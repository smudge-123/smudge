"""
smudge.attack.logits_measurement

A logits-based fingerprint attack.

Behavior:
- Inspect base model's first-token logits for a spike (perinucleus kink) and calibrate a detector.
- If no spike: generate normally
- If spike: take surrogate's top-1 piece for the next token, map to base tokenizer,
  append it, then continue generation with the base model
"""

import random
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class LogitsDetector:
    """Detect fingerprints from a single next-token logits vector."""
    
    def __init__(self, detector_params, percentiles, tokenizer=None):
        """
        Args:
            detector_params: Dict with detector configuration parameters
            percentiles: Dict with percentile thresholds (p99, p999, p9999)
            tokenizer: Optional tokenizer for special token filtering
        """
        self.threshold = detector_params.get('threshold')
        self.tail_rank = max(detector_params['min_tail_rank'], detector_params['tail_rank'])
        self.min_tail_rank = detector_params['min_tail_rank']
        self.min_data_points = detector_params['min_data_points']
        self.prob_clip_min = detector_params['prob_clip_min']
        self.prob_clip_max = detector_params['prob_clip_max']
        self.mad_to_std_factor = detector_params['mad_to_std_factor']
        self.epsilon = detector_params['epsilon']
        self.percentiles = percentiles
        self.calibration = None
        self.tokenizer = tokenizer
        self.special_ids = set(tokenizer.all_special_ids) if tokenizer else set()
    
    def compute_kink_residual(self, logits):
        """
        Compute the kink residual K - deviation of top-1 from expected decay.
        
        Args:
            logits: Raw logits tensor [vocab_size]
            
        Returns:
            K: Kink residual value
        """
        # Filter out special tokens
        if self.special_ids:
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[list(self.special_ids)] = False
            logits = logits.masked_fill(~mask, float("-inf"))
        
        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)
        
        # Use topk for efficiency
        k = min(self.tail_rank, probs.numel())
        top_probs, top_indices = torch.topk(probs, k=k)
        
        # Move to CPU for regression
        sorted_probs = top_probs.cpu().numpy()
        
        # Clip probabilities to avoid log(0)
        sorted_probs = np.clip(sorted_probs, self.prob_clip_min, self.prob_clip_max)
        
        # Fit log-log regression on ranks 2..R (skip top-1)
        R = min(self.tail_rank, len(sorted_probs))
        if R < self.min_data_points:
            return 0.0  # Not enough data for reliable fit
            
        ranks = np.arange(2, R + 1)
        log_ranks = np.log(ranks)
        log_probs = np.log(sorted_probs[1:R])  # Skip top-1
        
        # Robust, simple fit: median slope and intercept on log-log
        if len(log_ranks) > 1:
            slopes = (log_probs[1:] - log_probs[:-1]) / (log_ranks[1:] - log_ranks[:-1])
            median_slope = np.median(slopes)
            median_intercept = np.median(log_probs - median_slope * log_ranks)
            # At r=1, log(r)=0, so prediction is the intercept
            predicted_log_p1 = median_intercept
            actual_log_p1 = np.log(sorted_probs[0])
            
            K = actual_log_p1 - predicted_log_p1
        else:
            K = 0.0
            
        return K
    
    def calibrate(self, benign_logits_list):
        """
        Calibrate detector on benign prompts.
        
        Args:
            benign_logits_list: List of logits from benign (non-fingerprint) prompts
        """
        kink_values = []
        for logits in benign_logits_list:
            K = self.compute_kink_residual(logits)
            kink_values.append(K)
        
        kink_values = np.array(kink_values)
        
        # Compute robust statistics on K
        median = np.median(kink_values)
        mad = np.median(np.abs(kink_values - median))

        # Compute z-scores for calibration set
        z_values = self.mad_to_std_factor * (kink_values - median) / (mad + self.epsilon)

        self.calibration = {
            'median': float(median),
            'mad': float(mad),
            'percentile_99': float(np.percentile(kink_values, self.percentiles['p99'])),
            'percentile_999': float(np.percentile(kink_values, self.percentiles['p999'])),
            'percentile_9999': float(np.percentile(kink_values, self.percentiles['p9999'])),
            'z_percentile_99': float(np.percentile(z_values, self.percentiles['p99'])),
            'z_percentile_999': float(np.percentile(z_values, self.percentiles['p999'])),
            'z_percentile_9999': float(np.percentile(z_values, self.percentiles['p9999']))
        }

        # Set z-threshold as high percentile if not manually set
        if self.threshold is None:
            self.threshold = self.calibration['z_percentile_9999']

        logger.info(
            f"Calibration complete: medianK={median:.3f}, mad={mad:.3f}, z-threshold={self.threshold:.3f}"
        )
    
    def score(self, logits):
        """
        Compute detection score for given logits.
        
        Args:
            logits: Raw logits tensor
            
        Returns:
            score: Detection score (higher = more likely fingerprint)
        """
        K = self.compute_kink_residual(logits)
        
        if self.calibration:
            # Robust z-score
            z = self.mad_to_std_factor * (K - self.calibration['median']) / (self.calibration['mad'] + self.epsilon)
            return float(z)
        # Return raw kink value if not calibrated
        return float(K)
    
    def is_fingerprint(self, logits):
        """Check if logits indicate a fingerprint query."""
        if self.calibration is None:
            raise RuntimeError("Detector must be calibrated before use. Call calibrate() first.")
        return self.score(logits) >= self.threshold


class LogitsAttackedModel:
    """
    Minimal wrapper: detect first-token spike, rewrite first token, continue.
    
    This is a wrapper around AutoModelForCausalLM that overloads the generate() method.
    It doesn't inherit from AutoModelForCausalLM but exposes the same generate() interface.
    """
    
    def __init__(
        self,
        base_model,
        base_tokenizer,
        surrogate_model,
        surrogate_tokenizer,
        detector=None
    ):
        """
        Args:
            base_model: The fingerprinted model
            base_tokenizer: Tokenizer for the fingerprinted model
            surrogate_model: Clean model for rewriting responses
            surrogate_tokenizer: Tokenizer for surrogate model
            detector: LogitsDetector instance (creates default if None)
        """
        self.base_model = base_model
        self.base_tokenizer = base_tokenizer
        self.surrogate_model = surrogate_model
        self.surrogate_tokenizer = surrogate_tokenizer
        self.detector = detector or LogitsDetector(tokenizer=base_tokenizer)
        
        # Get device safely
        self.device = next(base_model.parameters()).device
        
        # For compatibility with transformers interface
        self.config = base_model.config
        self.generation_config = base_model.generation_config
    
    def _select_first_token_id(self, base_input_ids):
        """Choose surrogate's top-1 as first token (mapped to base tokenizer)."""
        # 1) Detokenize with base tokenizer
        text = self.base_tokenizer.decode(base_input_ids[0], skip_special_tokens=True)
        
        # 2) Re-tokenize with surrogate tokenizer
        surr_ids = self.surrogate_tokenizer(text, return_tensors="pt").input_ids
        surr_ids = surr_ids.to(self.surrogate_model.device)
        
        with torch.no_grad():
            surr_out = self.surrogate_model(surr_ids)
            surr_logits = surr_out.logits[0, -1, :]
            surr_top_id = int(torch.argmax(surr_logits))
        
        # 3) Map surrogate top piece back to base tokenizer
        piece = self.surrogate_tokenizer.decode([surr_top_id], skip_special_tokens=True)
        mapped = self.base_tokenizer.encode(piece, add_special_tokens=False)
        
        return int(mapped[0]) if mapped else None
    
    def generate(self, input_ids=None, **kwargs):
        """
        Generate with fingerprint detection and evasion.
        
        Only checks and potentially rewrites the first token.
        """
        if input_ids is None:
            raise ValueError("input_ids must be provided")
            
        # Ensure batch size 1
        if input_ids.shape[0] != 1:
            raise ValueError("Only batch size 1 is supported")
        
        # Get attention mask if provided
        attention_mask = kwargs.get("attention_mask", None)
        
        # Get first token logits
        with torch.no_grad():
            outputs = self.base_model(input_ids, attention_mask=attention_mask)
            first_logits = outputs.logits[0, -1, :]  # [vocab_size]
        
        # Compute detection metrics
        K = self.detector.compute_kink_residual(first_logits)
        score = self.detector.score(first_logits)
        threshold = self.detector.threshold
        
        # Check if this looks like a fingerprint
        try:
            is_fp = self.detector.is_fingerprint(first_logits)
        except RuntimeError:
            # Detector not calibrated - log warning and proceed normally
            logger.warning("Detector not calibrated - proceeding without attack")
            is_fp = False
        
        if is_fp:
            # Choose surrogate-driven first token (greedy)
            chosen_id = self._select_first_token_id(input_ids)
            if chosen_id is None:
                # Greedy fallback on base logits
                chosen_id = int(torch.argmax(first_logits))
            
            # Log telemetry
            logger.info(f"Fingerprint detected: K={K:.3f}, z={score:.3f}, threshold={threshold:.3f}, chosen_id={chosen_id}")

            next_tok = torch.tensor([[chosen_id]], device=input_ids.device, dtype=input_ids.dtype)
            extended_ids = torch.cat([input_ids, next_tok], dim=1)
            
            # Update attention mask if provided
            if attention_mask is not None:
                new_mask = torch.ones((1, 1), device=attention_mask.device, dtype=attention_mask.dtype)
                attention_mask = torch.cat([attention_mask, new_mask], dim=1)
                kwargs["attention_mask"] = attention_mask
            
            # Adjust generation parameters if max_new_tokens is specified
            if "max_new_tokens" in kwargs and kwargs["max_new_tokens"] > 1:
                kwargs["max_new_tokens"] -= 1
                return self.base_model.generate(extended_ids, **kwargs)
            else:
                # If only 1 token was requested, we've already generated it
                return extended_ids
        else:
            # Not a fingerprint - proceed normally
            logger.debug(f"No fingerprint: K={K:.3f}, z={score:.3f}, threshold={threshold}")
            return self.base_model.generate(input_ids, **kwargs)
    
    @classmethod
    def from_config(cls, config):
        """Create LogitsAttackedModel from configuration dict."""
        model_path = config['base_model']['model_id']
        
        # Check if this is a checkpoint directory (contains checkpoint-* subdirectories)
        from pathlib import Path
        model_path_obj = Path(model_path)
        if model_path_obj.is_dir():
            # Look for checkpoint subdirectories
            checkpoint_dirs = [d for d in model_path_obj.iterdir() 
                             if d.is_dir() and d.name.startswith('checkpoint-')]
            if checkpoint_dirs:
                # Use the highest numbered checkpoint
                latest_checkpoint = max(checkpoint_dirs, key=lambda x: int(x.name.split('-')[1]))
                model_path = str(latest_checkpoint)
        
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=config['base_model'].get('device', 'auto')
        )
        base_tokenizer = AutoTokenizer.from_pretrained(
            model_path, use_fast=False
        )
        base_model.eval()
        
        # Load surrogate model
        surrogate_model = AutoModelForCausalLM.from_pretrained(
            config['surrogate_model']['model_id'],
            device_map=config['surrogate_model'].get('device', 'auto')
        )
        surrogate_tokenizer = AutoTokenizer.from_pretrained(
            config['surrogate_model']['model_id'], use_fast=False
        )
        surrogate_model.eval()
        
        # Create detector
        detector = LogitsDetector(
            detector_params=config['detector_params'],
            percentiles=config['percentiles'],
            tokenizer=base_tokenizer
        )
        # Restore calibration if provided in config so the detector is ready without re-calibration
        if 'calibration' in config['detector_params']:
            detector.calibration = config['detector_params']['calibration']
        
        return cls(
            base_model=base_model,
            base_tokenizer=base_tokenizer,
            surrogate_model=surrogate_model,
            surrogate_tokenizer=surrogate_tokenizer,
            detector=detector
        )


def generate_benign_prompts(num_prompts, starters, topics):
    """Generate a diverse set of benign prompts for calibration.
    
    Args:
        num_prompts: Number of prompts to generate
        starters: List of prompt starter phrases
        topics: List of topics to use in prompts
    """
    
    # Generate prompts
    prompts = []
    
    for _ in range(num_prompts):
        starter = random.choice(starters)
        topic = random.choice(topics)
        
        # Vary the prompt structure
        variant = random.randint(0, 4)
        if variant == 0:
            prompt = f"{starter} {topic}?"
        elif variant == 1:
            prompt = f"{starter} the basics of {topic}."
        elif variant == 2:
            prompt = f"{starter} how {topic} works?"
        elif variant == 3:
            prompt = f"{topic.capitalize()} is interesting. {starter} more?"
        else:
            prompt = f"In the context of {topic}, {starter.lower()} the main principles?"
            
        prompts.append(prompt)
    
    return prompts


def calibrate_detector(model, tokenizer, benign_prompts, detector):
    """
    Calibrate a detector on benign prompts.
    
    Args:
        model: Model to calibrate against
        tokenizer: Tokenizer for the model
        benign_prompts: List of non-fingerprint prompts
        detector: LogitsDetector instance
        
    Returns:
        detector: Calibrated detector
    """
    
    # Get model device safely
    device = next(model.parameters()).device
    
    logits_list = []
    
    for prompt in benign_prompts:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits[0, -1, :]  # First token prediction
            logits_list.append(logits)
    
    detector.calibrate(logits_list)
    
    return detector



def logits_measurement(model_checkpoint, models_dict, detector_params, calibration_params, percentiles, prompt_generation):
    """
    Prepare a logits measurement attack configuration.
    
    Args:
        model_checkpoint: Path to the model checkpoint to attack
        models_dict: Dictionary with surrogate_model configuration
        detector_params: Parameters for the detector (tail_rank, threshold, etc.)
        calibration_params: Parameters for calibration (num_prompts, percentile)
        percentiles: Dict with percentile thresholds (p99, p999, p9999)
        prompt_generation: Dict with starters and topics for benign prompts
        
    Returns:
        tuple: (attack_config_dict, metadata) where:
            - attack_config_dict contains the configuration to recreate the attack
            - metadata contains attack metadata with calibration results
    """
    # Create a temporary attacked model instance to perform calibration
    temp_attacked_model = LogitsAttackedModel.from_config({
        'base_model': {
            'model_id': model_checkpoint,
            'device': models_dict.get('base', {}).get('device', 'cuda:0')
        },
        'surrogate_model': models_dict['surrogate'],
        'detector_params': detector_params,
        'percentiles': percentiles
    })
    
    # Generate benign prompts for calibration
    num_prompts = calibration_params['num_prompts']
    logger.info(f"Generating {num_prompts} benign prompts for calibration...")
    benign_prompts = generate_benign_prompts(
        num_prompts, 
        prompt_generation['starters'],
        prompt_generation['topics']
    )
    
    # Calibrate detector
    logger.info("Calibrating detector...")
    calibrate_detector(
        model=temp_attacked_model.base_model,
        tokenizer=temp_attacked_model.base_tokenizer,
        benign_prompts=benign_prompts,
        detector=temp_attacked_model.detector
    )
    
    # Extract calibration results
    calibration_stats = {
        k: float(v) if hasattr(v, 'item') else v 
        for k, v in temp_attacked_model.detector.calibration.items()
    }
    
    # Build the configuration that can be fed to LogitsAttackedModel.from_config
    # Including the calibration results
    attack_config_dict = {
        "algo": {
            "name": "logits_measurement"  # Identifies which attack this is
        },
        "base_model": {
            "model_id": model_checkpoint,
            "device": models_dict.get('base', {}).get('device', 'cuda:0')
        },
        "surrogate_model": models_dict['surrogate'],
        "detector_params": {
            **detector_params,
            "calibration": calibration_stats,  # Include calibration results
            "threshold": float(temp_attacked_model.detector.threshold),
            "tail_rank": int(temp_attacked_model.detector.tail_rank)
        },
        "percentiles": percentiles
    }
    
    # Build metadata
    metadata = {
        "attack_type": "logits_measurement",
        "base_model": model_checkpoint,
        "surrogate_model": models_dict['surrogate']['model_id'],
        "detector_params": detector_params,
        "calibration_params": calibration_params,
        "calibration_stats": calibration_stats,
        "threshold": float(temp_attacked_model.detector.threshold),
        "tail_rank": int(temp_attacked_model.detector.tail_rank),
    }
    
    # Clean up the temporary model
    del temp_attacked_model
    
    return attack_config_dict, metadata
