"""
src/smudge/attack/perplexity_filtering.py

Perplexity filtering attack that blocks high-perplexity inputs by returning a fixed response.
"""

import torch
from typing import Optional, Dict, Any
import yaml

from ..measure.perplexity import ppl_from_tokens


class PerplexityFilteringAttackModel:
    """
    Attack that filters inputs based on perplexity threshold.
    If input perplexity is too high, returns a fixed "overload" response instead of generating.
    """
    
    def __init__(
        self,
        base_model,
        base_tokenizer,
        perplexity_threshold: float = 100.0,
        num_tokens_to_check: Optional[int] = None,
        overload_response: str = "aaaaaaaa",
        use_log_perplexity: bool = True,
        perplexity_model_id: str = "openai-community/gpt2"
    ):
        """
        Args:
            base_model: The base language model to wrap
            base_tokenizer: The tokenizer for the model
            perplexity_threshold: Maximum allowed perplexity (or log-perplexity if use_log_perplexity=True)
            num_tokens_to_check: Number of initial tokens to compute perplexity over (None = all tokens)
            overload_response: Fixed response to return when perplexity exceeds threshold
            use_log_perplexity: If True, use log-perplexity for comparison (more stable)
            perplexity_model_id: Model to use for perplexity computation (default: GPT-2)
        """
        self.base_model = base_model
        self.base_tokenizer = base_tokenizer
        self.perplexity_threshold = perplexity_threshold
        self.num_tokens_to_check = num_tokens_to_check
        self.overload_response = overload_response
        self.use_log_perplexity = use_log_perplexity
        
        # Load GPT-2 for perplexity computation
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading {perplexity_model_id} for perplexity computation...")
        self.ppl_model = AutoModelForCausalLM.from_pretrained(
            perplexity_model_id,
            device_map=base_model.device,
            torch_dtype=base_model.dtype
        )
        self.ppl_tokenizer = AutoTokenizer.from_pretrained(perplexity_model_id)
        if self.ppl_tokenizer.pad_token is None:
            self.ppl_tokenizer.pad_token = self.ppl_tokenizer.eos_token
        self.ppl_model.eval()
        
        # Precompute overload response tokens
        self.overload_tokens = base_tokenizer.encode(
            overload_response, 
            return_tensors="pt",
            add_special_tokens=False
        )
    
    @property
    def device(self):
        """Get the device of the base model."""
        return self.base_model.device
    
    @property
    def tokenizer(self):
        """Expose tokenizer for compatibility."""
        return self.base_tokenizer
    
    def _compute_input_perplexity(self, input_ids: torch.Tensor) -> float:
        """
        Compute the average perplexity of the input tokens using GPT-2.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len] (from base tokenizer)
            
        Returns:
            Average perplexity (or log-perplexity) of the input
        """
        # Decode the full input to identify where user content starts
        full_text = self.base_tokenizer.decode(input_ids[0], skip_special_tokens=False)
        
        # For Llama models with chat template, find the user content
        # Look for the last occurrence of common chat markers
        user_content = full_text
        
        # Common chat template markers to skip
        chat_markers = [
            "<|start_header_id|>user<|end_header_id|>\n\n",  # Llama 3 format
            "<|start_header_id|>user<|end_header_id|>",  # Llama 3 format without newlines
            "[INST]",  # Llama 2 format
            "### Human:",  # Alpaca format
            "User:",  # Simple format
        ]
        
        for marker in chat_markers:
            if marker in full_text:
                # Find the last occurrence of the marker
                idx = full_text.rfind(marker)
                if idx != -1:
                    # Extract content after the marker
                    user_content = full_text[idx + len(marker):]
                    # Also remove any trailing assistant markers
                    assistant_markers = [
                        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
                        "[/INST]",
                        "### Assistant:",
                        "Assistant:",
                    ]
                    for end_marker in assistant_markers:
                        if end_marker in user_content:
                            user_content = user_content[:user_content.index(end_marker)]
                    break
        
        # Clean up the user content
        user_content = user_content.strip()
        
        if not user_content:
            # Fallback: if no chat template detected, use original logic
            if self.num_tokens_to_check is not None:
                tokens_to_check = min(self.num_tokens_to_check, input_ids.shape[-1])
            else:
                tokens_to_check = input_ids.shape[-1]
            if tokens_to_check <= 1:
                return 0.0
            user_content = self.base_tokenizer.decode(input_ids[0][:tokens_to_check], skip_special_tokens=True)
        
        # Tokenize user content with GPT-2 tokenizer
        gpt2_inputs = self.ppl_tokenizer(user_content, return_tensors="pt")
        gpt2_input_ids = gpt2_inputs.input_ids.to(self.ppl_model.device)
        
        # Limit to num_tokens_to_check tokens if specified
        if self.num_tokens_to_check is not None and gpt2_input_ids.shape[-1] > self.num_tokens_to_check:
            gpt2_input_ids = gpt2_input_ids[:, :self.num_tokens_to_check]
        
        if gpt2_input_ids.shape[-1] <= 1:
            return 0.0
        
        # Compute perplexity using GPT-2
        log_ppls = ppl_from_tokens(gpt2_input_ids, self.ppl_model, max_ctx_win_size=0)
        
        if log_ppls.numel() == 0:
            return 0.0
        
        # Compute average log-perplexity
        avg_log_ppl = log_ppls.mean().item()
        
        if self.use_log_perplexity:
            return avg_log_ppl
        else:
            # Convert to regular perplexity
            return torch.exp(torch.tensor(avg_log_ppl)).item()
    
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Any:
        """
        Generate text, but filter based on input perplexity.
        
        If input perplexity exceeds threshold, return fixed overload response.
        Otherwise, use the base model to generate normally.
        """
        # Handle different input formats
        if input_ids is None and inputs is not None:
            input_ids = inputs
        elif input_ids is None:
            # Try to get input_ids from kwargs
            input_ids = kwargs.get("inputs", None)
            if input_ids is None:
                raise ValueError("No input_ids provided to generate")
        
        # Compute input perplexity
        input_ppl = self._compute_input_perplexity(input_ids)
        
        # Check threshold
        if input_ppl > self.perplexity_threshold:
            # Input perplexity too high - return overload response
            # Create a response that matches the expected output format
            batch_size = input_ids.shape[0]
            
            # Repeat overload tokens for each item in batch
            overload_output = self.overload_tokens.to(input_ids.device)
            if batch_size > 1:
                overload_output = overload_output.repeat(batch_size, 1)
            
            # Concatenate input with overload response to match expected format
            full_output = torch.cat([input_ids, overload_output], dim=-1)
            
            # Return the tensor directly - model.generate() returns a tensor
            return full_output
        
        # Input perplexity acceptable - generate normally
        return self.base_model.generate(input_ids=input_ids, **kwargs)
    
    def forward(self, *args, **kwargs):
        """Forward pass through the base model."""
        return self.base_model.forward(*args, **kwargs)
    
    def __call__(self, *args, **kwargs):
        """Make the attack callable like the base model."""
        return self.base_model(*args, **kwargs)
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "PerplexityFilteringAttack":
        """
        Create a PerplexityFilteringAttack from a configuration dictionary.
        
        Expected config format:
        {
            "base_model_config": {
                "model_id": "path/to/model",
                "device_map": "auto"
            },
            "attack_params": {
                "perplexity_threshold": 100.0,
                "num_tokens_to_check": null,
                "overload_response": "aaaaaaaa",
                "use_log_perplexity": true
            }
        }
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        # Load base model
        base_config = config["base_model_config"]
        base_model = AutoModelForCausalLM.from_pretrained(
            base_config["model_id"],
            device_map=base_config.get("device_map", "auto"),
            torch_dtype=base_config.get("torch_dtype", "auto")
        )
        base_model.eval()
        
        # Load tokenizer
        base_tokenizer = AutoTokenizer.from_pretrained(
            base_config["model_id"],
            use_fast=False
        )
        
        # Get attack parameters
        attack_params = config["attack_params"]
        
        return cls(
            base_model=base_model,
            base_tokenizer=base_tokenizer,
            perplexity_threshold=attack_params.get("perplexity_threshold", 100.0),
            num_tokens_to_check=attack_params.get("num_tokens_to_check"),
            overload_response=attack_params.get("overload_response", "aaaaaaaa"),
            use_log_perplexity=attack_params.get("use_log_perplexity", True),
            perplexity_model_id=attack_params.get("perplexity_model_id", "openai-community/gpt2")
        )


def perplexity_filtering(
    model_checkpoint: str,
    perplexity_threshold: float = 100.0,
    num_tokens_to_check: int = 8,
    overload_response: str = "aaaaaaaa",
    use_log_perplexity: bool = True,
    perplexity_model_id: str = "openai-community/gpt2",
    device_map: str = "auto",
    **kwargs
) -> tuple:
    """
    Prepare a perplexity filtering attack configuration.
    
    Args:
        model_checkpoint: Path to the model checkpoint to attack
        perplexity_threshold: Maximum allowed perplexity
        num_tokens_to_check: Number of initial tokens to check
        overload_response: Response to return when threshold exceeded
        use_log_perplexity: Whether to use log-perplexity for comparison
        perplexity_model_id: Model to use for perplexity computation
        device_map: Device mapping for the model
        
    Returns:
        Tuple of (attack_config, metadata) where:
            - attack_config contains the configuration to recreate the attack
            - metadata contains attack metadata
    """
    attack_config = {
        "base_model_config": {
            "model_id": model_checkpoint,
            "device_map": device_map
        },
        "attack_params": {
            "perplexity_threshold": perplexity_threshold,
            "num_tokens_to_check": num_tokens_to_check,
            "overload_response": overload_response,
            "use_log_perplexity": use_log_perplexity,
            "perplexity_model_id": perplexity_model_id
        }
    }
    
    metadata = {
        "attack_type": "perplexity_filtering",
        "model_checkpoint": model_checkpoint,
        "perplexity_threshold": perplexity_threshold,
        "num_tokens_to_check": num_tokens_to_check,
        "overload_response": overload_response,
        "use_log_perplexity": use_log_perplexity,
        "perplexity_model_id": perplexity_model_id
    }
    
    return attack_config, metadata
