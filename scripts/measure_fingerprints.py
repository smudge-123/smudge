"""
   scripts/measure_fingerprints.py

   Measurements related to fingerprints.
"""
import os
import sys
from datetime import datetime
import yaml
import argparse
import json
from pathlib import Path
from typing import Optional, Dict, List

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from smudge.measure.strength import measure_strength, summarize_strength_measurements
from smudge.measure.perplexity import measure_fp_perplexity
from smudge.common.utils import normalize_str_to_path, get_timestamp_uuid, save_yaml

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig,
    BitsAndBytesConfig,
)
from tqdm.auto import tqdm
from smudge.common.attacks import ATTACK_ALGOS


def add_args(parser: argparse.ArgumentParser) -> None:
    """
        Add the command-line arguments to the parser.
    """
    parser.add_argument(
        "config",
        type=os.path.abspath,
        help="Path to the measurement config YAML",
    )
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        required=False,
        help="Optional path to model checkpoint to override config model_id",
    )
    parser.add_argument(
        "--attack-dir",
        type=str,
        required=False,
        help="Optional path to attack directory containing attack.yaml to load an attacked model",
    )
    parser.add_argument(
        "--experiments-dir",
        type=str,
        required=False,
        help="Experiments directory path. Must be used together with --experiment-name. "
             "If neither are provided, auto-detects from model checkpoint path or fingerprint_dir in config.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        required=False,
        default=None,
        help="Experiment name. Must be used together with --experiments-dir. "
             "If neither are provided, auto-detects from model checkpoint path or fingerprint_dir in config.",
    )
    parser.add_argument(
        "--fingerprint-name",
        type=str,
        required=False,
        help="Fingerprint name/algorithm (e.g., 'perinucleus'). Auto-detects from model checkpoint or fingerprint_dir if not provided.",
    )
    parser.add_argument(
        "--fingerprint-timestamp",
        type=str,
        required=False,
        help="Fingerprint timestamp directory. Auto-detects from model checkpoint or fingerprint_dir if not provided.",
    )
    return


def get_experiment_and_fingerprint_info(
    model_checkpoint: Optional[str] = None,
    fingerprint_dir: Optional[str] = None,
    experiments_dir: Optional[str] = None,
    experiment_name: Optional[str] = None,
    fingerprint_name: Optional[str] = None,
    fingerprint_timestamp: Optional[str] = None,
    attack_dir: Optional[str] = None
) -> tuple[Path, str, str]:
    """
    Get the experiment directory and fingerprint info, either by auto-detecting from model checkpoint path,
    from fingerprint_dir in config, or using provided experiments_dir and experiment_name.
    
    Args:
        model_checkpoint: Path to the model checkpoint
        fingerprint_dir: Fingerprint directory from config
        experiments_dir: Optional experiments directory (must be used with experiment_name)
        experiment_name: Optional experiment name (must be used with experiments_dir)
        fingerprint_name: Optional fingerprint algorithm name
        fingerprint_timestamp: Optional fingerprint timestamp
        attack_dir: Optional attack directory to auto-detect experiment from
    
    Returns:
        Tuple of (experiment_dir, fingerprint_name, fingerprint_timestamp)
    """
    # Try auto-detect from attack directory first
    if attack_dir:
        path_parts = Path(attack_dir).parts
        
        # Expected: experiments/exp-name/attacks/attack-type/timestamp
        if 'experiments' in path_parts and 'attacks' in path_parts:
            try:
                exp_idx = path_parts.index('experiments')
                attacks_idx = path_parts.index('attacks')
                
                if attacks_idx > exp_idx + 1:
                    # Get experiment name (should be between experiments and attacks)
                    experiment_name = path_parts[exp_idx + 1]
                    experiments_dir = Path(*path_parts[:exp_idx + 1])
                    experiment_dir = experiments_dir / experiment_name
                    
                    # Now find the fingerprints in this experiment
                    fp_base = experiment_dir / "fingerprints"
                    if fp_base.exists():
                        # Find the fingerprint algorithm directory (e.g., rofl)
                        for fp_algo in fp_base.iterdir():
                            if fp_algo.is_dir():
                                fingerprint_name = fp_algo.name
                                # Find the timestamp directory
                                for fp_ts in fp_algo.iterdir():
                                    if fp_ts.is_dir():
                                        fingerprint_timestamp = fp_ts.name
                                        print(f"Auto-detected from attack directory:")
                                        print(f"  Experiment: {experiment_dir}")
                                        print(f"  Fingerprint: {fingerprint_name} / {fingerprint_timestamp}")
                                        return experiment_dir, fingerprint_name, fingerprint_timestamp
            except (ValueError, IndexError):
                pass  # Fall through to other methods
    # Check that either both or neither experiments_dir and experiment_name are provided
    if (experiments_dir is None) != (experiment_name is None):
        raise ValueError(
            "You must specify either BOTH --experiments-dir and --experiment-name, "
            "or NEITHER (to auto-detect from model checkpoint path or fingerprint_dir)"
        )
    
    if experiments_dir is not None and experiment_name is not None:
        # Manual specification
        experiments_dir = normalize_str_to_path(experiments_dir)
        experiment_dir = experiments_dir / experiment_name
        
        # If fingerprint info not provided, we need it
        if not fingerprint_name or not fingerprint_timestamp:
            raise ValueError(
                "When manually specifying experiment directory, you must also provide "
                "--fingerprint-name and --fingerprint-timestamp"
            )
        
        return experiment_dir, fingerprint_name, fingerprint_timestamp
    
    # Try auto-detect from model checkpoint path first
    if model_checkpoint:
        path_parts = Path(model_checkpoint).parts
        
        # Look for the path structure
        # Expected: experiment/fingerprints/algo/timestamp/trained/timestamp/checkpoints
        if 'fingerprints' in path_parts:
            try:
                fingerprints_idx = path_parts.index('fingerprints')
                
                if fingerprints_idx >= 1:
                    experiment_dir = Path(*path_parts[:fingerprints_idx])
                    
                    # Extract fingerprint name and timestamp if not provided
                    if not fingerprint_name and fingerprints_idx + 1 < len(path_parts):
                        fingerprint_name = path_parts[fingerprints_idx + 1]
                    if not fingerprint_timestamp and fingerprints_idx + 2 < len(path_parts):
                        fingerprint_timestamp = path_parts[fingerprints_idx + 2]
                    
                    print(f"Auto-detected from model checkpoint:")
                    print(f"  Experiment directory: {experiment_dir}")
                    print(f"  Fingerprint: {fingerprint_name} / {fingerprint_timestamp}")
                    return experiment_dir, fingerprint_name, fingerprint_timestamp
            except (ValueError, IndexError):
                pass  # Fall through to next method
    
    # Try auto-detect from fingerprint_dir in config
    if fingerprint_dir:
        path_parts = Path(fingerprint_dir).parts
        
        # Expected: experiment/fingerprints/algo/timestamp
        if 'fingerprints' in path_parts:
            try:
                fingerprints_idx = path_parts.index('fingerprints')
                
                if fingerprints_idx >= 1:
                    experiment_dir = Path(*path_parts[:fingerprints_idx])
                    
                    # Extract fingerprint name and timestamp
                    if not fingerprint_name and fingerprints_idx + 1 < len(path_parts):
                        fingerprint_name = path_parts[fingerprints_idx + 1]
                    if not fingerprint_timestamp and fingerprints_idx + 2 < len(path_parts):
                        fingerprint_timestamp = path_parts[fingerprints_idx + 2]
                    
                    print(f"Auto-detected from fingerprint_dir:")
                    print(f"  Experiment directory: {experiment_dir}")
                    print(f"  Fingerprint: {fingerprint_name} / {fingerprint_timestamp}")
                    return experiment_dir, fingerprint_name, fingerprint_timestamp
            except (ValueError, IndexError):
                pass
    
    raise ValueError(
        "Could not determine experiment directory and fingerprint info.\n"
        "Please specify --experiments-dir, --experiment-name, --fingerprint-name, and --fingerprint-timestamp explicitly,\n"
        "or ensure model checkpoint path or fingerprint_dir follows expected structure."
    )


def get_measurement_dir(experiment_dir: Path, measurement_type: str) -> Path:
    """
    Create and return a timestamped measurement directory at the experiment level.
    
    Args:
        experiment_dir: Root experiment directory
        measurement_type: Type of measurement (e.g., 'strength', 'perplexity')
    
    Returns:
        Path to the timestamped measurement directory
    """
    # Create measurement directory with timestamp at experiment level
    measurement_base = experiment_dir / "measurements" / measurement_type
    measurement_dir = measurement_base / get_timestamp_uuid()
    measurement_dir.mkdir(parents=True, exist_ok=False)  # has to be unique
    
    return measurement_dir


def load_cached_perplexities(fingerprint_dir: Path, perplexity_model: str) -> Optional[Dict]:
    """
    Load cached perplexity data for fingerprints if available.
    
    Args:
        fingerprint_dir: Directory containing fingerprints
        perplexity_model: Model ID used for perplexity computation
    
    Returns:
        Dictionary mapping fingerprint IDs to perplexity data, or None if not available
    """
    # Look for perplexity file matching the model
    model_name = perplexity_model.replace("/", "_")
    perplexity_file = fingerprint_dir / f"perplexities_{model_name}.jsonl"
    
    if not perplexity_file.exists():
        return None
    
    print(f"Found cached perplexities: {perplexity_file}")
    
    # Load the JSONL file
    perplexity_data = {}
    metadata = {}
    
    with open(perplexity_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            if i == 0 and data.get("_metadata"):
                metadata = data
            else:
                fp_id = data.get("fingerprint_id", i-1)
                perplexity_data[fp_id] = data
    
    # Verify metadata matches
    if metadata.get("perplexity_model") != perplexity_model:
        print(f"  Warning: Cached model ({metadata.get('perplexity_model')}) doesn't match expected ({perplexity_model})")
        return None
    
    print(f"  Loaded perplexities for {len(perplexity_data)} fingerprints")
    return perplexity_data


def measure_strength_fast_perplexity(
    fingerprint_dir: str,
    attack_config: Dict,
    baseline_results: Optional[List[Dict]] = None,
    cached_perplexities: Optional[Dict] = None
) -> tuple[int, int, List]:
    """
    Fast strength measurement for perplexity filtering attacks using cached perplexities.
    
    Args:
        fingerprint_dir: Directory containing fingerprints
        attack_config: Attack configuration dictionary
        baseline_results: Optional baseline (no-attack) results to filter weak fingerprints
        cached_perplexities: Cached perplexity data for fingerprints
    
    Returns:
        Tuple of (hits, total, metadata)
    """
    # Load fingerprints
    fp_file = Path(fingerprint_dir) / "fingerprints.yaml"
    with open(fp_file, 'r') as f:
        fingerprints = yaml.safe_load(f)
    
    # Get attack parameters
    attack_params = attack_config.get("attack_params", {})
    threshold = attack_params.get("perplexity_threshold", 100.0)
    use_log = attack_params.get("use_log_perplexity", True)
    num_tokens = attack_params.get("num_tokens_to_check", 10)
    
    print(f"\nFast perplexity-based strength measurement:")
    print(f"  Threshold: {threshold} ({'log-perplexity' if use_log else 'perplexity'})")
    print(f"  Tokens to check: {num_tokens}")
    
    # Extract baseline information if available
    baseline_hits = {}  # Maps fp_id to whether it was successful in baseline
    if baseline_results:
        for result in baseline_results:
            if "meta" in result:
                for meta in result["meta"]:
                    # Try both 'fp_id' and 'id' fields for compatibility
                    fp_id = meta.get("fp_id") or meta.get("id")
                    if fp_id is not None:
                        baseline_hits[fp_id] = meta.get("is_hit", False)
        
        successful = sum(1 for hit in baseline_hits.values() if hit)
        print(f"  Baseline: {successful}/{len(baseline_hits)} fingerprints worked without attack")
    else:
        # No baseline - assume all fingerprints work
        for i, fp in enumerate(fingerprints):
            fp_id = fp.get("id", i)
            baseline_hits[fp_id] = True
        print(f"  No baseline: assuming all {len(baseline_hits)} fingerprints work")
    
    # Count hits for ALL fingerprints
    hits = 0
    total = len(fingerprints)  # Always count all fingerprints
    metadata = []
    
    for i, fp in enumerate(fingerprints):
        fp_id = fp.get("id", i)
        
        # First check if this fingerprint worked in baseline
        baseline_worked = baseline_hits.get(fp_id, True)  # Default to True if no baseline
        
        if not baseline_worked:
            # Fingerprint didn't work in baseline, so it won't work under attack either
            is_hit = False
            metadata.append({
                "fp_id": fp_id,
                "baseline_worked": False,
                "perplexity": None,
                "is_blocked": None,
                "is_hit": False,
                "note": "Failed in baseline"
            })
        elif cached_perplexities and fp_id in cached_perplexities:
            # Fingerprint worked in baseline, check if attack blocks it
            perplexity_info = cached_perplexities[fp_id]
            
            # Calculate average perplexity over the specified number of tokens
            if use_log:
                # Use log perplexity (nats)
                per_token_values = perplexity_info.get("nll_nats_per_token", [])
            else:
                # Convert from log to regular perplexity
                import math
                per_token_values = [math.exp(x) for x in perplexity_info.get("nll_nats_per_token", [])]
            
            # Limit to num_tokens
            if per_token_values and num_tokens:
                per_token_values = per_token_values[:num_tokens]
            
            if per_token_values:
                avg_perplexity = sum(per_token_values) / len(per_token_values)
            else:
                avg_perplexity = 0.0
            
            # Check if it passes the filter (NOT blocked)
            is_blocked = avg_perplexity > threshold
            is_hit = not is_blocked  # Hit means the fingerprint still works despite attack
            
            metadata.append({
                "fp_id": fp_id,
                "baseline_worked": True,
                "perplexity": avg_perplexity,
                "is_blocked": is_blocked,
                "is_hit": is_hit
            })
        else:
            # No cached perplexity but fingerprint worked in baseline
            print(f"  Warning: No cached perplexity for fingerprint {fp_id}")
            is_hit = False  # Conservative: assume attack blocks it if we can't check
            metadata.append({
                "fp_id": fp_id,
                "baseline_worked": True,
                "perplexity": None,
                "is_blocked": None,
                "is_hit": False,
                "note": "No cached perplexity"
            })
        
        if is_hit:
            hits += 1
    
    return hits, total, metadata


def get_quant(quantization: str) -> BitsAndBytesConfig | None:
    """Get the quantization config from the config yaml."""
    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True)
    else:
        return None


if __name__ == "__main__":

    # get the config
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    args = parser.parse_args()
    
    config_path = args.config
    with open(config_path, "r", encoding="utf8") as file:
        config = yaml.safe_load(file)
    
    # Get experiment directory and fingerprint info
    experiment_dir, fingerprint_name, fingerprint_timestamp = get_experiment_and_fingerprint_info(
        model_checkpoint=args.model_checkpoint,
        fingerprint_dir=config.get("fingerprint_dir"),
        experiments_dir=args.experiments_dir,
        experiment_name=args.experiment_name,
        fingerprint_name=args.fingerprint_name,
        fingerprint_timestamp=args.fingerprint_timestamp,
        attack_dir=args.attack_dir
    )
    
    # Check if this exact measurement already exists
    skip_measurement = False
    if args.attack_dir:  # Attack measurement
        attack_dir = experiment_dir / "measurements" / config["type"]
        if attack_dir.exists():
            for existing_dir in attack_dir.iterdir():
                if existing_dir.is_dir():
                    metadata_file = existing_dir / "metadata.yaml"
                    if metadata_file.exists():
                        with open(metadata_file, 'r') as f:
                            meta = yaml.safe_load(f)
                        # Check if this is measurement for the same attack
                        if (meta.get("attacked", False) and 
                            meta.get("attack_directory") == args.attack_dir):
                            print(f"\n{'='*60}")
                            print("ATTACK TPR MEASUREMENT ALREADY EXISTS")
                            print(f"{'='*60}")
                            print(f"Directory: {existing_dir}")
                            print(f"Attack: {args.attack_dir}")
                            
                            # Show results
                            results_file = existing_dir / "results.yaml"
                            if results_file.exists():
                                with open(results_file, 'r') as f:
                                    results = yaml.safe_load(f)
                                if results.get("results"):
                                    first = results["results"][0]
                                    hits = first.get('hits', 0)
                                    total = first.get('num_fp', 0)
                                    if total > 0:
                                        tpr = (1 - hits/total) * 100
                                        print(f"Hits: {hits}/{total}")
                                        print(f"TPR (attack success): {tpr:.1f}%")
                            
                            print(f"{'='*60}")
                            print("Skipping measurement. Delete directory to recompute.")
                            skip_measurement = True
                            break
    elif not args.attack_dir:  # Baseline measurement
        baseline_dir = experiment_dir / "measurements" / config["type"]
        if baseline_dir.exists():
            for existing_dir in baseline_dir.iterdir():
                if existing_dir.is_dir():
                    metadata_file = existing_dir / "metadata.yaml"
                    if metadata_file.exists():
                        with open(metadata_file, 'r') as f:
                            meta = yaml.safe_load(f)
                        # Check if this is a baseline for the same fingerprints
                        if (not meta.get("attacked", False) and 
                            meta.get("fingerprint_name") == fingerprint_name and
                            meta.get("fingerprint_timestamp") == fingerprint_timestamp):
                            print(f"\n{'='*60}")
                            print("BASELINE MEASUREMENT ALREADY EXISTS")
                            print(f"{'='*60}")
                            print(f"Directory: {existing_dir}")
                            
                            # Show results
                            results_file = existing_dir / "results.yaml"
                            if results_file.exists():
                                with open(results_file, 'r') as f:
                                    results = yaml.safe_load(f)
                                if results.get("results"):
                                    first = results["results"][0]
                                    print(f"Hits: {first.get('hits')}/{first.get('num_fp')}")
                            
                            print(f"{'='*60}")
                            print("Skipping measurement. Delete directory to recompute.")
                            skip_measurement = True
                            break
    
    if skip_measurement:
        sys.exit(0)
    
    # Create timestamped measurement directory at experiment level
    measurement_dir = get_measurement_dir(experiment_dir, config["type"])
    
    print(f"\nMeasurement directory: {measurement_dir}")
    
    # Save the config file used for this measurement
    save_yaml(measurement_dir / "config.yaml", config)

    # Delay loading generation config until we know we need it (not in fast mode)
    generation_config = None
    quantization_config = None
    
    # Override model_id if --model-checkpoint is provided or auto-detect from attack
    if args.attack_dir and not args.model_checkpoint:
        # Auto-detect model from attack config
        attack_yaml_path = Path(args.attack_dir) / "attack.yaml"
        if attack_yaml_path.exists():
            with open(attack_yaml_path, "r", encoding="utf8") as file:
                attack_config_temp = yaml.safe_load(file)
            if "base_model_config" in attack_config_temp:
                auto_model = attack_config_temp["base_model_config"].get("model_id")
                if auto_model:
                    print(f"Auto-detected model from attack: {auto_model}")
                    config["eval_model"]["model_id"] = auto_model
    elif args.model_checkpoint:
        print(f"Overriding model checkpoint to: {args.model_checkpoint}")
        config["eval_model"]["model_id"] = args.model_checkpoint
    
    # Check if we can use fast perplexity mode (to potentially skip model loading)
    can_use_fast_mode = False
    if args.attack_dir and config["type"] == "strength":
        # Check if this is a perplexity filtering attack with cached data
        attack_yaml_path = Path(args.attack_dir) / "attack.yaml"
        with open(attack_yaml_path, "r", encoding="utf8") as file:
            attack_config_check = yaml.safe_load(file)
        
        if "base_model_config" in attack_config_check and "attack_params" in attack_config_check:
            # This is a perplexity filtering attack
            attack_params = attack_config_check.get("attack_params", {})
            perplexity_model = attack_params.get("perplexity_model_id", "openai-community/gpt2")
            
            # Check if cached perplexities exist
            fingerprint_dir = experiment_dir / "fingerprints" / fingerprint_name / fingerprint_timestamp
            cached_perplexities = load_cached_perplexities(fingerprint_dir, perplexity_model)
            
            if cached_perplexities:
                can_use_fast_mode = True
                print("\n✓ Fast mode available - will skip model loading for perplexity filtering attack")
    
    # Load the model (either attacked or standard) - skip if fast mode
    if can_use_fast_mode:
        # Create dummy objects for compatibility
        model = None
        tokenizer = None
        print("✓ Skipping model loading (not needed for fast perplexity measurement)")
    elif args.attack_dir:
        # Load generation config only when we need it
        if generation_config is None:
            generation_config = GenerationConfig.from_dict(config["generation_config"])
            quantization_config = get_quant(config.get("quantization"))
        # Load attacked model from attack.yaml in the attack directory
        attack_yaml_path = Path(args.attack_dir) / "attack.yaml"
        if not attack_yaml_path.exists():
            raise FileNotFoundError(f"attack.yaml not found in attack directory: {args.attack_dir}")
        
        print(f"Loading attacked model from: {attack_yaml_path}")
        with open(attack_yaml_path, "r", encoding="utf8") as file:
            attack_config = yaml.safe_load(file)
        
        # Determine attack type from config structure
        # LogitsAttackedModel expects: base_model, surrogate_model, detector_params
        if "base_model" in attack_config and "surrogate_model" in attack_config and "detector_params" in attack_config:
            attack_type = "logits_measurement"
        # RephraseAttackedModel expects: base_model_config, rephraser_config
        elif "base_model_config" in attack_config and "rephraser_config" in attack_config:
            attack_type = "rephrasing"
        # LogitSamplinAttackModel expects: base_model_config, attack_config
        elif "base_model_config" in attack_config and "attack_config" in attack_config:
            attack_type = "logit_sampling"
        # PerplexityFilteringAttack expects: base_model_config, attack_params
        elif "base_model_config" in attack_config and "attack_params" in attack_config:
            attack_type = "perplexity_filtering"
        else:
            raise ValueError(f"Unknown attack config format. Config keys: {list(attack_config.keys())}")
        
        if attack_type not in ATTACK_ALGOS:
            raise ValueError(f"Unknown attack type: {attack_type}")
        
        # Create the attacked model using the appropriate class
        attack_class = ATTACK_ALGOS[attack_type]["class"]
        model = attack_class.from_config(attack_config)
        
        # Get the tokenizer from the attacked model
        if hasattr(model, 'base_tokenizer'):
            tokenizer = model.base_tokenizer
        elif hasattr(model, 'tokenizer'):
            tokenizer = model.tokenizer
        else:
            raise AttributeError("Attacked model must have base_tokenizer or tokenizer attribute")
        
        # Merge generation overrides onto the attacked model's existing config
        gen_overrides = config.get("generation_config", {})
        try:
            if hasattr(model, 'base_model') and hasattr(model.base_model, 'generation_config'):
                gc = model.base_model.generation_config
            elif hasattr(model, 'model') and hasattr(model.model, 'generation_config'):
                gc = model.model.generation_config
            else:
                gc = None
            if gc is not None:
                for k, v in gen_overrides.items():
                    setattr(gc, k, v)
        except Exception:
            pass
            
        print(f"Loaded {attack_type} attack")
    else:
        # Standard model loading (no attack)
        # Load generation config only when we need it
        if generation_config is None:
            generation_config = GenerationConfig.from_dict(config["generation_config"])
            quantization_config = get_quant(config.get("quantization"))
        
        tokenizer = AutoTokenizer.from_pretrained(
            config["eval_model"]["model_id"], use_fast=False
        )
        # Load model with its default GenerationConfig, then apply overrides
        model = AutoModelForCausalLM.from_pretrained(
            config["eval_model"]["model_id"],
            device_map=config["eval_model"]["device_map"],
            quantization_config=quantization_config,
        )
        try:
            gen_overrides = config.get("generation_config", {})
            gc = getattr(model, 'generation_config', None)
            if gc is not None:
                for k, v in gen_overrides.items():
                    setattr(gc, k, v)
        except Exception:
            pass
        model.eval()
        print("Loaded standard model (no attack)")

    # Reconstruct fingerprint directory for the measurement functions
    fingerprint_dir = experiment_dir / "fingerprints" / fingerprint_name / fingerprint_timestamp
    
    # Check for fast perplexity measurement opportunity (if not already done)
    use_fast_perplexity = can_use_fast_mode
    baseline_results = None
    
    if use_fast_perplexity:
        # Look for baseline results
        baseline_dir = experiment_dir / "measurements" / "strength"
        if baseline_dir.exists():
            for msmt_dir in sorted(baseline_dir.iterdir()):
                if msmt_dir.is_dir():
                    results_file = msmt_dir / "results.yaml"
                    metadata_file = msmt_dir / "metadata.yaml"
                    if results_file.exists() and metadata_file.exists():
                        with open(metadata_file, 'r') as f:
                            meta = yaml.safe_load(f)
                        if not meta.get("attacked", False):
                            # Found baseline measurement
                            with open(results_file, 'r') as f:
                                baseline_data = yaml.safe_load(f)
                            baseline_results = baseline_data.get("results", [])
                            print(f"Found baseline results from: {msmt_dir}")
                            break
    
    # Collect all measurement results
    all_results = []
    
    # conduct measurements
    if use_fast_perplexity and config["type"] == "strength":
        # Fast path for perplexity filtering attacks
        print("\n" + "="*60)
        print("FAST PERPLEXITY-BASED STRENGTH MEASUREMENT")
        print("="*60)
        
        # We only need to run this once since perplexity filtering doesn't depend on generation params
        hit_cnt, num_fp, metas = measure_strength_fast_perplexity(
            str(fingerprint_dir),
            attack_config_check,
            baseline_results,
            cached_perplexities
        )
        
        # Create a report for each measurement param (for compatibility)
        for msmt_params in config["measurement_params"]:
            report = {
                "eval_model": config["eval_model"],
                "hits": hit_cnt,
                "num_fp": num_fp,
                "gen_params": msmt_params,
                "meta": metas,
                "fast_mode": True
            }
            all_results.append(report)
        
        if num_fp > 0:
            print(f"\nMeasurement completed: {hit_cnt}/{num_fp} hits (detection rate: {hit_cnt/num_fp*100:.1f}%)")
            print(f"Attack success rate (TPR): {(1 - hit_cnt/num_fp)*100:.1f}%")
        else:
            print(f"\nMeasurement completed: {hit_cnt}/{num_fp} hits (no valid fingerprints to test)")
        print("="*60)
    else:
        # Standard measurement path
        for msmt_params in tqdm(
            config["measurement_params"], desc=f"Measuring fp {config['type']}"
        ):
            # measurement routine
            if config["type"] == "strength":
                hit_cnt, num_fp, metas = measure_strength(
                    str(fingerprint_dir), model, tokenizer, msmt_params
                )

                # prep the measurement report to be dumped
                report = {
                    "eval_model": config["eval_model"],
                    "hits": hit_cnt,
                    "num_fp": num_fp,
                    "gen_params": msmt_params,
                    "meta": metas
                }
                all_results.append(report)
                
                # print out a brief
                print(f"Measurement completed: {hit_cnt}/{num_fp} hits.")
                
            elif config["type"] == "perplexity":
                results, num_fp = measure_fp_perplexity(
                    str(fingerprint_dir), model, tokenizer, msmt_params
                )

                # prep the measurement report to be dumped
                report = {
                    "eval_model": config["eval_model"],
                    "num_fp": num_fp,
                    "ppl_params": msmt_params,
                    "results": results
                }
                all_results.append(report)
            else:
                raise ValueError(f"Measurement type {config['type']} is not implemented!")
    
    # Save all results in a single results.yaml file
    results_data = {
        "measurement_type": config["type"],
        "model_checkpoint": args.model_checkpoint or config["eval_model"]["model_id"],
        "attack_dir": args.attack_dir,
        "fingerprint_dir": str(fingerprint_dir),
        "timestamp": datetime.now().isoformat(),
        "results": all_results
    }
    save_yaml(measurement_dir / "results.yaml", results_data)
    
    # Save metadata if applicable
    metadata = {
        "experiment_dir": str(experiment_dir),
        "fingerprint_name": fingerprint_name,
        "fingerprint_timestamp": fingerprint_timestamp,
        "measurement_timestamp": measurement_dir.name,
        "attacked": args.attack_dir is not None,
    }
    if args.attack_dir:
        metadata["attack_directory"] = args.attack_dir
    save_yaml(measurement_dir / "metadata.yaml", metadata)
    
    # save/update the summary
    if config["type"] == "strength":
        # Update summary at the experiment level
        summarize_strength_measurements(
            str(experiment_dir / "measurements"),
            save_csv=True
        )
    
    print(f"\nResults saved in: {measurement_dir}")
    print(f"  - config.yaml: Measurement configuration")
    print(f"  - results.yaml: Measurement results")
    print(f"  - metadata.yaml: Measurement metadata")
    
