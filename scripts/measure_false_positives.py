"""
scripts/measure_false_positives.py

Measure false positive rates - how often attacks mistakenly defend against benign queries.
"""
import os
import sys
from datetime import datetime
import yaml
import argparse
import json
import math
from pathlib import Path
from typing import Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from smudge.measure.false_positives import measure_fp_false_positives
from smudge.common.utils import normalize_str_to_path, get_timestamp_uuid, save_yaml

from transformers import (AutoTokenizer, 
                          AutoModelForCausalLM, 
                          GenerationConfig, 
                          BitsAndBytesConfig)
from smudge.common.attacks import ATTACK_ALGOS


def add_args(parser: argparse.ArgumentParser) -> None:
    """Add command-line arguments to the parser."""
    parser.add_argument(
        "config",
        type=os.path.abspath,
        help="Path to the false positive measurement config YAML",
    )
    parser.add_argument(
        "--attack-dir",
        type=str,
        required=True,
        help="Path to attack directory containing attack.yaml",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="/path/to/wildchats",
        help="Path to benign queries dataset",
    )
    parser.add_argument(
        "--precomputed-perplexities",
        type=str,
        default="/path/to/wildchat/perplexities",
        help="Path to precomputed perplexities file in JSONL format (if available)",
    )
    parser.add_argument(
        "--experiments-dir",
        type=str,
        required=False,
        help="Experiments directory path. Must be used with --experiment-name.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        required=False,
        help="Experiment name. Must be used with --experiments-dir.",
    )
    return


def get_experiment_dir(
    attack_dir: str,
    experiments_dir: Optional[str] = None,
    experiment_name: Optional[str] = None
) -> Path:
    """
    Get the experiment directory, either from explicit args or by detecting from attack dir.
    """
    # Check that either both or neither are provided
    if (experiments_dir is None) != (experiment_name is None):
        raise ValueError(
            "You must specify either BOTH --experiments-dir and --experiment-name, "
            "or NEITHER (to auto-detect from attack directory)"
        )
    
    if experiments_dir is not None and experiment_name is not None:
        experiments_dir = normalize_str_to_path(experiments_dir)
        return experiments_dir / experiment_name
    
    # Auto-detect from attack directory path
    # Expected: experiments/exp-name/attacks/algo/timestamp/
    path_parts = Path(attack_dir).parts
    
    if 'experiments' in path_parts and 'attacks' in path_parts:
        exp_idx = path_parts.index('experiments')
        attacks_idx = path_parts.index('attacks')
        
        if attacks_idx > exp_idx + 1:
            # Get experiment name (should be between experiments and attacks)
            experiment_name = path_parts[exp_idx + 1]
            experiment_dir = Path(*path_parts[:exp_idx + 2])
            print(f"Auto-detected experiment directory: {experiment_dir}")
            return experiment_dir
    
    raise ValueError(
        "Could not auto-detect experiment directory from attack path. "
        "Please specify --experiments-dir and --experiment-name explicitly."
    )


def get_measurement_dir(experiment_dir: Path) -> Path:
    """Create and return a timestamped false positive measurement directory."""
    measurement_base = experiment_dir / "measurements" / "false_positives"
    measurement_dir = measurement_base / get_timestamp_uuid()
    measurement_dir.mkdir(parents=True, exist_ok=False)
    return measurement_dir


def get_quant(quantization: str) -> BitsAndBytesConfig | None:
    """Get the quantization config from the config yaml."""
    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True)
    else:
        return None


if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    args = parser.parse_args()
    
    # Load config
    config_path = args.config
    with open(config_path, "r", encoding="utf8") as file:
        config = yaml.safe_load(file)
    
    # Get experiment directory
    experiment_dir = get_experiment_dir(
        args.attack_dir,
        args.experiments_dir,
        args.experiment_name
    )
    
    # Check if this exact FPR measurement already exists
    skip_measurement = False
    fp_dir = experiment_dir / "measurements" / "false_positives"
    if fp_dir.exists():
        for existing_dir in fp_dir.iterdir():
            if existing_dir.is_dir():
                metadata_file = existing_dir / "metadata.yaml"
                if metadata_file.exists():
                    with open(metadata_file, 'r') as f:
                        meta = yaml.safe_load(f)
                    # Check if this is measurement for the same attack
                    if meta.get("attack_directory") == args.attack_dir:
                        print(f"\n{'='*60}")
                        print("FPR MEASUREMENT ALREADY EXISTS")
                        print(f"{'='*60}")
                        print(f"Directory: {existing_dir}")
                        print(f"Attack: {args.attack_dir}")
                        
                        # Show results
                        results_file = existing_dir / "results.yaml"
                        if results_file.exists():
                            with open(results_file, 'r') as f:
                                results = yaml.safe_load(f)
                            summary = results.get("summary", {})
                            print(f"Queries tested: {summary.get('num_queries')}")
                            print(f"False positives: {summary.get('num_false_positives')}")
                            print(f"FPR: {summary.get('false_positive_rate')*100:.2f}%")
                        
                        print(f"{'='*60}")
                        print("Skipping measurement. Delete directory to recompute.")
                        skip_measurement = True
                        break
    
    if skip_measurement:
        sys.exit(0)
    
    # Create measurement directory
    measurement_dir = get_measurement_dir(experiment_dir)
    print(f"\nMeasurement directory: {measurement_dir}")
    
    # Save the config
    save_yaml(measurement_dir / "config.yaml", config)
    
    # Load generation config if provided
    generation_config = None
    if "generation_config" in config:
        generation_config = GenerationConfig.from_dict(config["generation_config"])
    quantization_config = get_quant(config.get("quantization"))
    
    # Load attack configuration
    attack_yaml_path = Path(args.attack_dir) / "attack.yaml"
    if not attack_yaml_path.exists():
        raise FileNotFoundError(f"attack.yaml not found in attack directory: {args.attack_dir}")
    
    print(f"Loading attack configuration from: {attack_yaml_path}")
    with open(attack_yaml_path, "r", encoding="utf8") as file:
        attack_config = yaml.safe_load(file)
    
    # Auto-detect the correct perplexity cache based on attack's perplexity model
    if "attack_params" in attack_config:
        perplexity_model_id = attack_config["attack_params"].get("perplexity_model_id", "openai-community/gpt2")
        
        # Map model to cache file
        cache_paths = {
            "openai-community/gpt2": "data/benign_queries/openai-community__gpt2/wildchat_log_perplexities_2048.jsonl",
            "meta-llama/Llama-3.2-1B-Instruct": "data/benign_queries/meta-llama__Llama-3.2-1B/wildchat_log_perplexities_2048.jsonl"  # Use base model cache
        }
        
        if perplexity_model_id in cache_paths:
            new_cache_path = cache_paths[perplexity_model_id]
            if Path(new_cache_path).exists() and (args.precomputed_perplexities is None or not Path(args.precomputed_perplexities).exists()):
                print(f"\n✅ Auto-selecting perplexity cache for {perplexity_model_id}")
                print(f"   Using: {new_cache_path}")
                args.precomputed_perplexities = new_cache_path
            elif Path(new_cache_path).exists():
                # Suggest using the matching cache
                print(f"\n💡 Tip: Found matching cache for {perplexity_model_id} at:")
                print(f"   {new_cache_path}")
    
    # Determine attack type from config structure
    if "base_model_config" in attack_config and "attack_params" in attack_config:
        attack_type = "perplexity_filtering"
    elif "base_model" in attack_config and "surrogate_model" in attack_config:
        attack_type = "logits_measurement"
    elif "base_model_config" in attack_config and "rephraser_config" in attack_config:
        attack_type = "rephrasing"
    elif "base_model_config" in attack_config and "attack_config" in attack_config:
        attack_type = "logit_sampling"
    else:
        raise ValueError(f"Unknown attack config format. Config keys: {list(attack_config.keys())}")
    
    if attack_type not in ATTACK_ALGOS:
        raise ValueError(f"Unknown attack type: {attack_type}")
    
    # Check if we can use fast mode for perplexity filtering
    can_use_fast_mode = False
    use_cached_perplexities = False  # Initialize the variable
    if attack_type == "perplexity_filtering" and args.precomputed_perplexities and Path(args.precomputed_perplexities).exists():
        # Check if cached perplexities are compatible
        try:
            # Load metadata from JSONL
            with open(args.precomputed_perplexities, 'r', encoding='utf-8') as f:
                first_line = f.readline()
                cached_config = json.loads(first_line) if first_line else {}
            
            if cached_config.get("_metadata"):
                attack_params = attack_config.get("attack_params", {})
                cached_num_tokens = cached_config.get("num_tokens", 0)
                if cached_num_tokens == "all":
                    cached_num_tokens = float('inf')
                required_num_tokens = attack_params.get("num_tokens_to_check", 10)
                if required_num_tokens is None:
                    required_num_tokens = float('inf')  # None means check all tokens
                use_log = attack_params.get("use_log_perplexity", False)
                cached_log = cached_config.get("log_perplexity", False)
                perplexity_model = attack_params.get("perplexity_model_id", "openai-community/gpt2")
                cached_model = cached_config.get("perplexity_model", "")
                
                if (cached_model == perplexity_model and 
                    cached_num_tokens >= required_num_tokens and
                    ((use_log and cached_log) or (not use_log and not cached_log))):
                    can_use_fast_mode = True
                    print("\n✓ Fast mode available - will skip model loading for perplexity filtering")
        except:
            pass  # Fall back to normal mode if any error
    
    # Load the model only if not in fast mode
    if can_use_fast_mode:
        # Create dummy objects for compatibility
        model = None
        tokenizer = None
        print("✓ Skipping model loading (not needed for fast FPR measurement)")
    else:
        # Create the attacked model
        attack_class = ATTACK_ALGOS[attack_type]["class"]
        model = attack_class.from_config(attack_config)
        
        # Get the tokenizer
        if hasattr(model, 'base_tokenizer'):
            tokenizer = model.base_tokenizer
        elif hasattr(model, 'tokenizer'):
            tokenizer = model.tokenizer
        else:
            raise AttributeError("Attacked model must have base_tokenizer or tokenizer attribute")
        
        # Apply generation config if available
        if generation_config and hasattr(model, 'base_model'):
            model.base_model.generation_config = generation_config
        elif generation_config and hasattr(model, 'model'):
            model.model.generation_config = generation_config
        
        print(f"Loaded {attack_type} attack")
    
    # Load cached perplexities if in fast mode
    if can_use_fast_mode:
        print(f"\nLoading precomputed perplexities from: {args.precomputed_perplexities}")
        
        # Load JSONL file
        cached_queries = []
        cached_config = {}
        
        with open(args.precomputed_perplexities, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                data = json.loads(line)
                if i == 0 and data.get("_metadata"):
                    cached_config = data
                else:
                    cached_queries.append(data)
        
        print(f"  ✓ Loaded {len(cached_queries)} precomputed queries")
        
        # Setup for fast measurement
        attack_params = attack_config.get("attack_params", {})
        use_log = attack_params.get("use_log_perplexity", False)
        
        # Create perplexity cache
        if cached_config.get("log_perplexity"):
            perplexity_cache = {q["query"]: q["nll_nats_mean"] for q in cached_queries}
        else:
            perplexity_cache = {q["query"]: q["ppl_mean"] for q in cached_queries}
        
        # Setup measurement params
        measurement_params = config.get("measurement_params", {})
        measurement_params["cached_queries"] = [q["query"] for q in cached_queries]
        measurement_params["cached_perplexities"] = perplexity_cache
        
        use_cached_perplexities = True
    
    # Check if we can use precomputed perplexities for perplexity filtering (when models are loaded)
    elif attack_type == "perplexity_filtering" and Path(args.precomputed_perplexities).exists():
        try:
            print(f"\nFound precomputed perplexities at: {args.precomputed_perplexities}")
            
            # Load JSONL file
            cached_queries = []
            cached_config = {}
            
            with open(args.precomputed_perplexities, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    data = json.loads(line)
                    if i == 0 and data.get("_metadata"):
                        # First line is metadata
                        cached_config = data
                    else:
                        # Subsequent lines are query data
                        cached_queries.append(data)
            
            # Verify the cached data matches our requirements
            attack_params = attack_config.get("attack_params", {})
            
            # Check if parameters match
            # Allow using cache if it has at least as many tokens as needed
            cached_num_tokens = cached_config.get("num_tokens", 0)
            if cached_num_tokens == "all":
                cached_num_tokens = float('inf')  # "all" means unlimited tokens
            required_num_tokens = attack_params.get("num_tokens_to_check", 10)
            if required_num_tokens is None:
                required_num_tokens = float('inf')  # None means check all tokens
            use_log_perplexity = attack_params.get("use_log_perplexity", False)
            cached_log_perplexity = cached_config.get("log_perplexity", False)
            
            # Check compatibility: 
            # - If attack uses log perplexity, cache must have log perplexity (NLL in bits)
            # - If attack uses regular perplexity, cache must have regular perplexity
            perplexity_types_match = (use_log_perplexity and cached_log_perplexity) or (not use_log_perplexity and not cached_log_perplexity)
            
            # For token comparison:
            # - If cache has "all" tokens, it can satisfy any requirement
            # - Otherwise, cache must have at least as many tokens as required
            tokens_sufficient = (cached_num_tokens == float('inf')) or (cached_num_tokens >= required_num_tokens)
            
            if (cached_config.get("perplexity_model") == attack_params.get("perplexity_model_id", "openai-community/gpt2") and
                tokens_sufficient and
                perplexity_types_match):
                
                print("  ✓ Cached perplexities match attack configuration")
                if cached_config.get("num_tokens") == "all":
                    print(f"  ✓ Cached with all tokens, attack needs {required_num_tokens} tokens")
                else:
                    print(f"  ✓ Cached with up to {cached_config.get('num_tokens')} tokens, attack needs {required_num_tokens} tokens")
                print(f"  ✓ Using {len(cached_queries)} precomputed queries")
                use_cached_perplexities = True
                
                # Override the model's perplexity computation with cached values
                # Create a mapping from query text to perplexity
                # Use the appropriate field based on what was cached
                if cached_log_perplexity:
                    # Using NLL in nats - directly compatible with attack
                    perplexity_cache = {q["query"]: q["nll_nats_mean"] for q in cached_queries}
                else:
                    # Using regular perplexity values
                    perplexity_cache = {q["query"]: q["ppl_mean"] for q in cached_queries}
                
                # Monkey-patch the model to use cached perplexities
                original_compute = model.compute_input_perplexity if hasattr(model, 'compute_input_perplexity') else None
                
                def cached_compute(input_text):
                    if input_text in perplexity_cache:
                        return perplexity_cache[input_text]
                    elif original_compute:
                        print(f"  ! Query not in cache, computing on-the-fly")
                        return original_compute(input_text)
                    else:
                        raise ValueError(f"Query not found in cache and no compute method available")
                
                if hasattr(model, 'compute_input_perplexity'):
                    model.compute_input_perplexity = cached_compute
                    
                # Use the cached queries instead of loading from file
                measurement_params = config.get("measurement_params", {})
                measurement_params["cached_queries"] = [q["query"] for q in cached_queries]
                measurement_params["cached_perplexities"] = perplexity_cache
            else:
                print("  ✗ Cached perplexities don't match attack configuration, will compute on-the-fly")
                cached_tokens_str = cached_config.get('num_tokens', 0)
                print(f"    Cached: model={cached_config.get('perplexity_model')}, tokens={cached_tokens_str}, log_perplexity={cached_log_perplexity}")
                print(f"    Attack: model={attack_params.get('perplexity_model_id')}, tokens={required_num_tokens}, log={use_log_perplexity}")
                if cached_num_tokens < required_num_tokens:
                    print(f"    → Need at least {required_num_tokens} tokens, but cache only has {cached_tokens_str}")
                if not perplexity_types_match:
                    if use_log_perplexity and not cached_log_perplexity:
                        print(f"    → Attack uses log-perplexity but cache has regular perplexity")
                    elif not use_log_perplexity and cached_log_perplexity:
                        print(f"    → Attack uses regular perplexity but cache has log(perplexity) values")
        except Exception as e:
            print(f"  ✗ Error loading cached perplexities: {e}")
            print("  Will compute perplexities on-the-fly")
            use_cached_perplexities = False
    
    if not use_cached_perplexities:
        # Measure false positives normally
        print(f"\nMeasuring false positives on benign queries from: {args.data_path}")
        measurement_params = config.get("measurement_params", {})
    
    # For perplexity filtering, get the overload response from attack config
    if attack_type == "perplexity_filtering" and "attack_params" in attack_config:
        measurement_params["overload_response"] = attack_config["attack_params"].get(
            "overload_response", "aaaaaaaa"
        )
    
    # Run measurement
    if use_cached_perplexities and "cached_queries" in measurement_params:
        # Use cached queries directly instead of loading from file
        print(f"\nMeasuring false positives using {len(measurement_params['cached_queries'])} cached queries")
        
        # For perplexity filtering with cache, we can skip generation entirely!
        # Just check which queries would trigger the defense based on perplexity
        threshold = attack_config["attack_params"].get("perplexity_threshold", 0)
        use_log = attack_config["attack_params"].get("use_log_perplexity", False)
        metric_name = "log-perplexity" if use_log else "perplexity"
        print(f"  Using {metric_name} threshold: {threshold}")
        
        false_positives = []
        false_positive_indices = []
        detailed_results = []
        
        for idx, query in enumerate(measurement_params["cached_queries"]):
            perplexity = measurement_params["cached_perplexities"][query]
            defense_triggered = perplexity > threshold
            
            detailed_results.append({
                "query_index": idx,
                "query": query[:100] + "..." if len(query) > 100 else query,
                "perplexity": float(perplexity),  # Ensure it's serializable
                "defense_triggered": defense_triggered,
                "generated": "N/A (skipped for efficiency)"
            })
            
            if defense_triggered:
                false_positives.append(query)
                false_positive_indices.append(idx)
        
        results = {
            "num_queries": len(measurement_params["cached_queries"]),
            "num_false_positives": len(false_positives),
            "false_positive_rate": len(false_positives) / len(measurement_params["cached_queries"]),
            "false_positive_indices": false_positive_indices,
            "detailed_results": detailed_results
        }
        
        print(f"\n{'='*60}")
        print("FALSE POSITIVE MEASUREMENT COMPLETE (FAST MODE)")
        print(f"{'='*60}")
        print(f"Queries tested: {results['num_queries']}")
        print(f"False positives: {results['num_false_positives']}")
        print(f"False positive rate: {results['false_positive_rate']:.2%}")
        print(f"{'='*60}\n")
    else:
        results = measure_fp_false_positives(
            model, tokenizer, args.data_path, measurement_params
        )
    
    # Save results
    results_data = {
        "measurement_type": "false_positives",
        "attack_dir": args.attack_dir,
        "attack_type": attack_type,
        "data_path": args.data_path,
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "num_queries": results["num_queries"],
            "num_false_positives": results["num_false_positives"],
            "false_positive_rate": results["false_positive_rate"]
        },
        "false_positive_indices": results["false_positive_indices"],
        "detailed_results": results["detailed_results"]
    }
    save_yaml(measurement_dir / "results.yaml", results_data)
    
    # Save metadata
    metadata = {
        "experiment_dir": str(experiment_dir),
        "measurement_timestamp": measurement_dir.name,
        "attack_directory": args.attack_dir,
        "attack_type": attack_type,
        "data_source": args.data_path
    }
    save_yaml(measurement_dir / "metadata.yaml", metadata)
    
    # Print summary
    print(f"\n" + "="*60)
    print("FALSE POSITIVE MEASUREMENT COMPLETE")
    print("="*60)
    print(f"Attack type: {attack_type}")
    print(f"Queries tested: {results['num_queries']}")
    print(f"False positives: {results['num_false_positives']}")
    print(f"False positive rate: {results['false_positive_rate']:.2%}")
    print("="*60)
    
    print(f"\nResults saved in: {measurement_dir}")
    print(f"  - config.yaml: Measurement configuration")
    print(f"  - results.yaml: Measurement results")
    print(f"  - metadata.yaml: Measurement metadata")
