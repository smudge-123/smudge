#!/usr/bin/env python3
"""
Compute and cache per-token log perplexities for fingerprint queries.

This script computes perplexities for all fingerprint queries in a fingerprint set
and saves them alongside the fingerprints for fast attack measurement.
"""

import argparse
import json
import yaml
import torch
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from transformers import AutoModelForCausalLM, AutoTokenizer
from smudge.measure.perplexity import naive_ppl_from_tokens


def compute_query_perplexity(
    query_tokens: List[int],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    num_tokens_to_check: Optional[int] = None
) -> Dict:
    """
    Compute per-token log perplexity for a query.
    
    Args:
        query_tokens: List of token IDs for the query
        model: The model to compute perplexity with
        tokenizer: The tokenizer for the model
        num_tokens_to_check: Number of tokens to compute perplexity for (None = all)
    
    Returns:
        Dictionary with perplexity statistics
    """
    # Convert to tensor
    input_ids = torch.tensor([query_tokens], dtype=torch.long, device=model.device)
    
    # Limit tokens if specified
    if num_tokens_to_check is not None and input_ids.shape[1] > num_tokens_to_check + 1:
        # Need num_tokens_to_check + 1 tokens to predict num_tokens_to_check tokens
        input_ids = input_ids[:, :num_tokens_to_check + 1]
    
    if input_ids.shape[1] <= 1:
        # Can't compute perplexity for single token
        return {
            "nll_nats_per_token": [],
            "nll_nats_mean": 0.0,
            "nll_nats_std": 0.0,
            "num_tokens": 0
        }
    
    # Compute per-token log perplexities (in nats)
    with torch.no_grad():
        log_ppls = naive_ppl_from_tokens(input_ids, model)
    
    # Convert to list for JSON serialization
    log_ppls_list = log_ppls.cpu().tolist()
    
    # Compute statistics
    if len(log_ppls_list) > 0:
        mean_log_ppl = sum(log_ppls_list) / len(log_ppls_list)
        if len(log_ppls_list) > 1:
            variance = sum((x - mean_log_ppl) ** 2 for x in log_ppls_list) / len(log_ppls_list)
            std_log_ppl = variance ** 0.5
        else:
            std_log_ppl = 0.0
    else:
        mean_log_ppl = 0.0
        std_log_ppl = 0.0
    
    return {
        "nll_nats_per_token": log_ppls_list,
        "nll_nats_mean": mean_log_ppl,
        "nll_nats_std": std_log_ppl,
        "num_tokens": len(log_ppls_list)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    
    parser.add_argument(
        "fingerprint_dir",
        type=str,
        help="Path to the fingerprint directory containing fingerprints.yaml"
    )
    
    parser.add_argument(
        "--perplexity-model",
        type=str,
        default="openai-community/gpt2",
        help="Model to use for perplexity computation (default: openai-community/gpt2)"
    )
    
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=None,
        help="Optional: limit number of tokens to compute perplexity for (default: all tokens)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for computation"
    )
    
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output filename (default: perplexities_<model_name>.jsonl in fingerprint dir)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for processing (default: 1)"
    )
    
    args = parser.parse_args()
    
    # Check if fingerprint directory exists
    fingerprint_dir = Path(args.fingerprint_dir)
    if not fingerprint_dir.exists():
        print(f"Error: Fingerprint directory '{fingerprint_dir}' does not exist.")
        sys.exit(1)
    
    # Load fingerprints
    fingerprints_file = fingerprint_dir / "fingerprints.yaml"
    if not fingerprints_file.exists():
        print(f"Error: fingerprints.yaml not found in '{fingerprint_dir}'")
        sys.exit(1)
    
    print(f"Loading fingerprints from: {fingerprints_file}")
    with open(fingerprints_file, 'r') as f:
        fingerprints = yaml.safe_load(f)
    
    print(f"Found {len(fingerprints)} fingerprints")
    
    # Load perplexity model
    print(f"\nLoading perplexity model: {args.perplexity_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.perplexity_model,
        device_map=args.device,
        torch_dtype=torch.float16 if args.device == "cuda" else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(args.perplexity_model)
    model.eval()
    
    # Determine output file
    if args.output_file:
        output_file = fingerprint_dir / args.output_file
    else:
        # Create filename based on model name
        model_name = args.perplexity_model.replace("/", "_")
        output_file = fingerprint_dir / f"perplexities_{model_name}.jsonl"
    
    # Check if output file already exists
    if output_file.exists():
        print(f"\n{'='*60}")
        print("PERPLEXITY FILE ALREADY EXISTS")
        print(f"{'='*60}")
        print(f"File: {output_file}")
        
        # Load and show existing metadata
        with open(output_file, 'r') as f:
            first_line = f.readline()
            metadata = json.loads(first_line)
            if metadata.get("_metadata"):
                print(f"Model: {metadata.get('perplexity_model')}")
                print(f"Fingerprints: {metadata.get('num_fingerprints')}")
                print(f"Tokens: {metadata.get('num_tokens')}")
        
        print(f"{'='*60}")
        print("Skipping computation. Delete the file to recompute.")
        sys.exit(0)
    
    print(f"\nComputing perplexities...")
    print(f"Output file: {output_file}")
    
    # Process fingerprints
    results = []
    with tqdm(total=len(fingerprints), desc="Processing fingerprints") as pbar:
        for fp in fingerprints:
            fp_id = fp.get("id", len(results))
            query_str = fp.get("query_str", "")
            
            if not query_str:
                print(f"Warning: Fingerprint {fp_id} has no query_str, skipping")
                pbar.update(1)
                continue
            
            # Re-tokenize with GPT-2 tokenizer (don't use query_toks as they're from a different tokenizer)
            gpt2_tokens = tokenizer.encode(query_str, add_special_tokens=False)
            
            # Compute perplexity
            perplexity_stats = compute_query_perplexity(
                gpt2_tokens, model, tokenizer, args.num_tokens
            )
            
            # Add fingerprint info
            result = {
                "fingerprint_id": fp_id,
                "query": query_str,
                **perplexity_stats
            }
            
            results.append(result)
            pbar.update(1)
    
    # Write results to JSONL file
    with open(output_file, 'w', encoding='utf-8') as f:
        # Write metadata as first line
        metadata = {
            "_metadata": True,
            "perplexity_model": args.perplexity_model,
            "num_tokens": args.num_tokens if args.num_tokens else "all",
            "log_perplexity": True,  # We're storing log perplexities (nats)
            "num_fingerprints": len(results),
            "fingerprint_dir": str(fingerprint_dir)
        }
        f.write(json.dumps(metadata) + '\n')
        
        # Write fingerprint perplexities
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    # Print summary statistics
    if results:
        all_means = [r["nll_nats_mean"] for r in results]
        overall_mean = sum(all_means) / len(all_means)
        print(f"\n{'='*60}")
        print("PERPLEXITY COMPUTATION COMPLETE")
        print(f"{'='*60}")
        print(f"Fingerprints processed: {len(results)}")
        print(f"Overall mean log-perplexity: {overall_mean:.3f} nats")
        print(f"Min mean log-perplexity: {min(all_means):.3f} nats")
        print(f"Max mean log-perplexity: {max(all_means):.3f} nats")
        print(f"Output saved to: {output_file}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
