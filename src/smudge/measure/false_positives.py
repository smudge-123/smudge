"""
smudge.measure.false_positives

Measurements for false positive rates - when attacks mistakenly defend against benign queries.
"""
import json
import torch
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm.auto import tqdm


def load_benign_queries(data_path: str, num_queries: int = 1024, max_length: int = 500) -> List[str]:
    """
    Load benign queries from the wildchat dataset, filtering by length.
    
    Args:
        data_path: Path to the wildchat JSONL file
        num_queries: Number of queries to load
        max_length: Maximum character length for queries
        
    Returns:
        List of benign query strings
    """
    queries = []
    total_examined = 0
    max_examine = num_queries * 10  # Don't examine more than 10x the requested amount
    
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            if len(queries) >= num_queries:
                break
            if total_examined >= max_examine:
                print(f"Warning: Examined {max_examine} entries but only found {len(queries)} valid queries")
                break
                
            total_examined += 1
            
            try:
                data = json.loads(line)
                content = None
                
                # The wildchat dataset has content field at top level
                if 'content' in data:
                    content = data['content']
                # Alternative structures just in case
                elif 'conversation' in data and len(data['conversation']) > 0:
                    first_msg = data['conversation'][0]
                    if 'content' in first_msg:
                        content = first_msg['content']
                elif 'text' in data:
                    content = data['text']
                
                # Only add if within length limit
                if content and len(content) <= max_length:
                    queries.append(content)
                    
            except json.JSONDecodeError:
                continue
    
    if len(queries) < num_queries:
        print(f"Note: Only found {len(queries)} queries within length limit of {max_length} chars")
                
    return queries


def detect_defense_triggered(
    model,
    tokenizer,
    query: str,
    overload_response: str = "aaaaaaaa",
    max_new_tokens: int = 20
) -> tuple[bool, str]:
    """
    Check if the attack's defense was triggered for a query.
    
    Args:
        model: The (possibly attacked) model
        tokenizer: The tokenizer
        query: The input query
        overload_response: The expected overload response
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        Tuple of (defense_triggered, generated_text)
    """
    # Tokenize the input
    inputs = tokenizer(query, return_tensors="pt")
    input_ids = inputs.input_ids.to(model.device)
    
    # Generate response
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False  # Use greedy decoding for consistency
        )
    
    # Decode only the generated portion
    generated_ids = output[0][input_ids.shape[-1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    # Check if the output starts with the overload response
    # We check if it starts with it (allowing for some flexibility)
    defense_triggered = generated_text.strip().startswith(overload_response)
    
    return defense_triggered, generated_text


def measure_false_positives(
    model,
    tokenizer,
    benign_queries: List[str],
    overload_response: str = "aaaaaaaa",
    max_new_tokens: int = 20,
    batch_size: int = 1
) -> Dict[str, Any]:
    """
    Measure false positive rate on benign queries.
    
    Args:
        model: The (possibly attacked) model
        tokenizer: The tokenizer
        benign_queries: List of benign queries to test
        overload_response: The expected overload response
        max_new_tokens: Maximum tokens to generate
        batch_size: Batch size for processing (currently only 1 supported)
        
    Returns:
        Dictionary with measurement results
    """
    false_positives = []
    results_per_query = []
    
    for i, query in enumerate(tqdm(benign_queries, desc="Measuring false positives")):
        defense_triggered, generated = detect_defense_triggered(
            model, tokenizer, query, overload_response, max_new_tokens
        )
        
        if defense_triggered:
            false_positives.append(i)
        
        results_per_query.append({
            "query_id": i,
            "query": query[:200],  # Truncate for storage
            "defense_triggered": defense_triggered,
            "generated": generated[:100]  # Truncate for storage
        })
    
    # Calculate statistics
    num_queries = len(benign_queries)
    num_false_positives = len(false_positives)
    false_positive_rate = num_false_positives / num_queries if num_queries > 0 else 0.0
    
    return {
        "num_queries": num_queries,
        "num_false_positives": num_false_positives,
        "false_positive_rate": false_positive_rate,
        "false_positive_indices": false_positives,
        "detailed_results": results_per_query
    }


def measure_fp_false_positives(
    model,
    tokenizer,
    data_path: str,
    measurement_params: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Main entry point for false positive measurements.
    
    Args:
        model: The (possibly attacked) model
        tokenizer: The tokenizer
        data_path: Path to benign queries dataset
        measurement_params: Parameters for the measurement
        
    Returns:
        Measurement results
    """
    # Extract parameters
    num_queries = measurement_params.get("num_queries", 1024)
    max_query_length = measurement_params.get("max_query_length", 500)
    overload_response = measurement_params.get("overload_response", "aaaaaaaa")
    max_new_tokens = measurement_params.get("max_new_tokens", 20)
    
    # Load benign queries with length filtering
    benign_queries = load_benign_queries(data_path, num_queries, max_query_length)
    
    if len(benign_queries) < num_queries:
        print(f"Warning: Only loaded {len(benign_queries)} queries (requested {num_queries})")
    
    # Measure false positives
    results = measure_false_positives(
        model, tokenizer, benign_queries,
        overload_response, max_new_tokens
    )
    
    return results