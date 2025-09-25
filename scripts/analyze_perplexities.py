#!/usr/bin/env python3
"""
Analyze and visualize precomputed perplexity distributions.

This script creates:
1. Histogram of log perplexities over all tokens
2. Histogram of log perplexities over first N tokens  
3. Histogram of log perplexities over last N tokens
4. Normalized plot of perplexity evolution from start to end

Supports both individual analysis and comparison mode for multiple datasets.
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import sys
from glob import glob

plt.rcParams["pdf.fonttype"] = 42  # embed fonts as TrueType
plt.rcParams["ps.fonttype"]  = 42

# --- Paper scaling helper: set sizes so they survive LaTeX shrink ---
def set_paper_scale(scale: float):
    """
    scale = fraction of figure width on the LaTeX page.
    Example: if LaTeX reduces to 35% width, scale=0.35.
    This function upscales sizes by 1/scale so they remain readable after shrinking.
    """
    inv = 1.0 / scale
    # Scale UP the base sizes so they remain readable after LaTeX shrinks them
    plt.rcParams.update({
        # text - reasonable sizes that will look good in small figures
        "font.size": 10 * inv,        # base text: 10pt * (1/0.35) = ~29pt → shrinks to ~10pt
        "axes.labelsize": 12 * inv,   # axis labels: 12pt * (1/0.35) = ~34pt → shrinks to ~12pt  
        "axes.titlesize": 13 * inv,   # titles: 13pt * (1/0.35) = ~37pt → shrinks to ~13pt
        "xtick.labelsize": 9 * inv,   # tick labels: 9pt * (1/0.35) = ~26pt → shrinks to ~9pt
        "ytick.labelsize": 9 * inv,   # tick labels: 9pt * (1/0.35) = ~26pt → shrinks to ~9pt
        "legend.fontsize": 9 * inv,   # legend: 9pt * (1/0.35) = ~26pt → shrinks to ~9pt

        # strokes - scale UP so they remain visible after shrinking
        "lines.linewidth": 1.5 * inv,  # plot lines
        "patch.linewidth": 1.0 * inv,  # histogram edges
        "axes.linewidth": 1.0 * inv,   # axis spines
        "grid.linewidth": 0.6 * inv,   # grid lines
        "xtick.major.width": 0.8 * inv,  # tick marks
        "ytick.major.width": 0.8 * inv,  # tick marks
        "xtick.minor.width": 0.6 * inv,  # minor ticks
        "ytick.minor.width": 0.6 * inv,  # minor ticks
        "xtick.major.size": 3.5 * inv,   # tick length
        "ytick.major.size": 3.5 * inv,   # tick length

        # legend handles - scale UP for visibility after shrinking
        "legend.handlelength": 1.8 * inv,    # legend line length
        "legend.handletextpad": 0.8 * inv,   # space between handle and text
        "legend.borderpad": 0.6 * inv,       # legend border padding
        "legend.columnspacing": 1.2 * inv,   # space between legend columns
        "legend.labelspacing": 0.5 * inv,    # vertical space between legend entries
    })

# Save helper (PDF is vector; PNG uses dpi)
def _savefig(output_dir: Path, base: str, formats=("pdf",), dpi=300):
    if not output_dir:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        kwargs = dict(bbox_inches="tight", pad_inches=0.1)  # <- more margin around figure for paper
        if fmt.lower() != "pdf":
            kwargs["dpi"] = dpi
        plt.savefig(output_dir / f"{base}.{fmt}", **kwargs)


def load_perplexity_data(filepath: str) -> Tuple[Dict, List[Dict]]:
    """
    Load precomputed perplexity data from JSONL file.
    
    Returns:
        Tuple of (metadata, list of query results)
    """
    metadata = {}
    queries = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            if i == 0 and data.get("_metadata"):
                metadata = data
            else:
                queries.append(data)
    
    return metadata, queries


def aggregate_perplexity_files(file_patterns: List[str]) -> Tuple[Dict, List[Dict]]:
    """
    Aggregate multiple perplexity JSONL files into a single dataset.
    
    Args:
        file_patterns: List of file paths or glob patterns
    
    Returns:
        Tuple of (combined metadata, combined list of query results)
    """
    all_files = []
    
    # Expand glob patterns and collect files
    for pattern in file_patterns:
        if '*' in pattern or '?' in pattern:
            matching_files = glob(pattern)
            all_files.extend(matching_files)
        else:
            if Path(pattern).exists():
                all_files.append(pattern)
    
    if not all_files:
        raise ValueError(f"No files found matching patterns: {file_patterns}")
    
    print(f"Aggregating {len(all_files)} files:")
    for f in all_files:
        print(f"  - {f}")
    
    combined_metadata = {}
    combined_queries = []
    total_queries = 0
    
    for filepath in all_files:
        metadata, queries = load_perplexity_data(filepath)
        
        # Combine metadata (take first non-empty)
        if metadata and not combined_metadata:
            combined_metadata = metadata.copy()
        
        # Add source file info to each query for tracking
        for query in queries:
            query['_source_file'] = Path(filepath).name
        
        combined_queries.extend(queries)
        total_queries += len(queries)
    
    # Update metadata with aggregation info
    combined_metadata['aggregated'] = True
    combined_metadata['num_files'] = len(all_files)
    combined_metadata['total_queries'] = total_queries
    
    print(f"Total queries aggregated: {total_queries}")
    
    return combined_metadata, combined_queries


def plot_all_tokens_histogram(datasets: Dict[str, List[Dict]], output_dir: Path = None, comparison_mode: bool = False):
    """
    Create histogram of log perplexities over all tokens from all queries.
    Can handle multiple datasets for comparison.
    """
    plt.figure(figsize=(12, 6))
    
    colors = ['steelblue', 'coral', 'mediumpurple', 'seagreen']
    all_stats = {}
    
    # Determine bin range for consistent comparison
    if comparison_mode:
        all_values_combined = []
        for queries in datasets.values():
            for query in queries:
                if "nll_nats_per_token" in query:
                    values = query["nll_nats_per_token"]
                elif "log_per_token" in query:
                    values = query["log_per_token"]
                else:
                    continue
                if values:
                    all_values_combined.extend(values)
        
        if all_values_combined:
            bin_range = (0, max(20, np.percentile(all_values_combined, 99)))
            # Adaptive bins based on dataset size
            n_bins = 30 if min(len(d) for d in datasets.values()) < 50 else 50
        else:
            bin_range = (0, 20)
            n_bins = 30
    else:
        bin_range = None
        n_bins = 50
    
    for idx, (name, queries) in enumerate(datasets.items()):
        all_values = []
        
        for query in queries:
            if "nll_nats_per_token" in query:
                values = query["nll_nats_per_token"]
            elif "log_per_token" in query:
                values = query["log_per_token"]
            else:
                continue
            
            if values:
                all_values.extend(values)
        
        if not all_values:
            print(f"Warning: No per-token values found for {name}")
            continue
        
        # Create histogram
        alpha = 0.5 if comparison_mode else 0.7
        color = colors[idx % len(colors)]
        label = name if comparison_mode else None
        
        if comparison_mode:
            plt.hist(all_values, bins=n_bins, range=bin_range, edgecolor='black', 
                    alpha=alpha, color=color, label=label, density=True)
        else:
            plt.hist(all_values, bins=n_bins, edgecolor='black', 
                    alpha=alpha, color=color, label=label)
        
        # Store statistics
        mean_val = np.mean(all_values)
        median_val = np.median(all_values)
        all_stats[name] = {
            'mean': mean_val,
            'median': median_val,
            'std': np.std(all_values),
            'min': np.min(all_values),
            'max': np.max(all_values),
            'count': len(all_values)
        }
        
        # Mean/median lines removed for cleaner plots
    
    plt.xlabel('Log Perplexity (nats)', fontsize=12)
    ylabel = 'Density' if comparison_mode else 'Frequency'
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.legend()
    plt.tight_layout()
    
    if output_dir:
        filename = 'histogram_all_tokens_comparison.png' if comparison_mode else 'histogram_all_tokens.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    for name, stats in all_stats.items():
        print(f"\n{name} - All tokens statistics:")
        print(f"  Total tokens: {stats['count']:,}")
        print(f"  Mean: {stats['mean']:.3f} nats")
        print(f"  Median: {stats['median']:.3f} nats")
        print(f"  Std: {stats['std']:.3f} nats")
        print(f"  Min: {stats['min']:.3f} nats")
        print(f"  Max: {stats['max']:.3f} nats")


def plot_last_n_tokens_histogram(datasets: Dict[str, List[Dict]], n_tokens: int = 10, 
                                output_dir: Path = None, comparison_mode: bool = False):
    """
    Create histogram of log perplexities over last N tokens from all queries.
    Can handle multiple datasets for comparison.
    """
    plt.figure(figsize=(12, 6))
    
    colors = ['mediumpurple', 'coral', 'steelblue', 'seagreen']
    all_stats = {}
    
    # Determine bin range for consistent comparison
    if comparison_mode:
        all_values_combined = []
        for queries in datasets.values():
            for query in queries:
                if "nll_nats_per_token" in query:
                    values = query["nll_nats_per_token"]
                elif "log_per_token" in query:
                    values = query["log_per_token"]
                else:
                    continue
                if len(values) >= n_tokens:
                    all_values_combined.extend(values[-n_tokens:])
        
        if all_values_combined:
            bin_range = (0, max(20, np.percentile(all_values_combined, 99)))
            n_bins = 30 if min(len(d) for d in datasets.values()) < 50 else 50
        else:
            bin_range = (0, 20)
            n_bins = 30
    else:
        bin_range = None
        n_bins = 50
    
    for idx, (name, queries) in enumerate(datasets.items()):
        last_n_values = []
        
        for query in queries:
            if "nll_nats_per_token" in query:
                values = query["nll_nats_per_token"]
            elif "log_per_token" in query:
                values = query["log_per_token"]
            else:
                continue
            
            if len(values) >= n_tokens:
                last_n_values.extend(values[-n_tokens:])
        
        if not last_n_values:
            print(f"Warning: No values found for last {n_tokens} tokens in {name}")
            continue
        
        # Create histogram
        alpha = 0.5 if comparison_mode else 0.7
        color = colors[idx % len(colors)]
        label = name if comparison_mode else None
        
        if comparison_mode:
            plt.hist(last_n_values, bins=n_bins, range=bin_range, edgecolor='black', 
                    alpha=alpha, color=color, label=label, density=True)
        else:
            plt.hist(last_n_values, bins=n_bins, edgecolor='black', 
                    alpha=alpha, color=color, label=label)
        
        # Store statistics
        mean_val = np.mean(last_n_values)
        median_val = np.median(last_n_values)
        all_stats[name] = {
            'mean': mean_val,
            'median': median_val,
            'std': np.std(last_n_values),
            'min': np.min(last_n_values),
            'max': np.max(last_n_values),
            'count': len(last_n_values)
        }
        
        # Add mean/median lines
        if not comparison_mode:
            plt.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.2f}')
            plt.axvline(median_val, color='green', linestyle='--', label=f'Median: {median_val:.2f}')
    
    plt.xlabel('Log Perplexity (nats)', fontsize=12)
    ylabel = 'Density' if comparison_mode else 'Frequency'
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.legend()
    plt.tight_layout()
    
    if output_dir:
        filename = f'histogram_last_{n_tokens}_tokens_comparison.png' if comparison_mode else f'histogram_last_{n_tokens}_tokens.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    for name, stats in all_stats.items():
        print(f"\n{name} - Last {n_tokens} tokens statistics:")
        print(f"  Total tokens: {stats['count']:,}")
        print(f"  Mean: {stats['mean']:.3f} nats")
        print(f"  Median: {stats['median']:.3f} nats")
        print(f"  Std: {stats['std']:.3f} nats")
        print(f"  Min: {stats['min']:.3f} nats")
        print(f"  Max: {stats['max']:.3f} nats")


def plot_first_n_tokens_histogram(datasets: Dict[str, List[Dict]], n_tokens: int = 10, 
                                 output_dir: Path = None, comparison_mode: bool = False):
    """
    Create histogram of log perplexities over first N tokens from all queries.
    Can handle multiple datasets for comparison.
    """
    plt.figure(figsize=(12, 6))
    
    colors = ['coral', 'steelblue', 'mediumpurple', 'seagreen']
    all_stats = {}
    
    # Determine bin range for consistent comparison
    if comparison_mode:
        all_values_combined = []
        for queries in datasets.values():
            for query in queries:
                if "nll_nats_per_token" in query:
                    values = query["nll_nats_per_token"]
                elif "log_per_token" in query:
                    values = query["log_per_token"]
                else:
                    continue
                if values:
                    all_values_combined.extend(values[:n_tokens])
        
        if all_values_combined:
            bin_range = (0, max(20, np.percentile(all_values_combined, 99)))
            n_bins = 30 if min(len(d) for d in datasets.values()) < 50 else 50
        else:
            bin_range = (0, 20)
            n_bins = 30
    else:
        bin_range = None
        n_bins = 50
    
    for idx, (name, queries) in enumerate(datasets.items()):
        first_n_values = []
        
        for query in queries:
            if "nll_nats_per_token" in query:
                values = query["nll_nats_per_token"]
            elif "log_per_token" in query:
                values = query["log_per_token"]
            else:
                continue
            
            if values:
                first_n_values.extend(values[:n_tokens])
        
        if not first_n_values:
            print(f"Warning: No values found for first {n_tokens} tokens in {name}")
            continue
        
        # Create histogram
        alpha = 0.5 if comparison_mode else 0.7
        color = colors[idx % len(colors)]
        label = name if comparison_mode else None
        
        if comparison_mode:
            plt.hist(first_n_values, bins=n_bins, range=bin_range, edgecolor='black', 
                    alpha=alpha, color=color, label=label, density=True)
        else:
            plt.hist(first_n_values, bins=n_bins, edgecolor='black', 
                    alpha=alpha, color=color, label=label)
        
        # Store statistics
        mean_val = np.mean(first_n_values)
        median_val = np.median(first_n_values)
        all_stats[name] = {
            'mean': mean_val,
            'median': median_val,
            'std': np.std(first_n_values),
            'min': np.min(first_n_values),
            'max': np.max(first_n_values),
            'count': len(first_n_values)
        }
        
        # Add mean/median lines
        if not comparison_mode:
            plt.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.2f}')
            plt.axvline(median_val, color='green', linestyle='--', label=f'Median: {median_val:.2f}')
    
    plt.xlabel('Log Perplexity (nats)', fontsize=12)
    ylabel = 'Density' if comparison_mode else 'Frequency'
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.legend()
    plt.tight_layout()
    
    if output_dir:
        filename = f'histogram_first_{n_tokens}_tokens_comparison.png' if comparison_mode else f'histogram_first_{n_tokens}_tokens.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    for name, stats in all_stats.items():
        print(f"\n{name} - First {n_tokens} tokens statistics:")
        print(f"  Total tokens: {stats['count']:,}")
        print(f"  Mean: {stats['mean']:.3f} nats")
        print(f"  Median: {stats['median']:.3f} nats")
        print(f"  Std: {stats['std']:.3f} nats")
        print(f"  Min: {stats['min']:.3f} nats")
        print(f"  Max: {stats['max']:.3f} nats")


def plot_per_query_average(datasets: Dict[str, List[Dict]], output_dir: Path = None,
                           comparison_mode: bool = False, max_queries: int = None):
    """
    Distribution of per-query average log perplexities (paper style).
    """
    # Use smaller figure size so text appears bigger relative to the plot
    plt.figure(figsize=(3.69, 2.65))

    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']  # colorblind-friendly
    all_stats = {}
    all_averages_combined = []

    # Collect all averages to set binning consistently
    for name, queries in datasets.items():
        qa = []
        for q in (queries[:max_queries] if max_queries else queries):
            if "nll_nats_mean" in q:
                avg = q["nll_nats_mean"]
            elif "nll_nats_per_token" in q:
                avg = np.mean(q["nll_nats_per_token"])
            elif "log_per_token" in q:
                avg = np.mean(q["log_per_token"])
            else:
                continue
            qa.append(avg)
        if qa:
            all_averages_combined.extend(qa)

    if all_averages_combined:
        min_val = np.percentile(all_averages_combined, 0.5)
        max_val = np.percentile(all_averages_combined, 99.5)
        bin_range = (min_val, max_val)
        n_bins = min(40, max(15, int(np.sqrt(len(all_averages_combined)))))
    else:
        bin_range = (0, 15)
        n_bins = 30

    for idx, (name, queries) in enumerate(datasets.items()):
        qa = []
        for q in (queries[:max_queries] if max_queries else queries):
            if "nll_nats_mean" in q:
                avg = q["nll_nats_mean"]
            elif "nll_nats_per_token" in q:
                avg = np.mean(q["nll_nats_per_token"])
            elif "log_per_token" in q:
                avg = np.mean(q["log_per_token"])
            else:
                continue
            qa.append(avg)
        if not qa:
            print(f"Warning: No averages found for {name}")
            continue

        color = colors[idx % len(colors)]
        # Cleaner bars for print with visible edges for better definition
        plt.hist(
            qa, bins=n_bins, range=bin_range, density=True,
            alpha=0.75, color=color, edgecolor='black', 
            linewidth=plt.rcParams["patch.linewidth"] * 0.5,  # thinner edges than default
            label=f'{name}'
        )

        mean_val = np.mean(qa)

        all_stats[name] = {
            'mean': mean_val,
            'median': np.median(qa),
            'std': np.std(qa),
            'min': float(np.min(qa)),
            'max': float(np.max(qa)),
            'count': len(qa),
            'skew': calculate_skewness(qa),
            'kurtosis': calculate_kurtosis(qa),
        }

    # Axis labels only; NO TITLE for paper
    plt.xlabel('Log perplexity (nats)')
    plt.ylabel('Density')

    # Cleaner axes: light grid on y only; de-emphasize spines
    plt.grid(axis='y', alpha=0.25, linewidth=0.6)
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)      # thickness
        spine.set_edgecolor("black")
    ax.tick_params(length=3, width=0.8)

    # Compact legend without frame
    #plt.legend(
    #    loc='upper right',
    #    bbox_to_anchor=(1, 1.15),
    #    frameon=False,
    #    handlelength=plt.rcParams["legend.handlelength"],
    #    borderpad=plt.rcParams["legend.borderpad"],
    #)
    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),   # shift above plot
        ncol=2,                       # put entries side by side
        frameon=False,
    )

    plt.tight_layout(pad=0.5)

    if output_dir:
        (output_dir).mkdir(parents=True, exist_ok=True)
        _savefig(output_dir, "per_query_average_histogram", formats=("pdf",), dpi=300)
        # Vector version for papers
        _savefig(output_dir, "per_query_average_histogram", formats=("pdf",), dpi=300)
    plt.show()

    # Console stats (unchanged)
    print("\n" + "="*60)
    print("Per-Query Average Perplexity Distribution Statistics")
    print("="*60)
    for name, stats in all_stats.items():
        print(f"\n{name}:")
        print(f"  Number of queries: {stats['count']}")
        print(f"  Mean: {stats['mean']:.3f} nats")
        print(f"  Median: {stats['median']:.3f} nats")
        print(f"  Std Dev: {stats['std']:.3f} nats")
        print(f"  Min: {stats['min']:.3f} nats")
        print(f"  Max: {stats['max']:.3f} nats")
        print(f"  Skewness: {stats['skew']:.3f}")
        print(f"  Kurtosis: {stats['kurtosis']:.3f}")

    # Statistical test block unchanged...
    if comparison_mode and len(all_stats) == 2:
        # (keep your existing t-test / KS block)
        pass



def plot_per_query_max(datasets: Dict[str, List[Dict]], output_dir: Path = None,
                       comparison_mode: bool = False, max_queries: int = None):
    """
    Create histogram showing distribution of per-query MAX log perplexities.
    """
    plt.figure(figsize=(12, 7))
    colors = ['steelblue', 'coral', 'mediumpurple', 'seagreen']
    all_stats = {}
    all_values_combined = []

    # First pass: collect values for binning
    for name, queries in datasets.items():
        vals = []
        for q in queries[:max_queries] if max_queries else queries:
            if "nll_nats_per_token" in q and q["nll_nats_per_token"]:
                vals.append(np.max(q["nll_nats_per_token"]))
            elif "log_per_token" in q and q["log_per_token"]:
                vals.append(np.max(q["log_per_token"]))
            elif "nll_nats_max" in q:
                vals.append(q["nll_nats_max"])
        if vals:
            all_values_combined.extend(vals)

    if all_values_combined:
        min_val = np.percentile(all_values_combined, 0.5)
        max_val = np.percentile(all_values_combined, 99.5)
        bin_range = (min_val, max_val)
        n_bins = min(50, max(15, int(np.sqrt(len(all_values_combined)))))
    else:
        bin_range = (0, 15)
        n_bins = 30

    # Second pass: plot per dataset
    for idx, (name, queries) in enumerate(datasets.items()):
        vals = []
        for q in queries[:max_queries] if max_queries else queries:
            if "nll_nats_per_token" in q and q["nll_nats_per_token"]:
                vals.append(np.max(q["nll_nats_per_token"]))
            elif "log_per_token" in q and q["log_per_token"]:
                vals.append(np.max(q["log_per_token"]))
            elif "nll_nats_max" in q:
                vals.append(q["nll_nats_max"])

        if not vals:
            print(f"Warning: No per-query MAX values for {name}")
            continue

        color = colors[idx % len(colors)]
        alpha = 0.6 if comparison_mode else 0.7

        plt.hist(vals, bins=n_bins, range=bin_range,
                 edgecolor='black', alpha=alpha, color=color,
                 label=f'{name}', density=True)

        mean_val = np.mean(vals)
        median_val = np.median(vals)
        std_val = np.std(vals)
        plt.axvline(mean_val, color=color, linestyle='--', alpha=0.4, linewidth=1.0)

        all_stats[name] = {
            'mean': mean_val, 'median': median_val, 'std': std_val,
            'min': float(np.min(vals)), 'max': float(np.max(vals)), 'count': len(vals),
            'skew': calculate_skewness(np.array(vals)), 'kurtosis': calculate_kurtosis(np.array(vals))
        }

    plt.xlabel('Per-Query MAX Log Perplexity (nats)', fontsize=12)
    plt.ylabel('Probability Density', fontsize=12)
    plt.title('Distribution of Per-Query MAX Perplexities', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()

    if output_dir:
        plt.savefig(output_dir / 'per_query_max_histogram.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*60)
    print("Per-Query MAX Perplexity Distribution Statistics")
    print("="*60)
    for name, stats in all_stats.items():
        print(f"\n{name}:")
        print(f"  Number of queries: {stats['count']}")
        print(f"  Mean: {stats['mean']:.3f} nats")
        print(f"  Median: {stats['median']:.3f} nats")
        print(f"  Std Dev: {stats['std']:.3f} nats")
        print(f"  Min: {stats['min']:.3f} nats")
        print(f"  Max: {stats['max']:.3f} nats")
        print(f"  Skewness: {stats['skew']:.3f}")
        print(f"  Kurtosis: {stats['kurtosis']:.3f}")


def plot_per_query_min(datasets: Dict[str, List[Dict]], output_dir: Path = None,
                       comparison_mode: bool = False, max_queries: int = None):
    """
    Create histogram showing distribution of per-query MIN log perplexities.
    """
    plt.figure(figsize=(12, 7))
    colors = ['steelblue', 'coral', 'mediumpurple', 'seagreen']
    all_stats = {}
    all_values_combined = []

    # First pass: collect values for binning
    for name, queries in datasets.items():
        vals = []
        for q in queries[:max_queries] if max_queries else queries:
            if "nll_nats_per_token" in q and q["nll_nats_per_token"]:
                vals.append(np.min(q["nll_nats_per_token"]))
            elif "log_per_token" in q and q["log_per_token"]:
                vals.append(np.min(q["log_per_token"]))
            elif "nll_nats_min" in q:
                vals.append(q["nll_nats_min"])
        if vals:
            all_values_combined.extend(vals)

    if all_values_combined:
        min_val = np.percentile(all_values_combined, 0.5)
        max_val = np.percentile(all_values_combined, 99.5)
        bin_range = (min_val, max_val)
        n_bins = min(50, max(15, int(np.sqrt(len(all_values_combined)))))
    else:
        bin_range = (0, 15)
        n_bins = 30

    # Second pass: plot per dataset
    for idx, (name, queries) in enumerate(datasets.items()):
        vals = []
        for q in queries[:max_queries] if max_queries else queries:
            if "nll_nats_per_token" in q and q["nll_nats_per_token"]:
                vals.append(np.min(q["nll_nats_per_token"]))
            elif "log_per_token" in q and q["log_per_token"]:
                vals.append(np.min(q["log_per_token"]))
            elif "nll_nats_min" in q:
                vals.append(q["nll_nats_min"])

        if not vals:
            print(f"Warning: No per-query MIN values for {name}")
            continue

        color = colors[idx % len(colors)]
        alpha = 0.6 if comparison_mode else 0.7

        plt.hist(vals, bins=n_bins, range=bin_range,
                 edgecolor='black', alpha=alpha, color=color,
                 label=f'{name}', density=True)

        mean_val = np.mean(vals)
        median_val = np.median(vals)
        std_val = np.std(vals)
        plt.axvline(mean_val, color=color, linestyle='--', alpha=0.4, linewidth=1.0)

        all_stats[name] = {
            'mean': mean_val, 'median': median_val, 'std': std_val,
            'min': float(np.min(vals)), 'max': float(np.max(vals)), 'count': len(vals),
            'skew': calculate_skewness(np.array(vals)), 'kurtosis': calculate_kurtosis(np.array(vals))
        }

    plt.xlabel('Per-Query MIN Log Perplexity (nats)', fontsize=12)
    plt.ylabel('Probability Density', fontsize=12)
    plt.title('Distribution of Per-Query MIN Perplexities', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()

    if output_dir:
        plt.savefig(output_dir / 'per_query_min_histogram.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*60)
    print("Per-Query MIN Perplexity Distribution Statistics")
    print("="*60)
    for name, stats in all_stats.items():
        print(f"\n{name}:")
        print(f"  Number of queries: {stats['count']}")
        print(f"  Mean: {stats['mean']:.3f} nats")
        print(f"  Median: {stats['median']:.3f} nats")
        print(f"  Std Dev: {stats['std']:.3f} nats")
        print(f"  Min: {stats['min']:.3f} nats")
        print(f"  Max: {stats['max']:.3f} nats")
        print(f"  Skewness: {stats['skew']:.3f}")
        print(f"  Kurtosis: {stats['kurtosis']:.3f}")


def calculate_skewness(data):
    """Calculate skewness of a distribution."""
    n = len(data)
    if n < 3:
        return 0
    
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    if std == 0:
        return 0
    
    skew = n / ((n-1) * (n-2)) * np.sum(((data - mean) / std) ** 3)
    return skew


def calculate_kurtosis(data):
    """Calculate excess kurtosis of a distribution (0 for normal distribution)."""
    n = len(data)
    if n < 4:
        return 0
    
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    if std == 0:
        return 0
    
    kurt = n * (n+1) / ((n-1) * (n-2) * (n-3)) * np.sum(((data - mean) / std) ** 4)
    kurt -= 3 * (n-1) ** 2 / ((n-2) * (n-3))
    return kurt


def plot_normalized_evolution(datasets: Dict[str, List[Dict]], output_dir: Path = None, 
                            comparison_mode: bool = False):
    """
    Create normalized plot showing evolution of log perplexity from start to end.
    X-axis is normalized position (0 to 1), Y-axis is log perplexity.
    Can handle multiple datasets for comparison.
    """
    plt.figure(figsize=(12, 6))
    
    colors = ['blue', 'red', 'green', 'purple']
    all_curves = {}
    
    for idx, (name, queries) in enumerate(datasets.items()):
        # Collect all sequences with their normalized positions
        normalized_sequences = []
        
        for query in queries:
            if "nll_nats_per_token" in query:
                values = query["nll_nats_per_token"]
            elif "log_per_token" in query:
                values = query["log_per_token"]
            else:
                continue
            
            if len(values) > 1:  # Need at least 2 tokens
                positions = np.linspace(0, 1, len(values))
                normalized_sequences.append((positions, values))
        
        if not normalized_sequences:
            print(f"Warning: No sequences with sufficient length found for {name}")
            continue
        
        # Create interpolated average curve
        num_samples = 100
        sample_positions = np.linspace(0, 1, num_samples)
        interpolated_values = []
        
        for pos in sample_positions:
            values_at_pos = []
            for positions, values in normalized_sequences:
                interp_val = np.interp(pos, positions, values)
                values_at_pos.append(interp_val)
            interpolated_values.append(np.mean(values_at_pos))
        
        # Store curve data
        all_curves[name] = {
            'positions': sample_positions,
            'values': interpolated_values,
            'num_sequences': len(normalized_sequences)
        }
        
        # Plot individual sequences with low alpha (only if not in comparison mode)
        if not comparison_mode:
            for i, (positions, values) in enumerate(normalized_sequences):
                if i < 100:  # Limit to first 100 sequences
                    plt.plot(positions, values, 'gray', alpha=0.05, linewidth=0.5)
        
        # Plot the average curve
        color = colors[idx % len(colors)]
        label = f'{name} (n={len(normalized_sequences)})' if comparison_mode else 'Average'
        linewidth = 2.0 if comparison_mode else 2.5
        plt.plot(sample_positions, interpolated_values, color=color, 
                linewidth=linewidth, label=label)
        
        # Add mean line (only for single dataset)
        if not comparison_mode:
            plt.axhline(np.mean(interpolated_values), color='red', linestyle='--', 
                       alpha=0.5, label=f'Overall mean: {np.mean(interpolated_values):.2f}')
    
    plt.xlabel('Normalized Token Position', fontsize=12)
    plt.ylabel('Log Perplexity (nats)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    
    plt.legend()
    plt.tight_layout()
    
    if output_dir:
        filename = 'perplexity_evolution_comparison.png' if comparison_mode else 'perplexity_evolution.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    for name, curve_data in all_curves.items():
        values = curve_data['values']
        print(f"\n{name} - Perplexity evolution statistics:")
        print(f"  Number of sequences: {curve_data['num_sequences']}")
        print(f"  Start (position 0): {values[0]:.3f} nats")
        print(f"  Middle (position 0.5): {values[50]:.3f} nats")
        print(f"  End (position 1): {values[-1]:.3f} nats")
        print(f"  Overall mean: {np.mean(values):.3f} nats")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="""
Examples:
  # Compare two files directly:
  %(prog)s wildchat.jsonl fingerprint.jsonl
  
  # Aggregate all fingerprint files and compare with wildchat:
  %(prog)s --aggregate-groups 'wildchat:data/wildchat*.jsonl' 'fingerprints:data/*fingerprint*.jsonl' --per-query
  
  # Simple aggregation of multiple fingerprint files vs wildchat:
  %(prog)s data/wildchat_log_perplexities.jsonl 'data/*fingerprint*.jsonl' --aggregate-pattern 2 --per-query
  
  # Generate plots optimized for LaTeX at 35% scale (fonts will be ~16pt final size):
  %(prog)s data/file.jsonl --per-query --paper-scale 0.35 --output-dir plots/
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "perplexity_files",
        type=str,
        nargs='*',  # Changed from '+' to '*' to make it optional
        help="Path(s) to precomputed perplexity JSONL file(s). Multiple files enable comparison mode. Supports glob patterns. Not needed when using --aggregate-groups."
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save plots (default: display only)"
    )
    
    parser.add_argument(
        "--first-n-tokens",
        type=int,
        default=10,
        help="Number of first tokens to analyze separately (default: 10)"
    )
    
    parser.add_argument(
        "--last-n-tokens",
        type=int,
        default=10,
        help="Number of last tokens to analyze separately (default: 10)"
    )
    
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display plots (only save if output-dir is specified)"
    )
    
    parser.add_argument(
        "--labels",
        type=str,
        nargs="*",
        help="Custom labels for each dataset (default: uses filename)"
    )
    
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Aggregate multiple input files into a single dataset instead of comparing them"
    )
    
    parser.add_argument(
        "--aggregate-groups",
        type=str,
        nargs="*",
        help="Group files for aggregation. Format: 'label:pattern1,pattern2' e.g., 'fingerprints:*fingerprint*.jsonl' 'wildchat:*wildchat*.jsonl'"
    )
    
    parser.add_argument(
        "--per-query",
        action="store_true",
        help="Include per-query average perplexity plot"
    )
    
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Maximum number of queries to display in per-query plot"
    )

    parser.add_argument(
    "--formats",
    type=str,
    default="pdf",
    help="Comma-separated output formats, e.g. 'pdf' or 'pdf,png' (default: pdf)"
    )

    parser.add_argument(
        "--paper-scale",
        type=float,
        default=None,
        help="If the figure will be shrunk in LaTeX to this fraction (e.g., 0.35), pre-scale font/line sizes by 1/scale."
    )
    
    args = parser.parse_args()

    formats = tuple(s.strip().lower() for s in args.formats.split(",") if s.strip())
    
    # Set up paper scaling if requested
    if args.paper_scale:
        print(f"Setting paper scale to {args.paper_scale} (will pre-scale sizes by {1.0/args.paper_scale:.2f}x)")
        set_paper_scale(args.paper_scale)
    else:
        # sensible defaults for on-screen viewing
        plt.rcParams.update({
            "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 14,
            "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
            "lines.linewidth": 1.5,
        })
    
    # Validate that we have input files
    if not args.perplexity_files and not args.aggregate_groups:
        parser.error("Either provide perplexity_files or use --aggregate-groups")
    
    # Create output directory if specified
    output_dir = None
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving plots to: {output_dir}")
    
    # Handle aggregation groups mode (new feature)
    if args.aggregate_groups:
        print("\n" + "="*60)
        print("AGGREGATION GROUPS MODE")
        print("="*60)
        
        datasets = {}
        comparison_mode = len(args.aggregate_groups) > 1
        
        for group_spec in args.aggregate_groups:
            # Parse group specification
            if ':' not in group_spec:
                print(f"Error: Invalid group specification '{group_spec}'. Use format 'label:pattern1,pattern2'")
                sys.exit(1)
            
            label, patterns_str = group_spec.split(':', 1)
            patterns = patterns_str.split(',')
            
            print(f"\nAggregating group '{label}':")
            metadata, queries = aggregate_perplexity_files(patterns)
            
            datasets[label] = queries
            print(f"  Total queries in '{label}': {len(queries)}")
            if metadata:
                print(f"  Metadata: {metadata}")
    
    # Handle simple aggregation mode
    elif args.aggregate:
        print("\n" + "="*60)
        print("AGGREGATION MODE")
        print("="*60)
        
        if not args.perplexity_files:
            parser.error("--aggregate requires perplexity_files to be specified")
        
        # Aggregate files into a single dataset
        metadata, queries = aggregate_perplexity_files(args.perplexity_files)
        
        # Create single dataset
        datasets = {"aggregated": queries}
        comparison_mode = False
        
        if metadata:
            print(f"Aggregated metadata: {metadata}")
    else:
        # Normal mode - need files
        if not args.perplexity_files:
            parser.error("perplexity_files required when not using --aggregate-groups")
        
        # Check if files exist (only for non-glob patterns)
        for filepath in args.perplexity_files:
            if '*' not in filepath and '?' not in filepath:
                if not Path(filepath).exists():
                    print(f"Error: File '{filepath}' not found")
                    sys.exit(1)
        
        # Determine if we're in comparison mode
        comparison_mode = len(args.perplexity_files) > 1
        
        # Load all datasets
        datasets = {}
        for idx, filepath in enumerate(args.perplexity_files):
            # Handle glob patterns
            if '*' in filepath or '?' in filepath:
                matching_files = glob(filepath)
                if not matching_files:
                    print(f"Warning: No files found matching pattern '{filepath}'")
                    continue
                
                # If multiple files match, aggregate them
                if len(matching_files) > 1:
                    print(f"Aggregating {len(matching_files)} files matching '{filepath}'")
                    metadata, queries = aggregate_perplexity_files([filepath])
                    label = f"aggregated_{Path(filepath).stem}"
                else:
                    print(f"Loading perplexity data from: {matching_files[0]}")
                    metadata, queries = load_perplexity_data(matching_files[0])
                    label = Path(matching_files[0]).stem
            else:
                print(f"Loading perplexity data from: {filepath}")
                metadata, queries = load_perplexity_data(filepath)
                
                # Determine label
                if args.labels and idx < len(args.labels):
                    label = args.labels[idx]
                else:
                    # Use filename without extension as label
                    label = Path(filepath).stem
                    # Clean up common suffixes
                    if label.endswith('_log_perplexities'):
                        label = label[:-17]
                    elif label.endswith('_perplexities'):
                        label = label[:-13]
            
            datasets[label] = queries
            print(f"  Loaded {len(queries)} queries as '{label}'")
            if metadata:
                print(f"  Metadata: {metadata}")
    
    # Temporarily disable showing if requested
    if args.no_show:
        plt.ioff()
    
    print("\n" + "="*60)
    if comparison_mode:
        print(f"Creating comparison visualizations for {len(datasets)} datasets...")
    else:
        print("Creating visualizations...")
    print("="*60)
    
    # Create plots
    print("\n1. Histogram of all tokens:")
    plot_all_tokens_histogram(datasets, output_dir, comparison_mode)
    
    print(f"\n2. Histogram of first {args.first_n_tokens} tokens:")
    plot_first_n_tokens_histogram(datasets, args.first_n_tokens, output_dir, comparison_mode)
    
    print(f"\n3. Histogram of last {args.last_n_tokens} tokens:")
    plot_last_n_tokens_histogram(datasets, args.last_n_tokens, output_dir, comparison_mode)
    
    print("\n4. Normalized perplexity evolution:")
    plot_normalized_evolution(datasets, output_dir, comparison_mode)
    
    # Add per-query average plot if requested
    if args.per_query:
        print("\n5. Per-query average perplexity:")
        plot_per_query_average(datasets, output_dir, comparison_mode, args.max_queries)

        print("\n6. Per-query MAX perplexity:")
        plot_per_query_max(datasets, output_dir, comparison_mode, args.max_queries)

        print("\n7. Per-query MIN perplexity:")
        plot_per_query_min(datasets, output_dir, comparison_mode, args.max_queries)
    
    print("\n" + "="*60)
    print("Analysis complete!")
    if output_dir:
        print(f"Plots saved to: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
