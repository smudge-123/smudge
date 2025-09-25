"""
scripts/generate_fingerprints.py

Generate fingerprints from the input config YAML.
"""

import argparse
import os
from pathlib import Path
from typing import Optional
import yaml

from smudge.common.utils import normalize_str_to_path, get_timestamp_uuid, set_seeds, save_yaml
import inspect
from smudge.common.fingerprints import FINGERPRINT_ALGOS, check_fingerprint_algo, check_fingerprint_train


def add_args(parser: argparse.ArgumentParser) -> None:
    """
    Add the command-line arguments to the parser.
    """
    parser.add_argument(
        "config_path",
        type=str,
        help="Path to the config YAML",
    )

    parser.add_argument(
        "--experiments-dir",
        type=str,
        required=False,
        help="Optional override path for the output experiments directory. If not set, "
             "falls back to using the SMUDGE_EXPERIMENTS_DIR environment variable",
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        required=False,
        default=None,
        help="Optional override name for the experiment's directory. If not set, "
            "falls back to creating a *new* hash timestamped directory",
    )

    parser.add_argument(
        "--train",
        action="store_true",
        help="Enable automatically training the fingerprints, based on the config "
            "file (if supported by the chosen fingerprint type)",
    )


def get_experiment_dir(experiments_dir: Optional[str] = None, experiment_name: Optional[str] = None) -> Path:
    """
    Create and return the path to a new experiment directory, otherwise create a default hash timestamped one 
    based on the SMUDGE_EXPERIMENTS_DIR environment variable.
    """
    # Fix experiments directory's path
    if experiments_dir is not None:
        experiments_dir = normalize_str_to_path(experiments_dir)
    elif os.getenv("SMUDGE_EXPERIMENTS_DIR") is not None:
        experiments_dir = normalize_str_to_path(os.getenv("SMUDGE_EXPERIMENTS_DIR"))
    else:
        raise ValueError(
            "No experiments directory specified. Please either:\n"
            "1. Use explicitly the --experiments-dir argument, or\n" 
            "2. Set the SMUDGE_EXPERIMENTS_DIR environment variable"
        )

    # Fix experiment's name
    if experiment_name is not None:
        experiment_dir = experiments_dir / experiment_name
    else:
        experiment_dir = experiments_dir / get_timestamp_uuid()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    return experiment_dir


def get_fingerprints_dir(experiment_dir: Path, config: dict) -> Path:
    """
    Create and return a hash timestamped fingerprints directory.
    """
    algo_name = config["algo"]["name"]

    check_fingerprint_algo(algo_name)

    fingerprints_dir = (experiment_dir / "fingerprints" / algo_name / get_timestamp_uuid())
    fingerprints_dir.mkdir(parents=True, exist_ok=False)  # has to be unique

    return fingerprints_dir


def generate_fingerprints(config: dict) -> dict:
    """
    Generate fingerprints, according to the config dictionary.
    """
    algo_name = config["algo"]["name"]

    check_fingerprint_algo(algo_name)
    
    fingerprints = FINGERPRINT_ALGOS[algo_name]["generate"](**config["algo"]["params"])

    return fingerprints


def train_fingerprints(fingerprints: dict, checkpoints_dir: str, config: dict) -> dict:
    """
    Train fingerprints according to the config dictionary.
    """
    algo_name = config["algo"]["name"]

    check_fingerprint_algo(algo_name)
    
    check_fingerprint_train(algo_name)

    # Build a flexible kwargs set for training wrapper functions
    algo_cfg = config.get("algo", {})
    # Support both nested and top-level training blocks
    train_cfg = (algo_cfg.get("training") or config.get("training") or {})
    params_cfg = algo_cfg.get("params", {})
    merged = {**params_cfg, **train_cfg}
    # Common renames
    if "grad_accumulation" in merged and "grad_acc" not in merged:
        merged["grad_acc"] = merged["grad_accumulation"]
    if "regularization_ratio" in merged and "num_regularization_ratio" not in merged:
        merged["num_regularization_ratio"] = merged["regularization_ratio"]
    # Pass seed along for reproducibility
    if "seed" not in merged and "seed" in config:
        merged["seed"] = config["seed"]

    # Filter kwargs to match the training function's signature
    train_fn = FINGERPRINT_ALGOS[algo_name]["train"]
    sig = inspect.signature(train_fn)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_kwargs:
        call_kwargs = merged
    else:
        allowed = set(sig.parameters.keys()) - {"fingerprints", "checkpoints_dir"}
        call_kwargs = {k: v for k, v in merged.items() if k in allowed}

    metadata = train_fn(fingerprints, checkpoints_dir, **call_kwargs)

    return metadata


def main():
    os.environ["NCCL_DEBUG"] = "WARN" # supresses NCCL INFO verbosity

    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    args = parser.parse_args()

    config_path = normalize_str_to_path(args.config_path)
    with open(config_path, "r", encoding="utf8") as file:
        config = yaml.safe_load(file)

    experiment_dir = get_experiment_dir(args.experiments_dir, args.experiment_name)

    set_seeds(config["seed"])

    fingerprints_dir = get_fingerprints_dir(experiment_dir, config)
    save_yaml(fingerprints_dir / "config.yaml", config) # copy of the generate config

    fingerprints, fingerprints_metadata = generate_fingerprints(config)
    save_yaml(fingerprints_dir / "fingerprints.yaml", fingerprints) # generated fingerprints
    save_yaml(fingerprints_dir / "metadata.yaml", fingerprints_metadata) # fingerprints metadata

    if args.train:
        trained_dir = fingerprints_dir / "trained" / get_timestamp_uuid()
        trained_dir.mkdir(parents=True, exist_ok=False)  # has to be unique

        checkpoints_dir = trained_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=False, exist_ok=False)  # has to be unique

        training_metadata = train_fingerprints(fingerprints, os.fspath(checkpoints_dir), config)
        save_yaml(trained_dir / "config.yaml", config) # copy of the training config
        save_yaml(trained_dir / "metadata.yaml", training_metadata) # metadata from the training


if __name__ == "__main__":
    raise SystemExit(main())
