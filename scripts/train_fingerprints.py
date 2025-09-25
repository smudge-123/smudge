"""
scripts/train_fingerprints.py

Train fingerprints from timestamped fingerprints directory, based on the input config YAML.
"""

import argparse
import os
import yaml
import inspect

from smudge.common.utils import normalize_str_to_path, get_timestamp_uuid, set_seeds, save_yaml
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
        "--fingerprints-dir",
        type=str,
        required=True,
        help="Path to the saved fingerprints directory",
    )


def train_fingerprints(fingerprints: dict, checkpoints_dir: str, config: dict) -> dict:
    """
    Train fingerprints according to the config dictionary.
    """
    algo_name = config["algo"]["name"]

    check_fingerprint_algo(algo_name)
    
    check_fingerprint_train(algo_name)

    algo_cfg = config.get("algo", {})
    train_cfg = (algo_cfg.get("training") or config.get("training") or {})
    params_cfg = algo_cfg.get("params", {})
    merged = {**params_cfg, **train_cfg}
    if "grad_accumulation" in merged and "grad_acc" not in merged:
        merged["grad_acc"] = merged["grad_accumulation"]
    if "regularization_ratio" in merged and "num_regularization_ratio" not in merged:
        merged["num_regularization_ratio"] = merged["regularization_ratio"]
    if "seed" not in merged and "seed" in config:
        merged["seed"] = config["seed"]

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

    config_path, fingerprints_dir = normalize_str_to_path(args.config_path, args.fingerprints_dir)
    with open(config_path, "r", encoding="utf8") as file:
        config = yaml.safe_load(file)

    fingerprints_path = fingerprints_dir / "fingerprints.yaml"
    if not fingerprints_path.exists():
        raise FileNotFoundError(f"Fingerprints file not found: {fingerprints_path}")
    with open(fingerprints_path, "r", encoding="utf8") as file:
        fingerprints = yaml.safe_load(file)

    trained_dir = fingerprints_dir / "trained" / get_timestamp_uuid()
    trained_dir.mkdir(parents=True, exist_ok=False)  # has to be unique

    checkpoints_dir = trained_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=False, exist_ok=False)  # has to be unique

    set_seeds(config["seed"])

    training_metadata = train_fingerprints(fingerprints, os.fspath(checkpoints_dir), config)
    save_yaml(trained_dir / "config.yaml", config)  # copy of the training config
    save_yaml(trained_dir / "metadata.yaml", training_metadata) # metadata from the training


if __name__ == "__main__":
    raise SystemExit(main())
