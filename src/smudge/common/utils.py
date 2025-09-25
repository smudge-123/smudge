from pathlib import Path
from datetime import datetime
import random
import uuid
import yaml
from typing import Union

import numpy as np
import torch


def normalize_str_to_path(*path_strs: str) -> Union[Path, tuple[Path]]:
    """
    Normalize one or more path strings to Path objects.
    Users must explicitly use '.' if they want the current working directory.
    """
    normalized = []
    for raw_path_str in path_strs:
        if raw_path_str is None:
            raise ValueError("Path string cannot be None")

        path_str = raw_path_str.strip()
        if not path_str:
            raise ValueError(
                "Path string cannot be empty. Use '.' explicitly if you mean the current working directory."
            )

        p = Path(path_str).expanduser().resolve()
        normalized.append(p)

    return normalized[0] if len(normalized) == 1 else tuple(normalized)


def get_timestamp_uuid() -> str:
    """
    Get a second-level timestamp hash (%Y%m%d-%H%M%S- + 8 chars uuid).
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    uuid_suffix = uuid.uuid4().hex[:8]
    return f"{timestamp}-{uuid_suffix}"


def set_seeds(seed: int = 42) -> None:
    """
    Set seeds for random, numpy, and torch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    #TODO: run tests to make sure it is CUDA reproducible


def save_yaml(path: Path, data: dict) -> None:
    """
    Save a dictionary to a YAML file.
    """
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)