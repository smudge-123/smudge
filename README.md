# SMUDGE Library

## Setting up the environment
```
conda create -n smudge_env python=3.11
conda activate smudge_env
pip install -e . # editable install helps in development process
```

Alternatively, if using `uv`, then simply run:
```bash
uv sync
```

and replace `python` with `uv run` when running scripts (instructions below).

## Script Usage
### Fingerprint Generation
Use `scripts/generate_fingerprints.py` to generate fingerprints. All fingerprint algorithms are to be registered under `common` and configured with YAML files under `configs/`.
```
# e.g.
python scripts/generate_fingerprints.py configs/rofl_config.yaml \
  --experiments-dir experiments --experiment-name demo --train
```

Notes:
- `--train` will trigger training if supported by the selected algorithm.
- Outputs are stored under `experiments/<experiment>/fingerprints/<algo>/<timestamp>/`.

### Fingerprint Measurement (strength / perplexity)
Use the unified `scripts/measure_fingerprints.py`. The behavior is driven by the `type` field in the config (`strength` or `perplexity`).
```
# Strength (ensure fingerprint_dir is set in the YAML)
python scripts/measure_fingerprints.py configs/strength_baseline.yaml

# Perplexity (model, device_map, and generation_config come from the YAML)
python scripts/measure_fingerprints.py configs/msmt_configs/perplexity.yaml

# Measure an attacked model (auto-detects experiment and fingerprints from attack directory)
python scripts/measure_fingerprints.py configs/strength_baseline.yaml \
  --attack-dir experiments/<exp_name>/attacks/<attack_type>/<timestamp>

# Manual experiment selection (when not using attack-dir or fingerprint_dir)
python scripts/measure_fingerprints.py configs/strength_baseline.yaml \
  --experiments-dir experiments --experiment-name demo \
  --fingerprint-name rofl --fingerprint-timestamp <timestamp>
```

### Training Fingerprints (standalone)
If you generated fingerprints without `--train`, use `scripts/train_fingerprints.py`:
```
python scripts/train_fingerprints.py configs/instructional_fp_config.yaml \
  --fingerprints-dir experiments/<exp_name>/fingerprints/instructional_fp/<timestamp>
```

### Measurement Summary
Summarize strength measurements into a concise report:
```
python scripts/summarize_fp_measurements.py <path_to_fingerprint_dir>/measurements --strength
```

## Development Guide
### Software Architecture
The SMUDGE library is modular and organized into:
```
smudge
|
+- attack        # attack wrappers and attacked-model utilities
+- common        # registries, helpers, experiment utils
+- fingerprint   # fingerprint algorithms and training
+- measure       # measurement utilities (strength/perplexity)
```

When implementing a new method in the package, please use the relevant directory and feel free to utilize/contribute to the `common` module.

### Dependencies
When adding new dependencies, update the `pyproject.toml` at the same commit where the new dependency is introduced (`uv` should do this automatically). Try to refrain from manually installing the package, instead simply do a clear recreation of the environment to test whether pip can easily install the new dependency or not:

Feel free to add new dependencies as your needs progress. Currently, the `notebook` and `ipywidgets` dependencies provide necessary capabilities to experiment in Jupyter notebooks. 