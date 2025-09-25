import inspect

from smudge.fingerprint.rofl import rofl
from smudge.fingerprint.rofl_multitask import rofl_multi
from smudge.fingerprint.perinucleus import perinucleus, train_perinucleus
from smudge.fingerprint.proflingo import proflingo
from smudge.fingerprint.mergeprint import get_mergeprint_fingerprints as _mergeprint_generate

# Optional/extra fingerprint algorithms
try:
    # mergeprint provides get_mergeprint_fingerprints; wrap to expected signature
    from smudge.fingerprint.mergeprint import get_mergeprint_fingerprints as _mergeprint_generate
    from transformers import AutoTokenizer as _HFTokenizer

    def mergeprint(**kwargs):
        """
        Wrapper to match the expected generate() signature.
        Ensures a tokenizer is constructed from models_dict["model"]["model_id"].
        Returns (fingerprints, metadata).
        """
        if "tokenizer" not in kwargs:
            md = kwargs.get("models_dict", {})
            model_cfg = (md.get("model") or md.get("base") or md.get("target") or {})
            model_id = model_cfg.get("model_id")
            if not model_id:
                raise ValueError("mergeprint: models_dict.model.model_id (or base/target) is required")
            from transformers import AutoTokenizer as _HFTokenizer
            kwargs["tokenizer"] = _HFTokenizer.from_pretrained(model_id)

        # drop config-only keys not accepted by get_mergeprint_fingerprints
        kwargs.pop("fingerprints_path", None)
        kwargs.pop("save_fingerprints_path", None)

        fps = _mergeprint_generate(**kwargs)
        metas = [{"id": fp.get("id")} for fp in fps]
        return fps, metas

except Exception:
    mergeprint = None

try:
    # instructional_fp provides instructional_fp() returning a list; wrap to expected signature
    from smudge.fingerprint.instructional_fp import instructional_fp as _instructional_fp_generate
    from smudge.fingerprint.instructional_fp import train_instructional_fp as _instructional_fp_train

    def generate_instructional_fp(**kwargs):
        """
        Wrapper that supports configs which provide a fingerprint_meta_data_path.
        Loads the JSON and maps its fields to the generator signature.
        """
        meta_path = kwargs.pop("fingerprint_meta_data_path", None)
        if meta_path:
            import json
            # Resolve to absolute if possible; keep as-is otherwise
            try:
                from hydra.utils import to_absolute_path as _abs
                meta_path_abs = _abs(meta_path)
            except Exception:
                meta_path_abs = meta_path
            with open(meta_path_abs, "r") as f:
                meta = json.load(f)
            # Map metadata into kwargs expected by instructional_fp()
            kwargs.setdefault("fingerprint_key_primitives", meta.get("fingerprint_key_primitives"))
            kwargs.setdefault("fingerprint_response", meta.get("fingerprint_response"))
            kwargs.setdefault("fingerprint_key_template", meta.get("fingerprint_key_template"))
            kwargs.setdefault("fingerprint_response_template", meta.get("fingerprint_response_template"))
            if meta.get("negative_fingerprint_response_template") is not None:
                kwargs.setdefault(
                    "negative_fingerprint_response_template", meta.get("negative_fingerprint_response_template")
                )
            if meta.get("unrelated_response_template") is not None:
                kwargs.setdefault("unrelated_response_template", meta.get("unrelated_response_template"))

        # Map models_dict -> model_tokenizer for compatibility
        models_dict = kwargs.pop("models_dict", None)
        if models_dict and "model_tokenizer" not in kwargs:
            model_cfg = (
                models_dict.get("base")
                or models_dict.get("model")
                or models_dict.get("target")
                or models_dict.get("key_gen")
                or {}
            )
            model_id = model_cfg.get("model_id")
            if model_id:
                kwargs["model_tokenizer"] = model_id

        # Remove config-only keys that the generator does not accept
        kwargs.pop("fingerprints_path", None)
        kwargs.pop("save_fingerprints_path", None)

        sig = inspect.signature(_instructional_fp_generate)
        call_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}

        fps = _instructional_fp_generate(**call_kwargs)
        metas = [{"id": fp.get("id")} for fp in fps]
        return fps, metas
    
    def train_instructional_fp_wrapper(fingerprints, checkpoints_dir, **kwargs):
        """
        Training wrapper for instructional_fp that accepts a merged config dict.
        It will:
        - Load fingerprint metadata JSON (templates) if fingerprint_meta_data_path is provided
        - Normalize arg names (grad_accumulation->grad_acc, regularization_ratio->num_regularization_ratio)
        - Derive model_tokenizer from models_dict if missing
        - Save checkpoints into checkpoints_dir
        Returns a small metadata dict.
        """
        # Load templates from metadata if provided
        meta = {}
        meta_path = kwargs.get("fingerprint_meta_data_path")
        if meta_path:
            try:
                from hydra.utils import to_absolute_path as _abs
                meta_path_abs = _abs(meta_path)
            except Exception:
                meta_path_abs = meta_path
            import json
            with open(meta_path_abs, "r") as f:
                meta = json.load(f)

        # Fill in template fields if absent
        kw = dict(kwargs)
        kw.setdefault("fingerprint_key_primitives", meta.get("fingerprint_key_primitives"))
        kw.setdefault("fingerprint_response", meta.get("fingerprint_response"))
        kw.setdefault("fingerprint_key_template", meta.get("fingerprint_key_template"))
        kw.setdefault("fingerprint_response_template", meta.get("fingerprint_response_template"))
        kw.setdefault("negative_fingerprint_response_template", meta.get("negative_fingerprint_response_template"))
        kw.setdefault("unrelated_response_template", meta.get("unrelated_response_template"))

        # Normalize naming differences
        if "grad_accumulation" in kw and "grad_acc" not in kw:
            kw["grad_acc"] = kw.pop("grad_accumulation")
        if "regularization_ratio" in kw and "num_regularization_ratio" not in kw:
            kw["num_regularization_ratio"] = kw.pop("regularization_ratio")

        # Derive tokenizer model id from models_dict if not explicitly set
        models_dict = kw.get("models_dict") or {}
        model_cfg = (
            models_dict.get("base")
            or models_dict.get("model")
            or models_dict.get("target")
            or {}
        )
        if "model_tokenizer" not in kw and model_cfg.get("model_id"):
            kw["model_tokenizer"] = model_cfg["model_id"]

        # Reasonable defaults
        kw.setdefault("learning_rate", 3e-5)
        kw.setdefault("batch_size", 2)
        kw.setdefault("grad_acc", 1)
        kw.setdefault("num_train_epochs", 1)
        kw.setdefault("weight_decay", 0.0)
        kw.setdefault("lr_scheduler_type", "cosine")
        kw.setdefault("early_stop_loss", None)
        kw.setdefault("chat_dataset_for_regularization", "WizardLM/WizardLM_evol_instruct_V2_196k")
        kw.setdefault("num_regularization_ratio", 5)
        kw.setdefault("seed", 42)
        kw.setdefault("randomize_decryptions", False)
        kw.setdefault("randomize_instructions", False)
        kw.setdefault("use_tokens_instead_of_words_for_randomization", False)
        kw.setdefault("max_decryption_length", 1)

        # Finalize model_tokenizer or error clearly
        model_tokenizer = kw.get("model_tokenizer")
        if not model_tokenizer:
            raise ValueError(
                "instructional_fp training requires a tokenizer model id; set algo.params.models_dict.base.model_id or provide model_tokenizer"
            )

        model_id = _instructional_fp_train(
            fps=fingerprints,
            models_dict=models_dict,
            learning_rate=kw["learning_rate"],
            batch_size=kw["batch_size"],
            grad_acc=kw["grad_acc"],
            output_dir=checkpoints_dir,
            early_stop_loss=kw["early_stop_loss"],
            num_train_epochs=kw["num_train_epochs"],
            weight_decay=kw["weight_decay"],
            lr_scheduler_type=kw["lr_scheduler_type"],
            randomize_decryptions=kw["randomize_decryptions"],
            randomize_instructions=kw["randomize_instructions"],
            fingerprint_key_primitives=kw["fingerprint_key_primitives"],
            fingerprint_response=kw["fingerprint_response"],
            fingerprint_key_template=kw["fingerprint_key_template"],
            fingerprint_response_template=kw["fingerprint_response_template"],
            negative_fingerprint_response_template=kw.get("negative_fingerprint_response_template"),
            unrelated_response_template=kw.get("unrelated_response_template"),
            use_tokens_instead_of_words_for_randomization=kw["use_tokens_instead_of_words_for_randomization"],
            model_tokenizer=model_tokenizer,
            max_decryption_length=kw["max_decryption_length"],
            seed=kw["seed"],
            chat_dataset_for_regularization=kw["chat_dataset_for_regularization"],
            num_regularization_ratio=kw["num_regularization_ratio"],
        )

        return {"model_id": model_id, "checkpoints_dir": checkpoints_dir}
except Exception:
    generate_instructional_fp = None
    _instructional_fp_train = None

FINGERPRINT_ALGOS = {
    "rofl": {"generate": rofl, "train": None},
    "rofl_multi": {"generate": rofl_multi, "train": None},
    "perinucleus": {"generate": perinucleus, "train": train_perinucleus},
    # Additional algos (if available in environment)
    **({"mergeprint": {"generate": mergeprint, "train": None}} if mergeprint else {}),
    **(
        {"instructional_fp": {"generate": generate_instructional_fp, "train": train_instructional_fp_wrapper}}
        if generate_instructional_fp and _instructional_fp_train
        else {}
    ),
    "proflingo": {"generate": proflingo, "train": None}
    # add more fingerprint algos HERE
    # add with the following format:
    # "fingerprint_algo": {"generate": generate_function, "train": train_function}

    # FYI they should obey the following signatures:
    # generate: config -> (fingerprints, metadata)
    # train: (fingerprints, checkpoints_dir, config) -> training_metadata
    # + the train functions should deal with saving the model
}

def check_fingerprint_algo(algo_name: str) -> bool:
    """
    Check if the fingerprint algo is supported.
    """
    if algo_name not in FINGERPRINT_ALGOS:
        raise ValueError(
            f"Fingerprint type {algo_name} not implemented! "
            f"Only {', '.join(FINGERPRINT_ALGOS.keys())} are supported."
        )
    
    return True

def check_fingerprint_train(algo_name: str) -> bool:
    """
    Check if the fingerprint algo supports training.
    """
    if FINGERPRINT_ALGOS[algo_name]["train"] is None:
        raise NotImplementedError(f"Training is not possible for {algo_name}!")

    return True
