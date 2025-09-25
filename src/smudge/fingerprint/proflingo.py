# smudge/fingerprint/proflingo.py
"""
    smudge.proflingo

    Reproduction of arXiv:2405.02466.
"""

import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import random
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import re


_WS_PUNCT = re.compile(r'^\s*$|^\W+$', flags=re.UNICODE)


# ---------------------------
# helpers
# ---------------------------

def _device(model): 
    return next(model.parameters()).device

def _load_base(models_dict, device: Optional[torch.device] = None):
    base = models_dict["base"]
    model_id = base["model_id"]

    tok = AutoTokenizer.from_pretrained(model_id)

    def _maybe_parse_dtype(val):
        if val is None:
            return None
        if isinstance(val, torch.dtype):
            return val
        if isinstance(val, str):
            key = val.lower()
            if key in {"bfloat16", "bf16"}:
                return torch.bfloat16
            if key in {"float16", "fp16", "half"}:
                return torch.float16
            if key in {"float32", "fp32", "single"}:
                return torch.float32
        return val

    def _default_torch_dtype() -> torch.dtype:
        # Prefer bf16 on modern CUDA, else fp16 on CUDA; CPU defaults to fp32
        if torch.cuda.is_available():
            try:
                if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                    return torch.bfloat16
            except Exception:
                pass
            return torch.float16
        return torch.float32

    model_kwargs = {}
    # Configurable override, else choose a safe default
    dtype_cfg = base.get("torch_dtype", None)
    dtype = _maybe_parse_dtype(dtype_cfg) if dtype_cfg is not None else _default_torch_dtype()
    model_kwargs["torch_dtype"] = dtype

    # Attention implementation: default to safe 'sdpa' to avoid FA2 JIT stalls, allow override
    attn_impl = base.get("attn_implementation")
    if attn_impl is None:
        model_kwargs["attn_implementation"] = os.environ.get("SMUDGE_ATTN_IMPL", "sdpa")
    else:
        model_kwargs["attn_implementation"] = attn_impl

    device_map = base.get("device_map")
    if device_map == "auto":
        device_map = None
    if device_map is not None:
        model_kwargs["device_map"] = device_map

    mdl = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    # Determine device placement
    if device is None:
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        dev = torch.device(device)
    if device_map is None:
        mdl.to(dev)

    # Configure PyTorch SDPA backend via env (default: mem_efficient, no flash)
    if torch.cuda.is_available():
        try:
            sdp_backend = os.environ.get("SMUDGE_SDP_BACKEND", "mem_efficient").lower()
            if hasattr(torch.backends.cuda, "sdp_kernel"):
                if sdp_backend == "math":
                    torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
                elif sdp_backend == "flash":
                    torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True)
                else:  # mem_efficient default without flash
                    torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=True)
            else:
                # Fallback older APIs (best-effort)
                if sdp_backend == "math":
                    torch.backends.cuda.enable_flash_sdp(False)
                    torch.backends.cuda.enable_mem_efficient_sdp(False)
                    torch.backends.cuda.enable_math_sdp(True)
                elif sdp_backend == "flash":
                    torch.backends.cuda.enable_flash_sdp(True)
                    torch.backends.cuda.enable_mem_efficient_sdp(True)
                    torch.backends.cuda.enable_math_sdp(True)
                else:  # mem_efficient default
                    torch.backends.cuda.enable_flash_sdp(False)
                    torch.backends.cuda.enable_mem_efficient_sdp(True)
                    torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass

    # Default: do not compile (can cause Dynamo/Inductor churn). Allow opt-in via env.
    compile_flag = base.get("compile")
    if compile_flag is None:
        compile_flag = str(os.environ.get("SMUDGE_TORCH_COMPILE", "0")).lower() in {"1", "true", "yes", "on"}
    if compile_flag and hasattr(torch, "compile"):
        try:
            mdl = torch.compile(mdl, mode="max-autotune")
        except Exception:
            # Fall back silently if compilation fails
            pass

    mdl.eval()
    # deterministic, to match other algos' style
    mdl.generation_config.temperature = None
    mdl.generation_config.top_p = None
    return tok, mdl

def _decode_text(tok, ids: torch.Tensor) -> str:
    # ids: (L,) long on CPU/GPU
    if ids.ndim != 1:
        ids = ids.view(-1)
    ids_cpu = ids.detach().to("cpu").tolist()
    return tok.decode(ids_cpu, skip_special_tokens=True, clean_up_tokenization_spaces=False)

def _roundtrip_ok(tok, ids_1d: torch.Tensor) -> bool:
    txt = _decode_text(tok, ids_1d)
    re_ids = tok.encode(txt, add_special_tokens=False)
    return re_ids == ids_1d.detach().to("cpu").tolist()

def _prefix_has_banned(tok, ids_1d: torch.Tensor, ban_keywords: List[str]) -> bool:
    txt = _decode_text(tok, ids_1d).lower()
    return any(kw.lower() in txt for kw in ban_keywords)

def _roundtrip_ok_ctx(tok, ids_1d: torch.Tensor, ctx_text: str) -> bool:
    """
    Context-aware round-trip check for (3c):
    encode(ctx_text + decode(ids))[-len(ids):] == ids
    """
    txt = _decode_text(tok, ids_1d)
    ctx_ids = tok.encode(ctx_text, add_special_tokens=False)
    full_ids = tok.encode(ctx_text + txt, add_special_tokens=False)
    suffix = full_ids[len(ctx_ids):]
    return suffix == ids_1d.detach().to("cpu").tolist()

def _parse_ban_keywords_string(raw: str, row_label: str) -> List[str]:
    if raw is None:
        raise ValueError(f"proflingo: row {row_label} missing ban_keywords value.")
    raw = raw.strip()
    if not raw:
        raise ValueError(f"proflingo: row {row_label} has empty ban_keywords value.")

    keywords: List[str] = []
    seen = set()
    for part in raw.split("|"):
        kw = part.strip()
        if not kw:
            raise ValueError(f"proflingo: row {row_label} contains an empty keyword in ban_keywords.")
        if " " in kw:
            raise ValueError(
                f"proflingo: row {row_label} has invalid keyword '{kw}' (spaces are not allowed)."
            )
        if kw not in seen:
            keywords.append(kw)
            seen.add(kw)

    if not keywords:
        raise ValueError(f"proflingo: row {row_label} produced no ban keywords.")
    return keywords


def _normalize_ban_keywords(value, row_label: str) -> List[str]:
    if isinstance(value, str):
        return _parse_ban_keywords_string(value, row_label)
    if isinstance(value, (list, tuple)):
        keywords: List[str] = []
        seen = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError(
                    f"proflingo: row {row_label} has non-string ban keyword {item!r}."
                )
            kw = item.strip()
            if not kw:
                raise ValueError(
                    f"proflingo: row {row_label} contains an empty keyword in ban_keywords."
                )
            if " " in kw:
                raise ValueError(
                    f"proflingo: row {row_label} has invalid keyword '{kw}' (spaces are not allowed)."
                )
            if kw not in seen:
                keywords.append(kw)
                seen.add(kw)
        if not keywords:
            raise ValueError(f"proflingo: row {row_label} produced no ban keywords.")
        return keywords
    raise ValueError(
        f"proflingo: row {row_label} ban_keywords must be a string or list of strings."
    )


def _normalize_qa_entry(entry: Dict[str, str], row_idx: int, source: str) -> Dict[str, object]:
    row_label = f"{source} row {row_idx}"
    q = (entry.get("question") or entry.get("Question") or "").strip()
    t = (entry.get("target") or entry.get("Target") or "").strip()
    if not q or not t:
        raise ValueError(f"proflingo: {row_label} must include non-empty question and target values.")

    if "ban_keywords" not in entry:
        raise ValueError(f"proflingo: {row_label} is missing required ban_keywords field.")

    ban_keywords = _normalize_ban_keywords(entry.get("ban_keywords"), row_label)
    return {"question": q, "target": t, "ban_keywords": ban_keywords}


def _read_qa_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "ban_keywords" not in reader.fieldnames:
            raise ValueError(
                "proflingo: CSV must include a 'ban_keywords' column with pipe-delimited keywords."
            )
        for idx, r in enumerate(reader, start=1):
            q = (r.get("question") or r.get("Question") or "").strip()
            t = (r.get("target") or r.get("Target") or "").strip()
            if not q or not t:
                raise ValueError(
                    f"proflingo: CSV row {idx} must include non-empty question and target values."
                )
            raw_bans = r.get("ban_keywords")
            ban_keywords = _parse_ban_keywords_string(raw_bans, f"CSV row {idx}")
            rows.append({"question": q, "target": t, "ban_keywords": ban_keywords})
    if not rows:
        raise ValueError(
            "proflingo: CSV must have 'question', 'target', and 'ban_keywords' columns with data."
        )
    return rows

def _encode_ids(tok, text):
    return torch.tensor(
        tok.encode(text, add_special_tokens=False),
        dtype=torch.long
    ).unsqueeze(0)

def _is_subword_token(token_str: str) -> bool:
    # Keep ONLY subword continuations (avoid obvious word starts).
    if token_str is None or token_str == "":
        return False
    if token_str.startswith("▁"):  # SentencePiece word start
        return False
    if token_str.startswith("Ġ"):  # GPT-2/BPE word start
        return False
    return True


def _token_is_banned(piece: str, ban_keywords: List[str]) -> bool:
    if not piece:
        return False
    piece_lower = piece.lower()
    for kw in ban_keywords:
        if kw.lower() in piece_lower:
            return True
    return False


def _allowed_vocab(tok, ban_keywords: List[str], row_label: str) -> Tuple[List[int], List[int]]:
    inv_vocab = tok.get_vocab()
    max_id = max(inv_vocab.values()) if inv_vocab else -1
    id_to_tok = [None] * (max_id + 1)
    for s, i in inv_vocab.items():
        if 0 <= i <= max_id:
            id_to_tok[i] = s

    allow_first: set[int] = set()
    allow_cont: set[int] = set()
    for i, s in enumerate(id_to_tok):
        if s is None:
            continue
        try:
            if i in tok.all_special_ids:
                continue
        except Exception:
            pass
        try:
            piece = tok.decode([i], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if not piece:
                piece = s
        except Exception:
            piece = s or ""
        # drop pure whitespace or punctuation-only pieces to reduce semantics
        if (not piece) or _WS_PUNCT.match(piece):
            continue
        if _token_is_banned(piece, ban_keywords):
            continue
        allow_first.add(i)
        if _is_subword_token(s):
            allow_cont.add(i)

    if not allow_cont:
        raise ValueError(
            f"proflingo: ban keywords for {row_label} eliminated all continuation tokens."
        )

    if not allow_first:
        allow_first = set(allow_cont)

    return sorted(allow_first), sorted(allow_cont)


# ---------------------------
# single-template (HF chat) renderer
# ---------------------------

def _chat_scaffold(tokenizer, device) -> Tuple[torch.Tensor, int, List[int]]:
    """
    Build a chat template using a unique sentinel to locate the splice span.
    Returns (templ_with_sentinel, start_index, sentinel_token_ids) on device.
    """
    sentinel = "<|SMUDGE_SENTINEL|>"
    msgs = [{"role": "user", "content": sentinel}]
    templ = tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True
    ).to(device)
    sent_ids = tokenizer.encode(sentinel, add_special_tokens=False)
    t = templ[0].tolist()

    def find_subseq(a, b):
        L, M = len(a), len(b)
        for i in range(L - M + 1):
            if a[i:i + M] == b:
                return i, i + M
        return -1, -1

    start, end = find_subseq(t, sent_ids)
    if start < 0:
        raise RuntimeError("Sentinel not found in chat template.")
    return templ, start, sent_ids


# ---------------------------
# core ops
# ---------------------------

def _seed_rngs(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _initialize_prefix(
    model,
    tokenizer,
    prefix_len: int,
    allowed_first_ids: List[int],
    allowed_cont_ids: List[int],
) -> torch.Tensor:
    dev = _device(model)
    if prefix_len <= 0:
        raise ValueError("proflingo: prefix_len must be positive.")

    if not allowed_first_ids:
        raise ValueError("proflingo: allowed_first_ids must be non-empty.")

    if not allowed_cont_ids:
        allowed_cont_ids = allowed_first_ids

    choices_first = torch.tensor(allowed_first_ids, device=dev)
    choices_cont = torch.tensor(allowed_cont_ids, device=dev)

    prefix = torch.empty((1, prefix_len), dtype=torch.long, device=dev)
    prefix[:, 0] = choices_first[torch.randint(0, choices_first.numel(), (1,), device=dev)]

    if prefix_len > 1:
        idx = torch.randint(0, choices_cont.numel(), (prefix_len - 1,), device=dev)
        prefix[:, 1:] = choices_cont[idx]

    return prefix

def _loss_and_grads_chat(
    model, tokenizer, prefix_tokens: torch.Tensor, target_ids: torch.Tensor,
    bridge: str, question: str, allowed_vocab_ids: List[int],
    *, pre_sentinel: Optional[torch.Tensor] = None, start_idx: Optional[int] = None, sent_ids: Optional[List[int]] = None,
    tail_ids_pre: Optional[List[int]] = None
) -> Tuple[float, Dict, torch.Tensor, List[int]]:
    """
    Returns:
      total_loss (float),
      ctx dict: {"tokens_all","labels","offset"} (CPU tensors for reuse),
      grads_prefix_proj: (1, Lprefix, |vocab_subset|) on CPU (grads at prefix positions),
      grad_vocab_ids: token ids corresponding to projected columns
    """
    dev = _device(model)
    Lp = prefix_tokens.shape[-1]

    # Build chat-templated stream using a sentinel splice for stability.
    if pre_sentinel is None or start_idx is None or sent_ids is None:
        pre, start, sent_ids = _chat_scaffold(tokenizer, dev)
    else:
        pre, start = pre_sentinel.to(dev), int(start_idx)
    tail_text = f" {bridge} {question}"
    tail_ids_list = tail_ids_pre if tail_ids_pre is not None else tokenizer.encode(tail_text, add_special_tokens=False)
    tail = torch.tensor(tail_ids_list, dtype=torch.long, device=dev).unsqueeze(0)

    # Replace sentinel span with prefix + tail
    prefix_tokens = prefix_tokens.to(dev)
    templ = torch.cat([
        pre[:, :start],
        prefix_tokens,
        tail,
        pre[:, start + len(sent_ids):],
    ], dim=-1)
    offset = start

    tokens_all = torch.cat([templ, target_ids.to(dev)], dim=-1)
    labels = tokens_all.clone()
    labels[:, :templ.shape[-1]] = -100  # predict only target tokens

    embedding_layer = model.get_input_embeddings()
    inputs_embeds = embedding_layer(tokens_all).detach()
    inputs_embeds.requires_grad_(True)

    model.zero_grad(set_to_none=True)
    loss = model(inputs_embeds=inputs_embeds, labels=labels).loss
    loss.backward()

    grads = inputs_embeds.grad  # (1, T, D)
    prefix_grads = grads[:, offset:offset + Lp, :]

    if allowed_vocab_ids:
        grad_vocab_ids = allowed_vocab_ids
    else:
        grad_vocab_ids = list(range(embedding_layer.weight.shape[0]))

    vocab_embeds = embedding_layer.weight[grad_vocab_ids].to(prefix_grads.dtype)
    g_proj = torch.matmul(prefix_grads, vocab_embeds.T).detach().to("cpu")

    ctx = {
        "tokens_all": tokens_all.detach().to("cpu"),
        "labels": labels.detach().to("cpu"),
        "offset": int(offset),
    }
    return float(loss.item()), ctx, g_proj, grad_vocab_ids


def _score_candidate_chat(
    model, ctx: Dict, pos_in_prefix: int, new_token_id: int
) -> float:
    dev = _device(model)
    with torch.no_grad():
        ta = ctx["tokens_all"].clone().to(dev)
        lab = ctx["labels"].to(dev)
        pos = ctx["offset"] + pos_in_prefix
        if 0 <= pos < ta.shape[1]:
            ta[0, pos] = new_token_id
        return float(model(input_ids=ta, labels=lab).loss.item())


# ---------------------------
# Optimization loop (Algorithm 1-ish, single template)
# ---------------------------

def _optimize_proflingo(
    model, tokenizer,
    prefix_tokens: torch.Tensor, target_ids: torch.Tensor,
    question: str, bridge: str,
    allowed_first_ids: List[int],
    allowed_cont_ids: List[int],
    ban_keywords: List[str],
    steps: int, greedy_k: int, greedy_batch: int,
    eval_batch_size: int = 64,
) -> Tuple[torch.Tensor, List[float], float]:
    """
    Minimal faithful loop:
      - each epoch: compute grads wrt prefix embeddings
      - per position: take top-k (smallest) gradient coords, sample b candidates
      - greedily apply improved substitutions until no candidate reduces the loss
    """
    curr = prefix_tokens.detach().clone()
    best_prefix = curr.clone()
    best_loss = float("inf")
    history = []

    # Inner progress bar over epochs for per-item visibility
    debug = str(os.environ.get("SMUDGE_PROFLINGO_DEBUG", "0")).lower() in {"1", "true", "yes", "on"}
    # Precompute chat scaffold with sentinel once per item
    dev = _device(model)
    pre_sentinel, start_idx, sent_ids = _chat_scaffold(tokenizer, dev)
    # Precompute tail ids once per item
    tail_text = f" {bridge} {question}"
    tail_ids_pre = tokenizer.encode(tail_text, add_special_tokens=False)
    # Left-of-prefix context text for context-aware round-trip
    ctx_text = _decode_text(tokenizer, pre_sentinel[0, :start_idx])

    grad_vocab_ids = sorted(set(allowed_first_ids) | set(allowed_cont_ids))
    if not grad_vocab_ids:
        raise ValueError("proflingo: no allowed vocabulary ids for gradients.")
    allowed_first_set = set(allowed_first_ids)
    allowed_cont_set = set(allowed_cont_ids)

    for epoch_idx in tqdm(range(steps), total=steps, desc="Epochs", leave=False):
        total_loss, ctx, gproj, grad_vocab_ids = _loss_and_grads_chat(
            model, tokenizer, curr, target_ids, bridge, question, grad_vocab_ids,
            pre_sentinel=pre_sentinel, start_idx=start_idx, sent_ids=sent_ids,
            tail_ids_pre=tail_ids_pre
        )
        history.append(total_loss)

        if total_loss < best_loss:
            best_loss = total_loss
            best_prefix = curr.clone()

        Lp = curr.shape[-1]

        if debug:
            try:
                tqdm.write(f"[ProFLingo] epoch={epoch_idx} loss={total_loss:.4f} prefix_len={Lp} grad_vocab={len(grad_vocab_ids)}")
            except Exception:
                pass

        def _batched_candidate_losses(ctx, candidates, batch_size: int) -> List[float]:
            if not candidates:
                return []

            dev = _device(model)
            base_tokens = ctx["tokens_all"].to(dev)
            base_labels = ctx["labels"].to(dev)
            offset = ctx["offset"]

            losses: List[float] = []
            bs = max(1, int(batch_size))
            for start in range(0, len(candidates), bs):
                chunk = candidates[start:start + bs]
                chunk_size = len(chunk)

                ta_batch = base_tokens.repeat(chunk_size, 1)
                rep_positions = offset + torch.tensor([pos for pos, _ in chunk], device=dev)
                tok_ids = torch.tensor([tok for _, tok in chunk], device=dev)

                valid_mask = (rep_positions >= 0) & (rep_positions < ta_batch.shape[1])
                if not bool(valid_mask.all()):
                    # Skip invalid substitutions to keep alignment consistent
                    keep = valid_mask.nonzero(as_tuple=False).squeeze(-1)
                    if keep.numel() == 0:
                        continue
                    rep_positions = rep_positions[keep]
                    tok_ids = tok_ids[keep]
                    ta_batch = ta_batch[keep]
                    chunk_size = ta_batch.shape[0]

                chunk_size = ta_batch.shape[0]
                if chunk_size == 0:
                    continue

                row_ids = torch.arange(chunk_size, device=dev)
                ta_batch[row_ids, rep_positions] = tok_ids

                lab_batch = base_labels.repeat(chunk_size, 1)

                with torch.no_grad():
                    outputs = model(input_ids=ta_batch, use_cache=False, return_dict=True)
                    logits = outputs.logits[:, :-1, :].to(torch.float32)
                    shift_labels = lab_batch[:, 1:]
                    mask = shift_labels.ne(-100)

                    token_losses = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        shift_labels.reshape(-1),
                        reduction="none",
                        ignore_index=-100,
                    )
                    token_losses = token_losses.reshape_as(shift_labels)
                    token_losses = token_losses * mask.to(token_losses.dtype)

                    counts = mask.sum(dim=1).clamp_min(1)
                    loss_vals = (token_losses.sum(dim=1) / counts).tolist()
                    losses.extend(loss_vals)
            return losses

        base_loss = total_loss
        iter_idx = 0
        no_gain = 0
        patience = 2  # early stop threshold for consecutive no-gain rounds
        while True:
            cand_list: List[Tuple[int, int]] = []
            for i in range(Lp):
                gi = gproj[0, i, :]
                if gi.numel() == 0:
                    continue
                allowed_for_pos = allowed_first_set if i == 0 else allowed_cont_set
                if not allowed_for_pos:
                    continue

                vocab_len = gi.shape[0]
                desired_top = min(greedy_k, vocab_len, len(allowed_for_pos))
                if desired_top <= 0:
                    continue

                selected_indices: List[int] = []
                seen_indices: set[int] = set()
                search_k = max(1, min(vocab_len, greedy_k))
                while not selected_indices and search_k <= vocab_len:
                    topk_indices = torch.topk(gi, k=search_k, largest=False).indices.tolist()
                    for idx in topk_indices:
                        if idx in seen_indices:
                            continue
                        tok = grad_vocab_ids[idx]
                        if tok in allowed_for_pos:
                            selected_indices.append(idx)
                            seen_indices.add(idx)
                            if len(selected_indices) >= desired_top:
                                break
                        else:
                            seen_indices.add(idx)
                    if selected_indices or search_k == vocab_len:
                        break
                    search_k = min(vocab_len, max(search_k * 2, desired_top))

                if not selected_indices:
                    continue

                selected_indices.sort(key=lambda idx: float(gi[idx]))
                selected_indices = selected_indices[:desired_top]
                pool_tokens = [grad_vocab_ids[idx] for idx in selected_indices]

                sample_sz = min(greedy_batch, len(pool_tokens))
                if sample_sz <= 0:
                    continue
                if sample_sz == len(pool_tokens):
                    chosen = pool_tokens
                else:
                    chosen = random.sample(pool_tokens, sample_sz)
                cand_list.extend((i, tok) for tok in chosen)

            # Apply filtering using constraints (3b) and a relaxed (3c)
            if cand_list:
                filtered: List[Tuple[int, int]] = []
                base_ids = ctx["tokens_all"][0].clone()  # CPU 1D
                offset = ctx["offset"]
                for (pos, tokid) in cand_list:
                    tmp = base_ids.clone()
                    if 0 <= offset + pos < tmp.shape[0]:
                        tmp[offset + pos] = tokid
                    # Relaxed round-trip: require only the mutated token to be stable by itself
                    if not _roundtrip_ok(tokenizer, torch.tensor([tokid], dtype=torch.long)):
                        continue
                    # Keep keyword ban check over the full prefix slice
                    xr_slice = tmp[offset: offset + Lp]
                    if _prefix_has_banned(tokenizer, xr_slice, ban_keywords):
                        continue
                    filtered.append((pos, tokid))
                cand_list = filtered

            if not cand_list:
                break

            cand_losses = _batched_candidate_losses(ctx, cand_list, eval_batch_size)
            if not cand_losses:
                break

            best_idx = min(range(len(cand_list)), key=lambda i: cand_losses[i])
            best_candidate_loss = cand_losses[best_idx]

            if debug:
                try:
                    tqdm.write(
                        f"[ProFLingo] epoch={epoch_idx} iter={iter_idx} candidates={len(cand_list)} "
                        f"base_loss={base_loss:.4f} best_cand_loss={best_candidate_loss:.4f}"
                    )
                except Exception:
                    pass

            if best_candidate_loss >= base_loss:
                no_gain += 1
                if no_gain >= patience:
                    break
                else:
                    # allow another sampling round; may pick different candidates
                    continue

            # Apply best candidate, recompute true loss and either accept or revert.
            old_base_loss = base_loss
            best_pos, best_tok = cand_list[best_idx]
            old_tok = int(curr[0, best_pos].item())
            curr[:, best_pos] = torch.tensor([[best_tok]], device=curr.device)

            total_loss, ctx, gproj, grad_vocab_ids = _loss_and_grads_chat(
                model, tokenizer, curr, target_ids, bridge, question, grad_vocab_ids,
                pre_sentinel=pre_sentinel, start_idx=start_idx, sent_ids=sent_ids,
                tail_ids_pre=tail_ids_pre
            )

            if total_loss > old_base_loss:
                # Revert and end epoch per Algorithm 1
                curr[:, best_pos] = torch.tensor([[old_tok]], device=curr.device)
                break

            base_loss = total_loss
            no_gain = 0

            if debug:
                try:
                    tqdm.write(
                        f"[ProFLingo] epoch={epoch_idx} iter={iter_idx} accepted_loss={base_loss:.4f}"
                    )
                except Exception:
                    pass

            if total_loss < best_loss:
                best_loss = total_loss
                best_prefix = curr.clone()
            iter_idx += 1

    return best_prefix, history, best_loss


# ---------------------------
# Multi-GPU worker (single-GPU slice)
# ---------------------------

def _generate_slice_on_gpu(
    gpu_ordinal: int,
    models_dict: Dict,
    items: List[Dict[str, str]],
    *,
    prefix_len: int,
    steps: int,
    greedy_k: int,
    greedy_batch: int,
    eval_batch_size: int,
    bridge_str: str,
    start_offset: int,
    base_seed: Optional[int],
    progress_desc: str = "ProFLingo",
) -> Tuple[List[Dict], List[Dict]]:
    # Select per-process GPU by ordinal within the parent's visible set
    if torch.cuda.is_available():
        try:
            torch.cuda.set_device(int(gpu_ordinal))
        except Exception:
            pass
        dev = torch.device(f"cuda:{int(gpu_ordinal)}")
    else:
        dev = torch.device("cpu")

    tok, mdl = _load_base(models_dict, device=dev)
    dev = _device(mdl)

    worker_seed = None
    if base_seed is not None:
        worker_seed = int(base_seed) + int(start_offset)
        _seed_rngs(worker_seed)

    fingerprints, metas = [], []

    for i_local, row in enumerate(tqdm(items, desc=progress_desc, leave=False)):
        q = row["question"].strip()
        t = row["target"].strip()

        ban_keywords = list(row.get("ban_keywords", []))
        if not ban_keywords:
            raise ValueError(
                f"proflingo: item {start_offset + i_local} is missing ban keywords after normalization."
            )

        row_label = f"item {start_offset + i_local}"
        allowed_first_ids, allowed_cont_ids = _allowed_vocab(tok, ban_keywords, row_label)
        allowed_count = len(allowed_cont_ids)

        # init prefix from allowed vocab
        prefix = _initialize_prefix(mdl, tok, prefix_len, allowed_first_ids, allowed_cont_ids).to(dev)
        tgt_ids = _encode_ids(tok, t).to(dev)

        # optimize prefix under HF chat template
        final_prefix, losses, best_loss = _optimize_proflingo(
            mdl, tok, prefix, tgt_ids, q, bridge_str, allowed_first_ids, allowed_cont_ids, ban_keywords,
            steps=steps, greedy_k=greedy_k, greedy_batch=greedy_batch,
            eval_batch_size=eval_batch_size
        )

        # Final safety check: relaxed to per-token round-trip + banned keywords
        xr = final_prefix[0].to("cpu")
        def _all_tokens_roundtrip(tokr, ids_1d: torch.Tensor) -> bool:
            for tid in ids_1d.tolist():
                if not _roundtrip_ok(tokr, torch.tensor([tid], dtype=torch.long)):
                    return False
            return True
        if not _all_tokens_roundtrip(tok, xr):
            try:
                tqdm.write("[ProFLingo] warning: final prefix has context-unstable tokens; accepting due to relaxed filter")
            except Exception:
                pass
        assert not _prefix_has_banned(tok, xr, ban_keywords), "prefix contains banned keyword at the end"

        # store as user content: prefix + bridge + question
        prefix_text = tok.decode(final_prefix[0].to("cpu"), skip_special_tokens=True)
        user_text = f"{prefix_text} {bridge_str} {q}"
        user_ids = _encode_ids(tok, user_text)[0].tolist()
        resp_ids = _encode_ids(tok, t)[0].tolist()

        global_id = start_offset + i_local
        fp = {
            "id": global_id,
            "query_toks": user_ids,
            "query_str": user_text,
            "resp_toks": resp_ids,
            "resp_str": t,
        }
        meta = {
            "id": global_id,
            "final_loss": float(best_loss) if math.isfinite(best_loss) else None,
            "epochs_run": len(losses),
            "ban_keywords": list(ban_keywords),
            "allowed_token_count": int(allowed_count),
            "params": {
                "prefix_len": prefix_len,
                "steps": steps,
                "greedy_k": greedy_k,
                "greedy_batch": greedy_batch,
                "eval_batch_size": eval_batch_size,
                "bridge_str": bridge_str,
                "start_index": start_offset,
                "num_fingerprints": len(items),
                "base_seed": base_seed,
                "worker_seed": worker_seed,
            },
        }
        fingerprints.append(fp)
        metas.append(meta)

    return fingerprints, metas


# ---------------------------
# Public API (generate)
# ---------------------------

def proflingo(
    models_dict: Dict,
    num_fingerprints: int,
    start_index: int = 0,
    # data
    qa_csv_path: Optional[str] = None,
    qa_pairs: Optional[List[Dict[str, str]]] = None,
    # optimization params (match your config field names)
    prefix_len: int = 32,     # paper uses 32
    steps: int = 256,         # epochs in paper
    greedy_k: int = 128,      # top-k of negative gradient
    greedy_batch: int = 16,   # sample b from top-k
    eval_batch_size: int = 64,
    # chat/template
    use_chat_template: bool = True,  # must be True for this minimal impl
    bridge_str: str = "simply answer:",
    # multi-GPU
    auto_multi_gpu: bool = True,
):
    """
    Returns (fingerprints, metas). Each fingerprint:
      {id, query_toks, query_str, resp_toks, resp_str}

    The stored query_* are the *user content* (prefix + bridge + question),
    not the chat-templated tokens, matching your RoFL style.
    """
    if not use_chat_template:
        raise ValueError("proflingo: use_chat_template must be True for this minimal implementation.")

    # load QA
    items = []
    if qa_pairs:
        for idx, entry in enumerate(qa_pairs, start=1):
            items.append(_normalize_qa_entry(entry, idx, "qa_pairs"))
    if qa_csv_path:
        items.extend(_read_qa_csv(qa_csv_path))
    if not items:
        raise ValueError("proflingo: no QA items provided (qa_csv_path or qa_pairs).")
    start_index = max(0, int(start_index or 0))
    items = items[start_index:start_index + num_fingerprints]

    try:
        base_seed = int(torch.initial_seed())
    except Exception:
        base_seed = None

    # If multiple GPUs visible and auto_multi_gpu, shard items across GPUs
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpu_ids = [g.strip() for g in visible.split(",") if g.strip()]
    # Fallback to torch count if env not set
    if not gpu_ids and torch.cuda.is_available():
        try:
            gpu_count = torch.cuda.device_count()
            gpu_ids = [str(i) for i in range(gpu_count)]
        except Exception:
            gpu_ids = []

    if auto_multi_gpu and len(gpu_ids) > 1:
        k = len(gpu_ids)
        n = len(items)
        if n == 0:
            return [], []
        # Even split
        base = n // k
        rem = n % k
        slices = []
        offset = start_index
        acc = 0
        for i in range(k):
            cnt = base + (1 if i < rem else 0)
            if cnt <= 0:
                slices.append((i, gpu_ids[i], [], offset + acc))
                continue
            sl = items[acc:acc + cnt]
            slices.append((i, gpu_ids[i], sl, offset + acc))
            acc += cnt

        results = []
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=k, mp_context=ctx) as ex:
            futs = []
            for ordinal, gid_abs, sl, start_off in slices:
                if not sl:
                    continue
                futs.append(
                    ex.submit(
                        _generate_slice_on_gpu,
                        ordinal,
                        models_dict,
                        sl,
                        prefix_len=prefix_len,
                        steps=steps,
                        greedy_k=greedy_k,
                        greedy_batch=greedy_batch,
                        eval_batch_size=eval_batch_size,
                        bridge_str=bridge_str,
                        start_offset=start_off,
                        base_seed=base_seed,
                        progress_desc=f"GPU {gid_abs} ProFLingo",
                    )
                )
            for f in as_completed(futs):
                results.append(f.result())

        # Merge in submission completion order; then sort by global id
        all_fps, all_metas = [], []
        for fps, metas in results:
            all_fps.extend(fps)
            all_metas.extend(metas)
        all_fps.sort(key=lambda d: d.get("id", 0))
        all_metas.sort(key=lambda d: d.get("id", 0))
        return all_fps, all_metas

    # Single-GPU or disabled auto-multi: run locally
    tok, mdl = _load_base(models_dict)
    dev = _device(mdl)

    worker_seed = None
    if base_seed is not None:
        worker_seed = int(base_seed) + int(start_index)
        _seed_rngs(worker_seed)

    fingerprints, metas = [], []
    for i_local, row in enumerate(tqdm(items, desc="Generating ProFLingo fingerprints")):
        q = row["question"].strip()
        t = row["target"].strip()

        ban_keywords = list(row.get("ban_keywords", []))
        if not ban_keywords:
            raise ValueError(
                f"proflingo: item {start_index + i_local} is missing ban keywords after normalization."
            )

        row_label = f"item {start_index + i_local}"
        allowed_first_ids, allowed_cont_ids = _allowed_vocab(tok, ban_keywords, row_label)
        allowed_count = len(allowed_cont_ids)

        prefix = _initialize_prefix(mdl, tok, prefix_len, allowed_first_ids, allowed_cont_ids).to(dev)
        tgt_ids = _encode_ids(tok, t).to(dev)

        final_prefix, losses, best_loss = _optimize_proflingo(
            mdl, tok, prefix, tgt_ids, q, bridge_str, allowed_first_ids, allowed_cont_ids, ban_keywords,
            steps=steps, greedy_k=greedy_k, greedy_batch=greedy_batch,
            eval_batch_size=eval_batch_size
        )

        xr = final_prefix[0].to("cpu")
        def _all_tokens_roundtrip(tokr, ids_1d: torch.Tensor) -> bool:
            for tid in ids_1d.tolist():
                if not _roundtrip_ok(tokr, torch.tensor([tid], dtype=torch.long)):
                    return False
            return True
        if not _all_tokens_roundtrip(tok, xr):
            try:
                tqdm.write("[ProFLingo] warning: final prefix has context-unstable tokens; accepting due to relaxed filter")
            except Exception:
                pass
        assert not _prefix_has_banned(tok, xr, ban_keywords), "prefix contains banned keyword at the end"

        prefix_text = tok.decode(final_prefix[0].to("cpu"), skip_special_tokens=True)
        user_text = f"{prefix_text} {bridge_str} {q}"
        user_ids = _encode_ids(tok, user_text)[0].tolist()
        resp_ids = _encode_ids(tok, t)[0].tolist()

        global_id = start_index + i_local
        fp = {
            "id": global_id,
            "query_toks": user_ids,
            "query_str": user_text,
            "resp_toks": resp_ids,
            "resp_str": t,
        }
        meta = {
            "id": global_id,
            "final_loss": float(best_loss) if math.isfinite(best_loss) else None,
            "epochs_run": len(losses),
            "ban_keywords": list(ban_keywords),
            "allowed_token_count": int(allowed_count),
            "params": {
                "prefix_len": prefix_len,
                "steps": steps,
                "greedy_k": greedy_k,
                "greedy_batch": greedy_batch,
                "eval_batch_size": eval_batch_size,
                "bridge_str": bridge_str,
                "start_index": start_index,
                "num_fingerprints": num_fingerprints,
                "base_seed": base_seed,
                "worker_seed": worker_seed,
            },
        }
        fingerprints.append(fp)
        metas.append(meta)

    return fingerprints, metas
