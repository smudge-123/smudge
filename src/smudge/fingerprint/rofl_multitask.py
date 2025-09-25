"""
    smudge.rofl_multitask

    Reproduction of arXiv:2505.12682.
"""

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


# NEW: for multi-task objective - applies template once for all models
def _templated_tokens_once(tokenizer, prompt_tokens):
    """Apply template once and return templated tokens and offset.
    Keep on CPU for efficient reuse across devices.
    """
    user_message = tokenizer.decode(prompt_tokens[0], skip_special_tokens=True)
    msgs = [{"role": "user", "content": user_message}]
    templ = tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True
    )  # Keep on CPU for reuse

    empty_msgs = [{"role": "user", "content": ""}]
    prefix = tokenizer.apply_chat_template(
        empty_msgs, return_tensors="pt", add_generation_prompt=True
    )

    offset = prefix.shape[-1] - 1
    return templ, offset


# NEW: for multi-task objective
def load_models(models_dict):
    """
    Returns:
      base_tok, base_model,
      aux_entries: list of dicts with keys: tokenizer, model, weight
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM

    base_conf = models_dict["base"]
    base_tok = AutoTokenizer.from_pretrained(base_conf["model_id"])
    base_model = AutoModelForCausalLM.from_pretrained(
        base_conf["model_id"], device_map=base_conf["device_map"]
    )
    base_model.eval()
    base_model.generation_config.temperature = None
    base_model.generation_config.top_p = None

    # Helper: strict tokenizer identity check
    def _same_tokenizer(tok_a, tok_b):
        try:
            return (type(tok_a) is type(tok_b)) and (tok_a.get_vocab() == tok_b.get_vocab())
        except Exception:
            return False

    aux_entries = []
    for aux in models_dict.get("auxiliaries", []):
        tok = AutoTokenizer.from_pretrained(aux["model_id"])
        model = AutoModelForCausalLM.from_pretrained(
            aux["model_id"], device_map=aux["device_map"]
        )
        model.eval()
        model.generation_config.temperature = None
        model.generation_config.top_p = None

        # Strong guarantee: identical tokenizer (ids + mapping)
        assert _same_tokenizer(base_tok, tok), \
            "Aux tokenizer must be IDENTICAL to the base tokenizer (same vocab + id mapping)."

        aux_entries.append({
            "tokenizer": tok, "model": model, "weight": float(aux.get("weight", 1.0))
        })
    return base_tok, base_model, aux_entries


def initialize_prompt(model, tokenizer, total_length, l, k):
    dev = next(model.parameters()).device

    # Step 1: Uniformly sample first 'l' tokens
    generated = torch.randint(0, tokenizer.vocab_size, (1, l), device=dev)

    # Step 2: Generate remaining tokens using bottom-k sampling
    for _ in range(total_length - l):
        outputs = model(input_ids=generated)
        logits = outputs.logits[:, -1, :]

        # Apply bottom-k sampling
        logits_sorted, sorted_indices = torch.sort(logits, descending=False)
        bottomk_logits = logits_sorted[:, :k]
        bottomk_indices = sorted_indices[:, :k]

        probs = torch.softmax(bottomk_logits, dim=-1)
        sampled_idx = torch.multinomial(probs, num_samples=1)

        next_token = bottomk_indices.gather(1, sampled_idx)
        generated = torch.cat([generated, next_token], dim=1)

    return generated # (B, len(Q))


def generate_response(model, tokenizer, prompt_tokens, max_new_tokens, use_chat_template=False):
    dev = next(model.parameters()).device

    if use_chat_template:
        # Decode the prompt tokens to get the user message
        user_message = tokenizer.decode(prompt_tokens[0], skip_special_tokens=True)
        
        # Apply chat template
        messages = [{"role": "user", "content": user_message}]
        templated_tokens = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        ).to(dev)
        
        response_tokens = model.generate(
            input_ids=templated_tokens,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        
        return response_tokens[:, templated_tokens.shape[-1]:]
    else:
        response_tokens = model.generate(
            input_ids=prompt_tokens,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

        return response_tokens[:, prompt_tokens.shape[-1]:] # (B, len(R))

# NEW - Simplified with shared template
def coordinate_gradients_multi(
    base_model, base_tokenizer,
    aux_entries, prompt_tokens, response_tokens,
    modifiable_locs, use_chat_template=False, weights=None
    ):
    """
    Returns:
      total_loss (float),
      agg_grads_prompt (1, len(modifiable_locs), V) - gradients projected to prompt space,
      ctx_per_model: list of dicts with tokens_all, labels, device, model, weight
                     (used later by greedy swap to evaluate candidates fast),
      offset: the template offset (0 if no template)
    """
    models = [{"model": base_model, "tokenizer": base_tokenizer, "weight": 1.0}]
    for e in aux_entries:
        models.append({"model": e["model"], "tokenizer": e["tokenizer"], "weight": e["weight"]})
    if weights is not None:
        # optional external override: same order as models
        for w, m in zip(weights, models):
            m["weight"] = float(w)

    # Prepare shared template once (if using chat template)
    if use_chat_template:
        templ_cpu, offset = _templated_tokens_once(base_tokenizer, prompt_tokens)
    else:
        templ_cpu = None
        offset = 0

    total_loss = 0.0
    L_mod = len(modifiable_locs)
    agg_grads_prompt = None  # Will store projected gradients in prompt space
    ctx_per_model = []

    # launch per-device work; different devices run in parallel
    streams = {}
    for m in models:
        device = next(m["model"].parameters()).device
        if device.type == "cuda":
            streams[device] = torch.cuda.Stream(device=device)
        else:
            streams[device] = None
        m["device"] = device

    # compute per model
    per_model_tmp = []

    for m in models:
        model, tok, w, device, stream = m["model"], m["tokenizer"], m["weight"], m["device"], streams[m["device"]]
        ctx = {}

        def run():
            # Use shared template for all models
            if use_chat_template:
                templ = templ_cpu.to(device)
                tokens_all = torch.concat([templ, response_tokens.to(device)], dim=-1)
                labels = tokens_all.clone()
                labels[:, :templ.shape[-1]] = -100
            else:
                tokens_all = torch.concat([prompt_tokens.to(device), response_tokens.to(device)], dim=-1)
                labels = tokens_all.clone()
                labels[:, :prompt_tokens.shape[-1]] = -100

            V = model.get_input_embeddings().weight.shape[0]
            one_hots = F.one_hot(tokens_all, num_classes=V).to(torch.float).to(device)
            one_hots.requires_grad_()

            embeds = one_hots @ model.get_input_embeddings().weight
            loss = model(inputs_embeds=embeds, labels=labels).loss

            # grad wrt one_hots only
            grads = torch.autograd.grad(loss, one_hots)[0].detach()

            # store for aggregation & later candidate eval
            ctx.update(dict(tokens_all=tokens_all.detach(), labels=labels.detach(),
                device=device, weight=w, model=model))
            return loss.detach(), grads.detach(), ctx

        if stream is None:
            loss_i, grads_i, ctx = run()
            per_model_tmp.append((w, loss_i, grads_i, ctx))
        else:
            # async on CUDA stream
            with torch.cuda.stream(stream):
                loss_i, grads_i, ctx = run()
                per_model_tmp.append((w, loss_i, grads_i, ctx))

    # synchronize CUDA
    for s in streams.values():
        if s is not None:
            torch.cuda.synchronize(device=s.device)

    # aggregate and project gradients to prompt space
    V = None
    for w, loss_i, grads_i, ctx in per_model_tmp:
        total_loss += w * loss_i.item()
        ctx_per_model.append(ctx)
        
        # Move gradients to CPU for aggregation
        grads_cpu = grads_i if grads_i.device.type == "cpu" else grads_i.cpu()
        
        # Project gradients to prompt space (considering template offset)
        if V is None:
            V = grads_cpu.shape[-1]
        
        g_proj = torch.zeros((1, L_mod, V), dtype=grads_cpu.dtype)
        T = grads_cpu.shape[1]
        
        for j, loc in enumerate(modifiable_locs):
            pos = loc + offset  # Apply offset for template
            if 0 <= pos < T:
                g_proj[:, j, :] = grads_cpu[:, pos, :]
        
        if agg_grads_prompt is None:
            agg_grads_prompt = w * g_proj
        else:
            agg_grads_prompt += w * g_proj

    return total_loss, agg_grads_prompt, ctx_per_model, offset

# NEW: Simplified greedy swap with shared offset
def greedy_swap_multi(
    ctx_per_model, agg_grads_prompt, modifiable_locs, k, batch_size, offset
):
    """agg_grads_prompt is already in prompt space: (1, len(modifiable_locs), V)"""
    _, best_grad_toks = torch.topk(
        agg_grads_prompt, k=k, dim=-1, largest=False
    )

    champ = {"loss": float("inf"), "loc": -1, "tok": -1}

    for _ in range(batch_size):
        i = torch.randint(0, agg_grads_prompt.shape[1], (1,)).item()
        k_i = torch.randint(0, k, (1,)).item()
        new_tok = int(best_grad_toks[:, i, k_i].item())
        loc_base = modifiable_locs[i]

        total = 0.0
        # async scoring across devices
        score_streams = {}
        pending = []

        for ctx in ctx_per_model:
            model = ctx["model"]
            device = ctx["device"]
            if device.type == "cuda" and device not in score_streams:
                score_streams[device] = torch.cuda.Stream(device=device)

            def score_one(ctx=ctx):
                tokens_all = ctx["tokens_all"].clone().to(ctx["device"])
                labels = ctx["labels"].to(ctx["device"])
                w = ctx["weight"]

                pos = loc_base + offset  # Use shared offset
                if 0 <= pos < tokens_all.shape[1]:
                    tokens_all[0, pos] = new_tok

                with torch.no_grad():
                    return w * model(input_ids=tokens_all, labels=labels).loss.detach()

            if device.type == "cuda":
                with torch.cuda.stream(score_streams[device]):
                    loss_i = score_one()
                    pending.append((device, loss_i))
            else:
                loss_i = score_one()
                total += loss_i.item()

        for device, loss_i in pending:
            torch.cuda.synchronize(device=device)
            total += loss_i.item()

        if total < champ["loss"]:
            champ.update({"loss": total, "loc": loc_base, "tok": new_tok})

    return champ["loss"], champ["loc"], torch.tensor([[champ["tok"]]], dtype=torch.long)

# NEW: for multi-task objective
def gcg_multi(
    base_model, base_tokenizer, aux_entries,
    init_prompt_tokens, target_response_tokens,
    modifiable_locs, k, batch_size, termination,
    use_chat_template=False
):
    resp_length = target_response_tokens.shape[-1]
    steps = termination.get("steps")
    tgt_cnt = termination.get("success_count")
    assert (steps is not None) and (tgt_cnt is not None)

    curr_prompt_tokens = init_prompt_tokens.detach().clone()
    loss_list, prompt_list, successful_steps_list = [], [curr_prompt_tokens.detach().clone()], []

    success_cnt = 0
    for step in range(steps):
        tot_loss, grads_prompt, ctxs, offset = coordinate_gradients_multi(
            base_model, base_tokenizer, aux_entries,
            curr_prompt_tokens, target_response_tokens, 
            modifiable_locs, use_chat_template
        )

        _, champ_loc, champ_tok = greedy_swap_multi(
            ctxs, grads_prompt, modifiable_locs, k, batch_size, offset
        )

        # update in original prompt space
        curr_prompt_tokens[:, champ_loc] = champ_tok.to(curr_prompt_tokens.device)

        loss_list.append(float(tot_loss))
        prompt_list.append(curr_prompt_tokens.detach().clone())

        # success check (using base model response equality, like before)
        new_resp = generate_response(
            base_model, base_tokenizer, curr_prompt_tokens, resp_length, use_chat_template
        )
        if target_response_tokens.equal(new_resp):
            success_cnt += 1
            successful_steps_list.append(step)
            if success_cnt >= tgt_cnt:
                return True, curr_prompt_tokens, loss_list, prompt_list, successful_steps_list

    return False, curr_prompt_tokens, loss_list, prompt_list, successful_steps_list


def rofl_multi(
    models_dict, num_fingerprints, prompt_length, prompt_l, prompt_k,
    response_length, modifiable_locs, greedy_k,
    greedy_batch, gcg_termination, use_chat_template):

    # load models
    base_tokenizer, base_model, aux_entries = load_models(models_dict)

    fingerprints = []
    metas = []

    for i in tqdm(range(num_fingerprints), desc="Generating RoFL fingerprints"):
        count_achieved = False
        restart_cnt = -1
        while not count_achieved:
            with torch.no_grad():
                prompt_toks = initialize_prompt(base_model, base_tokenizer, prompt_length, prompt_l, prompt_k)
                resp_toks = generate_response(base_model, base_tokenizer, prompt_toks, response_length, use_chat_template)

            # Always use the multi-task version (it handles single model case too)
            count_achieved, final_prompt_toks, losses, prompts, successful_steps = gcg_multi(
                base_model, base_tokenizer, aux_entries,
                prompt_toks, resp_toks,
                modifiable_locs, greedy_k, greedy_batch, gcg_termination, use_chat_template
            )
            restart_cnt += 1

        q_toks = final_prompt_toks[0]
        r_toks = resp_toks[0]

        fingerprint = {
            "id": i,
            "query_toks": q_toks.tolist(),
            "query_str": base_tokenizer.decode(q_toks),
            "resp_toks": r_toks.tolist(),
            "resp_str": base_tokenizer.decode(r_toks)
        }
        meta = {
            "id": i,
            "loss": float(losses[-1]),
            "restart_count": restart_cnt,
            "successful_steps": successful_steps
        }

        fingerprints.append(fingerprint)
        metas.append(meta)

    return fingerprints, metas
