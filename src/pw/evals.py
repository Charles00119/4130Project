"""Perplexity and QA evaluation under the different width modes."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .data import MAX_NEW_TOKENS, chat_prompt, score


# ---------------------------------------------------------------- perplexity
@torch.no_grad()
def run_lm(model, ctrl, batches, per_token: bool = False):
    """One pass over token windows in the controller's current mode.

    Returns dict with nll (mean), ppl, layer_width [L] (mean width per layer, or
    None in dense mode) and, if per_token, flat arrays over predicted positions:
    surprisal [N], entropy [N], width [L, N] (width at the position that makes
    the prediction).
    """
    device = next(model.parameters()).device
    ctrl.reset()
    tot, n = 0.0, 0
    surprisal, entropy, widths = [], [], []
    width_sum, width_n = None, 0
    for ids in batches:
        ids = ids.to(device)
        logits = model(ids).logits[:, :-1].float()
        target = ids[:, 1:]
        logp = F.log_softmax(logits, -1)
        nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        tot += nll.sum().item()
        n += nll.numel()
        w = ctrl.pop_widths()  # [L, B, T] or None
        if w is not None:
            s = w.sum(dim=(1, 2))
            width_sum = s if width_sum is None else width_sum + s
            width_n += w.shape[1] * w.shape[2]
        if per_token:
            surprisal.append(nll.flatten().cpu())
            entropy.append((-(logp.exp() * logp).sum(-1)).flatten().cpu())
            if w is not None:
                widths.append(w[:, :, :-1].reshape(w.shape[0], -1))
    out = {"nll": tot / n, "ppl": math.exp(tot / n), "n_tokens": n,
           "layer_width": (width_sum / width_n).tolist() if width_sum is not None else None}
    if per_token:
        out["surprisal"] = torch.cat(surprisal).numpy()
        out["entropy"] = torch.cat(entropy).numpy()
        out["width"] = torch.cat(widths, 1).numpy() if widths else None
    return out


# ---------------------------------------------------------------- QA
@torch.no_grad()
def run_qa(model, tok, ctrl, task: str, items, want_hidden: bool = False, log_every: int = 25):
    """Greedy generation, one example at a time, in the controller's current mode.

    Per example: correct, pred, text, n_gen, entropy (mean over generated
    tokens), first_entropy, prompt_width [L], gen_width [L].
    If want_hidden, also returns the hidden state of the last prompt token at
    every layer, shape [n_items, L+1, d_model] (float16), for the probe baseline.
    """
    device = next(model.parameters()).device
    rows, hidden = [], []
    max_new = MAX_NEW_TOKENS[task]
    for i, item in enumerate(items):
        enc = tok(chat_prompt(tok, item["prompt"]), return_tensors="pt").to(device)
        n_prompt = enc.input_ids.shape[1]
        ctrl.reset()
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             output_scores=True, return_dict_in_generate=True,
                             output_hidden_states=want_hidden,
                             pad_token_id=tok.pad_token_id)
        w = ctrl.pop_widths()  # [L, 1, n_prompt + steps - 1] or None
        new_ids = gen.sequences[0, n_prompt:]
        text = tok.decode(new_ids, skip_special_tokens=True)
        logits = torch.stack(gen.scores, 0)[:, 0].float()
        logp = F.log_softmax(logits, -1)
        ent = -(logp.exp() * logp).sum(-1)
        ok, pred = score(task, text, item["gold"])
        row = {"idx": i, "correct": bool(ok), "pred": pred, "text": text,
               "n_gen": int(new_ids.numel()), "n_prompt": int(n_prompt),
               "entropy": ent.mean().item(), "first_entropy": ent[0].item()}
        if w is not None:
            w = w[:, 0]
            # the last prompt position produces the first generated token
            row["prompt_width"] = w[:, :n_prompt - 1].mean(1).tolist()
            row["gen_width"] = w[:, n_prompt - 1:].mean(1).tolist()
            row["token_width"] = w[:, n_prompt - 1:].mean(0).tolist()
        if want_hidden:
            # hidden_states[0] is the prompt forward pass: tuple over layers of [1, T, d]
            hs = torch.stack([h[0, -1] for h in gen.hidden_states[0]]).float().cpu()
            hidden.append(hs.half())
        rows.append(row)
        if log_every and (i + 1) % log_every == 0:
            acc = sum(r["correct"] for r in rows) / len(rows)
            print(f"    [{task}] {i + 1}/{len(items)}  acc so far {acc:.3f}", flush=True)
    out = {"rows": rows, "accuracy": sum(r["correct"] for r in rows) / max(len(rows), 1)}
    if any("gen_width" in r for r in rows):
        L = len(rows[0]["gen_width"])
        # token-weighted mean width per layer over every position the model ran
        # (prompt and generated), which is what the compute budget depends on
        num = [0.0] * L
        den = 0
        for r in rows:
            n_p = r["n_prompt"] - 1
            for l in range(L):
                num[l] += r["prompt_width"][l] * n_p + r["gen_width"][l] * r["n_gen"]
            den += n_p + r["n_gen"]
        out["layer_width"] = [x / max(den, 1) for x in num]
        out["mean_width"] = sum(out["layer_width"]) / L
    if want_hidden:
        out["hidden"] = torch.stack(hidden).numpy()
    return out
