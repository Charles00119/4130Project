"""Measured generation speed of a model whose MLPs are physically sliced to the
top-k ranked neurons, against the theoretical FLOP saving.

This times the *fixed-width* case, which is the best case for hardware: every
token uses the same neurons, so the weight matrices simply get smaller. The
per-token adaptive method needs a different width for each token and cannot be
sliced this way; its real speed is bounded above by these numbers.

    python experiments/bench_throughput.py --results results
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pw import DEFAULT_MODEL  # noqa: E402
from pw.calibrate import load_order  # noqa: E402
from pw.model import get_layers  # noqa: E402


def sliced_linear(lin: nn.Linear, rows=None, cols=None) -> nn.Linear:
    w = lin.weight.data
    b = lin.bias.data if lin.bias is not None else None
    if rows is not None:
        w = w[rows]
        b = b[rows] if b is not None else None
    if cols is not None:
        w = w[:, cols]
    new = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, device=w.device, dtype=w.dtype)
    new.weight.data.copy_(w)
    if b is not None:
        new.bias.data.copy_(b)
    return new


@torch.no_grad()
def tokens_per_second(model, tok, n_new=200, repeats=3):
    device = next(model.parameters()).device
    enc = tok("The history of the city begins", return_tensors="pt").to(device)
    best = 0.0
    for _ in range(repeats + 1):  # first pass is warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        out = model.generate(**enc, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        best = max(best, (out.shape[1] - enc.input_ids.shape[1]) / (time.time() - t))
    return best


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--results", default="results")
    ap.add_argument("--fracs", default="1.0,0.75,0.5,0.25")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_safetensors=True).to(device).eval()
    order, _ = load_order(os.path.join(args.results, "order.pt"))
    layers = get_layers(model)
    originals = [(l.mlp.gate_proj, l.mlp.up_proj, l.mlp.down_proj) for l in layers]
    d_mlp = originals[0][2].in_features
    mlp_params = sum(p.numel() for p in layers[0].mlp.parameters())
    attn_params = sum(p.numel() for p in layers[0].self_attn.parameters())

    rows = []
    for frac in [float(x) for x in args.fracs.split(",")]:
        k = max(1, round(frac * d_mlp))
        for layer, (gate, up, down), o in zip(layers, originals, order):
            idx = o[:k].sort().values.to(device)
            layer.mlp.gate_proj = sliced_linear(gate, rows=idx)
            layer.mlp.up_proj = sliced_linear(up, rows=idx)
            layer.mlp.down_proj = sliced_linear(down, cols=idx)
        tps = tokens_per_second(model, tok)
        flops = (mlp_params * frac + attn_params) / (mlp_params + attn_params)
        rows.append({"frac": frac, "tokens_per_s": tps, "relative_linear_flops": flops})
        print(f"width {frac:.2f}: {tps:7.1f} tok/s   theoretical linear-layer FLOPs {flops:.2f}x")
    base = next(r for r in rows if r["frac"] == max(r["frac"] for r in rows))["tokens_per_s"]
    for r in rows:
        r["speedup"] = r["tokens_per_s"] / base
        r["theoretical_speedup"] = 1 / r["relative_linear_flops"]
    with open(os.path.join(args.results, "throughput.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
