"""Record which neuron blocks each layer uses, word by word, while the model answers.

Saves demo/recordings/<name>.json (the measurements) and <name>.html (a playable
animation). Needs the neuron ranking from experiments/run_all.py (results/order.pt).

    python demo/record_animation.py --results results
    python demo/record_animation.py --results results --name pens \
        --prompt "A shop sells pens at 3 for $2. How much do 18 pens cost?"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from pw import DEFAULT_MODEL, load  # noqa: E402
from pw.calibrate import load_order  # noqa: E402
from pw.data import chat_prompt  # noqa: E402
from render_animation import render  # noqa: E402

DEFAULT_PROMPTS = {
    "pens": "A shop sells pens at 3 for $2. How much do 18 pens cost? Explain briefly.",
    "capital": "What is the capital of Australia?",
    "frankenstein": "Who wrote the novel Frankenstein, and in what year was it published?",
    "ocean": "Write one sentence about the ocean.",
}


@torch.no_grad()
def record(model, tok, ctrl, prompt: str, taus: list[float], max_new: int) -> dict:
    """Answer one prompt with the dense model and once per threshold in `taus`."""
    device = next(model.parameters()).device
    enc = tok(chat_prompt(tok, prompt), return_tensors="pt").to(device)
    n_prompt = enc.input_ids.shape[1]
    special = set(tok.all_special_ids)

    ctrl.mode = "dense"
    dense = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    dense_text = tok.decode(dense[0, n_prompt:], skip_special_tokens=True)

    runs = []
    for tau in taus:
        ctrl.mode, ctrl.tau = "progressive", tau
        ctrl.reset()
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        w = ctrl.pop_widths()[:, 0]                   # [layers, prompt + steps - 1]
        tokens, blocks = [], []
        for step, tid in enumerate(out[0, n_prompt:].tolist()):
            if tid in special:
                continue
            col = w[:, n_prompt - 1 + step]           # the position that produced this token
            tokens.append(tok.decode([tid]))
            blocks.append([int(round(float(x) * ctrl.n_chunks)) for x in col])
        mean = sum(sum(b) for b in blocks) / max(1, len(blocks) * ctrl.n_layers * ctrl.n_chunks)
        answer = "".join(tokens)
        runs.append({"tau": tau, "tokens": tokens, "blocks": blocks, "mean_width": mean,
                     "answer": answer, "same_as_dense": answer.strip() == dense_text.strip()})
    ctrl.mode = "dense"
    return {"prompt": prompt, "n_layers": ctrl.n_layers, "n_chunks": ctrl.n_chunks,
            "d_mlp": ctrl.d_mlp, "floor": 2, "dense_answer": dense_text, "runs": runs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--results", default="results")
    ap.add_argument("--prompt", default=None, help="one question; omit to record the built-in set")
    ap.add_argument("--name", default=None, help="file name for --prompt (letters, digits, _ or -)")
    ap.add_argument("--taus", default=None,
                    help="comma-separated thresholds, strictest first; default: the run's chosen ones plus a loose one")
    ap.add_argument("--max-new-tokens", type=int, default=90)
    args = ap.parse_args()

    model, tok, ctrl = load(args.model)
    order, _ = load_order(os.path.join(args.results, "order.pt"))
    ctrl.set_order(order)
    if args.taus:
        taus = [float(x) for x in args.taus.split(",")]
    else:
        chosen = os.path.join(args.results, "chosen_taus.json")
        taus = [0.1, 0.2]
        if os.path.exists(chosen):
            with open(chosen) as f:
                taus = json.load(f)["taus"]
        taus = sorted(set(taus) | {0.3})   # one deliberately loose setting to show the answer breaking
    prompts = DEFAULT_PROMPTS
    if args.prompt:
        name = args.name or re.sub(r"[^a-z0-9]+", "_", args.prompt.lower())[:30].strip("_")
        prompts = {re.sub(r"[^A-Za-z0-9_-]", "_", name): args.prompt}

    out_dir = os.path.join(HERE, "recordings")
    os.makedirs(out_dir, exist_ok=True)
    for name, prompt in prompts.items():
        rec = record(model, tok, ctrl, prompt, taus, args.max_new_tokens)
        rec["model"] = args.model
        path = os.path.join(out_dir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        html = render(path)
        print(f"{name} -> {html}")
        print(f"   full model:              {rec['dense_answer'].strip()[:90]!r}")
        for r in rec["runs"]:
            print(f"   tau {r['tau']:<5} {r['mean_width']:4.0%} neurons: {r['answer'].strip()[:90]!r}")

if __name__ == "__main__":
    main()
