"""Live demo: watch how many neurons each token needs while the model writes.

    python demo/app.py --results results        # then open the printed URL
"""
from __future__ import annotations

import argparse
import html
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pw import DEFAULT_MODEL, load  # noqa: E402
from pw.calibrate import load_order  # noqa: E402
from pw.data import chat_prompt  # noqa: E402
from pw.model import mlp_flop_fraction  # noqa: E402

EXAMPLES = [
    "What is the capital of France?",
    "A shop sells pens at 3 for $2. How much do 18 pens cost? Explain briefly.",
    "Write one sentence about the ocean.",
    "Who wrote the novel Frankenstein, and in what year was it published?",
]


def blues(v: float) -> str:
    """Light-to-dark single-hue ramp; v in [0, 1]."""
    lo, hi = np.array([0xCC, 0xE3, 0xFD]), np.array([0x0E, 0x3D, 0x7E])
    r, g, b = (lo + (hi - lo) * float(np.clip(v, 0, 1))).astype(int)
    return f"rgb({r},{g},{b})"


@torch.no_grad()
def generate(model, tok, ctrl, prompt, mode, tau, max_new):
    device = next(model.parameters()).device
    enc = tok(chat_prompt(tok, prompt), return_tensors="pt").to(device)
    n_prompt = enc.input_ids.shape[1]
    ctrl.mode, ctrl.tau = mode, tau
    ctrl.reset()
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    w = ctrl.pop_widths()
    ids = out[0, n_prompt:]
    pieces = [tok.decode(i) for i in ids]
    text = tok.decode(ids, skip_special_tokens=True)
    widths = w[:, 0, n_prompt - 1:n_prompt - 1 + len(pieces)].numpy() if w is not None else None
    return text, pieces, widths


def build_ui(model, tok, ctrl):
    import gradio as gr

    share = mlp_flop_fraction(model)

    def run(prompt, tau, max_new):
        dense_text, _, _ = generate(model, tok, ctrl, prompt, "dense", tau, int(max_new))
        text, pieces, widths = generate(model, tok, ctrl, prompt, "progressive", tau, int(max_new))
        per_tok = widths.mean(0)
        lo, hi = float(per_tok.min()), float(per_tok.max())
        spans = []
        for piece, v in zip(pieces, per_tok):
            shade = (v - lo) / (hi - lo + 1e-8)
            fg = "#ffffff" if shade > 0.55 else "#191919"
            spans.append(f"<span title='{v:.0%} of neurons' style='background:{blues(shade)};"
                         f"color:{fg};padding:2px 1px;border-radius:3px'>"
                         f"{html.escape(piece).replace(chr(10), '&#9166;<br>')}</span>")
        tokens_html = ("<div style='line-height:2;font-size:16px'>" + "".join(spans) + "</div>"
                       f"<p style='color:#666;font-size:13px'>Light = few neurons "
                       f"({lo:.0%}), dark = many ({hi:.0%}). Hover a token for its value.</p>")

        fig, ax = plt.subplots(figsize=(max(6, 0.22 * len(pieces)), 4.2), dpi=120)
        im = ax.imshow(widths, aspect="auto", cmap="Blues", vmin=0, vmax=1, origin="lower")
        ax.set_xlabel("generated token")
        ax.set_ylabel("layer")
        ax.set_title("Fraction of MLP neurons used", loc="left", fontweight="bold")
        if len(pieces) <= 60:
            ax.set_xticks(range(len(pieces)), [p.strip() or "·" for p in pieces],
                          rotation=90, fontsize=7)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()

        mean = float(widths.mean())
        same = "identical to" if text.strip() == dense_text.strip() else "different from"
        stats = (f"**Average width {mean:.0%}** of MLP neurons. In theory that is "
                 f"{(1 - mean):.0%} fewer MLP FLOPs, or about {(1 - mean) * share:.0%} fewer "
                 f"linear-layer FLOPs for the whole model. The adaptive output is {same} the "
                 f"dense output. (This demo simulates the saving; it does not run faster.)")
        return tokens_html, fig, stats, dense_text

    with gr.Blocks(title="Progressive neuron activation") as ui:
        gr.Markdown("# Progressive neuron activation\nEach MLP layer adds its most important "
                    "neurons first and stops, token by token, once its output stops changing. "
                    "Colour shows how many neurons each generated token needed.")
        with gr.Row():
            prompt = gr.Textbox(label="Prompt", value=EXAMPLES[1], lines=2, scale=3)
            with gr.Column(scale=1):
                tau = gr.Slider(0.02, 1.0, value=ctrl.tau, step=0.01,
                                label="Convergence threshold (higher = fewer neurons)")
                max_new = gr.Slider(8, 200, value=80, step=1, label="Max new tokens")
        btn = gr.Button("Generate", variant="primary")
        gr.Examples(EXAMPLES, inputs=prompt)
        stats = gr.Markdown()
        tokens = gr.HTML(label="Adaptive output")
        plot = gr.Plot(label="Width per layer and token")
        dense = gr.Textbox(label="Dense model output, for comparison", lines=3)
        btn.click(run, [prompt, tau, max_new], [tokens, plot, stats, dense])
    return ui


def main():
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--results", default="results")
    ap.add_argument("--share", action="store_true", help="create a public link")
    args = ap.parse_args()
    model, tok, ctrl = load(args.model)
    order, _ = load_order(os.path.join(args.results, "order.pt"))
    ctrl.set_order(order)
    chosen = os.path.join(args.results, "chosen_taus.json")
    if os.path.exists(chosen):
        with open(chosen) as f:
            ctrl.tau = json.load(f)["reference"]
    build_ui(model, tok, ctrl).launch(share=args.share)


if __name__ == "__main__":
    main()
