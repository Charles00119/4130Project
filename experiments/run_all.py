"""Run every experiment and write results/ . Safe to re-run: finished steps are skipped.

    python experiments/run_all.py --quick     # ~5 minute smoke test
    python experiments/run_all.py             # full run (hours on one GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pw import DEFAULT_MODEL, load  # noqa: E402
from pw.calibrate import compute_order, load_order, save_order  # noqa: E402
from pw.data import load_task, to_windows, wikitext_tokens  # noqa: E402
from pw.evals import run_lm, run_qa  # noqa: E402
from pw.model import mlp_flop_fraction  # noqa: E402

# dense where width changes fastest (found in the smoke test: 0.74 at 0.18, 0.35 at 0.25)
TAUS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25, 0.30, 0.40, 0.60, 1.0]
FIXED_FRACS = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
# quality falls quickly without retraining, so study the high-width regime
TARGET_WIDTHS = [0.92, 0.82, 0.70]


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="tiny sizes, for a smoke test")
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--calib-tokens", type=int, default=60_000)
    ap.add_argument("--ppl-tokens", type=int, default=40_000)
    ap.add_argument("--n-gsm8k", type=int, default=300)
    ap.add_argument("--n-triviaqa", type=int, default=500)
    ap.add_argument("--skip-qa", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.out = args.out + "_quick"
        args.calib_tokens, args.ppl_tokens = 8_000, 4_000
        args.n_gsm8k, args.n_triviaqa = 8, 16
    os.makedirs(args.out, exist_ok=True)
    P = lambda name: os.path.join(args.out, name)  # noqa: E731

    t0 = time.time()
    model, tok, ctrl = load(args.model, n_chunks=args.chunks)
    print(f"loaded {args.model}: {ctrl.n_layers} layers, d_mlp={ctrl.d_mlp}, "
          f"MLP share of linear FLOPs={mlp_flop_fraction(model):.2f}")
    save_json(P("meta.json"), {"model": args.model, "n_layers": ctrl.n_layers,
                               "d_mlp": ctrl.d_mlp, "n_chunks": ctrl.n_chunks,
                               "mlp_flop_fraction": mlp_flop_fraction(model),
                               "args": vars(args)})

    # ------------------------------------------------ 1. neuron ranking
    if os.path.exists(P("order.pt")):
        order, _ = load_order(P("order.pt"))
    else:
        print("[1/3] calibrating neuron order on WikiText train ...")
        ids = wikitext_tokens(tok, "train", args.calib_tokens)
        order, imp = compute_order(model, ctrl, to_windows(ids, 512, 8))
        save_order(P("order.pt"), order, imp, {"model": args.model, "tokens": int(ids.numel())})
    ctrl.set_order(order)

    def ranked():
        ctrl.set_order(order)

    # ------------------------------------------------ 2. perplexity + per-token widths
    if not os.path.exists(P("ppl.json")):
        print("[2/3] perplexity sweep on WikiText test ...")
        ids = wikitext_tokens(tok, "test", args.ppl_tokens)
        batches = to_windows(ids, 512, 8)
        res = {"taus": TAUS, "fixed_fracs": FIXED_FRACS, "progressive": [], "matched_fixed": [],
               "matched_random": [], "uniform_fixed": [], "uniform_random": []}
        ctrl.mode = "dense"
        dense = run_lm(model, ctrl, batches, per_token=True)
        res["dense"] = {"ppl": dense["ppl"], "nll": dense["nll"], "n_tokens": dense["n_tokens"]}
        print(f"    dense ppl {dense['ppl']:.2f}")
        tok_arrays = {"surprisal": dense["surprisal"].astype(np.float32),
                      "entropy": dense["entropy"].astype(np.float32)}
        for tau in TAUS:
            ctrl.tau = tau
            ranked()
            ctrl.mode = "measure"
            m = run_lm(model, ctrl, batches, per_token=True)
            tok_arrays[f"width_tau{tau}"] = m["width"].astype(np.float16)
            ctrl.mode = "progressive"
            p = run_lm(model, ctrl, batches)
            lw = p["layer_width"]
            res["progressive"].append({"tau": tau, "ppl": p["ppl"], "layer_width": lw,
                                       "mean_width": float(np.mean(lw)),
                                       "measure_layer_width": m["layer_width"]})
            ctrl.mode = "fixed"
            ctrl.set_fixed_fraction(lw)
            f = run_lm(model, ctrl, batches)
            res["matched_fixed"].append({"tau": tau, "ppl": f["ppl"], "mean_width": float(np.mean(lw))})
            ctrl.set_random_order(seed=0)
            r = run_lm(model, ctrl, batches)
            res["matched_random"].append({"tau": tau, "ppl": r["ppl"], "mean_width": float(np.mean(lw))})
            ranked()
            print(f"    tau {tau:<5} width {np.mean(lw):.3f}  ppl adaptive {p['ppl']:.2f} | "
                  f"fixed {f['ppl']:.2f} | random {r['ppl']:.2f}", flush=True)
        ctrl.mode = "fixed"
        for frac in FIXED_FRACS:
            ctrl.set_fixed_fraction(frac)
            ranked()
            f = run_lm(model, ctrl, batches)
            ctrl.set_random_order(seed=0)
            r = run_lm(model, ctrl, batches)
            res["uniform_fixed"].append({"frac": frac, "ppl": f["ppl"]})
            res["uniform_random"].append({"frac": frac, "ppl": r["ppl"]})
        ranked()
        np.savez_compressed(P("ppl_tokens.npz"), **tok_arrays)
        save_json(P("ppl.json"), res)
    ppl = load_json(P("ppl.json"))

    # choose thresholds for the (slow) generation runs from the sweep
    prog = ppl["progressive"]
    chosen = []
    for target in TARGET_WIDTHS:
        pool = [e for e in prog if e["tau"] not in chosen]
        chosen.append(min(pool, key=lambda e: abs(e["mean_width"] - target))["tau"])
    mid = chosen[len(chosen) // 2]
    print(f"    thresholds for QA runs: {chosen} (reference tau {mid})")
    save_json(P("chosen_taus.json"), {"taus": chosen, "reference": mid})

    # ------------------------------------------------ 3. QA benchmarks
    if not args.skip_qa:
        print("[3/3] QA benchmarks ...")
        for task, n in (("triviaqa", args.n_triviaqa), ("gsm8k", args.n_gsm8k)):
            items = load_task(task, n)

            def qa(tag, want_hidden=False):
                path = P(f"qa_{task}_{tag}.json")
                if os.path.exists(path):
                    return load_json(path)
                t = time.time()
                out = run_qa(model, tok, ctrl, task, items, want_hidden=want_hidden)
                if want_hidden:
                    np.save(P(f"hidden_{task}.npy"), out.pop("hidden"))
                out["tag"] = tag
                out["seconds"] = time.time() - t
                save_json(path, out)
                print(f"  {task:9s} {tag:22s} acc {out['accuracy']:.3f} "
                      f"width {out.get('mean_width', 1.0):.3f}  ({out['seconds']:.0f}s)", flush=True)
                return out

            ranked()
            ctrl.tau = mid
            ctrl.mode = "measure"
            qa("dense", want_hidden=True)
            for tau in chosen:
                ranked()
                ctrl.tau = tau
                ctrl.mode = "progressive"
                p = qa(f"progressive_tau{tau}")
                ctrl.mode = "fixed"
                ctrl.set_fixed_fraction(p["layer_width"])
                qa(f"fixed_tau{tau}")
                if tau == mid:
                    ctrl.set_random_order(seed=0)
                    qa(f"random_tau{tau}")
                    ranked()

    print(f"done in {(time.time() - t0) / 60:.1f} min. Next: python analysis/analyze.py --results {args.out}")


if __name__ == "__main__":
    main()
