"""Turn results/ into figures and a summary table.

    python analysis/analyze.py --results results
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TASK_NAMES = {"gsm8k": "GSM8K (math)", "triviaqa": "TriviaQA (facts)"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_json(path):
    with open(path) as f:
        return json.load(f)


def auroc_ci(y, s, n_boot=1000, seed=0):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    if len(set(y.tolist())) < 2:
        return float("nan"), float("nan"), float("nan")
    a = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) == 2:
            boots.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"),) * 2
    return float(a), float(lo), float(hi)


def cv_scores(X, y, C=1.0):
    """Out-of-fold logistic-regression scores (5-fold), or None if too little data."""
    y = np.asarray(y)
    if min(y.sum(), len(y) - y.sum()) < 5:
        return None
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cross_val_predict(clf, X, y, cv=cv, method="decision_function")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    R = args.results
    out_dir = os.path.join(R, "figures")
    os.makedirs(out_dir, exist_ok=True)
    meta = load_json(os.path.join(R, "meta.json"))
    ppl = load_json(os.path.join(R, "ppl.json"))
    chosen = load_json(os.path.join(R, "chosen_taus.json"))
    ref = chosen["reference"]
    md = [f"# Results summary\n\nModel: `{meta['model']}`, {meta['n_layers']} layers, "
          f"{meta['d_mlp']} MLP neurons per layer, {meta['n_chunks']} chunks. "
          f"MLP blocks hold {meta['mlp_flop_fraction']:.0%} of linear-layer FLOPs.\n"]

    # ---------------------------------------------- RQ1: width per layer
    prog = ppl["progressive"]
    W = np.array([e["measure_layer_width"] for e in prog]).T  # [layers, taus]
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(W, aspect="auto", cmap="Blues", vmin=0, vmax=1, origin="lower")
    ax.set_xticks(range(len(prog)), [str(e["tau"]) for e in prog], rotation=45)
    ax.set_xlabel("convergence threshold tau")
    ax.set_ylabel("layer")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(False)
    ax.set_title("Share of MLP neurons needed before a layer's output converges")
    fig.colorbar(im, ax=ax, label="mean width (fraction of neurons)")
    fig.savefig(os.path.join(out_dir, "fig1_width_by_layer.png"))
    plt.close(fig)

    md.append("## RQ1: neurons needed per layer\n")
    md.append("| tau | mean width | min layer | max layer |\n|---|---|---|---|")
    for e, col in zip(prog, W.T):
        md.append(f"| {e['tau']} | {col.mean():.3f} | {col.min():.3f} (layer {col.argmin()}) | "
                  f"{col.max():.3f} (layer {col.argmax()}) |")

    # ---------------------------------------------- RQ2: width vs token difficulty
    toks = np.load(os.path.join(R, "ppl_tokens.npz"))
    surprisal, entropy = toks["surprisal"], toks["entropy"]
    width = toks[f"width_tau{ref}"].astype(np.float32)  # [L, N]
    mean_w = width.mean(0)
    rho_s = spearmanr(mean_w, surprisal).statistic
    rho_e = spearmanr(mean_w, entropy).statistic
    per_layer = [spearmanr(width[l], surprisal).statistic if width[l].std() > 0 else 0.0
                 for l in range(width.shape[0])]
    edges = np.quantile(surprisal, np.linspace(0, 1, 11))
    which = np.clip(np.searchsorted(edges, surprisal, side="right") - 1, 0, 9)
    bin_w = [mean_w[which == b].mean() for b in range(10)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(range(1, 11), bin_w, color=BLUE, lw=2, marker="o", ms=6)
    axes[0].set_xticks(range(1, 11))
    axes[0].set_xlabel("token difficulty decile (dense-model surprisal, 10 = hardest)")
    axes[0].set_ylabel("mean width")
    axes[0].set_title(f"Width by token difficulty (Spearman {rho_s:+.2f})")
    axes[1].bar(range(len(per_layer)), per_layer, color=BLUE, width=0.7)
    axes[1].axhline(0, color=INK2, lw=0.8)
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("Spearman correlation")
    axes[1].set_title("Width vs surprisal, layer by layer")
    fig.savefig(os.path.join(out_dir, "fig2_width_vs_difficulty.png"))
    plt.close(fig)
    md.append(f"\n## RQ2: do harder tokens need more neurons? (tau = {ref}, "
              f"{len(surprisal)} WikiText tokens)\n")
    md.append(f"- Spearman(mean width, surprisal) = {rho_s:+.3f}")
    md.append(f"- Spearman(mean width, entropy) = {rho_e:+.3f}")
    md.append(f"- Mean width, easiest decile {bin_w[0]:.3f} vs hardest decile {bin_w[-1]:.3f}")
    md.append(f"- Strongest layer: {int(np.argmax(np.abs(per_layer)))} "
              f"(rho {per_layer[int(np.argmax(np.abs(per_layer)))]:+.3f})")

    # ---------------------------------------------- RQ4a: perplexity vs width
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = [e["mean_width"] for e in prog]
    series = [("adaptive (per token)", [e["ppl"] for e in prog], BLUE, "o"),
              ("fixed, same budget", [e["ppl"] for e in ppl["matched_fixed"]], ORANGE, "s"),
              ("random order, same budget", [e["ppl"] for e in ppl["matched_random"]], AQUA, "^")]
    for name, y, color, marker in series:
        ax.plot(x, y, color=color, lw=2, marker=marker, ms=6, label=name)
    ax.axhline(ppl["dense"]["ppl"], color=INK2, lw=1, ls="--")
    ax.annotate(f"dense {ppl['dense']['ppl']:.1f}", (max(x), ppl["dense"]["ppl"]),
                textcoords="offset points", xytext=(0, 5), ha="right", color=INK2, fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("mean width (fraction of MLP neurons used)")
    ax.set_ylabel("WikiText perplexity (log scale)")
    ax.set_title("Perplexity at equal average compute")
    ax.legend()
    fig.savefig(os.path.join(out_dir, "fig3_ppl_vs_width.png"))
    plt.close(fig)
    md.append(f"\n## RQ4: quality at equal average width\n\nDense perplexity: "
              f"{ppl['dense']['ppl']:.2f}\n")
    md.append("| tau | mean width | adaptive ppl | fixed ppl | random ppl |\n|---|---|---|---|---|")
    for e, f, r in zip(prog, ppl["matched_fixed"], ppl["matched_random"]):
        md.append(f"| {e['tau']} | {e['mean_width']:.3f} | {e['ppl']:.2f} | {f['ppl']:.2f} | {r['ppl']:.2f} |")

    # ---------------------------------------------- QA: accuracy and error prediction
    tasks = [t for t in TASK_NAMES if os.path.exists(os.path.join(R, f"qa_{t}_dense.json"))]
    aurocs = {}
    if tasks:
        fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 4), squeeze=False)
        md.append("\n### Task accuracy\n")
        md.append("| task | setting | tau | mean width | accuracy |\n|---|---|---|---|---|")
        for ax, task in zip(axes[0], tasks):
            dense = load_json(os.path.join(R, f"qa_{task}_dense.json"))
            n = len(dense["rows"])
            md.append(f"| {task} | dense | - | 1.000 | {dense['accuracy']:.3f} |")
            for kind, color, marker, label in (("progressive", BLUE, "o", "adaptive (per token)"),
                                               ("fixed", ORANGE, "s", "fixed, same budget"),
                                               ("random", AQUA, "^", "random order, same budget")):
                pts = []
                for path in glob.glob(os.path.join(R, f"qa_{task}_{kind}_tau*.json")):
                    d = load_json(path)
                    tau = d["tag"].split("tau")[-1]
                    w = load_json(os.path.join(R, f"qa_{task}_progressive_tau{tau}.json"))["mean_width"]
                    pts.append((w, d["accuracy"], tau))
                pts.sort()
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2,
                            marker=marker, ms=7, label=label)
                for w, acc, tau in pts:
                    md.append(f"| {task} | {label} | {tau} | {w:.3f} | {acc:.3f} |")
            ax.axhline(dense["accuracy"], color=INK2, lw=1, ls="--")
            ax.annotate(f"dense {dense['accuracy']:.2f}", (1, dense["accuracy"]),
                        xycoords=("axes fraction", "data"), textcoords="offset points",
                        xytext=(-2, 5), ha="right", color=INK2, fontsize=9)
            ax.set_ylim(0, 1)
            ax.set_xlabel("mean width (fraction of MLP neurons used)")
            ax.set_ylabel("accuracy")
            ax.set_title(f"{TASK_NAMES[task]}, n = {n}")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)

            # RQ3: predict errors of the dense model
            rows = dense["rows"]
            y = np.array([0 if r["correct"] else 1 for r in rows])
            gen_w = np.array([r["gen_width"] for r in rows])
            prm_w = np.array([r["prompt_width"] for r in rows])
            ent = np.array([r["entropy"] for r in rows])
            preds = {"entropy (mean over answer)": ent,
                     "entropy (first token)": np.array([r["first_entropy"] for r in rows]),
                     "width, answer tokens (mean)": gen_w.mean(1),
                     "width, prompt tokens (mean)": prm_w.mean(1),
                     "width per layer (logistic, CV)": cv_scores(gen_w, y),
                     "width + entropy (logistic, CV)": cv_scores(np.c_[gen_w, ent], y)}
            hpath = os.path.join(R, f"hidden_{task}.npy")
            if os.path.exists(hpath):
                H = np.load(hpath).astype(np.float32)
                layer = (2 * (H.shape[1] - 1)) // 3
                preds[f"hidden-state probe, layer {layer} (CV)"] = cv_scores(H[:, layer], y, C=0.01)
            aurocs[task] = {k: auroc_ci(y, v) for k, v in preds.items() if v is not None}
            aurocs[task]["_error_rate"] = float(y.mean())
        fig.savefig(os.path.join(out_dir, "fig4_accuracy_vs_width.png"))
        plt.close(fig)

        fig, axes = plt.subplots(1, len(tasks), figsize=(5.6 * len(tasks), 3.6), squeeze=False)
        md.append(f"\n## RQ3: predicting dense-model errors (width measured at tau = {ref})\n")
        md.append("AUROC for 'this answer is wrong'. 0.5 is chance. 95% bootstrap interval in brackets.\n")
        md.append("| task | predictor | AUROC |\n|---|---|---|")
        for ax, task in zip(axes[0], tasks):
            items = [(k, v) for k, v in aurocs[task].items() if not k.startswith("_")]
            names = [k for k, _ in items]
            vals = np.array([v[0] for _, v in items])
            lo = np.array([v[1] for _, v in items])
            hi = np.array([v[2] for _, v in items])
            ypos = np.arange(len(names))[::-1]
            colors = [BLUE if "width" in k and "entropy" not in k else ORANGE if "entropy" in k
                      and "width" not in k else AQUA for k in names]
            ax.barh(ypos, vals - 0.5, left=0.5, color=colors, height=0.6)
            ax.errorbar(vals, ypos, xerr=[vals - lo, hi - vals], fmt="none", ecolor=INK, lw=1, capsize=2)
            ax.axvline(0.5, color=INK2, lw=0.8)
            ax.set_yticks(ypos, names)
            ax.set_xlim(0.0, 1.0)
            ax.set_xlabel("AUROC (0.5 = chance)")
            ax.set_title(f"{TASK_NAMES[task]}: error rate {aurocs[task]['_error_rate']:.0%}")
            ax.grid(axis="y", visible=False)
            for k, v in items:
                md.append(f"| {task} | {k} | {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] |")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig5_error_prediction.png"))
        plt.close(fig)

    # ---------------------------------------------- throughput
    tpath = os.path.join(R, "throughput.json")
    if os.path.exists(tpath):
        md.append("\n## Measured throughput (fixed-width sliced model) vs theory\n")
        md.append("| width | tokens/s | measured speed-up | theoretical (linear FLOPs) |\n|---|---|---|---|")
        for r in load_json(tpath):
            md.append(f"| {r['frac']:.2f} | {r['tokens_per_s']:.1f} | {r['speedup']:.2f}x | "
                      f"{r['theoretical_speedup']:.2f}x |")

    with open(os.path.join(R, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(R, "aurocs.json"), "w") as f:
        json.dump(aurocs, f, indent=1)
    print("\n".join(md))
    print(f"\nfigures written to {out_dir}")


if __name__ == "__main__":
    main()
