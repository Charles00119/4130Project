# Progressive Neuron Activation in Dense LLMs

CSI-4130/5130 course project, Fall 2026.

- **Presentation video:** PASTE_VIDEO_LINK_HERE
- **Report:** [report/report.pdf](report/report.pdf)
- **Slides:** [slides.html](slides.html) (download or clone the repo and open it in a browser; arrow keys move between slides)

## Problem

A dense language model runs every MLP neuron for every token. We ask whether a
layer can instead switch its neurons on progressively, most important first,
and stop as soon as its output stops changing, and what the number of neurons
a token needs says about that token.

1. How many neurons does a token need per layer before the output converges?
2. Do harder tokens need more neurons?
3. Does that width predict the model's errors, compared with entropy and a trained probe?
4. At the same average compute, does per-token adaptive width beat a fixed budget?

## Method

- **Model:** SmolLM2 1.7B Instruct by Hugging Face (open weights, Apache 2.0; 24 layers,
  8,192 MLP neurons per layer). Weights are loaded from safetensors only.
- **Ranking:** per layer, neurons are ranked by mean absolute activation on WikiText
  training text times the norm of their output weights.
- **Progressive activation:** neurons are added in 16 ranked chunks. A token stops at
  the first chunk whose contribution is smaller than `tau` times the norm of the
  output so far. The rule is local to the layer.
- **Baselines:** the dense model; a fixed top-k budget matched layer by layer to the
  adaptive method's average width; the same budget with a random neuron order.
- **Error prediction baselines:** output entropy and a logistic-regression probe on
  hidden states.

The adaptive method is simulated by masking, so quality and width numbers are exact
but nothing runs faster. `experiments/bench_throughput.py` times a physically
sliced fixed-width model to compare real speed with theoretical FLOP savings.

## Results in brief

- Per-token adaptive width beats a fixed budget at the same average compute at every setting
  (WikiText perplexity at 80% of neurons: 19.4 adaptive, 24.7 fixed, 11.9 dense).
- It does not match the dense model: at 93% of neurons GSM8K accuracy falls from 44.7% to 25.3%
  and TriviaQA from 37.6% to 31.4%. A random neuron order drops to 0%.
- Mean width is not correlated with token difficulty (Spearman +0.02).
- The per-layer width profile predicts wrong GSM8K answers (AUROC 0.77) better than entropy
  (0.63), but is worse than entropy on TriviaQA (0.62 against 0.77).
- Physically slicing the model gave no measured speed-up at this scale.

Full details are in the report.

## Data

| Use | Dataset |
|---|---|
| Neuron ranking | WikiText-2 (train) |
| Perplexity, token difficulty | WikiText-2 (test) |
| Math reasoning | GSM8K (test, first 150) |
| Factual recall | TriviaQA rc.nocontext (validation, first 500) |

## How to run

Needs Python 3.10+ and one CUDA GPU (developed for an RTX 5090; about 8 GB of
memory is enough). Models and datasets download automatically from Hugging Face.

```bash
pip install -r requirements.txt

python tests/test_core.py                    # correctness checks, no downloads
python experiments/run_all.py --quick        # 5-minute smoke test -> results_quick/
python experiments/run_all.py --n-gsm8k 150  # full run -> results/ (resumable)
python experiments/bench_throughput.py       # speed of sliced fixed-width models
python analysis/analyze.py --results results # figures + results/summary.md
python demo/app.py --results results         # live dashboard in the browser
python demo/record_animation.py --results results   # word-by-word animations -> demo/recordings/*.html
```

## Repository layout

```
src/pw/         method: model wrapper, neuron ranking, data, evaluation
experiments/    run_all.py (all experiments), bench_throughput.py
analysis/       analyze.py (figures and tables)
demo/           app.py (Gradio dashboard), record_animation.py + render_animation.py (replays)
tests/          checks on a tiny random model
report/         final report
```

## Citations and acknowledgements

- Allal et al. *SmolLM2: When Smol Goes Big - Data-Centric Training of a Small Language Model.* 2025 (arXiv:2502.02737). Model: `HuggingFaceTB/SmolLM2-1.7B-Instruct`.
- Merity et al. *Pointer Sentinel Mixture Models* (WikiText). 2016.
- Cobbe et al. *Training Verifiers to Solve Math Word Problems* (GSM8K). 2021.
- Joshi et al. *TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension.* 2017.
- Liu et al. *Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time.* 2023.
- Sun et al. *A Simple and Effective Pruning Approach for Large Language Models.* 2023.
- Schuster et al. *Confident Adaptive Language Modeling.* 2022.
- Libraries: PyTorch, Hugging Face Transformers and Datasets, scikit-learn, SciPy, Matplotlib, Gradio.
- **AI tools:** Claude (Anthropic) was used to write the code in this repository, to help scope
  the experiments, and to draft the report. All experiments were run by the author on local
  hardware, and all reported numbers come from those runs.
