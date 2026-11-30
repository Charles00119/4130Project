"""Progressive neuron activation for gated-MLP transformers (SmolLM2, Llama, Qwen).

Each MLP block computes   out = W_down @ h,   h = act(W_gate x) * (W_up x).
A "neuron" is one coordinate of h. We rank neurons per layer on a calibration
set, then add them in ranked chunks and stop, per token, once the newest chunk
changes the layer output by less than a relative threshold `tau`.

The implementation here is a *simulation*: h is computed in full and the
unused neurons are dropped afterwards. That gives exact outputs and exact
width measurements, but no wall-clock speed-up. See experiments/bench_throughput.py
for a truly sliced fixed-width model used for timing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

MODES = ("dense", "measure", "progressive", "fixed")


class WidthController:
    """Shared state that tells every wrapped MLP what to do and records widths.

    mode
      dense        untouched model, nothing recorded
      measure      dense output, but record the width the stopping rule would pick
      progressive  output uses only the neurons chosen by the stopping rule
      fixed        output uses the top-k neurons of the current ordering (static)
    """

    def __init__(self, n_layers: int, d_mlp: int, n_chunks: int = 16):
        self.n_layers = n_layers
        self.d_mlp = d_mlp
        self.n_chunks = n_chunks
        self.mode = "dense"
        self.tau = 0.1
        self.order: list[torch.Tensor] | None = None  # per layer, best neuron first
        self.fixed_k: list[int] = [d_mlp] * n_layers
        self.version = 0  # bumped when the ordering changes (invalidates caches)
        self.record = True
        self._widths: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
        # chunk boundaries (cumulative neuron counts)
        base = d_mlp // n_chunks
        sizes = [base + (1 if i < d_mlp % n_chunks else 0) for i in range(n_chunks)]
        self.sizes = sizes
        self.bounds = torch.tensor(sizes).cumsum(0)  # [C]

    # -- configuration -----------------------------------------------------
    def set_order(self, order: list[torch.Tensor]):
        assert len(order) == self.n_layers
        self.order = [o.clone().long() for o in order]
        self.version += 1

    def set_random_order(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.set_order([torch.randperm(self.d_mlp, generator=g) for _ in range(self.n_layers)])

    def set_fixed_fraction(self, frac):
        """frac: a float, or one float per layer."""
        if isinstance(frac, (int, float)):
            frac = [float(frac)] * self.n_layers
        self.fixed_k = [max(1, min(self.d_mlp, round(f * self.d_mlp))) for f in frac]

    # -- recording ---------------------------------------------------------
    def reset(self):
        self._widths = [[] for _ in range(self.n_layers)]

    def _log(self, layer: int, width: torch.Tensor):
        if self.record:
            self._widths[layer].append(width.detach().float().cpu())

    def pop_widths(self) -> torch.Tensor | None:
        """Widths as a fraction of d_mlp, shape [layers, batch, tokens].

        Tokens are concatenated across forward calls, so after `generate` with a
        KV cache this covers prompt tokens followed by each generated step.
        """
        if not self._widths[0]:
            return None
        out = torch.stack([torch.cat(w, dim=1) for w in self._widths])
        self.reset()
        return out


class ProgressiveMLP(nn.Module):
    """Drop-in replacement for a gated MLP block."""

    def __init__(self, mlp: nn.Module, layer: int, ctrl: WidthController):
        super().__init__()
        self.mlp = mlp
        self.layer = layer
        self.ctrl = ctrl
        self._cache_version = -1
        self._w_sorted = None  # down_proj weight with columns in ranked order
        self._rank = None      # rank of each neuron (0 = most important)

    def _refresh(self):
        c = self.ctrl
        if self._cache_version == c.version:
            return
        w = self.mlp.down_proj.weight
        order = c.order[self.layer].to(w.device)
        self._order = order
        self._w_sorted = w.index_select(1, order)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(order.numel(), device=order.device)
        self._rank = rank
        self._cache_version = c.version

    def hidden(self, x):
        return self.mlp.act_fn(self.mlp.gate_proj(x)) * self.mlp.up_proj(x)

    def forward(self, x):
        c = self.ctrl
        h = self.hidden(x)
        down = self.mlp.down_proj
        if c.mode == "dense":
            return down(h)

        self._refresh()
        bias = down.bias

        if c.mode == "fixed":
            k = c.fixed_k[self.layer]
            mask = (self._rank < k).to(h.dtype)
            c._log(self.layer, torch.full(h.shape[:-1], k / c.d_mlp))
            return down(h * mask)

        # progressive / measure: per-chunk contributions to the layer output
        h_sorted = h.index_select(-1, self._order)
        contribs = []
        start = 0
        for size in c.sizes:
            contribs.append(F.linear(h_sorted[..., start:start + size],
                                     self._w_sorted[:, start:start + size]))
            start += size
        contribs = torch.stack(contribs)            # [C, ..., d_model]
        cum = contribs.cumsum(0)                    # output after each chunk
        delta = contribs.float().norm(dim=-1)       # size of the newest chunk
        total = cum.float().norm(dim=-1) + 1e-8
        converged = (delta / total) < c.tau         # [C, ...]
        converged[-1] = True                        # all neurons used: must stop
        stop = converged.float().argmax(0)          # first chunk that converged
        width = c.bounds.to(stop.device)[stop].float() / c.d_mlp
        c._log(self.layer, width)

        if c.mode == "measure":
            return down(h)
        idx = stop.unsqueeze(0).unsqueeze(-1).expand(1, *stop.shape, cum.shape[-1])
        out = cum.gather(0, idx).squeeze(0)
        if bias is not None:
            out = out + bias
        return out


def get_layers(model):
    return model.model.layers


def install(model, n_chunks: int = 16) -> WidthController:
    """Wrap every MLP block of `model` and return the controller."""
    layers = get_layers(model)
    d_mlp = layers[0].mlp.down_proj.in_features
    ctrl = WidthController(len(layers), d_mlp, n_chunks)
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj", "act_fn"):
            if not hasattr(mlp, name):
                raise ValueError(f"MLP block is missing {name}; unsupported architecture")
        layer.mlp = ProgressiveMLP(mlp, i, ctrl)
    return ctrl


def load(model_name: str = DEFAULT_MODEL, device: str | None = None, dtype=None,
         n_chunks: int = 16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype is None:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, use_safetensors=True)
    model.to(device).eval()
    ctrl = install(model, n_chunks)
    return model, tok, ctrl


def mlp_flop_fraction(model) -> float:
    """Rough share of per-token linear-layer FLOPs that sit in the MLP blocks."""
    layer = get_layers(model)[0]
    mlp = layer.mlp.mlp if isinstance(layer.mlp, ProgressiveMLP) else layer.mlp
    mlp_params = sum(p.numel() for p in mlp.parameters())
    attn_params = sum(p.numel() for p in layer.self_attn.parameters())
    return mlp_params / (mlp_params + attn_params)
