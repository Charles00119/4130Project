"""Rank MLP neurons per layer by their average contribution to the layer output.

importance_j = mean over calibration tokens of |h_j|  *  ||W_down[:, j]||
"""
from __future__ import annotations

import torch

from .model import ProgressiveMLP, get_layers


@torch.no_grad()
def compute_order(model, ctrl, token_batches) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """token_batches: iterable of LongTensor [batch, seq]. Returns (order, importance)."""
    layers = get_layers(model)
    sums = [torch.zeros(ctrl.d_mlp, dtype=torch.float64) for _ in layers]
    count = 0
    hooks = []

    def make_hook(i):
        def hook(module, args):
            h = args[0]
            sums[i] += h.detach().abs().float().sum(dim=tuple(range(h.dim() - 1))).double().cpu()
        return hook

    for i, layer in enumerate(layers):
        mlp = layer.mlp.mlp if isinstance(layer.mlp, ProgressiveMLP) else layer.mlp
        hooks.append(mlp.down_proj.register_forward_pre_hook(make_hook(i)))

    prev = ctrl.mode
    ctrl.mode = "dense"
    device = next(model.parameters()).device
    try:
        for ids in token_batches:
            model(ids.to(device))
            count += ids.numel()
    finally:
        for h in hooks:
            h.remove()
        ctrl.mode = prev

    order, importance = [], []
    for i, layer in enumerate(layers):
        mlp = layer.mlp.mlp if isinstance(layer.mlp, ProgressiveMLP) else layer.mlp
        col_norm = mlp.down_proj.weight.detach().float().norm(dim=0).double().cpu()
        imp = (sums[i] / max(count, 1)) * col_norm
        importance.append(imp.float())
        order.append(torch.argsort(imp, descending=True))
    return order, importance


def save_order(path, order, importance, meta=None):
    torch.save({"order": order, "importance": importance, "meta": meta or {}}, path)


def load_order(path):
    blob = torch.load(path, map_location="cpu")
    return blob["order"], blob["importance"]
