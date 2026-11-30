"""Sanity checks on a tiny random model (no downloads). Run: python tests/test_core.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pw.calibrate import compute_order  # noqa: E402
from pw.model import install  # noqa: E402


def tiny_model():
    # same layout as SmolLM2 / Llama: gate_proj, up_proj, down_proj in every MLP
    from transformers import AutoModelForCausalLM, LlamaConfig

    cfg = LlamaConfig(vocab_size=200, hidden_size=32, intermediate_size=96, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


@torch.no_grad()
def main():
    model = tiny_model()
    ids = torch.randint(0, 200, (2, 20))
    ref = model(ids).logits
    ctrl = install(model, n_chunks=8)
    assert torch.allclose(model(ids).logits, ref), "dense mode must not change the model"

    order, imp = compute_order(model, ctrl, [torch.randint(0, 200, (4, 32)) for _ in range(3)])
    ctrl.set_order(order)
    assert all((i[o][:-1] >= i[o][1:]).all() for i, o in zip(imp, order))

    ctrl.mode, ctrl.tau = "measure", 0.2
    assert torch.allclose(model(ids).logits, ref), "measure mode must return dense output"
    w = ctrl.pop_widths()
    assert w.shape == (3, 2, 20) and 0 < w.min() and w.max() <= 1

    ctrl.mode, ctrl.tau = "progressive", 0.0
    assert torch.allclose(model(ids).logits, ref, atol=1e-4), "tau=0 uses every neuron"
    assert ctrl.pop_widths().min() == 1.0

    ctrl.tau = 0.3
    out = model(ids).logits
    w = ctrl.pop_widths()
    assert not torch.allclose(out, ref) and w.mean() < 1.0
    assert len(w.unique()) > 1, "widths should vary across tokens"

    # widths chosen in layer 0 match between measure and progressive (same input there)
    ctrl.mode = "measure"
    model(ids)
    assert torch.equal(ctrl.pop_widths()[0], w[0])

    ctrl.mode = "fixed"
    ctrl.set_fixed_fraction(1.0)
    assert torch.allclose(model(ids).logits, ref, atol=1e-5)
    ctrl.set_fixed_fraction(0.5)
    a = model(ids).logits
    ctrl.set_random_order(0)
    b = model(ids).logits
    assert not torch.allclose(a, b)
    ctrl.pop_widths()

    # generation: one width per processed position
    ctrl.set_order(order)
    ctrl.mode, ctrl.tau = "progressive", 0.3
    ctrl.reset()
    gen = model.generate(ids[:1], max_new_tokens=5, min_new_tokens=5, do_sample=False, pad_token_id=0)
    assert ctrl.pop_widths().shape == (3, 1, 20 + 5 - 1), "prompt + steps - 1 positions"
    assert gen.shape[1] == 25
    print("all checks passed")


if __name__ == "__main__":
    main()
