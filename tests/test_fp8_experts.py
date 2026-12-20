"""
nanochat/fp8_experts.py on CPU, where the FP8 grouped matmul is emulated: quantization, scale layout,
gradients, group alignment and the weight cache's per-row entries. The kernel itself is GPU-only
(scripts/moe_speed_bench.py --part=fp8-experts). Example run:

python -m pytest tests/test_fp8_experts.py -v
"""
import torch
import torch.nn as nn

from nanochat import fp8_experts, weight_cache
from nanochat.moe import ExpertGroup, run_experts_for_loop

D, H, E = 128, 256, 8
COUNTS = [70, 0, 33, 130, 64, 17, 100, 98] # uneven, with an empty expert


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def make(seed=0):
    torch.manual_seed(seed)
    m = ExpertGroup(D, H, E)
    nn.init.normal_(m.w_up, std=0.05)
    nn.init.normal_(m.w_down, std=0.05)
    return m


def run(m, x, g, fn):
    m.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    out = fn(m, x)
    out.backward(g)
    return out.detach(), x.grad, m.w_up.grad.clone(), m.w_down.grad.clone()


def inputs(seed=1):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(sum(COUNTS), D, generator=gen)
    g = torch.randn(sum(COUNTS), D, generator=gen)
    return x, g, torch.tensor(COUNTS, dtype=torch.float32)


def test_quant_rows_round_trip():
    x = torch.randn(64, 128) * torch.logspace(-3, 3, 64)[:, None]
    x[5] = 0
    q, s = fp8_experts.quant_rows(x)
    assert q.dtype == torch.float8_e4m3fn and s.shape == (64,)
    back = q.float() * s[:, None]
    assert torch.equal(back[5], torch.zeros(128))
    rows = (back - x).norm(dim=1) / x.norm(dim=1).clamp_min(1e-30)
    assert rows.max() < 0.04 # e4m3 keeps 3 mantissa bits: per-element rounding up to 2^-4 relative


def test_fp8_experts_close_to_fp32_and_bf16_baseline():
    x, g, counts = inputs()
    truth = run(make(), x, g, lambda m, x: run_experts_for_loop(m.w_up, m.w_down, x, counts))
    bf16 = run(make(), x.bfloat16(), g.bfloat16(),
               lambda m, x: run_experts_for_loop(m.w_up.bfloat16(), m.w_down.bfloat16(), x, counts))
    m = make()
    fp8_experts.enable(m)
    weight_cache.enable(m)
    fp8 = run(m, x.bfloat16(), g.bfloat16(), lambda m, x: m(x, counts))
    for name, t, b, f in zip(("out", "grad_x", "grad_w_up", "grad_w_down"), truth, bf16, fp8):
        assert rel(b, t) < 0.01, name                   # BF16 baseline
        assert rel(f, t) < 0.08, (name, rel(f, t))      # FP8: a few percent
    assert m.w_up.grad.dtype == torch.float32 and m.w_down.grad.shape == (E, D, H)


def test_alignment_padding_changes_nothing():
    x, g, counts = inputs()
    results = []
    for align in (None, 16):
        fp8_experts.ALIGN = align
        try:
            m = make()
            fp8_experts.enable(m)
            weight_cache.enable(m)
            results.append(run(m, x.bfloat16(), g.bfloat16(), lambda m, x: m(x, counts)))
        finally:
            fp8_experts.ALIGN = None
    for a, b in zip(*results):
        torch.testing.assert_close(a.float(), b.float(), rtol=1e-2, atol=1e-3)


def test_weight_cache_rows_entries_refresh_and_staleness():
    m = make()
    fp8_experts.enable(m)
    n, nbytes = weight_cache.enable(m)
    assert n == 2 and nbytes > 0
    assert m.w_up_fp8r_cached.shape == (E, H, D) and m.w_up_fp8rt_cached.shape == (E, D, H)
    assert m.w_down_fp8r_s_cached.shape == (E, D) and m.w_down_fp8rt_s_cached.shape == (E, H)
    assert not hasattr(m, "w_up_cached")                # no bf16 copy for FP8 experts
    assert weight_cache.check_fresh(m) == []
    with torch.no_grad():
        m.w_down.mul_(2)
    assert weight_cache.check_fresh(m) == ["w_down_fp8r_cached"]
    weight_cache.refresh(m)
    assert weight_cache.check_fresh(m) == []


def test_forward_without_cache_explains():
    m = make()
    fp8_experts.enable(m)
    x, _, counts = inputs()
    try:
        m(x.bfloat16(), counts)
        assert False, "expected an error"
    except RuntimeError as e:
        assert "weight_cache.enable" in str(e)
