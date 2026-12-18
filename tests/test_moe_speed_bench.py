"""
Plumbing tests for scripts/moe_speed_bench.py (the GPU numbers need a GPU). Example run:

python -m pytest tests/test_moe_speed_bench.py -v
"""
import importlib.util

import pytest

from scripts.moe_speed_bench import classify_with_casts


@pytest.mark.parametrize("kernel,op,expected", [
    ("triton_poi_fused__to_copy_mul_3", "", "conversions and copies"),
    ("elementwise_kernel", "aten::_to_copy", "conversions and copies"),
    ("radix_sort", "aten::sort", "sort and recombine"),
    ("flash::FlashAttnFwdSm90", "", "attention"),
])
def test_classify_with_casts(kernel, op, expected):
    assert classify_with_casts(kernel, op, []) == expected


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_smoke_verify_and_layer_timing():
    import scripts.moe_speed_bench as b
    sh = b.shapes(smoke=True)
    v = b.verify(sh)
    assert v["layer_eager_exact_identical"] and v["layer_compiled_exact_identical"]
    assert v["layer_eager_fused_identical"] # eager rounds every op, so fused matches there too
    ms = b.time_layer(sh, iters=2)
    assert set(ms) == set(b.VARIANTS) and all(x > 0 for x in ms.values())
