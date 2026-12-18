"""
Tests for how scripts/step0_profile.py assigns GPU kernels. Example run:

python -m pytest tests/test_step0_profile.py -v
"""
import pytest

from scripts.step0_profile import classify, summarize


@pytest.mark.parametrize("kernel,op,dims,expected", [
    ("flash::FlashAttnFwdSm90", "", [], "attention"),
    ("gemm", "aten::mm", [[65536, 1024], [1024, 1024]], "attention"),
    ("gemm", "aten::mm", [[65536, 1024], [1024, 4096]], "dense MLP matmuls"),
    ("gemm", "aten::mm", [[2048, 65536], [65536, 1024]], "shared expert matmuls"),
    ("gemm", "aten::mm", [[65536, 1024], [1024, 32768]], "lm_head matmuls"),
    ("gemm", "aten::mm", [[65536, 1024], [1024, 8]], "other"),
    ("gemm", "aten::_grouped_mm", [[65536, 1024], [8, 1024, 2048]], "routed expert matmuls"),
    ("radix_sort", "aten::sort", [[65536]], "sort and recombine"),
    ("triton_poi_fused_index_put_3", "", [], "sort and recombine"),
    ("triton_poi_fused_relu_1", "", [], "other"),
])
def test_classify(kernel, op, dims, expected):
    assert classify(kernel, op, dims) == expected


def test_summarize_splits_phases_and_divides_by_steps():
    phase = lambda name, ts: dict(cat="user_annotation", name=f"phase:{name}", ts=ts, dur=100)
    kernel = lambda ts, dur, ext: dict(cat="kernel", name="gemm", ts=ts, dur=dur, args={"External id": ext})
    mm = dict(cat="cpu_op", name="aten::mm", args={"External id": 1, "Input Dims": [[65536, 1024], [1024, 4096]]})
    events = [phase("forward", 0), phase("backward", 100), phase("optimizer", 200), mm,
              kernel(10, 20, 1), kernel(110, 40, 1), kernel(210, 60, 1), kernel(310, 80, 1)]
    table, _ = summarize(events, num_steps=2)
    assert table["forward"] == {"dense MLP matmuls": 0.01}
    assert table["backward"] == {"dense MLP matmuls": 0.02}
    assert table["optimizer"] == {"optimizer": 0.03}
    assert table["outside"] == {"outside": 0.04}
