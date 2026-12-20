"""
Plumbing tests for scripts/moe_speed_bench.py (the GPU numbers need a GPU). Example run:

python -m pytest tests/test_moe_speed_bench.py -v
"""
import importlib.util

import pytest

from scripts.moe_speed_bench import classify_with_casts


@pytest.mark.parametrize("kernel,op,expected", [
    # only pure conversions count; fused kernels that merely include a cast don't (names from the H100 trace)
    ("triton_poi_fused__to_copy_6", "", "conversions and copies"),
    ("triton_poi_fused__grouped_mm__to_copy_transpose_15", "", "conversions and copies"),
    ("elementwise_kernel", "aten::_to_copy", "conversions and copies"),
    ("triton_poi_fused__to_copy_mul_3", "", "other"),
    ("triton_per_fused__fused_rms_norm_backward__to_copy_mul_14", "", "other"),
    ("triton_red_fused__log_softmax__to_copy__unsafe_view_div_mul_prepare_softmax_online_tanh_view_55", "", "other"),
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


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_smoke_weight_cache_layers(tmp_path):
    # bf16 compute, in a subprocess: the CPU default (fp32) would leave nothing to cache
    import json, os, subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-m", "scripts.moe_speed_bench", "--smoke", "--part=weight-cache", f"--out-dir={tmp_path}"],
                   cwd=root, env=dict(os.environ, NANOCHAT_DTYPE="bfloat16"), check=True, capture_output=True)
    v = json.loads((tmp_path / "report_weight_cache.json").read_text())["verify"]
    for name in ("moe_bf16", "moe_fp8_shared", "linear_fp8"):
        assert v[f"cache_layer_{name}_identical"], name
        assert v[f"cache_layer_{name}_tensors"] > 0, name


def test_rounding_rule_separates_rounding_from_bugs():
    # The pass rule in --part=rounding, on synthetic tensors: a bf16 re-rounding passes, real errors fail
    import torch
    from scripts.moe_speed_bench import tensor_diffs, judge
    torch.manual_seed(0)
    cur = torch.randn(4096, 256)
    def result(t):
        return (t, t, {"w": t})
    envelope = tensor_diffs(result(cur.bfloat16().float()), result(cur)) # one bf16 rounding
    rerounded = cur.bfloat16().float()
    assert judge(tensor_diffs(result(rerounded), result(cur)), envelope)[0]
    assert not judge(tensor_diffs(result(cur * 1.01), result(cur)), envelope)[0]        # 1% scale error
    bad_row = cur.clone(); bad_row[7] = -bad_row[7]                                      # one wrong row of 4096
    assert not judge(tensor_diffs(result(bad_row), result(cur)), envelope)[0]
    zero_env = tensor_diffs(result(cur), result(cur))                                    # envelope 0: floors apply
    assert judge(tensor_diffs(result(rerounded), result(cur)), zero_env)[0]
    assert not judge(tensor_diffs(result(bad_row), result(cur)), zero_env)[0]


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_smoke_rounding(tmp_path):
    import json, os, subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-m", "scripts.moe_speed_bench", "--smoke", "--part=rounding", f"--out-dir={tmp_path}"],
                   cwd=root, env=dict(os.environ, NANOCHAT_DTYPE="bfloat16"), check=True, capture_output=True)
    r = json.loads((tmp_path / "report_rounding.json").read_text())
    assert r["dispatch"]["changes"]["exact"]["passed"]
    for case in ("cache_moe_bf16", "cache_moe_fp8_shared", "cache_linear_fp8"):
        assert all(ch["passed"] for ch in r[case]["changes"].values()), case
    assert r["fp8_scales"]["weights"] > 64


def test_config_tags_keep_earlier_file_names():
    from scripts.moe_speed_bench import config, config_tag, tag
    assert tag("exact") == "exact" and tag("exact", True) == "exact_fp8" and tag("dense", True, "compiled") == "dense_fp8_cache-compiled"
    assert config_tag(config("exact", depth=24, fp8="attention,lm_head", rep=1)) == "exact_d24_fp8-attention+lm_head_rep1"
    assert config_tag(config("exact", fp8="all", fp8_experts=True)) == "exact_fp8_fp8x"


def test_model_shape_matches_base_train():
    from scripts.moe_speed_bench import model_shape
    assert model_shape(16) == dict(n_layer=16, n_embd=1024, n_head=8)
    assert model_shape(20) == dict(n_layer=20, n_embd=1280, n_head=10)
    assert model_shape(24) == dict(n_layer=24, n_embd=1536, n_head=12)


@pytest.mark.parametrize("scope,dense_expected,moe_expected", [
    ("all", {"attn", "mlp", "lm_head"}, {"attn", "shared_expert", "lm_head"}),
    ("attention", {"attn"}, {"attn"}),
    ("mlp", {"mlp"}, set()),
    ("shared", set(), {"shared_expert"}),
    ("lm_head", {"lm_head"}, {"lm_head"}),
    ("attention,lm_head", {"attn", "lm_head"}, {"attn", "lm_head"}),
])
def test_fp8_scopes_convert_only_their_layers(scope, dense_expected, moe_expected):
    import torch
    from nanochat.fp8 import Float8Linear
    from nanochat.gpt import GPT, GPTConfig
    from scripts.moe_speed_bench import fp8_convert
    def kinds(moe):
        cfg = GPTConfig(sequence_len=32, vocab_size=256, n_layer=2, n_head=2, n_kv_head=2, n_embd=128,
                        **(dict(num_experts=8, top_k=1) if moe else {}))
        with torch.device("meta"):
            m = GPT(cfg)
        fp8_convert(m, scope)
        out = set()
        for name, mod in m.named_modules():
            if isinstance(mod, Float8Linear):
                out.add("lm_head" if name == "lm_head" else "shared_expert" if "shared_expert" in name
                        else "attn" if ".attn." in name else "mlp" if ".mlp." in name else name)
        return out
    assert kinds(False) == dense_expected
    assert kinds(True) == moe_expected


def _have_data():
    import os
    from nanochat.common import get_base_dir
    return os.path.exists(os.path.join(get_base_dir(), "tokenizer"))


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None or not _have_data(),
                    reason="needs CPU torch.compile and a local tokenizer and data (NANOCHAT_BASE_DIR)")
def test_step_workers_end_to_end_on_cpu(tmp_path):
    # Depth 2 on CPU: the same worker processes, configs, repeats, profiles and hashes the GPU session uses
    from scripts.moe_speed_bench import config, config_tag, run_worker, time_configs
    class Args:
        out_dir, reps, no_profile = str(tmp_path), 2, False
    cfgs = [config("dense", depth=2), config("exact", depth=2, fp8="attention")]
    r = time_configs(cfgs, Args)
    for c in cfgs:
        t = config_tag(c)
        assert len(r[t]["ms_runs"]) == 2 and r[t]["spread"] >= 0
        assert "kernel_ms_per_step" in r[t]                            # first process profiled, dense too
        assert (tmp_path / f"trace_{t}.json.gz").exists() and (tmp_path / f"step_{t}_rep1.json").exists()
    a, b = (run_worker("train_hash", config("exact", depth=2), str(tmp_path), steps=2) for _ in range(2))
    assert len(a["losses"]) == 2 and a["hash"] == b["hash"]           # CPU training repeats exactly
