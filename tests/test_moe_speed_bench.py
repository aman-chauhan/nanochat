"""
Plumbing tests for scripts/moe_speed_bench.py (the GPU numbers need a GPU). Example run:

python -m pytest tests/test_moe_speed_bench.py -v
"""
import importlib.util

import pytest
import torch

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


def test_pin_part_end_to_end(tmp_path):
    # dense, port-exact and the pin (port-exact + count sort + fused grad) with the compiled cache, on CPU at depth 2;
    # on CPU the pin is bit-identical to port-exact (deterministic training)
    import json
    import scripts.moe_speed_bench as b
    class Args:
        out_dir, reps, no_profile, depth, mem_budgets = str(tmp_path), 1, True, 2, None
    b.run_pin_part(Args, None)
    r = json.loads((tmp_path / "report_pin_d2.json").read_text())
    assert set(r["timing"]) == {"dense_d2_cache-compiled", "port-exact_d2_cache-compiled", "port-exact_d2_cache-compiled_count_fgrad"}
    assert all(not b.failed(v) and v["ms_per_step"] > 0 for v in r["timing"].values())
    assert r["control_repeatable"] and r["pin_identical"]["identical"]


def test_live_blocks_groups_a_snapshot():
    import scripts.moe_speed_bench as b
    fr = lambda f, line, name: dict(filename=f, line=line, name=name)
    snap = {"segments": [{"blocks": [
        dict(state="active_allocated", size=2**30, requested_size=2**30, frames=[fr("/x/torch/a.py", 1, "f"), fr("/w/nanochat/moe.py", 9, "act")]),
        dict(state="active_allocated", size=2**30, requested_size=2**30, frames=[fr("/w/nanochat/moe.py", 9, "act")]),
        dict(state="inactive", size=2**31, frames=[]),
        dict(state="active_allocated", size=2**29, frames=[])]}]}
    r = b.live_blocks(snap)
    assert r["live_gib"] == 2.5
    assert r["by_site"][0] == dict(key="moe.py:9 act", count=2, gib=2.0) and r["by_site"][1]["key"] == "before recording"
    assert r["by_size"][0] == dict(key=2**30, count=2, gib=2.0)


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
    assert all(ch["passed"] for ch in r["dispatch"]["accuracy"]["changes"].values())
    assert r["routing"]["tokens"] > 0 and r["routing"]["top1max_mismatch"] == 0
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


def test_accuracy_check_catches_a_less_accurate_change_and_honors_routes():
    # Plan A5 on CPU, bf16 activations: an extra fp8 rounding of the output must fail the accuracy check;
    # the candidates are all at least as accurate here; and forced routes really change the output.
    import torch
    import scripts.moe_speed_bench as b
    sh = b.shapes(smoke=True)
    x = torch.randn(sh["B"], sh["S"], sh["n_embd"]).bfloat16()
    g = torch.randn_like(x)
    exact = b.PARTS["exact"][0]
    b.PARTS["worse"] = (lambda self, x: exact(self, x).to(torch.float8_e4m3fn).to(x.dtype), b.ROUTER_PINNED, b.EXPERTS_PINNED)
    try:
        variants = {v: (lambda m, forced, v=v: b.use(v, forced)) for v in ("exact", "worse") + b.CANDIDATES}
        r = b.rounding_case(lambda: b.make_layer(sh), x, g, variants, backend="aot_eager", truth_build=lambda: b.make_layer(sh))
    finally:
        del b.PARTS["worse"]
        b.use("exact")
    acc = r["accuracy"]["changes"]
    assert not acc["worse"]["passed"] and max(acc["worse"]["ratio"].values()) > 2
    assert all(acc[v]["passed"] for v in b.CANDIDATES)
    m = b.make_layer(sh)
    routes = b.pinned_routes(m, x)
    with torch.no_grad():
        base = m(x)
        b.FORCED["selected"] = (routes + 1) % 8
        try:
            b.use("exact", forced=True)
            moved = m(x)
        finally:
            b.FORCED["selected"] = None
            b.use("exact")
    assert not torch.equal(base, moved)


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None or not _have_data(),
                    reason="needs CPU torch.compile and a local tokenizer and data (NANOCHAT_BASE_DIR)")
def test_determinism_part_end_to_end_on_cpu(tmp_path, monkeypatch):
    # Depth 2 on CPU, one candidate, 3 fast-path steps: the plumbing of plan A6. CPU training repeats exactly,
    # so the control is 0 and exact (bit-identical on CPU) must still pass.
    import json
    import scripts.moe_speed_bench as b
    monkeypatch.setattr(b, "DETERMINISM_CANDIDATES", [("exact", "off")])
    class Args:
        out_dir, reps, no_profile, depth = str(tmp_path), 1, True, 2
    b.run_determinism_part(Args, None, fast_steps=3)
    r = json.loads((tmp_path / "report_determinism_d2.json").read_text())
    assert r["det_repeatable"] and r["det"]["exact"]["identical"]
    assert r["fast_control"]["max"]["weights"] == 0 and r["fast"]["exact"]["passed"]
    assert set(r["cost_ms"]) == {"reference_d2", "reference_d2_det"} and isinstance(r["survey"]["warnings"], list)


def test_session_c_tags_and_micro_steps(monkeypatch):
    import scripts.moe_speed_bench as b
    c = b.config("exact", depth=24, tokens_per_step=524288)
    assert c["accum"] == 32 and b.config_tag(c) == "exact_d24_tok512k"
    c = b.config("stack", depth=24, device_batch_size=16, tokens_per_step=524288, cache="compiled")
    assert c["accum"] == 16 and b.config_tag(c) == "stack_d24_dbs16_tok512k_cache-compiled"
    assert b.config("exact")["accum"] == b.ACCUM and b.config_tag(b.config("exact")) == "exact" # depth 16 unchanged
    monkeypatch.setitem(b.OVERRIDES, "device_batch_size", 4) # session B's fallback now gets its own file name
    assert b.config_tag(b.config("exact", depth=24)) == "exact_d24_dbs4"
    with pytest.raises(AssertionError):
        b.config("exact", depth=24, tokens_per_step=100000)


def test_gqa_tags_and_training(tmp_path):
    import scripts.moe_speed_bench as b
    assert b.config_tag(b.config("stack", depth=24, kv_heads=4, tokens_per_step=524288, cache="compiled")) == "stack_d24_kv4_tok512k_cache-compiled"
    assert b.config_tag(b.config("exact", depth=24, kv_heads=12)) == "exact_d24" # 12 = one per head: unchanged name
    with pytest.raises(AssertionError):
        b.config("exact", depth=24, kv_heads=5)


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_gqa_reaches_the_model_and_trains(monkeypatch):
    # The bench's depth 2 has a single head, so give it 2 heads here and use 1 key/value head
    import scripts.moe_speed_bench as b
    monkeypatch.setattr(b, "model_shape", lambda depth: dict(n_layer=2, n_embd=128, n_head=2))
    c = b.config("stack", depth=2, kv_heads=1, cache="compiled")
    assert c["kv_heads"] == 1
    model, train_step = b.build_training(c)
    attn = model.transformer.h[0].attn
    assert attn.c_k.weight.shape[0] == attn.c_v.weight.shape[0] == 64 and attn.c_q.weight.shape[0] == 128
    ms, loss = train_step(0)
    assert torch.isfinite(loss)


def test_select_candidates():
    import scripts.moe_speed_bench as b
    assert b.select_candidates("stack_cache-compiled") == [("stack", "compiled")]
    assert b.select_candidates("stack,exact") == [("exact", "off"), ("stack", "off")]
    assert b.select_candidates("port-exact_cache-compiled_count_fgrad") == [("port-exact", "compiled", b.PIN_KW)]
    class Args:
        mem_budgets = "0.9,0.8"
    assert [b.config_tag(b.config(v, depth=24, cache="compiled", **kw)) for v, kw in b.mem_budget_items(Args)] == [
        "port-exact_d24_cache-compiled_count_fgrad_mb0.9", "port-exact_d24_cache-compiled_count_fgrad_mb0.8"]
    assert "mem_budget" not in b.config("dense") # earlier configs and file names unchanged
    Args.recompute_act = True
    assert [b.config_tag(b.config(v, depth=24, cache="compiled", **kw)) for v, kw in b.mem_budget_items(Args)][2:] == [
        "port-exact_d24_cache-compiled_count_fgrad_ract", "port-exact_d24_cache-compiled_count_fgrad_mb0.9_ract",
        "port-exact_d24_cache-compiled_count_fgrad_mb0.8_ract"]
    assert "recompute_act" not in b.config("dense")
    assert b.select_candidates("port-exact_cache-compiled_count_fgrad_ract,port-exact_cache-compiled_count_fgrad_mb0.9") == [
        ("port-exact", "compiled", dict(b.PIN_KW, recompute_act=True)), ("port-exact", "compiled", dict(b.PIN_KW, mem_budget=0.9))]
    assert ("port-exact", "compiled", {}) in b.candidates() and b.PIN_KW == dict(count_sort=True, fused_grad=True)
    with pytest.raises(AssertionError):
        b.select_candidates("stack_cache-eager")


def test_stack_routes_like_top1max_and_matches_exact_closely():
    # Same routes as top1max; outputs and gradients as close to exact's as the separate changes were
    import scripts.moe_speed_bench as b
    sh = b.shapes(True)
    m = b.make_layer(sh, seed=3)
    x = torch.randn(sh["B"], sh["S"], sh["n_embd"], generator=torch.Generator().manual_seed(1))
    g = torch.randn_like(x)
    outs = {}
    for v in ("exact", "top1max", "stack"):
        b.use(v)
        xi = x.clone().requires_grad_()
        y = m(xi)
        y.backward(g)
        flat = xi.detach().view(-1, x.shape[-1])
        outs[v] = (y.detach(), xi.grad.clone(), b.route_from_logits(m.router, m.router.gate(flat), argmax=(v != "exact"))[1])
        m.zero_grad(set_to_none=True)
    b.use("exact")
    assert torch.equal(outs["stack"][2], outs["top1max"][2])
    assert torch.allclose(outs["stack"][0], outs["exact"][0], rtol=1e-4, atol=1e-5)
    assert torch.allclose(outs["stack"][1], outs["exact"][1], rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_stack_steps_part_end_to_end(tmp_path):
    # BF16 stack with the compiled cache, and the FP8 shared-expert fallback, through real training steps on CPU
    import json
    import scripts.moe_speed_bench as b
    class Args:
        out_dir, reps, no_profile, depth, short = str(tmp_path), 1, True, 2, False
    b.run_stack_steps_part(Args, None)
    r = json.loads((tmp_path / "report_stack_steps_d2.json").read_text())
    tags = {"dense_d2", "exact_d2", "stack_d2_cache-compiled", "dense_d2_fp8", "stack_d2_fp8_cache-compiled", "stack_d2_fp8-shared_cache-compiled"}
    assert set(r) == tags and all(not b.failed(v) and v["ms_per_step"] > 0 for v in r.values())
    assert all("peak_allocated_gib" in v for v in r.values())


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_a_failed_worker_is_recorded_and_the_part_goes_on(tmp_path, monkeypatch):
    # Session B attempt 1 lost five finished results when one candidate crashed. Now: the failure is recorded with
    # its last error line, its log is kept, the other items still run, and the report is written.
    import json
    import scripts.moe_speed_bench as b
    monkeypatch.setattr(b, "DETERMINISM_CANDIDATES", [("fused", "off"), ("exact", "off")])
    monkeypatch.setenv(b.FAIL_TAG_ENV, b.config_tag(b.config("fused", depth=2, deterministic=True)))
    class Args:
        out_dir, reps, no_profile, depth = str(tmp_path), 1, True, 2
    b.run_determinism_part(Args, None, fast_steps=3)
    r = json.loads((tmp_path / "report_determinism_d2.json").read_text())
    assert "forced failure" in r["det"]["fused"]["failed"]
    assert r["det"]["exact"]["identical"] and r["fast"]["fused"]["passed"] and r["fast"]["exact"]["passed"]
    logs = list((tmp_path / "logs").glob("train_hash_fused_d2_det*.log"))
    assert len(logs) == 1 and "Traceback" in logs[0].read_text()


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_time_configs_records_a_failure_and_saves_after_each_config(tmp_path, monkeypatch):
    import scripts.moe_speed_bench as b
    bad, good = b.config("top1max", depth=2), b.config("reference", depth=2)
    monkeypatch.setenv(b.FAIL_TAG_ENV, b.config_tag(bad))
    class Args:
        out_dir, reps, no_profile, depth = str(tmp_path), 1, True, 2
    saved = []
    st = b.time_configs([bad, good], Args, save=lambda out: saved.append(dict(out)))
    assert b.failed(st[b.config_tag(bad)]) and st[b.config_tag(good)]["ms_per_step"] > 0
    assert len(saved) == 2 and b.failed(saved[0][b.config_tag(bad)])


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")
def test_smoke_fp8_experts_part(tmp_path):
    # Plan A4 plumbing on CPU (emulated FP8): both alignments run, errors stay within the Float8Linear bar
    import json, os, subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-m", "scripts.moe_speed_bench", "--smoke", "--part=fp8-experts", f"--out-dir={tmp_path}"],
                   cwd=root, env=dict(os.environ, NANOCHAT_DTYPE="bfloat16"), check=True, capture_output=True)
    r = json.loads((tmp_path / "report_fp8_experts.json").read_text())["d16"]
    assert "ms" in r["fp8_align0"] and "ms" in r["fp8_align16"] and r["accuracy_pass"]


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None or not _have_data(),
                    reason="needs CPU torch.compile and a local tokenizer and data (NANOCHAT_BASE_DIR)")
def test_training_with_fp8_experts_on_cpu(tmp_path):
    import math
    from scripts.moe_speed_bench import config, run_worker
    r = run_worker("train_hash", config("exact", depth=2, fp8_experts=True), str(tmp_path), steps=2)
    assert len(r["losses"]) == 2 and all(math.isfinite(l) for l in r["losses"])
