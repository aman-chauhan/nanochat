"""
Step 4a (MoE tuning): the MoE-only settings, the diagnostics and the trial runner.

The golden values were recorded on CPU from the study pin (997dc75): 3 training steps of a tiny dense and a tiny
MoE model. Re-recorded on the study pod on 2026-12-22 (the first values came from another machine; losses and biases
were the same, the parameter checksums differed in the last digits). On the pod, 997dc75 and this code give these values. With every setting at its default the new code must reproduce them exactly, and so must a run with
the diagnostics switched on (they only read the model).
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.moe import MoE, update_expert_biases

PIN = {"dense": {"losses": [5.545648574829102, 5.541177272796631, 5.563287258148193], "checksum": 37.265526037302294, "biases": []},
       "moe": {"losses": [5.545648574829102, 5.541014671325684, 5.562615394592285], "checksum": 11.22955650822064,
               "biases": [[-0.0010000000474974513, 0.003000000026077032, -0.003000000026077032, 0.0010000000474974513],
                          [0.0010000000474974513, 0.0010000000474974513, -0.004000000189989805, 0.001999999862164259]]}}
needs_compile = pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="CPU torch.compile needs setuptools")


def tiny(moe=True, **extra):
    torch.manual_seed(0)
    cfg = GPTConfig(sequence_len=32, vocab_size=256, n_layer=2, n_head=2, n_kv_head=2, n_embd=128,
                    **(dict(num_experts=4, top_k=1) if moe else {}), **extra)
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cpu")
    m.init_weights()
    return m


def golden_run(moe, diag_path=None, **opt):
    # The golden values are CPU fp32. With a GPU visible, COMPUTE_DTYPE auto-detects bf16 (nanochat/common.py), which
    # would also put these CPU models in bf16: run them in fp32, as on a machine without a GPU.
    import contextlib, unittest.mock
    import nanochat.common, nanochat.gpt, nanochat.optim, nanochat.fp8
    with contextlib.ExitStack() as stack:
        for module in (nanochat.common, nanochat.gpt, nanochat.optim, nanochat.fp8):
            stack.enter_context(unittest.mock.patch.object(module, "COMPUTE_DTYPE", torch.float32))
        return _golden_run(moe, diag_path, **opt)


def _golden_run(moe, diag_path=None, **opt):
    torch._dynamo.reset() # earlier tests in the same process can exhaust the recompile limit, and eager rounds differently
    m = tiny(moe)
    optimizer = m.setup_optimizer(**opt)
    diag = None
    if diag_path:
        from nanochat.moe_diag import MoEDiag
        diag = MoEDiag(m, optimizer, torch.randint(0, 256, (2, 32), generator=torch.Generator().manual_seed(9)), diag_path, grad_every=1)
    g = torch.Generator().manual_seed(1)
    losses = []
    for step in range(3):
        if diag:
            diag.probe(step)
        x = torch.randint(0, 256, (4, 32), generator=g)
        y = torch.randint(0, 256, (4, 32), generator=g)
        loss = m(x, y)
        loss.backward()
        m.update_moe_balancing(1e-3)
        if diag:
            diag.before_step(step)
        optimizer.step()
        if diag:
            diag.after_step()
            diag.on_train_loss(loss.item())
        m.zero_grad(set_to_none=True)
        losses.append(loss.item())
    if diag:
        diag.finish(0.0, 0.0)
    return dict(losses=losses, checksum=sum(p.detach().double().sum().item() for p in m.parameters()),
                biases=[r.expert_bias.tolist() for r in m.moe_routers()])


@needs_compile
@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_defaults_reproduce_the_study_pin(kind):
    assert golden_run(kind == "moe") == PIN[kind]


@needs_compile
def test_diagnostics_do_not_change_training(tmp_path):
    out = tmp_path / "diag.jsonl"
    assert golden_run(True, diag_path=str(out)) == PIN["moe"]
    kinds = [json.loads(l)["kind"] for l in out.read_text().splitlines()]
    assert kinds.count("probe") == 3 and kinds.count("grads") == 3 and kinds[-1] == "final"
    probe = [json.loads(l) for l in out.read_text().splitlines()][2]
    assert {"max_imbalance", "dead_experts", "starved_experts", "flips", "similarity", "routed_shared_min"} <= set(probe["summary"])
    assert probe["summary"]["flips"] is not None # the third probe compares with the second


def test_router_score_and_logit_scale():
    m = tiny(moe_router_score="softmax")
    x = torch.randn(10, 128)
    s = m.transformer.h[0].mlp.router.scores(x)
    assert torch.allclose(s.sum(-1), torch.ones(10), atol=1e-6)
    a, b = tiny(), tiny(moe_router_logit_scale=2.0)
    r_a, r_b = a.transformer.h[0].mlp.router, b.transformer.h[0].mlp.router
    assert torch.allclose(r_b.scores(x), torch.sigmoid(2 * r_a.gate(x).float()), atol=1e-6)


def test_routed_scale_doubles_the_routed_output():
    outs = {}
    for scale in (1.0, 2.0):
        m = tiny(moe_routed_scale=scale)
        moe = m.transformer.h[0].mlp
        torch.nn.init.normal_(moe.experts.w_down, std=0.02, generator=torch.Generator().manual_seed(3))
        x = torch.randn(2, 5, 128, generator=torch.Generator().manual_seed(4))
        outs[scale] = (moe(x) - moe.shared_expert(x.view(-1, 128)).view(2, 5, 128)).detach()
    assert outs[1.0].abs().sum() > 0 and torch.allclose(outs[2.0], 2 * outs[1.0], atol=1e-6)


def test_stage_2c_hooks_reach_only_moe_layers(monkeypatch):
    from nanochat.gpt import norm
    x = torch.randn(2, 8, 128)
    assert torch.equal(tiny().transformer.h[0].mlp.prenorm(x), norm(x)) # the default is the pin's RMSNorm
    ref = tiny(moe_layers="1:2") # layer 0 dense, layer 1 MoE
    monkeypatch.setattr(MoE, "init_variant", lambda self, s: [p.data.fill_(0.5) for p in self.parameters()])
    monkeypatch.setattr(MoE, "prenorm", lambda self, x: 2 * x)
    m = tiny(moe_layers="1:2")
    for (n, p), q in zip(m.named_parameters(), ref.parameters()):
        assert torch.equal(p, q) == (not n.startswith("transformer.h.1.mlp.")), n # only the MoE layer's init changed
    calls = []
    monkeypatch.setattr(MoE, "prenorm", lambda self, x: calls.append(1) or x)
    m(torch.randint(0, 256, (1, 32)))
    assert len(calls) == 1 # Block.forward asks the one MoE layer for its input norm


def test_init_scales():
    a, b = tiny(), tiny(moe_router_init_scale=0.5, moe_expert_init_scale=0.8, moe_shared_init_scale=0.2)
    ma, mb = a.transformer.h[0].mlp, b.transformer.h[0].mlp
    ratio = lambda p, q: (q.abs().max() / p.abs().max()).item()
    assert ratio(ma.router.gate.weight, mb.router.gate.weight) == pytest.approx(0.5, rel=0.05)
    assert ratio(ma.experts.w_up, mb.experts.w_up) == pytest.approx(2.0, rel=0.05)
    assert ratio(ma.shared_expert.w_up.weight, mb.shared_expert.w_up.weight) == pytest.approx(0.5, rel=0.05)


def test_sequence_balance_loss_reaches_only_the_router_gradient():
    import nanochat.moe as moe_module
    grads, outs = {}, {}
    for coeff in (0.0, 0.1):
        m = tiny(moe_aux_coeff=coeff)
        moe = m.transformer.h[0].mlp
        x = torch.randn(2, 16, 128, generator=torch.Generator().manual_seed(5))
        y = moe(x)
        y.sum().backward()
        outs[coeff], grads[coeff] = y.detach(), moe.router.gate.weight.grad.clone()
    assert torch.equal(outs[0.0], outs[0.1]) # the output is unchanged
    assert not torch.allclose(grads[0.0], grads[0.1]) # the router gradient is not
    assert moe_module.AUX_LOSS_GRAD_SCALE == 1.0


def test_balance_rules():
    m = tiny()
    r = m.moe_routers()
    for router in r:
        router.tokens_per_expert_counter.copy_(torch.tensor([10.0, 30.0, 20.0, 20.0]))
    update_expert_biases(r, 0.01, "proportional")
    # mean 20: errors (+10, -10, 0, 0) / 20 * 0.01 = (+0.005, -0.005, 0, 0), already centered
    assert torch.allclose(r[0].expert_bias, torch.tensor([0.005, -0.005, 0.0, 0.0]))
    with pytest.raises(ValueError):
        update_expert_biases(r, 0.01, "other")


def test_optimizer_roles_and_multipliers():
    m = tiny()
    opt = m.setup_optimizer(matrix_lr=0.02, weight_decay=0.1, expert_lr_mult=2.0, shared_lr_mult=0.5, expert_wd_mult=3.0,
                            router_betas=(0.9, 0.99))
    roles = {}
    for g in opt.param_groups:
        roles.setdefault(g.get("role", "adamw"), []).append(g)
    assert {"expert", "shared", "matrix", "router", "adamw"} <= set(roles)
    assert all(g["lr"] == pytest.approx(0.04) and g["weight_decay"] == pytest.approx(0.3) and g["wd_mult"] == 3.0 for g in roles["expert"])
    assert all(g["lr"] == pytest.approx(0.01) and g["weight_decay"] == pytest.approx(0.1) for g in roles["shared"])
    assert all(g["lr"] == pytest.approx(0.02) for g in roles["matrix"])
    assert roles["router"][0]["betas"] == (0.9, 0.99)
    expert_ids = {id(p) for b in m.transformer.h for p in b.mlp.experts.parameters()}
    assert {id(p) for g in roles["expert"] for p in g["params"]} == expert_ids


def test_runner_rejects_settings_dense_models_share(tmp_path):
    from scripts.moe_trial import load_knobs
    f = tmp_path / "k.json"
    f.write_text(json.dumps({"router_lr": 0.01, "expert_lr_mult": 2}))
    assert load_knobs(str(f)) == {"router_lr": 0.01, "expert_lr_mult": 2}
    for bad in ({"matrix_lr": 0.03}, {"weight_decay": 0.1}, {"router_score": 1.0}, {"router_score": "relu"}, {"router_lr": 0.5},
                {"expert_wd_mult": -1.0}, {"moe_aux_coeff": True}):
        f.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            load_knobs(str(f))


def test_runner_guardrails():
    from scripts.moe_trial import guardrails
    base = dict(dead_starved_max=0, max_imbalance=2.0, step_ms=1000.0, loss_spike=0.02)
    ok = dict(val_bpb=0.9, nan=False, fa3=True, dead_starved=0, max_imbalance=2.5, step_ms=1015.0, loss_spike=0.05)
    assert guardrails(ok, base) == ("PASS", [])
    assert guardrails(dict(ok, step_ms=1090.0), base) == ("PASS", []) # speed is scored by the equal-time delta; 10% is a cap
    for k, v in (("dead_starved", 1), ("max_imbalance", 3.1), ("step_ms", 1110.0), ("loss_spike", 0.2), ("fa3", False), ("nan", True)):
        verdict, reasons = guardrails(dict(ok, **{k: v}), base)
        assert verdict == "FAIL" and reasons, k


def test_equal_time_delta():
    import math
    import scripts.moe_trial as mt
    bases = {"d12_half_moe": dict(val_bpb=0.90), "d12_full_moe": dict(val_bpb=0.85)}
    k = mt.time_k(12, bases)
    assert k == pytest.approx(0.05 / math.log(2)) and mt.time_k(16) == pytest.approx(0.049224 / math.log(4))
    assert mt.delta_time(-0.0004, 1000.0, 1000.0, k) == pytest.approx(-0.0004)
    # 1% faster at equal val_bpb is worth k * ln(1.01) ~ 0.0007; 1% slower costs the same
    assert mt.delta_time(0.0, 990.0, 1000.0, k) == pytest.approx(k * math.log(0.99))
    assert mt.delta_time(0.0, 1010.0, 1000.0, k) > 0.0007
    assert mt.delta_time(None, 1000.0, 1000.0, k) is None and mt.time_k(12, {}) is None


def test_protected_blocks_are_what_the_gate_compares():
    import scripts.moe_trial as mt
    text = open("nanochat/moe.py").read()
    blocks = mt.protected_blocks(text)
    assert len(blocks) == 7 and all(b.rstrip().endswith("# <<< protected") for b in blocks)
    seam = text.replace('        """Seam: the routed experts\' activation on the hidden rows (R, H). "" = relu^2."""\n        return relu2(h)',
                        '        if self.variant == "x":\n            return F.gelu(h)\n        return relu2(h)')
    assert seam != text and mt.protected_blocks(seam) == blocks # a seam edit passes
    inside = text.replace("h = act(h)\n    out = torch._grouped_mm", "h = F.gelu(h)\n    out = torch._grouped_mm")
    assert inside != text and mt.protected_blocks(inside) != blocks # an edit inside a protected block fails


def test_size_guardrail(monkeypatch):
    import scripts.moe_trial as mt
    size = dict(params_total=1000.0, params_active=500.0, flops_per_token=3000.0)
    monkeypatch.setattr(mt, "base_size", lambda base: size)
    base = dict(dead_starved_max=0, max_imbalance=2.0, step_ms=1000.0, loss_spike=0.02, tags=["b"])
    ok = dict(val_bpb=0.9, nan=False, fa3=True, dead_starved=0, max_imbalance=2.0, step_ms=1000.0, loss_spike=0.02,
              params_total=1009.0, params_active=496.0, flops_per_token=3020.0)
    assert mt.guardrails(ok, base) == ("PASS", [])
    for k, v in (("params_total", 1011.0), ("params_active", 494.0), ("flops_per_token", 3040.0)):
        verdict, reasons = mt.guardrails(dict(ok, **{k: v}), base)
        assert verdict == "FAIL" and k in reasons[0], k


def test_runner_parses_the_training_log():
    from scripts.moe_trial import parse_log
    text = "\n".join(["Using Flash Attention 3", "total                   : 484,516,322", "active_total            : 286,335,458",
                      "Estimated FLOPs per token: 7.601383e+08"] + [f"step {s:05d}/00020 (5.00%) | loss: 7.0 | lrm: 1.00 | dt: {100 + s}.00ms | tok/sec: 1" for s in range(20)]
                     + ["Step 00010 | Validation bpb: 1.500000", "Step 00020 | Validation bpb: 1.250000", "Peak memory usage: 2048.00MiB"])
    r = parse_log(text)
    assert r["val_bpb"] == 1.25 and r["curve"] == [(10, 1.5), (20, 1.25)] and r["step_ms"] == 115.0 and r["peak_gb"] == 2.0 and r["fa3"]
    assert (r["params_total"], r["params_active"], r["flops_per_token"]) == (484516322, 286335458, 7.601383e8)


def test_dense_run_refuses_moe_only_settings():
    r = subprocess.run([sys.executable, "-m", "scripts.base_train", "--device-type=cpu", "--depth=4", "--num-iterations=1",
                        "--expert-lr-mult=2"], capture_output=True, text=True)
    assert r.returncode != 0 and "MoE-only settings changed for a dense model" in r.stderr


@needs_compile
def test_runner_end_to_end_on_cpu(tmp_path):
    env = dict(os.environ, MOE_TRIAL_OUT=str(tmp_path))
    run = lambda *a: subprocess.run([sys.executable, "-m", "scripts.moe_trial", *a], capture_output=True, text=True, env=env)
    for tag in ("s0_a", "s0_b"):
        r = run("--smoke", "--tag", tag, "--stage", "0")
        assert r.returncode == 0 and "guardrails: PASS" in r.stdout, r.stdout + r.stderr
    assert run("--baseline", "d12_half_moe", "s0_a", "s0_b").returncode == 0
    knobs = tmp_path / "k.json"
    knobs.write_text(json.dumps({"expert_lr_mult": 1.5, "moe_aux_coeff": 1e-3}))
    r = run("--smoke", "--tag", "s1_x", "--stage", "1", "--knobs", str(knobs))
    assert r.returncode == 0 and "delta_vs_baseline:" in r.stdout and "guardrails:" in r.stdout, r.stdout + r.stderr
    assert run("--smoke", "--tag", "s1_x", "--stage", "1").returncode != 0 # tags are unique
    assert run("--set-status", "s1_x", "keep").returncode == 0
    rows = (tmp_path / "results.tsv").read_text().splitlines()
    assert len(rows) == 4 and rows[-1].split("\t")[-2] == "keep"
    trial = json.loads((tmp_path / "trials" / "s1_x.json").read_text())
    assert "--expert-lr-mult=1.5" in trial["command"] and trial["result"]["dead_starved"] is not None
    assert not (tmp_path / ".lock").exists()


# Stage 2c: code variants behind --moe-variant

def test_check_variant(monkeypatch):
    from nanochat import moe
    monkeypatch.setitem(moe.VARIANTS, "t", {"a": (0.0, 1.0), "m": ("x", "y")})
    assert moe.check_variant("", "{}") == ("", {})
    assert moe.check_variant("t", '{"a": 0.5, "m": "x"}') == ("t", {"a": 0.5, "m": "x"})
    for bad in [("t", '{"a": 2}'), ("u", "{}"), ("", '{"a": 1}'), ("t", '{"b": 1}'), ("t", '{"a": true}'), ("t", '{"m": "z"}')]:
        with pytest.raises(AssertionError):
            moe.check_variant(*bad)
    m = tiny(moe_variant="t", moe_variant_args='{"a": 0.25}')
    assert m.transformer.h[0].mlp.variant == "t" and m.transformer.h[0].mlp.router.variant_args == {"a": 0.25}
    assert tiny().transformer.h[0].mlp.variant == ""


def test_dense_run_refuses_a_variant():
    r = subprocess.run([sys.executable, "-m", "scripts.base_train", "--device-type=cpu", "--depth=4", "--num-iterations=1",
                        "--moe-variant=t"], capture_output=True, text=True)
    assert r.returncode != 0 and "MoE-only settings changed for a dense model" in r.stderr


def test_stage_rules(monkeypatch, tmp_path):
    import types
    import scripts.moe_trial as mt
    monkeypatch.setattr(mt, "code_changed", lambda: False)
    a = lambda stage: types.SimpleNamespace(stage=stage)
    v = {"moe_variant": "t"}
    assert mt.check_stage_rules(a("1"), {}, []) is False # pin code, no variant: no gate
    for stage in ("0", "1", "2"):
        with pytest.raises(SystemExit, match="must run the pin's code"):
            mt.check_stage_rules(a(stage), v, [])
    assert mt.check_stage_rules(a("2c"), v, []) is True
    assert mt.check_stage_rules(a("2"), {}, [{"stage": "2", "knobs": ""}] * 19) is False
    with pytest.raises(SystemExit, match="used its 20 trials"):
        mt.check_stage_rules(a("2"), {}, [{"stage": "2", "knobs": ""}] * 20)
    assert mt.check_stage_rules(a("2c"), v, [{"stage": "2c", "knobs": ""}] * 39) is True
    with pytest.raises(SystemExit, match="used its 40 trials"):
        mt.check_stage_rules(a("2c"), v, [{"stage": "2c", "knobs": ""}] * 40)
    assert mt.check_stage_rules(a("3"), v, []) is True # no approval step: kept variants go on to Stage 3
    assert mt.check_stage_rules(a("4"), v, []) is True
    rows = [{"stage": "3", "knobs": json.dumps({"moe_variant": n}, separators=(",", ":"))} for n in ("p", "q")]
    with pytest.raises(SystemExit, match="at most 2"):
        mt.check_stage_rules(a("3"), v, rows)
    monkeypatch.setattr(mt, "code_changed", lambda: True)
    with pytest.raises(SystemExit, match="must run the pin's code"):
        mt.check_stage_rules(a("1"), {}, []) # a changed moe.py can't run in Stages 0-2
    assert mt.check_stage_rules(a("2c"), {}, []) is True


def test_variant_args_reach_base_train_as_json():
    import types
    import scripts.moe_trial as mt
    args = types.SimpleNamespace(depth=12, length="half", smoke=False, dense=False, tag="x")
    cmd = mt.train_command(args, {"moe_variant": "t", "moe_variant_args": {"b": 2, "a": 1}}, "d.jsonl")
    assert '--moe-variant-args={"a":1,"b":2}' in cmd and "--moe-variant=t" in cmd
