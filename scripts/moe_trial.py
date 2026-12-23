"""
Step 4a trial runner (dev/autoresearch/program.md): one MoE training run with the settings in
dev/autoresearch/knobs.json, summarized for the tuning agent. Rules live here, not in the agent's judgment:
only MoE-only settings are accepted, one trial runs at a time, and nothing starts past the budget.

  python -m scripts.moe_trial --tag s1_router_lr_0.01 --stage 1 --desc "router lr 0.01"         # d12, half length
  python -m scripts.moe_trial --tag s3_best --stage 3 --length full
  python -m scripts.moe_trial --tag s0_dense_half --stage 0 --dense
  python -m scripts.moe_trial --baseline d12_half_moe s0_base_a s0_base_b s0_base_c              # Stage 0: set baselines
  python -m scripts.moe_trial --set-status s1_router_lr_0.01 discard
  python -m scripts.moe_trial --report                                                            # table, spend, Stage 1 sensitivity
  python -m scripts.moe_trial --rank-check                                                        # Stage 3: half vs full ranking

Outputs (untracked, on the network volume): run_records/tune/results.tsv, trials/<tag>.{log,json,diag.jsonl},
baselines.json. The trial's checkpoint is deleted after it ends.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

OUT = os.environ.get("MOE_TRIAL_OUT", "run_records/tune")
KNOBS = "dev/autoresearch/knobs.json"
STEPS = {(12, "half"): 840, (12, "full"): 1680, (16, "half"): 1792, (16, "full"): 3584}
TIMEOUT_MIN = {(12, "half"): 45, (12, "full"): 80, (16, "half"): 130, (16, "full"): 240}
RATE_USD_PER_HOUR = 4.39
BUDGET_USD = 250.0
# The only settings the agent may change: MoE-only, so the dense model is untouched (dense settings were tuned upstream)
ALLOWED = {
    "router_lr": float, "router_beta1": float, "router_beta2": float, "router_score": str, "router_logit_scale": float,
    "router_init_scale": float, "moe_routed_scale": float, "expert_init_scale": float, "shared_init_scale": float,
    "moe_aux_coeff": float, "moe_balance_coeff": float, "moe_balance_rule": str, "moe_balance_final_frac": float,
    "expert_lr_mult": float, "shared_lr_mult": float, "expert_wd_mult": float, "expert_momentum_scale": float,
    "moe_variant": str, "moe_variant_args": dict, # Stage 2c code variants (nanochat/moe.py VARIANTS); checked by check_variant
}
# Allowed ranges (inclusive); the study pin's values are inside every range
RANGES = {
    "router_lr": (0.001, 0.04), "router_beta1": (0.7, 0.95), "router_beta2": (0.9, 0.999), "router_logit_scale": (0.25, 8.0),
    "router_init_scale": (0.05, 4.0), "moe_routed_scale": (0.25, 8.0), "expert_init_scale": (0.05, 2.0), "shared_init_scale": (0.05, 2.0),
    "moe_aux_coeff": (0.0, 0.03), "moe_balance_coeff": (1e-4, 3e-2), "moe_balance_final_frac": (0.0, 1.0),
    "expert_lr_mult": (0.25, 4.0), "shared_lr_mult": (0.25, 4.0), "expert_wd_mult": (0.0, 4.0), "expert_momentum_scale": (0.25, 4.0),
}
CHOICES = {"router_score": ("sigmoid", "softmax"), "moe_balance_rule": ("sign", "proportional")}
# Guardrails against the Stage 0 baseline of the same depth and length
STEP_TIME_LIMIT = 1.10      # sanity cap: at most 10% slower per step (speed is scored by the equal-time delta)
# Equal-time scoring (user, 2026-12-22): a trial x times slower per step would get 1/x of the steps in the same
# time, worth about TIME_K * ln(x) of val_bpb, so delta_time = delta + TIME_K * ln(step_ms / baseline step_ms).
# Depth 12: Stage 0's half vs full MoE baselines (twice the steps), computed from baselines.json. Depth 16: the
# study's M1 (3,584 steps, 0.784864) vs M4b (14,336 steps, 0.735640). Approximate: the local slope falls with length.
TIME_K_D16 = (0.784864 - 0.735640) / math.log(14336 / 3584)
M1_VAL_BPB, M1_STEP_MS = 0.784864, 2043.65  # Stage 4's reference: M1, median step time from its log
IMBALANCE_LIMIT = 1.5       # worst-layer max/mean load at most 1.5x the baseline's
SPIKE_FLOOR = 0.10          # loss spike allowed up to max(10%, 2x the baseline's)
# Stage 2c (approved by the user on 2026-12-22): the agent may edit nanochat/moe.py, behind --moe-variant
STAGES = ["0", "1", "2", "2c", "3", "4"]
VARIANT_STAGES = ("2c", "3", "4")   # stages that may use a code variant or a changed moe.py
STAGE_2_MAX_TRIALS = 20
STAGE_2C_MAX_TRIALS = 40
SIZE_LIMIT = 0.01          # total and active parameters and FLOPs per token within 1% of the baseline
STAGE_3_MAX_VARIANTS = 2
CODE_BASE_TAG = os.environ.get("MOE_TRIAL_CODE_BASE", "step4a-2c-base6")   # git tag on the scaffold commit; diffs and moe.py changes are measured from it
CODE_FILES_ALLOWED = {"nanochat/moe.py", KNOBS}
# Approval of a kept variant's moe.py (sha256), written by the supervising session after the user's review; outside the worktree
COLUMNS = ["tag", "stage", "depth", "length", "model", "val_bpb", "delta", "margin_vs_dense", "step_ms", "peak_gb",
           "dead_starved", "unused_share", "max_imbalance", "routed_shared_min", "flips", "similarity", "loss_spike",
           "guardrails", "wall_min", "spent_usd", "knobs", "status", "description"]


def path(*p):
    return os.path.join(OUT, *p)


def read_results():
    if not os.path.exists(path("results.tsv")):
        return []
    with open(path("results.tsv")) as f:
        lines = f.read().splitlines()
    return [dict(zip(COLUMNS, l.split("\t"))) for l in lines[1:] if l.strip()]


def write_results(rows):
    with open(path("results.tsv"), "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")).replace("\t", " ") for c in COLUMNS) + "\n")


def spent_usd(rows=None):
    rows = read_results() if rows is None else rows
    return sum(float(r["wall_min"] or 0) for r in rows) / 60 * RATE_USD_PER_HOUR


def load_knobs(file):
    with open(file) as f:
        knobs = json.load(f)
    bad = sorted(set(knobs) - set(ALLOWED))
    if bad:
        sys.exit(f"Not allowed in {file}: {bad}. Only MoE-only settings: {sorted(ALLOWED)}")
    for k, v in knobs.items():
        if isinstance(v, bool) or not isinstance(v, (ALLOWED[k], int) if ALLOWED[k] is float else ALLOWED[k]):
            sys.exit(f"{k} must be {ALLOWED[k].__name__}, got {v!r}")
        if k in RANGES and not RANGES[k][0] <= v <= RANGES[k][1]:
            sys.exit(f"{k}={v} is outside its allowed range {RANGES[k]}")
        if k in CHOICES and v not in CHOICES[k]:
            sys.exit(f"{k} must be one of {CHOICES[k]}")
    if "moe_variant" in knobs or "moe_variant_args" in knobs:
        from nanochat.moe import check_variant
        try:
            check_variant(knobs.get("moe_variant", ""), knobs.get("moe_variant_args", {}))
        except AssertionError as e:
            sys.exit(f"Bad code variant in {file}: {e}")
    return knobs


def train_command(args, knobs, diag):
    steps = STEPS[(args.depth, args.length)]
    if args.smoke: # tiny CPU run, plumbing only
        cmd = ["--device-type=cpu", "--depth=4", "--max-seq-len=64", "--device-batch-size=2", "--total-batch-size=256",
               "--num-iterations=12", "--eval-every=3", "--eval-tokens=1024"]
    else:
        cmd = [f"--depth={args.depth}", "--device-batch-size=32", "--total-batch-size=524288", f"--num-iterations={steps}",
               f"--eval-every={steps // 4}"]
    cmd += ["--core-metric-every=-1", "--sample-every=-1", "--save-every=-1", "--run=dummy", f"--model-tag=tune_{args.tag}"]
    if not args.dense:
        cmd += ["--num-experts=8", "--top-k=1", f"--moe-diag-out={diag}"]
        fmt = lambda v: json.dumps(v, sort_keys=True, separators=(",", ":")) if isinstance(v, dict) else v
        cmd += [f"--{k.replace('_', '-')}={fmt(v)}" for k, v in sorted(knobs.items())]
    return [sys.executable, "-m", "scripts.base_train"] + cmd


def parse_log(text):
    curve = [(int(s), float(v)) for s, v in re.findall(r"^Step (\d+) \| Validation bpb: ([\d.]+)", text, re.M)]
    dts = [float(d) for s, d in re.findall(r"^step (\d+)/\d+ .*?\| dt: ([\d.]+)ms", text, re.M) if int(s) > 10]
    peak = re.search(r"^Peak memory usage: ([\d.]+)MiB", text, re.M)
    num = lambda pat: (lambda m: float(m.group(1).replace(",", "")) if m else None)(re.search(pat, text, re.M))
    return dict(curve=curve, val_bpb=curve[-1][1] if curve else None,
                params_total=num(r"^total\s*: ([\d,]+)"), params_active=num(r"^active_total\s*: ([\d,]+)"),
                flops_per_token=num(r"^Estimated FLOPs per token: ([\d.e+-]+)"),
                step_ms=statistics.median(dts) if dts else None,
                peak_gb=float(peak.group(1)) / 1024 if peak else None,
                fa3="Using Flash Attention 3" in text)


def parse_diag(file):
    out = dict(probe=None, final=None, grads=None)
    if os.path.exists(file):
        for line in open(file):
            r = json.loads(line)
            out[r["kind"]] = r # keep the last of each kind
    return out


def baseline_key(depth, length, dense):
    return f"d{depth}_{length}_{'dense' if dense else 'moe'}"


def load_baselines():
    return json.load(open(path("baselines.json"))) if os.path.exists(path("baselines.json")) else {}


def base_size(base):
    """Parameter counts and FLOPs per token of the baseline, from its first trial's log ({} if unavailable)."""
    log = path("trials", f"{base['tags'][0]}.log") if base.get("tags") else None
    return parse_log(open(log).read()) if log and os.path.exists(log) else {}


def time_k(depth, bases=None):
    """val_bpb per unit of ln(training steps), for the equal-time delta."""
    if depth == 16:
        return TIME_K_D16
    bases = load_baselines() if bases is None else bases
    half, full = bases.get("d12_half_moe"), bases.get("d12_full_moe")
    if not half or not full:
        return None
    return (half["val_bpb"] - full["val_bpb"]) / math.log(STEPS[(12, "full")] / STEPS[(12, "half")])


def delta_time(delta, step_ms, base_step_ms, k):
    """The equal-time delta: delta plus the val_bpb worth of the step-time difference (negative = better)."""
    if delta is None or not step_ms or not base_step_ms or k is None:
        return None
    return delta + k * math.log(step_ms / base_step_ms)


def protected_blocks(text):
    return re.findall(r"^[ \t]*# >>> protected.*?# <<< protected", text, re.S | re.M)


def guardrails(res, base):
    """Returns (verdict, reasons). Without a baseline only NaN and FA3 are checked."""
    reasons = []
    if res["val_bpb"] is None or res.get("nan"):
        reasons.append("no val_bpb or NaN loss")
    if not res["fa3"] and not res.get("smoke"):
        reasons.append("Flash Attention 3 did not load")
    if base:
        if res["dead_starved"] is not None and res["dead_starved"] > base["dead_starved_max"]:
            reasons.append(f"dead or starved experts {res['dead_starved']} > baseline {base['dead_starved_max']}")
        if res["max_imbalance"] is not None and res["max_imbalance"] > IMBALANCE_LIMIT * base["max_imbalance"]:
            reasons.append(f"worst-layer imbalance {res['max_imbalance']:.3f} > {IMBALANCE_LIMIT}x baseline {base['max_imbalance']:.3f}")
        if res["step_ms"] and base.get("step_ms") and res["step_ms"] > STEP_TIME_LIMIT * base["step_ms"]:
            reasons.append(f"step {res['step_ms']:.0f} ms > {STEP_TIME_LIMIT}x baseline {base['step_ms']:.0f} ms")
        if res["loss_spike"] is not None and res["loss_spike"] > max(SPIKE_FLOOR, 2 * base["loss_spike"]):
            reasons.append(f"loss spike {res['loss_spike']:.3f} > max({SPIKE_FLOOR}, 2x baseline {base['loss_spike']:.3f})")
        size = base_size(base)
        for k in ("params_total", "params_active", "flops_per_token"):
            if res.get(k) and size.get(k) and abs(res[k] / size[k] - 1) > SIZE_LIMIT:
                reasons.append(f"{k} {res[k]:.4g} is more than {SIZE_LIMIT:.0%} from the baseline's {size[k]:.4g}")
    return ("PASS" if not reasons else "FAIL"), reasons


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True)


def sha256(file):
    return hashlib.sha256(open(file, "rb").read()).hexdigest()


def code_changed():
    """True if nanochat/moe.py differs from the scaffold commit's. Fails closed if the tag is missing."""
    base = git("show", f"{CODE_BASE_TAG}:nanochat/moe.py")
    if base.returncode != 0:
        sys.exit(f"git tag {CODE_BASE_TAG} not found; the Stage 2c code gate can't run. Stop and report.")
    return hashlib.sha256(base.stdout.encode()).hexdigest() != sha256("nanochat/moe.py")


def check_stage_rules(args, knobs, rows):
    """Rules that don't need a trial: where variants may run, trial caps."""
    variant = bool(knobs.get("moe_variant"))
    changed = code_changed()
    if (variant or changed) and args.stage not in VARIANT_STAGES:
        sys.exit(f"Stage {args.stage} must run the pin's code: no moe_variant, and nanochat/moe.py as at {CODE_BASE_TAG}.")
    if args.stage == "2" and sum(r["stage"] == "2" for r in rows) >= STAGE_2_MAX_TRIALS:
        sys.exit(f"Stage 2 has used its {STAGE_2_MAX_TRIALS} trials.")
    if args.stage == "2c" and sum(r["stage"] == "2c" for r in rows) >= STAGE_2C_MAX_TRIALS:
        sys.exit(f"Stage 2c has used its {STAGE_2C_MAX_TRIALS} trials.")
    if args.stage == "3" and variant:
        used = {r["knobs"] for r in rows if r["stage"] == "3" and '"moe_variant":' in r["knobs"]}
        key = json.dumps(knobs, sort_keys=True, separators=(",", ":"))
        if key not in used and len(used) >= STAGE_3_MAX_VARIANTS:
            sys.exit(f"Stage 3 may include at most {STAGE_3_MAX_VARIANTS} configurations with a code variant.")
    return variant or changed


def code_gate(args, knobs):
    """Before a trial with a changed moe.py or a variant: only allowed files changed, everything committed, the
    dense and default-MoE golden tests pass, and a CPU smoke trial with these knobs runs. CPU only, with the GPU
    hidden; not charged to the budget. Passing results are cached by moe.py's hash (and the knobs, for the smoke run)."""
    names = git("diff", "--name-only", CODE_BASE_TAG, "HEAD").stdout.split()
    bad = sorted(set(names) - CODE_FILES_ALLOWED)
    if bad:
        sys.exit(f"Code gate: files changed since {CODE_BASE_TAG} outside {sorted(CODE_FILES_ALLOWED)}: {bad}")
    base_moe = git("show", f"{CODE_BASE_TAG}:nanochat/moe.py").stdout
    if protected_blocks(open("nanochat/moe.py").read()) != protected_blocks(base_moe):
        sys.exit(f"Code gate: a protected block of nanochat/moe.py differs from {CODE_BASE_TAG} (the speed stack "
                 "replaces those blocks; put variant code in the seams, see the comment above VARIANTS).")
    if git("status", "--porcelain").stdout.strip(): # untracked files count too (a new module would bypass the diff)
        sys.exit("Code gate: commit nanochat/moe.py and knobs.json before the trial (git status is not clean).")
    cache_file = path("gate_ok.json")
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    h = sha256("nanochat/moe.py")
    key = h + " " + json.dumps(knobs, sort_keys=True, separators=(",", ":"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", VIRTUAL_ENV=sys.prefix)
    uv = ["uv", "run", "--active", "--no-sync", "--with", "pytest", "--with", "setuptools", "python"]
    if cache.get(h) != "golden":
        print("code gate: golden tests (dense, default MoE, diagnostics) on CPU...", flush=True)
        r = subprocess.run(uv + ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_moe_tune.py", "-k", "pin or diagnostics"],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0 or " passed" not in r.stdout or "skipped" in r.stdout:
            sys.exit("Code gate FAILED: golden tests. The default path or dense changed.\n" + "\n".join((r.stdout + r.stderr).splitlines()[-30:]))
        cache[h] = "golden"
    if knobs.get("moe_variant") and not cache.get(key):
        print("code gate: CPU smoke trial with these knobs...", flush=True)
        with tempfile.TemporaryDirectory() as tmp, tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as kf:
            json.dump(knobs, kf)
            kf.close()
            r = subprocess.run(uv + ["-m", "scripts.moe_trial", "--smoke", "--tag", "gate", "--stage", args.stage, "--knobs", kf.name],
                               capture_output=True, text=True, env=dict(env, MOE_TRIAL_OUT=tmp, MOE_TRIAL_NO_GATE="1"))
            os.remove(kf.name)
        if r.returncode != 0 or "val_bpb: none" in r.stdout or "val_bpb:" not in r.stdout:
            sys.exit("Code gate FAILED: CPU smoke trial.\n" + "\n".join((r.stdout + r.stderr).splitlines()[-30:]))
        cache[key] = True
    json.dump(cache, open(cache_file, "w"), indent=1)
    print("code gate: PASS", flush=True)


def run_trial(args):
    os.makedirs(path("trials"), exist_ok=True)
    rows = read_results()
    if any(r["tag"] == args.tag for r in rows):
        sys.exit(f"Tag {args.tag} already used; pick a new one.")
    if spent_usd(rows) >= BUDGET_USD:
        sys.exit(f"Budget reached: ${spent_usd(rows):.2f} of ${BUDGET_USD:.0f}. Stop and report (program.md).")
    if not args.dense and not args.smoke:
        knobs = load_knobs(args.knobs)
        if check_stage_rules(args, knobs, rows) and not os.environ.get("MOE_TRIAL_NO_GATE"):
            code_gate(args, knobs)
    lock = path(".lock")
    if os.path.exists(lock):
        pid = int(open(lock).read().strip() or 0)
        try:
            os.kill(pid, 0)
            sys.exit(f"Trial already running (pid {pid}). One trial at a time.")
        except OSError:
            pass # stale lock
    with open(lock, "w") as f:
        f.write(str(os.getpid()))
    try:
        knobs = {} if args.dense else load_knobs(args.knobs)
        diag = path("trials", f"{args.tag}.diag.jsonl")
        cmd = train_command(args, knobs, diag)
        log = path("trials", f"{args.tag}.log")
        print(f"trial {args.tag}: {' '.join(cmd[3:])}", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            try:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=TIMEOUT_MIN[(args.depth, args.length)] * 60).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        wall_min = (time.time() - t0) / 60
        from nanochat.common import get_base_dir
        shutil.rmtree(os.path.join(get_base_dir(), "base_checkpoints", f"tune_{args.tag}"), ignore_errors=True)
        text = open(log).read()
        res = parse_log(text)
        d = parse_diag(diag)
        s = (d["probe"] or {}).get("summary", {})
        res.update(smoke=args.smoke, nan=(d["final"] or {}).get("nan", False), rc=rc,
                   loss_spike=(d["final"] or {}).get("loss_spike"),
                   dead_starved=(s["dead_experts"] + s["starved_experts"]) if s else None,
                   unused_share=s.get("unused_share_max"), max_imbalance=s.get("max_imbalance"),
                   routed_shared_min=s.get("routed_shared_min"), flips=s.get("flips"), similarity=s.get("similarity"),
                   grads=(d["grads"] or {}).get("roles"))
        if rc != 0:
            res["val_bpb"] = None
        bases = load_baselines()
        base = bases.get(baseline_key(args.depth, args.length, args.dense))
        dense = bases.get(baseline_key(args.depth, args.length, True))
        verdict, reasons = guardrails(res, None if args.dense else base)
        res["delta"] = res["val_bpb"] - base["val_bpb"] if base and res["val_bpb"] is not None else None
        res["delta_time"] = delta_time(res["delta"], res["step_ms"], (base or {}).get("step_ms"), time_k(args.depth, bases))
        if args.depth == 16 and args.length == "full" and not args.dense and res["val_bpb"] is not None:
            res["vs_m1"] = res["val_bpb"] - M1_VAL_BPB
            res["vs_m1_time"] = delta_time(res["vs_m1"], res["step_ms"], M1_STEP_MS, TIME_K_D16)
        res["margin_vs_dense"] = dense["val_bpb"] - res["val_bpb"] if dense and res["val_bpb"] is not None and not args.dense else None
        rows = read_results()
        f6 = lambda v: "" if v is None else f"{v:.6f}"
        f3 = lambda v: "" if v is None else f"{v:.3f}"
        row = dict(tag=args.tag, stage=args.stage, depth=args.depth, length=args.length, model="dense" if args.dense else "moe",
                   val_bpb=f6(res["val_bpb"]), delta=f6(res["delta"]), margin_vs_dense=f6(res["margin_vs_dense"]),
                   step_ms=f3(res["step_ms"]), peak_gb=f3(res["peak_gb"]),
                   dead_starved="" if res["dead_starved"] is None else res["dead_starved"],
                   unused_share=f3(res["unused_share"]), max_imbalance=f3(res["max_imbalance"]),
                   routed_shared_min=f3(res["routed_shared_min"]), flips=f3(res["flips"]), similarity=f3(res["similarity"]),
                   loss_spike=f3(res["loss_spike"]), guardrails=verdict if res["val_bpb"] is not None else "CRASH",
                   wall_min=f"{wall_min:.2f}", spent_usd="", knobs=json.dumps(knobs, sort_keys=True, separators=(",", ":")),
                   status="crash" if res["val_bpb"] is None else "", description=args.desc)
        rows.append(row)
        row["spent_usd"] = f"{spent_usd(rows):.2f}"
        write_results(rows)
        json.dump(dict(row=row, result=res, reasons=reasons, command=cmd, baseline=base), open(path("trials", f"{args.tag}.json"), "w"), indent=2)
        print(f"val_bpb: {row['val_bpb'] or 'none'}")
        print(f"val_curve: {', '.join(f'{v:.4f}' for _, v in res['curve'])}")
        print(f"delta_vs_baseline: {row['delta'] or 'n/a'}")
        print(f"delta_equal_time: {f6(res['delta_time']) or 'n/a'}  (delta + {time_k(args.depth, bases) or 0:.4f} x ln(step_ms / baseline's))")
        if res.get("vs_m1") is not None:
            print(f"vs_M1: {res['vs_m1']:+.6f}  vs_M1_equal_time: {f6(res['vs_m1_time'])}  (M1 {M1_VAL_BPB}, {M1_STEP_MS} ms per step)")
        print(f"margin_vs_dense: {row['margin_vs_dense'] or 'n/a'}")
        print(f"step_ms: {row['step_ms']}  peak_gb: {row['peak_gb']}  wall_min: {wall_min:.1f}")
        print(f"dead_or_starved_experts: {row['dead_starved']}  unused_share_max: {row['unused_share']}  max_imbalance: {row['max_imbalance']}")
        print(f"routed_shared_min: {row['routed_shared_min']}  flips: {row['flips']}  similarity: {row['similarity']}  loss_spike: {row['loss_spike']}")
        print(f"guardrails: {row['guardrails']}" + (f" ({'; '.join(reasons)})" if reasons else ""))
        print(f"spent_usd: {row['spent_usd']} of {BUDGET_USD:.0f}")
        if rc != 0:
            print(f"crashed (exit {rc}); last lines of {log}:\n" + "\n".join(text.splitlines()[-30:]))
    finally:
        os.remove(lock)


def make_baseline(key, tags):
    trials = [json.load(open(path("trials", f"{t}.json"))) for t in tags]
    res = [t["result"] for t in trials]
    vals = [r["val_bpb"] for r in res]
    assert None not in vals, "a baseline trial crashed"
    spread = max(vals) - min(vals) if len(vals) > 1 else 0.0
    base = dict(tags=tags, val_bpb=statistics.mean(vals), spread=spread, threshold=max(0.0005, 2 * spread),
                step_ms=statistics.mean(r["step_ms"] for r in res if r["step_ms"]) if any(r["step_ms"] for r in res) else None)
    if not key.endswith("dense"):
        base.update(dead_starved_max=max(r["dead_starved"] or 0 for r in res), max_imbalance=max(r["max_imbalance"] for r in res),
                    loss_spike=max(r["loss_spike"] for r in res))
    bases = load_baselines()
    bases[key] = base
    json.dump(bases, open(path("baselines.json"), "w"), indent=2)
    print(f"baseline {key}: {json.dumps(base)}")


def set_status(tag, status):
    assert status in ("keep", "discard", "screen", "crash", "baseline", "reference", "winner"), status
    rows = read_results()
    hit = [r for r in rows if r["tag"] == tag]
    assert hit, f"no trial {tag}"
    hit[0]["status"] = status
    write_results(rows)
    print(f"{tag}: {status}")


def report():
    rows = read_results()
    bases = load_baselines()
    print(f"spent ${spent_usd(rows):.2f} of ${BUDGET_USD:.0f} over {len(rows)} trials; baselines: "
          + ", ".join(f"{k} {v['val_bpb']:.6f} (threshold {v['threshold']:.4f})" for k, v in bases.items()))
    def dt(r):
        b = bases.get(baseline_key(int(r["depth"]), r["length"], r["model"] == "dense"))
        if not r["delta"] or not b or r["model"] == "dense":
            return None
        return delta_time(float(r["delta"]), float(r["step_ms"]) if r["step_ms"] else None, b.get("step_ms"), time_k(int(r["depth"]), bases))
    for r in rows:
        d_t = dt(r)
        print(f"{r['tag']:<34} s{r['stage']} d{r['depth']} {r['length']:<4} {r['val_bpb'] or 'crash':<9} delta {r['delta'] or '-':<10}"
              f" eq-time {'-' if d_t is None else f'{d_t:+.6f}':<10} {r['guardrails']:<5} {r['status']:<8} {r['knobs']}")
    s1 = [r for r in rows if r["stage"] == "1" and dt(r) is not None]
    thr = bases.get("d12_half_moe", {}).get("threshold")
    if s1 and thr:
        print(f"\nStage 1 sensitivity, equal-time delta (threshold {thr:.4f}): helps <= -{thr:.4f}, hurts >= +{thr:.4f}")
        for r in sorted(s1, key=dt):
            d = dt(r)
            verdict = "helps" if d <= -thr and r["guardrails"] == "PASS" else "hurts" if d >= thr else "neutral" if r["guardrails"] == "PASS" else "guardrail FAIL"
            print(f"  {r['knobs']:<50} {d:+.6f}  {verdict}  (equal steps {float(r['delta']):+.6f}, {r['step_ms']} ms)")


def rank_check():
    """Stage 3: Spearman rank correlation between half- and full-length val_bpb for the configurations run at both."""
    rows = [r for r in read_results() if r["depth"] == "12" and r["model"] == "moe" and r["val_bpb"]]
    half = {r["knobs"]: float(r["val_bpb"]) for r in rows if r["length"] == "half"}
    full = {r["knobs"]: float(r["val_bpb"]) for r in rows if r["length"] == "full"}
    both = sorted(set(half) & set(full))
    if len(both) < 3:
        sys.exit(f"Only {len(both)} configurations at both lengths.")
    rank = lambda xs: {k: i for i, k in enumerate(sorted(both, key=lambda k: xs[k]))}
    rh, rf = rank(half), rank(full)
    n = len(both)
    rho = 1 - 6 * sum((rh[k] - rf[k]) ** 2 for k in both) / (n * (n * n - 1))
    for k in sorted(both, key=lambda k: full[k]):
        print(f"  full {full[k]:.6f} (rank {rf[k] + 1})  half {half[k]:.6f} (rank {rh[k] + 1})  {k}")
    print(f"spearman_rho: {rho:.3f} over {n} configurations")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--length", choices=["half", "full"], default="half")
    p.add_argument("--depth", type=int, choices=[12, 16], default=12)
    p.add_argument("--dense", action="store_true", help="dense reference run (no MoE settings)")
    p.add_argument("--knobs", default=KNOBS)
    p.add_argument("--desc", default="")
    p.add_argument("--smoke", action="store_true", help="tiny CPU run, for tests only")
    p.add_argument("--baseline", nargs="+", metavar=("KEY", "TAG"), help="set a baseline from Stage 0 trials")
    p.add_argument("--set-status", nargs=2, metavar=("TAG", "STATUS"))
    p.add_argument("--report", action="store_true")
    p.add_argument("--rank-check", action="store_true")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.baseline:
        return make_baseline(args.baseline[0], args.baseline[1:])
    if args.set_status:
        return set_status(*args.set_status)
    if args.report:
        return report()
    if args.rank_check:
        return rank_check()
    if not args.tag or args.stage is None:
        p.error("--tag and --stage are required for a trial")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
        p.error("tag: letters, digits, _ . - only")
    run_trial(args)


if __name__ == "__main__":
    main()
