"""
Step 0 checks for the small-scale MoE study: record the environment, then run
short trainings to measure step time, peak memory and expert balance.

    python -m scripts.step0_check            # full size, on one H100
    python -m scripts.step0_check --smoke    # tiny models on CPU, tests the plumbing only

Logs and environment records go to ./run_records. The large checkpoints these
runs write (base_train always saves at the end) are deleted after each run.
"""
import argparse
import glob
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import statistics
import subprocess
import sys

import torch

from nanochat.common import get_base_dir
from nanochat.dataset import list_parquet_files

TAG_PREFIX = "step0check_"
WARMUP_STEPS = 10 # skip compilation and warmup, same as base_train's own timer


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        return f"unavailable: {e}"


def record_environment(out_dir):
    tokenizer_hashes = {}
    for path in sorted(glob.glob(os.path.join(get_base_dir(), "tokenizer", "*"))):
        with open(path, "rb") as f:
            tokenizer_hashes[os.path.basename(path)] = hashlib.sha256(f.read()).hexdigest()
    env = {
        "commit": sh("git", "rev-parse", "HEAD"),
        "uncommitted_changes": sh("git", "status", "--porcelain", "--untracked-files=no").splitlines(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "tokenizer_sha256": tokenizer_hashes,
        "shards": [os.path.basename(p) for p in list_parquet_files()],
        "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
    }
    with open(os.path.join(out_dir, "environment.json"), "w") as f:
        json.dump(env, f, indent=2)
    if torch.cuda.is_available():
        with open(os.path.join(out_dir, "gpu.txt"), "w") as f:
            f.write(sh("nvidia-smi", "-q"))
    if env["uncommitted_changes"]:
        print("WARNING: uncommitted changes, so the recorded commit does not fully describe this code")
    return env


def parse_log(text):
    """Pull step time, peak memory and the last expert-balance reading out of a base_train log."""
    dts = [(int(s), float(ms)) for s, ms in re.findall(r"^step (\d+)/\d+ .*?\| dt: ([\d.]+)ms", text, re.M)]
    timed = [ms for step, ms in dts if step > WARMUP_STEPS]
    memory = re.search(r"Peak memory usage: ([\d.]+)MiB", text)
    balance = re.findall(r"moe load imbalance: ([\d.]+)", text)
    return {
        "ms_per_step": statistics.median(timed) if timed else None,
        "peak_gib": float(memory.group(1)) / 1024 if memory else None,
        "load_imbalance": float(balance[-1]) if balance else None,
    }


def run_check(name, flags, out_dir):
    tag = TAG_PREFIX + name
    checkpoint_dir = os.path.join(get_base_dir(), "base_checkpoints", tag)
    log_path = os.path.join(out_dir, f"{name}.log")
    cmd = [sys.executable, "-m", "scripts.base_train", *flags, f"--model-tag={tag}",
           "--eval-every=-1", "--core-metric-every=-1", "--sample-every=-1"]
    print(f"[{name}] {' '.join(cmd[1:])}", flush=True)
    try:
        with open(log_path, "w") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    finally:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    with open(log_path) as f:
        text = f.read()
    if code != 0:
        print(text[-2000:])
        sys.exit(f"[{name}] failed, see {log_path}. If out of memory, use --device-batch-size=16 for every depth-16 model.")
    return {"command": cmd[1:], **parse_log(text)}


def main():
    parser = argparse.ArgumentParser(description="Step 0 checks for the small-scale MoE study")
    parser.add_argument("--smoke", action="store_true", help="tiny models on CPU, to test this script")
    parser.add_argument("--device-batch-size", type=int, default=32, help="for the depth-16 models")
    parser.add_argument("--out-dir", type=str, default="run_records")
    args = parser.parse_args()

    if args.smoke:
        common = ["--device-type=cpu", "--max-seq-len=64", "--device-batch-size=2", "--total-batch-size=256"]
        small, large = ["--depth=4", *common], lambda depth: [f"--depth={depth}", *common]
        steps, moe_steps, partial, large_depths = 20, 101, (1, 2), (5, 6)
    else:
        if not torch.cuda.is_available():
            sys.exit("The full checks need a GPU. Use --smoke to test on CPU.")
        small = ["--depth=16", f"--device-batch-size={args.device_batch_size}", "--total-batch-size=524288"]
        large = lambda depth: [f"--depth={depth}", "--device-batch-size=16", "--total-batch-size=1048576"]
        # 301 steps for the full MoE: balance is read every 100 steps and needs time to settle
        steps, moe_steps, partial, large_depths = 100, 301, (4, 8), (20, 22)
    moe = ["--num-experts=8", "--top-k=1"]

    os.makedirs(args.out_dir, exist_ok=True)
    record_environment(args.out_dir)

    results = {}
    results["dense"] = run_check("dense", [*small, f"--num-iterations={steps}"], args.out_dir)
    results["moe"] = run_check("moe", [*small, *moe, f"--num-iterations={moe_steps}"], args.out_dir)
    for n in partial:
        name = f"moe_last{n}"
        results[name] = run_check(name, [*small, *moe, f"--moe-last-n={n}", f"--num-iterations={steps}"], args.out_dir)
    dense_ms = results["dense"]["ms_per_step"]
    slowdown = results["moe"]["ms_per_step"] / dense_ms
    # Proposal, Step 2: depth 20, or depth 22 if the slowdown is 1.5x or more
    depth = large_depths[1] if slowdown >= 1.5 else large_depths[0]
    results[f"large_d{depth}"] = run_check(f"large_d{depth}", [*large(depth), f"--num-iterations={steps}"], args.out_dir)

    fmt = lambda v, spec: "-" if v is None else format(v, spec)
    print(f"\n{'model':<12}{'ms/step':>10}{'slowdown':>10}{'peak GiB':>10}{'imbalance':>11}")
    for name, r in results.items():
        r["slowdown"] = r["ms_per_step"] / dense_ms if not name.startswith("large") else None
        print(f"{name:<12}{r['ms_per_step']:>10.1f}{fmt(r['slowdown'], '.2f'):>10}{fmt(r['peak_gib'], '.1f'):>10}{fmt(r['load_imbalance'], '.3f'):>11}")
    with open(os.path.join(args.out_dir, "step0_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    if args.smoke:
        print("\nSmoke test only: these CPU timings say nothing about GPU speed.")


if __name__ == "__main__":
    main()
