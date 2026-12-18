"""
Step 0 GPU profile for the small-scale MoE study: where does a training step spend its time?
Measurement only. Profiles the dense and full-MoE depth-16 models, compiled as in base_train.

    python -m scripts.step0_profile

Every GPU kernel is assigned to a phase (forward, backward, optimizer) by when it ran, and to a
component by the op that launched it. torch.compile fuses small ops together, so "other" holds
fused kernels that belong to no single component. Writes step0_profile.json and one trace per
model (open in https://ui.perfetto.dev) to ./run_records.
"""
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True" # same as base_train
import argparse
import bisect
import gzip
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict

MODELS = {"dense": dict(num_experts=0), "moe": dict(num_experts=8, top_k=1)}
PHASES = ("forward", "backward", "optimizer")
WARMUP_STEPS = 11 # base_train also leaves out steps 0-10
TIMED_STEPS = 20
PROFILED_STEPS = 2
TOTAL_BATCH_SIZE = 524288


def classify(kernel, op, dims, n_embd=1024, vocab=32768):
    """Component of one forward or backward kernel. dims: input shapes of the op that launched it."""
    kernel, op = kernel.lower(), op.lower()
    if "flash" in kernel or "flash" in op:
        return "attention"
    if "grouped_mm" in op:
        return "routed expert matmuls"
    if op.split("::")[-1] in ("mm", "addmm", "bmm", "baddbmm", "matmul", "linear"):
        sizes = [d for shape in dims[:2] if isinstance(shape, list) for d in shape if isinstance(d, int)]
        for size, name in ((vocab, "lm_head matmuls"), (4 * n_embd, "dense MLP matmuls"), (2 * n_embd, "shared expert matmuls")):
            if size in sizes:
                return name
        if sizes and min(sizes) == n_embd:
            return "attention" # q, k, v and output projections
        return "other" # router, value-embedding and smear gates
    if any(s in kernel or s in op for s in ("sort", "radix", "index", "scatter", "gather", "topk", "histc", "cumsum")):
        return "sort and recombine"
    return "other"


def summarize(events, num_steps):
    """Sum kernel time from chrome trace events into {phase: {component: ms per step}}."""
    phases = sorted((e["ts"], e["ts"] + e["dur"], e["name"].removeprefix("phase:")) for e in events
                    if e.get("cat") == "user_annotation" and e["name"].startswith("phase:"))
    starts = [p[0] for p in phases]
    ops = {e["args"]["External id"]: e for e in events if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    table = {phase: defaultdict(float) for phase in (*PHASES, "outside")}
    by_kernel = defaultdict(float)
    for e in events:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        i = bisect.bisect_right(starts, e["ts"]) - 1
        phase = phases[i][2] if i >= 0 and e["ts"] < phases[i][1] else "outside"
        op = ops.get(e["args"].get("External id"), {"name": "", "args": {}})
        dims = op["args"].get("Input Dims", [])
        component = classify(e["name"], op["name"], dims) if phase in ("forward", "backward") else phase
        ms = e["dur"] / 1000 / num_steps
        table[phase][component] += ms
        by_kernel[(phase, component, op["name"], e["name"][:120], str(dims[:2]))] += ms
    top = sorted(by_kernel.items(), key=lambda kv: -kv[1])[:60]
    return {k: dict(v) for k, v in table.items()}, [[*k, round(v, 3)] for k, v in top]


def profile_model(name, device_batch_size, out_dir):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    from nanochat.common import compute_init
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.flash_attention import USE_FA3
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import get_tokenizer

    if not USE_FA3:
        sys.exit("Flash Attention 3 did not load, so timings would not describe the real training step.")
    *_, device = compute_init("cuda", seed=42)
    tokenizer = get_tokenizer()
    config = GPTConfig(sequence_len=2048, vocab_size=tokenizer.get_vocab_size(), n_layer=16, n_head=8, n_kv_head=8, n_embd=1024, **MODELS[name])
    with torch.device("meta"):
        orig_model = GPT(config)
    orig_model.to_empty(device=device)
    orig_model.init_weights()
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.recompile_limit = 16
    model = torch.compile(orig_model, dynamic=False)
    optimizer = orig_model.setup_optimizer(unembedding_lr=0.008, embedding_lr=0.3, weight_decay=0.28) # base_train defaults
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, device_batch_size, 2048, split="train", device=device)
    accum = TOTAL_BATCH_SIZE // (device_batch_size * 2048)
    x, y, _ = next(loader)

    def train_step(step, split):
        """One base_train step. split=True waits for the GPU between phases, so that kernels can be told apart."""
        nonlocal x, y
        sync = torch.cuda.synchronize if split else (lambda: None)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(accum):
            with record_function("phase:forward"):
                loss = model(x, y)
                sync()
            with record_function("phase:backward"):
                (loss / accum).backward()
                sync()
            x, y, _ = next(loader)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * min(1.0, (step + 1) / 40)
            if group["kind"] == "muon":
                group["momentum"] = 0.85
        with record_function("phase:optimizer"):
            orig_model.update_moe_balancing(1e-3)
            optimizer.step()
            sync()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return (time.time() - t0) * 1000

    step_ms = [train_step(step, split=False) for step in range(WARMUP_STEPS + TIMED_STEPS)][WARMUP_STEPS:]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        split_ms = [train_step(WARMUP_STEPS + TIMED_STEPS + i, split=True) for i in range(PROFILED_STEPS)]
    trace_path = os.path.join(out_dir, f"profile_{name}.json.gz")
    prof.export_chrome_trace(trace_path)
    with gzip.open(trace_path, "rt") as f:
        table, top = summarize(json.load(f)["traceEvents"], PROFILED_STEPS)
    result = {"ms_per_step": statistics.median(step_ms), "profiled_ms_per_step": statistics.mean(split_ms),
              "kernel_ms_per_step": table, "top_kernels": top}
    with open(os.path.join(out_dir, f"profile_{name}_summary.json"), "w") as f:
        json.dump(result, f, indent=2)


def print_tables(results):
    for name, r in results.items():
        table = r["kernel_ms_per_step"]
        totals = defaultdict(float)
        for row in table.values():
            for component, ms in row.items():
                totals[component] += ms
        busy = sum(totals.values())
        print(f"\n{name}: {r['ms_per_step']:.1f} ms per step, {r['profiled_ms_per_step']:.1f} while profiled, {busy:.1f} in GPU kernels")
        print(f"{'component':<24}{'forward':>10}{'backward':>10}{'total ms':>10}{'share':>8}")
        for component, ms in sorted(totals.items(), key=lambda kv: -kv[1]):
            fwd, bwd = (table[p].get(component, 0.0) for p in ("forward", "backward"))
            print(f"{component:<24}{fwd:>10.1f}{bwd:>10.1f}{ms:>10.1f}{ms / busy:>8.1%}")
        print(f"{'all':<24}{sum(table['forward'].values()):>10.1f}{sum(table['backward'].values()):>10.1f}{busy:>10.1f}")


def main():
    parser = argparse.ArgumentParser(description="Step 0 GPU profile for the small-scale MoE study")
    parser.add_argument("--device-batch-size", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default="run_records")
    parser.add_argument("--model", choices=MODELS, help="profile one model in this process (used internally)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.model:
        return profile_model(args.model, args.device_batch_size, args.out_dir)
    results = {}
    for name in MODELS: # one process each, so that memory and compilation do not carry over
        subprocess.run([sys.executable, "-m", "scripts.step0_profile", f"--model={name}",
                        f"--device-batch-size={args.device_batch_size}", f"--out-dir={args.out_dir}"], check=True)
        with open(os.path.join(args.out_dir, f"profile_{name}_summary.json")) as f:
            results[name] = json.load(f)
    print_tables(results)
    with open(os.path.join(args.out_dir, "step0_profile.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
