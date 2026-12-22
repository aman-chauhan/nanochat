"""Per-step GPU time of a profiled MoE training step, by what each kernel does, from the traces that
scripts/moe_speed_bench.py saves (run_records/moe_speed/trace_*.json.gz). Kernel time only: idle gaps
between kernels are not counted. Results and caveats: dev/MOE_SPEED.md.

    python dev/moe_trace_breakdown.py run_records/moe_speed/trace_dense.json.gz run_records/moe_speed/trace_exact.json.gz
    python dev/moe_trace_breakdown.py --n-embd 1536 run_records/moe_speed/trace_dense_d24.json.gz ...   # depth 24

With two or more traces, the last column is the last trace minus the first (e.g. MoE minus dense). "Idle inside
phases" is GPU time with no kernel running within forward, backward and the optimizer; gaps between phases are
left out, because profiled steps synchronize there."""
import argparse, bisect, gzip, json, re
from collections import defaultdict

N_EMBD, VOCAB = 1024, 32768 # N_EMBD is set by --n-embd

def category(kernel, op, dims, phase):
    k, o = kernel.lower(), op.lower()
    if phase == "optimizer":
        return "optimizer step"
    if "flash" in k or "flash" in o:
        return "attention core (FA3)"
    if "grouped_mm" in o and "triton" not in k:
        return "MoE: routed expert matmuls"
    if o.split("::")[-1] in ("mm", "addmm", "bmm", "matmul", "linear") or "nvjet" in k or "gemm" in k:
        sizes = [d for s in dims[:2] if isinstance(s, list) for d in s if isinstance(d, int)]
        if VOCAB in sizes: return "lm_head matmuls"
        if 8 in sizes and min(sizes) == 8: return "MoE: router matmuls"
        if 4 * N_EMBD in sizes: return "dense MLP matmuls"
        if 2 * N_EMBD in sizes: return "shared expert matmuls"
        if 2 * N_EMBD + 8 in sizes: return "shared expert matmuls" # router_shared/stack: router rows merged into w_up
        if sizes and min(sizes) == N_EMBD: return "attention projections"
        return "other matmuls"
    if "topk" in k or "topk" in o: return "MoE: top-k"
    if "radix" in k or "sort" in k or o.endswith("sort") or "histc" in k or "histc" in o or "cumsum" in k:
        return "MoE: sort and count"
    if "triton" in k:
        if "grouped_mm__to_copy_transpose" in k: return "MoE: expert weight casts (fwd)"
        if re.fullmatch(r"triton_\w+?_fused__to_copy_\d+", k): return "pure dtype casts"
        if "rms_norm" in k or ("mean" in k and "rsqrt" in k): return "RMSNorm (with fused adds/gathers)"
        if "log_softmax" in k or "nll_loss" in k: return "loss (softcap, log-softmax, NLL)"
        if "relu" in k: return "relu^2 activation"
        if any(s in k for s in ("index_select", "index_put", "scatter", "gather", "index_")): return "MoE: dispatch and combine"
        if "embedding" in k: return "embeddings and gates"
        return "other fused elementwise"
    if "memcpy" in k or "memset" in k: return "memcpy and memset"
    if "add" in o and dims and isinstance(dims[0], list) and len(dims[0]) == 3 and dims[0][0] == 8:
        return "MoE: expert grad accumulation"
    if o.endswith("add_"): return "grad accumulation (other)"
    return "other eager kernels"

def load(path):
    ev = json.load(gzip.open(path, "rt"))["traceEvents"]
    phases = sorted((e["ts"], e["ts"] + e["dur"], e["name"].removeprefix("phase:")) for e in ev
                    if e.get("cat") == "user_annotation" and e["name"].startswith("phase:"))
    starts = [p[0] for p in phases]
    nsteps = sum(1 for p in phases if p[2] == "optimizer")
    ops = {e["args"]["External id"]: e for e in ev if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    table = defaultdict(lambda: defaultdict(float))
    busy = []
    for e in sorted((e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"]):
        if busy and e["ts"] <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], e["ts"] + e["dur"])
        else:
            busy.append([e["ts"], e["ts"] + e["dur"]])
    for a, b in zip(busy, busy[1:]):
        i = bisect.bisect_right(starts, a[1]) - 1
        if i >= 0 and a[1] < phases[i][1] and b[0] <= phases[i][1]: # gap entirely inside one phase
            table["idle inside phases"][phases[i][2]] += (b[0] - a[1]) / 1000 / nsteps
    for e in ev:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        i = bisect.bisect_right(starts, e["ts"]) - 1
        phase = phases[i][2] if i >= 0 and e["ts"] < phases[i][1] else "outside"
        op = ops.get(e["args"].get("External id"), {"name": "", "args": {}})
        cat = category(e["name"], op["name"], op["args"].get("Input Dims", []), phase)
        table[cat][phase] += e["dur"] / 1000 / nsteps
    return table

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--n-embd", type=int, default=1024, help="model width: 1024 at depth 16, 1536 at depth 24")
    a = ap.parse_args()
    N_EMBD = a.n_embd
    tabs = {p.split("/")[-1].removeprefix("trace_").removesuffix(".json.gz"): load(p) for p in a.traces}
    names = list(tabs)
    total = lambda t, c: sum(t.get(c, {}).values())
    cats = sorted({c for t in tabs.values() for c in t if c != "idle inside phases"}, key=lambda c: -max(total(t, c) for t in tabs.values()))
    diff = len(names) > 1
    print(f"{'ms per step':<40}" + "".join(f"{n:>22}" for n in names) + (f"{'last - first':>14}" if diff else ""))
    for c in cats + ["idle inside phases"]:
        row = "".join(f"{total(tabs[n], c):>12.1f} (f{tabs[n].get(c, {}).get('forward', 0):5.0f}/b{tabs[n].get(c, {}).get('backward', 0):4.0f})" for n in names)
        print(f"{c:<40}" + row + (f"{total(tabs[names[-1]], c) - total(tabs[names[0]], c):>+14.1f}" if diff else ""))
    kern = {n: sum(total(tabs[n], c) for c in cats) for n in names}
    print(f"{'TOTAL kernel time':<40}" + "".join(f"{kern[n]:>22.1f}" for n in names) + (f"{kern[names[-1]] - kern[names[0]]:>+14.1f}" if diff else ""))
    json.dump({n: {c: dict(v) for c, v in t.items()} for n, t in tabs.items()}, open("moe_trace_breakdown.json", "w"), indent=1)
