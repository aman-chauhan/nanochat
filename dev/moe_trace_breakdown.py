"""Per-step GPU time of a profiled MoE training step, by what each kernel does, from the traces that
scripts/moe_speed_bench.py saves (run_records/moe_speed/trace_*.json.gz). Kernel time only: idle gaps
between kernels are not counted. Results and caveats: dev/MOE_SPEED.md.

    python dev/moe_trace_breakdown.py run_records/moe_speed/trace_exact.json.gz [more traces]"""
import bisect, gzip, json, re, sys
from collections import defaultdict

N_EMBD, VOCAB = 1024, 32768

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
        if 2 * N_EMBD in sizes: return "shared expert matmuls"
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
    tabs = {p.split("/")[-1].removeprefix("trace_").removesuffix(".json.gz"): load(p) for p in sys.argv[1:]}
    cats = sorted({c for t in tabs.values() for c in t}, key=lambda c: -sum(tabs[next(iter(tabs))].get(c, {}).values()))
    names = list(tabs)
    print(f"{'ms per step':<40}" + "".join(f"{n:>22}" for n in names))
    for c in cats:
        print(f"{c:<40}" + "".join(f"{sum(tabs[n].get(c, {}).values()):>12.1f} (f{tabs[n].get(c, {}).get('forward', 0):5.0f}/b{tabs[n].get(c, {}).get('backward', 0):4.0f})" for n in names))
    print(f"{'TOTAL kernel time':<40}" + "".join(f"{sum(sum(v.values()) for v in tabs[n].values()):>22.1f}" for n in names))
    json.dump({n: {c: dict(v) for c, v in t.items()} for n, t in tabs.items()}, open("moe_trace_breakdown.json", "w"), indent=1)
