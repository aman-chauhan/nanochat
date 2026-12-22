# MoE speed work: plan before Step 3

Agreed 2026-12-20. Separate from the study: nothing here enters the pinned code (`e451268`) or any study run. Results go to `dev/MOE_SPEED.md`.

Goal: close the gaps in what the speed branch has measured, settle the bit-identity question at its source, test the remaining speed candidates that need no custom kernels, and decide on FP8 routed experts with evidence from depth 24, where FP8 matters (Step 4, the speedrun).

## Gaps and limitations

| # | Gap | Effect | Addressed by |
|---|---|---|---|
| 1 | No dense trace saved | The MoE-minus-dense split is inferred, not measured | A1, B3 |
| 2 | FP8 cost per layer type comes from a heuristic | "Shared expert +22 ms, lm_head -13 ms" is approximate | A3, B4, B5 |
| 3 | Only depth 16 measured | Nothing yet on d24, where FP8 matters | A2, A4, B5, B6 |
| 4 | One timing process per configuration | Differences under about 10 ms sit near the noise | A1 |
| 5 | The rounding rule compares with compile's own rounding | Shows "no worse than compile", not "no less accurate"; the router gradient landed at 0.9x the envelope | A5, B2 |
| 6 | Training-level bit-identity can't be checked | The pinned code isn't repeatable run to run (loss differences about 1e-6), so 3-step hashes prove nothing | A6, B1 |
| 7 | Compiled and eager code compute some FP8 scales differently | Worked around with the compiled refresh; the cause remains | C4 |
| 8 | About 60 ms per step of idle GPU time inside phases | Unexplained; possibly a few percent | A8, B3 |
| 9 | One GPU | Communication between GPUs can't be measured | Out of scope (Step 4) |

## A. Code (CPU, no GPU cost)

1. **Repeats and dense profiles.** Two timing processes per configuration, reporting the spread. Profile dense as well as MoE.
2. **`--depth`** for 16 and 24. d24: width 1,536, expert hidden 3,072 (iso-FLOP: routed plus shared equal dense's 4x MLP), device batch 16 as in the speedrun.
3. **FP8 per layer type** (`--part=fp8-layers`): convert one Linear type at a time (attention, shared expert, dense MLP, lm_head) and time full steps, dense and MoE, d16 and d24.
4. **FP8 routed experts prototype** behind a flag: forward and input gradient through `torch._scaled_grouped_mm` with per-token scales; weight gradient in BF16 (as upstream's removed version); weights quantized once per step through the weight cache. `--part=fp8-experts`: layer benchmark of BF16 vs FP8 experts at d16 and d24, timing and error. CPU tests use an emulated FP8 matmul for the plumbing; the kernel itself is GPU-only.
5. **Accuracy against fp32**, in `--part=rounding`: each variant's error against an fp32 run of the same layer, with every token's route fixed to the BF16 run's choice so routing flips add no noise. Question: is the change at least as accurate as the pinned code? Hypothesis for the dispatch rewrite: compile fuses its backward gather into the following adds, so it rounds fewer times and is more accurate.
6. **Targeted determinism**, a measuring tool only, never for training:
   - First a warn-only run of `torch.use_deterministic_algorithms` to list which kernels are actually nondeterministic. Expected from the trace: FA3's backward and the embedding backward.
   - Make only those deterministic (FA3's deterministic backward if this build exposes it; the deterministic fallback for the rest); everything else stays on the fast path.
   - Then: does the pinned code repeat bit for bit? If so, check each speed change over 3 training steps. The cost of determinism is recorded as a side measurement.
   - Plus a fast-path check: 50 normal training steps, pinned code twice and each change once. A change passes if its divergence from the pinned code stays within the pinned code's own run-to-run divergence.
7. **Speed candidates** as bench variants:
   - top-1 by `max` instead of `topk` (up to about 15 ms; routing must come out identical)
   - the router's 8 outputs computed inside the shared expert's first matmul, which reads the same input; with the weight cache the combined weight is built once per step (up to about 20 ms)
   - ~~an expert loop: ordinary matmuls per expert instead of the grouped kernel~~ Dropped after session B attempt 1: it runs outside `torch.compile` (a graph break per layer), kept more activations, and ran out of memory at d16, batch 32 (73 of 79 GiB in use, 8 GiB more asked in the first backward). A smaller batch would make its timing incomparable, and its host sync per layer made it the weakest candidate anyway
   - the fused combine (exists; passed the rounding check)
8. **Trace analysis:** idle gaps inside each phase, and dense vs MoE once a dense trace exists.

## B. One GPU session (after LTb and the M4b checkpoint check; about 3.2 h, about $14)

Re-estimated after building A: the fast-path check needs 9 runs of 50 steps, and B3 times 9 configurations twice. Commands from `/workspace/nanochat` with `moe-speed` checked out:

| Order | Command (`python -m scripts.moe_speed_bench ...`) | What it does | Minutes |
|---|---|---|---|
| B1 | `--part=determinism` | Survey, cost, deterministic 3-step checks, 50-step fast-path check, rule C2 | 45 |
| B2 | `--part=rounding` | Rounding and fp32 accuracy checks for every candidate and the cache; route agreement | 15 |
| B3 | `--part=steps` | d16 full steps, 2 processes each: dense, pinned, exact, fused, top1max, router_shared, cache; traces | 40 |
| B4 | `--part=fp8-layers` | FP8 per layer type, d16 | 30 |
| B5 | `--part=fp8-layers --depth=24` | Same at d24 (dense and MoE, BF16 and FP8 baselines included) | 40 |
| B6 | `--part=fp8-experts` | FP8 experts layer benchmark, d16 and d24; rule C3; full d24 steps only if it passes | 10-25 |

If d24 runs out of memory, rerun B5 with `--device-batch-size=4`. Then `python dev/moe_trace_breakdown.py` on the dense and MoE traces from B3 (and `--n-embd 1536` for B5's).

## C. Decision rules (fixed before any B result)

1. **Adoptable speed change** (for Step 4 or upstream): passes the rounding check, is at least as accurate as the pinned code against fp32, and saves at least 1% of step time beyond the spread between repeat runs.
2. **Bit-identity:** if targeted determinism makes the pinned code repeatable, an adopted change must be bit-identical over 3 deterministic training steps, or pass the 50-step fast-path check.
3. **FP8 routed experts** go into the full training path only if, at d24, the layer benchmark predicts at least a 3% saving on the MoE step after quantization costs, with errors against BF16 no larger than a Float8Linear's. Otherwise record the negative result with its measurements.
4. **FP8 scale mismatch:** power-of-two scales would make quantization exact and identical in compiled and eager code, but change FP8 numerics for dense too and need a quality run. After Step 3, not now.

## Why depth 24 matters for FP8

Matmul work grows with tokens x in x out; quantization work with tokens x (in + out). The payoff tracks in x out / (in + out):

| Layer | d16 | d24 |
|---|---|---|
| Expert (shared or routed) | 683 | 1,024 |
| Dense MLP | 819 | 1,229 |

Scaling the d16 measurement, FP8 experts might save 4-6% of the MoE step at d24, against about 1% at d16. Rough, built on the heuristic of gap 2; B5 and B6 measure it. This assumes the iso-FLOP design carries over: finer experts (more, smaller, top-k > 1) would narrow them and weaken FP8.

## Session C (after Step 3; about 2 h, about $9; cap $12)

Session B left four things open. Each of the five changes was timed alone, and `fused` and `router_shared` replace the same function, so the combination was never measured. The FP8 scope result at depth 16 (shared expert only beating FP8 everywhere, with `lm_head` costing 36 ms) came from single processes. And depth 24 ran at 131,072 tokens per step, a quarter of the depth-16 batch. That inflated MoE's costs that scale with parameters rather than tokens (optimizer +151 ms, expert weight casts +58 ms, expert gradient accumulation +50 ms). Peak memory wasn't recorded, so whether a larger micro-batch fits at depth 24 is unknown.

New in the bench: `stack` = fused + top1max + router_shared. It always runs with the compiled weight cache here; with an FP8 shared expert the router keeps its own matmul, because the merged matmul needs BF16 weights. Also new: `--tokens-per-step`, a device-batch override that shows in file names, peak memory in every step file, `--part=stack-steps`, and `--candidates` for the determinism part.

| Order | Command (`python -m scripts.moe_speed_bench ...`) | What it does | Minutes |
|---|---|---|---|
| S1 | `--part=rounding` | Rounding and fp32 accuracy checks, now including `stack` | 2 |
| S2 | `--part=determinism --candidates=stack_cache-compiled` | Survey, cost, 3 deterministic steps and the 50-step fast path for the stack with the compiled cache | 25 |
| S3 | `--part=stack-steps` | Depth 16, 2 processes each: dense, pinned, exact, stack (BF16, profiled); dense FP8, stack with FP8 everywhere, stack with FP8 on the shared expert only | 35 |
| S4 | `--part=stack-steps --depth=24 --tokens-per-step=524288` | The same at depth 24 with 32 micro-steps of 8 sequences (no pinned) | 50 |
| S5 | `--part=stack-steps --depth=24 --tokens-per-step=524288 --device-batch-size=16 --reps=1 --short` | Dense and stack at micro-batch 16 (16 micro-steps). Out of memory is recorded, not fatal | 10 |
| S6 | `python dev/moe_trace_breakdown.py` on S3's dense and stack traces, and S4's with `--n-embd 1536` | Where the remaining time goes | 0 |

**Rules for session C** (fixed 2026-12-21, before any session C result):

1. **The stack is adoptable** (for a future pin or an upstream change) if it passes rule C1 (rounding check, at most 1.10x the pinned code's fp32 error, and at least 1% of the pinned step saved beyond the larger spread at depth 16) and rule C2 (the fast path, or bit-identity under deterministic training). The pieces were each ruled on in B and are not ruled on again.
2. **FP8 scope for MoE:** at each depth, FP8 on the shared expert only is recommended if its step beats FP8 everywhere by more than the larger of their two spreads; otherwise FP8 everywhere.
3. **Depth 24 at the training batch** has no pass or fail. Report MoE / dense for BF16, and for MoE's better FP8 scope against dense with FP8 everywhere. Compare with the estimate made from B's breakdown before this session: about 1.23x for exact without the cache, about 1.18x with it (the stack was not estimated).
4. **Micro-batch 16 at depth 24** has no pass or fail: report whether it fits (peak memory) and MoE / dense.

## GQA probe for Step 4 (about 35 min, about $2.60; cap $5)

Question: with fewer key/value heads (grouped-query attention), does the stack fit at micro-batch 16 at depth 24, and how much does GQA speed up dense and MoE? At micro-batch 16 the stack ran out of memory by little (77.2 GiB allocated, 196 MiB more asked). Fewer K/V heads shrink the K and V projections and their saved activations (about 3 GiB at 4 of 12 heads, by my estimate). Fitting would halve the micro-steps, and with them the gradient bookkeeping, MoE's largest overhead at depth 24. `base_train` hard-codes one K/V head per head, so using GQA in a study run would need a code change and a new pin; this probe uses the bench only (`--kv-heads`, new).

| Order | Command (`python -m scripts.moe_speed_bench --part=stack-steps --depth=24 --tokens-per-step=524288 --short --reps=1 --no-profile ...`) | What it answers |
|---|---|---|
| G1 | `--kv-heads=4 --device-batch-size=16` | Does the stack fit at micro-batch 16 with 4 K/V heads? Peak memory and speed for dense and stack |
| G2 | `--kv-heads=2 --device-batch-size=16` | The same with 2 K/V heads |
| G3 | `--kv-heads=2` | Micro-batch 8: the speed effect of GQA on its own, against session C's full-head runs |

No pass or fail: it informs the Step 4 design (GQA in both arms, and which micro-batch), which is the user's decision. GQA's effect on loss is not measured here.

## Status

| Item | State |
|---|---|
| A1, A2: configs, depth, repeats, dense profiles | Done, `d8adb6c` |
| A7, A5: candidates, fp32 accuracy check | Done, `29e95f8` |
| A6: determinism and fast-path check | Done, `8ea5c77` |
| A3: FP8 per layer type | Done, `5ac3ed6` |
| A4: FP8 experts prototype and benchmark | Done, `697553d` |
| A8: steps part, trace idle gaps and differences | Done, `c2385ca` |
| B, attempt 1 (2026-12-20, 23:26-23:43 UTC) | Stopped in B1 after 16.6 min ($1.22): `expert_loop` ran out of memory. The part ended at the first failure and its report is written only at the end, so five finished candidates' results were lost; worker output was hidden. Measured before the crash: determinism costs the pinned step 24% (2,080 to 2,585 ms), and the pinned code repeats bit for bit over 3 deterministic steps. The rerun of the failing step alone took 51 s ($0.06) |
| Bench fixes after attempt 1 | `expert_loop` dropped. Every worker writes `logs/<name>.log`, and a failure prints its last lines. A failed item is recorded in the report and the part goes on. Reports are rewritten after every item |
| B, attempt 2 (2026-12-21, about 00:58-03:13 UTC) | Done; session B cost $11.15 in total. All five changes pass rules C1 and C2. Rule C3 is not met: the FP8 expert block is slower than BF16 at both depths. Depth 24 ran at 131,072 tokens per step, which inflates MoE's per-step costs. Headlines in MOE_LOG (Speed study) |
| Session C bench changes | Done, `6331724`. Tested on CPU only |
| Session C (2026-12-21, 21:57-23:37 UTC) | Done, $7.29. Rule 1: the stack is adoptable (4.7% faster than the pinned code; rounding, accuracy and fast path pass). Rule 2: FP8 on the shared expert only at depth 16 (by 4.6 ms beyond the spread), FP8 everywhere at depth 24. Rule 3: depth 24 at the training batch, MoE/dense 1.222x exact (estimate 1.23x) and 1.164x stack. Rule 4: the stack does not fit at micro-batch 16. Results in dev/MOE_SPEED.md |

Everything in A was tested on CPU only, where FP8 matmuls are emulated and timings mean nothing. B is the first real measurement.
