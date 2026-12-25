# MoE Study Log

Working log for a study of when a Mixture of Experts model pays off in wall-clock training time at small scale: depth 16 on one H100, built on upstream's `moe3` branch. The design and the decision rules are in the proposal; "Section N" refers to it. All times are UTC. History runs oldest first.

Contents: Status, Setup, Results, Open items and known limits, History, Speed study, Corrections.

## Status

| | |
|---|---|
| Current step | **Step 4 pin work (one GPU), from 19:20, 2026-12-24:** the pin's settings (user agreed with FINAL.md). Session 1 done 19:30 (micro-batch 16 at depth 24 needs about 6-7 GiB more; heldout_eval works). Session 2 done 19:43 (micro-batch 16 fits with an activation memory budget). Session 3 (timing) done 20:52. Session 4 done 21:42 (the pin qualifies under C2 at depths 16 and 24). Micro-batch 16 options at `f5ceb61`; 5a done (the recompute alone runs out of memory; the budget fits). 5b done 22:25: the budget fails the rounding check (C2). 5c stopped. Expandable segments were never on (torch 2.9.1 reads only `PYTORCH_CUDA_ALLOC_CONF`); with them the recompute fits at micro-batch 16 (session 7). Session 8 done 00:59 (micro-batch 16 with the recompute, -4.0%, qualifies). Allocator fix `659a84b`; base_train smoke run at depth 24 micro-batch 16 fits (72.73 GiB). 4b/4c commands agreed 2026-12-25 (PROPOSAL updated). Full test suite at `659a84b` done 07:42: GPU hidden all pass; GPU visible 4 failures, all from the test setup (entry 07:42). **Pin frozen 09:50: tag `step4-pin` = `step4-partb` `100bcd4`** (code as `659a84b`; full suite passes with and without a GPU visible). GPU idle. Next: 4b on the 8-GPU pod (rate to confirm). Step 4a done 17:39 (`FINAL.md`; $226.73 over 121 trials; neither depth-16 run confirmed). 4b/4c on 8 H100s after the pin. Step 3 closed ($70.68) |
| Code commit | `997dc75` for Step 3 (adds `--moe-layers`; default unchanged). Steps 1-2 and the repeats ran on `e451268`. Step 4a: `moe-tune` from `8fd932c`; stop raised in `1cba9ce`; Stage 2c scaffold and stop $230 in `50815e2` (tag `step4a-2c-base`); Stage 2 cap 20, Stage 2c 40 on the whole MoE layer in `c6f9d52` (tag `step4a-2c-base2`); equal-time keep rule and `moe.py` seams in `f003824` (tag `step4a-2c-base3`); stop $250 in `3796182` (tag `step4a-2c-base4`); tests pass with or without a GPU in `bd73e92` (tag `step4a-2c-base5`); Stage 2 equal-step keep rule in `8866616` (tag `step4a-2c-base6`, on top of `s2_g1`); stop $265, Stage 2c to $230 in `518c874` (tag `step4a-2c-base7`, on top of `3b9e9ff`); Stage 3 code-variant cap 3 in `f48fc7b` (tag `step4a-2c-base8`, on top of `a4433bf`) (MoE-only settings, defaults reproduce the pin), in its own worktree; this checkout stays on `997dc75` |
| Approved | Steps 0-2 plus D1T, cap $265 (done). M4b, LTb and M4b's expert check, about $74, plus about $2 for the M4b checkpoint check; stop and ask if heading past $80. Rounding check, $2 (done). Speed bench session B, about $14; stop and ask if heading past $18 (done, $11.15). Step 3 (MID8, LAST8), about $71; stop and ask if heading past $80 (done, $70.68; closed, no third run). LAST8 checkpoint probe, about $0.50. Speed session C, about $9; stop and ask if heading past $12 (done, $7.29). Speed session E (Muon stacked storage, during Step 4a pause 2, 2026-12-23), about $4.50 (done, $4.03). LAST8 layer-15 token check, $0.50 (done, $0.03). Step 4 (2026-12-21): 4a MoE tuning, about $150, stop at $170 (enforced by the runner), stop raised to $210, then to $230 with Stage 2c (controlled `moe.py` variants, at most 12 trials), both on 2026-12-22; Stage 2 capped at 20 and Stage 2c raised to 40 and widened to the MoE layer's activation, normalization and init, no review step, paper reading in Stage 1 only, equal-time keep rule (2026-12-22, same $230 stop); stop $250 for the 12 Stage 1 reruns (2026-12-22); Stage 2c extended to its ideas' end, 40 trials or $230, and stop $265 (2026-12-23); the speed stack adopted for Step 4, merged after 4a; 4b and 4c not yet priced |
| GPU-hours used | Steps 0-2: ~46.5 ($204 of the $265 cap). Speed study: 9.42 ($41.36; session C 1.66, $7.29; GQA probe 0.32, $1.41; session D 2.99, $13.13; session E 0.92, $4.03). M4b and its expert check 8.56, LTb 8.25, M4b checkpoint check 0.08: 16.89 ($74.13 of about $76). Step 3: middle-8 check and its expert check 0.09, MID8 and its expert check 8.02, LAST8 and its expert check 7.99: 16.10 ($70.68 of about $71). LAST8 checkpoint probe 0.08 ($0.33 of about $0.50). LAST8 layer-15 token check 0.01 ($0.03). Step 4a: paused 03:05 after 3 of 12 reruns, runner's spend $89.73 after 52 trials; second pause for tests on CPU and GPU and Muon stacked storage (user); stop $250 |

GPU-hours count run time only, not idle pod time, at $4.39 per hour. Steps 0-2 are made up of:

| Item | GPU-hours |
|---|---|
| Step 0: invalid SDPA run 0.38, profile 0.09, checks 0.63, pre-D1 test 0.20 | 1.29 |
| Step 1 runs: D1, M1, D2, M2 | 12.08 |
| D1T | 2.17 |
| Step 2 runs: D1b, M1b, M4, DT, LT | 29.43 |
| Expert checks (M1, M2, M4) 0.03, CORE 1.34, FP8 timing 0.17 | 1.54 |
| **Total** | **46.5** |

The validity audit's short GPU use was not timed and is not included.

## Setup

| | |
|---|---|
| Code | `moe3` (`3a76bb9`) + tokenizer fix (`f7e6255`, from upstream `2ce972a`) + Step 0 options (`b484558`) + GPU profile (`e451268`). Step 3: + `--moe-layers` (`997dc75`) |
| Branch | `small-scale-moe` on `aman-chauhan/nanochat` |
| Hardware | RunPod, 1x H100 SXM |
| Rate | $4.39 per hour |
| Image | PyTorch 2.9.1, CUDA 12.8.1, Ubuntu 24.04 |
| Python | `uv sync --extra gpu`: torch 2.9.1+cu128 |
| Storage | Network volume at `/workspace` (~350 GB): home directory, repo, data and checkpoints |
| Data | 300 ClimbMix training shards (`shard_00000`-`shard_00299`, about 13.4B tokens) and the validation shard `shard_06542`, all downloaded before any training |
| Weights & Biases | Not used: set `WANDB_MODE=disabled` before every training command |

**Models**

| | Dense | MoE | Larger dense (LT) |
|---|---|---|---|
| Depth / width | 16 / 1024 | 16 / 1024 | 20 / 1280 |
| MLP | 4096 wide | 2048 shared + 8 routed experts of 2048, top-1, in all 16 layers | 5120 wide |
| Compute per token | 1.585 GFLOPs | 1.586 GFLOPs | 2.886 GFLOPs |
| Tokens per step | 524,288 | 524,288 | 1,048,576 |

**Flags**

- All runs: `--eval-every=1000 --save-every=2000 --core-metric-every=-1 --sample-every=-1`
- Depth 16: `--depth=16 --device-batch-size=32 --total-batch-size=524288`; MoE adds `--num-experts=8 --top-k=1`
- LT: `--depth=20 --device-batch-size=16 --total-batch-size=1048576`
- Step 3: M4's flags plus `--moe-layers=4:12` (MID8) or `--moe-last-n=8` (LAST8)
- BF16 and Flash Attention 3 for every run. `--fp8` was used only in the FP8 timing check and the speed study.

**Seeds**

- D1, M1, D2, M2, D1T, M4, DT, LT: default seed (42) and default data order (shards by name). Step-0 `val_bpb` is 3.171123 at depth 16 and 3.171300 at depth 20.
- D1b, M1b, M4b, LTb: `--seed=1 --data-seed=1`, which changes the initial weights and shuffles the 300 training shards. Step-0 `val_bpb` is 3.171513 at depth 16 and 3.171034 at depth 20. The validation shard never changes.

## Results

**Step 0: GPU checks**

| Model | ms per step | Slowdown | Peak memory (GiB) | Expert imbalance |
|---|---|---|---|---|
| Dense, depth 16 | 1798 | 1.00 | 47.1 | n/a |
| MoE, all 16 layers | 2080 | 1.16 | 57.4 | 0.058 (step 300) |
| MoE, last 4 layers | 1873 | 1.04 | 49.7 | 0.192 (step 0) |
| MoE, last 8 layers | 1950 | 1.08 | 52.3 | 0.218 (step 0) |
| Larger dense, depth 20 | 6501 | n/a | 40.7 | n/a |

**Training runs**

Every finished run: one epoch, no resume, no crash, FA3 on, final `val_bpb` is the run's minimum, only the final checkpoint kept (M4b's steps 4,000 and 6,000 were also kept until 2026-12-23).

| Run | Model | Seed | Steps | Tokens | Training time (min) | Training time (h) | Final `val_bpb` | GPU-hours | Peak (GiB) | Last expert imbalance |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | Dense | 42 | 3,584 | 1.88B | 105.99 | 1.77 | 0.799244 | 1.89 | 47.1 | n/a |
| M1 | MoE | 42 | 3,584 | 1.88B | 122.14 | 2.04 | 0.784864 | 2.17 | 57.4 | 0.050 (3,500) |
| D2 | Dense | 42 | 7,168 | 3.76B | 211.53 | 3.53 | 0.773089 | 3.72 | 47.1 | n/a |
| M2 | MoE | 42 | 7,168 | 3.76B | 244.41 | 4.07 | 0.755992 | 4.30 | 57.4 | 0.053 (7,100) |
| D1T (added after seeing M1, not in the original plan) | Dense | 42 | 4,128 | 2.16B | 121.96 | 2.03 | 0.793049 | 2.17 | 47.1 | n/a |
| D1b | Dense | 1 | 3,584 | 1.88B | 105.94 | 1.77 | 0.798469 | 1.88 | 47.1 | n/a |
| M1b | MoE | 1 | 3,584 | 1.88B | 122.93 | 2.05 | 0.785239 | 2.18 | 57.4 | 0.062 (3,500) |
| M4 | MoE | 42 | 14,336 | 7.52B | 491.82 | 8.20 | 0.735353 | 8.58 | 57.4 | 0.064 (14,300) |
| DT | Dense | 42 | 16,651 | 8.73B | 490.10 | 8.17 | 0.751209 | 8.53 | 47.1 | n/a |
| LT | Dense, depth 20 | 42 | 4,550 | 4.77B | 483.10 | 8.05 | 0.741725 | 8.26 | 40.7 | n/a |
| M4b | MoE | 1 | 14,336 | 7.52B | 489.89 | 8.16 | 0.735640 | 8.55 | 57.4 | 0.056 (14,300) |
| LTb | Dense, depth 20 | 1 | 4,550 | 4.77B | 482.19 | 8.04 | 0.742129 | 8.25 | 40.7 | n/a |
| MID8 | MoE, layers 4-11 | 42 | 14,336 | 7.52B | 458.53 | 7.64 | 0.742340 | 8.01 | 52.3 | 0.030 (14,300) |
| LAST8 | MoE, layers 8-15 | 42 | 14,336 | 7.52B | 456.81 | 7.61 | 0.741053 | 7.98 | 52.3 | 0.035 (14,300) |

MoE slowdown in full runs (median ms per step after step 10): M1 / D1 1.15x, M2 / D2 1.15x, M4 / DT 1.16x.

**Comparisons** (margin = dense `val_bpb` - MoE `val_bpb`, so positive means MoE is better; "clearly better" needs at least 0.002)

| Comparison | Margin | Verdict |
|---|---|---|
| M1 vs D1, equal tokens (1x) | 0.0144 | Clearly better |
| M1b vs D1b, equal tokens (1x, seed 1) | 0.0132 | Clearly better. Average of the 1x pairs: 0.0138 |
| M2 vs D2, equal tokens (2x) | 0.0171 | Clearly better. This is the result the Step 1 rule uses |
| M1 vs D1T, equal time | 0.0082 | Clearly better at M1's training time. Added after seeing M1. D1T trained 0.1% less time |
| M4 vs DT, equal time | 0.0159 | Clearly better at M4's training time. The primary comparison. DT trained 0.35% less time |
| M4 vs LT, equal time | 0.0064 | Clearly better at M4's training time. LT trained 1.8% less time |
| M4b vs LTb, equal time (seed 1) | 0.0065 | Clearly better at M4b's training time. LTb trained 1.6% less time |
| M4 vs LT, average of two seeds | 0.0064 | **"M4 beats LT" stands** (rule fixed 04:27, 2026-12-20). The margin moved by 0.0001 between seeds |
| MID8 vs M4, equal tokens | -0.0070 | **MID8 does not beat M4**: it is 0.0070 worse (margin = M4 - MID8 here, positive would favour MID8) |
| MID8 vs dense(T), equal time | 0.0106 | Clearly better than the interpolated dense curve at MID8's 458.53 min (dense(T) = 0.752943, inside the D2-DT bracket). **Promising only** (Section 7): no dense run was trained for this time |
| LAST8 vs M4, equal tokens | -0.0057 | **LAST8 does not beat M4**: it is 0.0057 worse (margin = M4 - LAST8) |
| LAST8 vs dense(T), equal time | 0.0120 | Clearly better than the interpolated dense curve at LAST8's 456.81 min (dense(T) = 0.753041, inside the D2-DT bracket). **Promising only** (Section 7) |
| MID8 vs LAST8, equal tokens | 0.0013 | LAST8 is 0.0013 better, under 0.002: **placement made no measurable difference** |
| M4b vs DT (extra, not a decision) | 0.0156 | Above the threshold, but DT has no repeat, so DT's verdict stays as it is |

**CORE** (too noisy to decide anything: seven identical upstream runs spanned 0.0165): M4 0.2365, DT 0.2324, LT 0.2211.

**Step 2 gate (02:34, 2026-12-20)**

- Both margins at M4's training time are above the 0.002 threshold, which was set before training and kept after the 1x repeat pair.
- **Section 7: M4 beats both DT and LT, so the action is "Go to Step 3".** This also meets the proposal's definition of "MoE works" at depth 16, provisional until Step 4.
- The learning gain G is above 1.16x at this length (DT / M4 tokens, 16,651 / 14,336).
- User's decision so far: speed bench first, then repeats of M4 and LT with seed 1. **Step 3 is not approved.** The repeat confirmed "M4 beats LT": average margin 0.0064 over two seeds, under the rule in the 04:27, 2026-12-20 history entry.

Limits of the gate result:

- One pair per comparison at this length. The only noise estimate is at 1x (the gap moved by 0.0012). M4b and LTb add a 4x noise sample for M4 vs LT (the margin moved by 0.0001); DT has no repeat.
- LT trained 1.8% less time than M4. Estimated effect: log2(491.82 / 483.10) x 0.0180 per doubling (dense, D2 to DT) = about 0.0005. Upper bound, from LT's rate of improvement over its last 550 steps: 0.0016. Both are estimates, and both are below the 0.0064 margin.
- M4 had three slow steps: 6,048, 6,056 and 6,071 took 6.3, 12.8 and 12.0 s against a median of 2.05 s. They added about 25 s (0.09%) to its training time, which also set DT's and LT's lengths, so those runs got slightly more time, not less. Likely cause: data loading. Step 6,048 is the last step logged on shard 70 (row group 81) and 6,049, also slow at 2.5 s, is the first on shard 71; 6,056 and 6,071 are at row groups 7 and 21 of shard 71. DT later read the same part of shard 71 with no step above 1.78 s, which points to a passing storage delay, not the data itself. Not proven.
- Weight decay, upstream tuning and FP8: see Known limits.
- Expert check on M4: 0 FAIL, 5 WARN.

## Open items and known limits

**Open items**

- [x] LTb, and the decision rule for M4 vs LT: "M4 beats LT" stands
- [x] When M4b's layer 1 expert 1 died: between steps 4,000 and 6,000 (checkpoints 4,000 and 6,000 deleted 2026-12-23 at the user's request; 14,336 kept)
- [x] User's decision after M4b's expert check FAIL: keep M4b as it is and run LTb
- [x] User's decision on Step 3: middle 8 and last 8 (2026-12-21)
- [x] Possible third Step 3 run: the fixed rule named last 4; the user declined (2026-12-21). Step 3 closed at $70.68
- [x] LAST8 checkpoint probe: experts 1 and 6 of layer 15 were both dead by step 2,000; the two trade one block of about a quarter of the tokens. Intermediate checkpoints deleted
- [x] Step 3: MID8 and LAST8, their expert checks, then the rules: both lose to M4, tie with each other (entry "Step 3 done, rules applied")
- [x] Speed session C (moe-speed, `bba54e2`): done 2026-12-21, $7.29. The stack qualifies (C1, C2); FP8 scope shared-only at depth 16, everywhere at depth 24; depth 24 at the training batch 1.164x (stack, BF16)
- [x] Step 4a: MoE tuning in `/workspace/nanochat-tune`, run by a second session: done 2026-12-24, `FINAL.md` recommends the pin's settings ($226.73)
- [x] Stage 2c draft: approved by the user with a $230 stop (2026-12-22); built and integrated as `50815e2`
- [x] ~~Review of any Stage 2c variant before Stage 3~~: dropped 2026-12-22 by the user (no go-aheads); this session reviews kept variants as they come and reports them; adoption is decided after `FINAL.md`
- [ ] Step 4b: 8-GPU setup check
- [ ] Step 4c: the BF16 equal-time pair at speedrun length on 8 H100s
- [x] `tests/test_moe_tune.py` golden checksums re-recorded on the pod in `50815e2` (997dc75 gives the same values here)
- [x] Stack adoption: **adopted for Step 4** (user, 2026-12-22), merged after Step 4a ends, with the kept variants; new Step 4 pin, rounding check and a depth-16 timing first, then 4b. Its top1max, router_shared and fused dispatch exist only in `scripts/moe_speed_bench.py` and must be ported into `moe.py`'s protected blocks
- [x] Fix `test_every_parameter_trains` on GPU machines (done on `step4-stack` 2026-12-22; passes with the GPU visible, session D and `cae9d67`) (was to follow Step 2; `tests/` is under the pin). **Approved 2026-12-22: goes into the Step 4 pin commit with the stack merge** (test-only: force SDPA in the test, no optimizer compile). On `997dc75` it has 4 cases, all failing on the pod for the same reason; all 22 tests in `tests/test_step0.py` pass with the GPU hidden and setuptools added for the run
- [ ] Exact resume: save the packing buffer in checkpoints (after the study)
- [x] Section 9's wording in the proposal: back to "beyond normal rounding" (see Corrections)
- [x] Download 300 shards and retrain the tokenizer
- [x] Rerun `scripts/step0_check.py` with Flash Attention 3 and fill the Step 0 table
- [x] Write and run the GPU profile (measurement only)
- [x] Re-cost Steps 1-2 from measured step times and the pod rate
- [x] User's go-ahead for Step 1
- [x] Freeze the code commit before D1 (`e451268`)

**Known limits**

- **Noise.** One repeat pair gives one sample of the noise, so a margin just above 0.002 is weak evidence.
- **Duplicate documents.** Share of validation characters in documents that also appear whole in training: 0.05% at 1x, 0.09% at 2x, 0.16% at 4x, 0.18% for DT. Small, but it grows with run length. If M4 vs DT or LT is close, rescore without those documents. Measured for default data order only, and for DT on its first 192 shards (it read 196).
- **Weight decay ignores run length.** By the repository's own scaling logic, M4 gets about 2.7x too much, DT about 3.5-4.3x (estimated for a 5-6.5x run; DT ended at 4.6x), and LT about the right amount. This could favor LT over M4, and M4 slightly over DT. Revisit if either result is close.
- **Upstream tuning.** The MoE settings were swept upstream at depth 16, so they may be better tuned for this size than the dense ones. LT is not proven to be the best dense model for this time. Disclose.
- **BF16 only.** All learning results are BF16. With `--fp8` the slowdown rises from 1.16x to 1.24x, and no FP8 model was trained to length.
- **Host changes.** Run lengths for DT and LT depend on step time. If the pod moves to another machine, re-measure dense and MoE step times first.
- **Upstream figures** (1.1x compute efficiency, 1.3-1.6x slowdown) come only from the `moe3` commit message.
- Aux-loss-free balancing hides dead experts: load stays normal while the gate goes to zero. M4b lost layer 1's expert 1 at 4x with no visible cost to val_bpb. **2 of 4 MoE runs at 4x lost experts, both in an edge layer:** M4b layer 1 (expert 1, died between steps 4,000 and 6,000) and LAST8 layer 15 (experts 1 and 6, both already dead at step 2,000, the first kept checkpoint). M4 and MID8 lost none. In both runs the dead experts keep a normal share of tokens and give them no routed output. In LAST8 the block (26% of tokens in 32 validation sequences) is mostly function words and commas, splits most of them about evenly with the live experts, never takes `.` or newlines, sits at the same positions as the rest, and has a higher loss on the final output (2.705 against 2.479 nats; not separated from the token mix). See entry "Which tokens LAST8's dead experts get". A fix (for example router weight decay) would need a new pin, so it's out of scope for this study.

## History

Oldest first. Each time is when the entry was recorded; run start and end times are in the text.

### 2026-12-16 (time not recorded): Design

Question: at what training length, if any, does MoE's learning gain (G, dense tokens needed to match MoE's `val_bpb`) exceed its slowdown (S, step-time ratio)? Compute per token is matched (1.585 vs 1.586 GFLOPs), so MoE wins on time exactly when G > S.

- **Equal time, not equal tokens, decides.** If MoE wins at 4x, its gain lies beyond a 4x dense run and could only be extrapolated. A dense model given M4's training time (DT, about 5-6.5x) tests G > S directly.
- **A larger dense model given the same time (LT)** checks that MoE is a good use of the time, not just better than an over-trained depth-16 model.
- **Margins:** "clearly better" is at least 0.002 `val_bpb`, raised if the repeat pair shows more noise. Closer results are repeated once, then called a tie.
- **No tuning in Steps 0-2,** and none of MoE alone. All rules were fixed before any GPU run.
- Prior work: Krajewski et al. (2024) found MoE needs longer training to compete, but measured compute, mostly at 16-66B tokens with 64x expansion. This study measures wall-clock time at 2-12B tokens.

### 2026-12-16 (time not recorded): Step 0 code, tested on CPU

Added to `moe3` plus the tokenizer fix:

- `--seed`: weight initialization seed (default 42, as before).
- `--data-seed`: shuffles the training shards only. The validation shard is the last file and never moves. Resuming with a different data seed is rejected, because the saved data position indexes the shuffled list.
- `--moe-last-n`: MoE only in the last N layers (default -1, all layers).
- MoE load imbalance printed to the console every 100 steps, not only to Weights & Biases.
- `scripts/step0_check.py`: records the environment, runs the short checks and prints a summary. Picks depth 20 or 22 for the larger dense model from the measured slowdown.
- `tests/test_step0.py`: 16 tests. Full suite: 29 passed, 10 skipped (need Flash Attention 3 on a GPU).

CPU results (tiny models, synthetic text; nothing here says anything about quality or GPU speed):

- Default options match the original code exactly: dense with compilation off, MoE with compilation on.
- Compiled dense runs on CPU differ slightly from run to run in the original code too (`val_bpb` within about 1e-6). The GPU noise floor still has to be measured.
- Partial MoE keeps compute per token within 0.1% of dense, and every parameter trains.
- Resume works with shuffled data and partial MoE. Partial-MoE checkpoints load, evaluate and generate.

Findings:

- **Compile limit.** The Muon step compiles once per matrix shape. Partial MoE has 8 shapes, exactly PyTorch's default limit, and lowering the limit to 7 reproduced the crash. The patch raises it to 16.
- **Balance needs more than 100 steps.** It is read every 100 steps, so a 100-step check reports only step 0. The MoE check runs 301 steps.
- **Weight decay ignores run length.** It is set from model size only. By the repository's own scaling logic, M4 gets about 2.7x too much, DT about 3.5-4.3x, and LT about the right amount. Kept as is and disclosed; revisit if M4 vs DT or M4 vs LT is close.
- **Upstream figures are unconfirmed.** The 1.1x compute-efficiency gain and 1.3-1.6x slowdown come only from the `moe3` commit message. D1 and M1 are the first attempt to reproduce them.

### 2026-12-17 (time not recorded): Infrastructure

- Study branch `small-scale-moe` on the fork, with the Step 0 patch as `b484558`.
- RunPod pod with one H100 and a network volume at `/workspace`. `HOME` points to `/workspace/home`, so tools, logins, the Python environment, data and checkpoints survive pod deletion; only the container disk is lost.
- OpenSSH ignores `HOME` and reads `/root/.ssh`, so git pushes use a repo-scoped deploy key through `core.sshCommand` in the global git config.

### 2026-12-18 01:48: Data

- 300 training shards (`shard_00000`-`shard_00299`) and the validation shard (`shard_06542`) are in `~/.cache/nanochat/base_data_climbmix`. No other files.
- Tokenizer in `~/.cache/nanochat/tokenizer`: vocab 32,768, `token_bytes` length 32,768. Loads cleanly.
- Validation shard: 84,992 rows.
- Network volume: 33 GB used, 340 GB free.

### 2026-12-18 02:25: Step 0 checks stopped, GPU profile

**First `step0_check` run is invalid.** Flash Attention 3 did not load, so it fell back to SDPA, which is much slower with sliding windows.

- Cause: the pod sets `HF_HUB_ENABLE_HF_TRANSFER=1` without the `hf_transfer` package, so the kernel download failed. `nanochat/flash_attention.py` hides the error and training only prints a warning.
- Fix: downloaded once with `HF_HUB_ENABLE_HF_TRANSFER=0`. The kernel is now cached on the network volume and loads with the default environment. No code or package change.
- Stopped during the full MoE check, because the later checks would have used FA3 and mixed the two. Logs kept in `run_records/sdpa_fallback`.
- SDPA timings, not used: dense 3,159 ms per step, full MoE 3,451 ms (1.09x). Last MoE imbalance 0.179 at step 200.
- Before every run, check that the log says `Using Flash Attention 3`.

**GPU profile** (`scripts/step0_profile.py`, FA3, compiled, batch 32, 2 profiled steps). GPU kernel time in ms per step:

| Component | Dense | MoE | Difference |
|---|---|---|---|
| Attention | 496 | 488 | -8 |
| MLP or expert matmuls | 552 | 616 (281 shared, 336 routed) | +65 |
| Token sort and recombine | 0 | 114 | +114 |
| `lm_head` matmuls | 133 | 132 | -1 |
| Other (activations, norms, rotary, loss, router) | 513 | 575 | +62 |
| Optimizer | 18 | 54 | +37 |
| Total | 1,711 | 1,979 | +267 |
| of which forward / backward | 560 / 1,134 | 664 / 1,261 | +104 / +127 |

- Unprofiled step time, median of 20 steps: dense 1,786 ms, MoE 2,080 ms, so a slowdown of about 1.16x. Preliminary: `step0_check` gives the official number. It is below upstream's 1.3-1.6x.
- Sorting and recombining tokens is the largest single cost (about 43% of the extra kernel time), then expert matmuls, then other.
- "Other" holds kernels that `torch.compile` fused across components.

**Tests:** the 11 new ones pass. `test_every_parameter_trains` (3 cases) fails on this pod: with the GPU visible it calls FA3 on a CPU model, and with it hidden the CPU compiler needs `setuptools`, which is not installed. All pass with the GPU hidden and `setuptools` added temporarily.

### 2026-12-18 03:11: Step 0 check results (FA3 confirmed in all five logs)

Median ms per step after step 10, peak memory in GiB (from MiB / 1024), last expert imbalance. Depth 20 for the larger dense model, because the MoE slowdown is below 1.5x. Single run each. No OOM.

- MoE slowdown is 1.16x (all 16 layers), 1.04x (last 4), 1.08x (last 8). Below upstream's 1.3-1.6x, so the proposal's Step 1-2 budget (based on 1.3-1.6x) is conservative. To re-cost from measured times.
- Imbalance is from step 300 for full MoE but step 0 for the partial runs (read every 100 steps, and those runs end at 100), so the partial readings say nothing about trained balance.
- Gate after Step 0: waiting for the user's decision before Step 1.

### 2026-12-18 04:22: Pre-D1 test and re-cost

Short full-MoE run with the Step 1 settings, 40 steps, approved by the user. Covers paths `step0_check` skips. No code change needed.

- Validation, mid-run checkpoint, resume and `CORE` scoring all run on the GPU. `CORE` used 20 examples per task; its data is now downloaded.
- Resume restores the model exactly: `val_bpb` at step 20 is 1.869946 before and after. Step time is unchanged.
- Resume does not repeat the data exactly. It skips to the next row group, so later batches differ: `val_bpb` at step 40 was 1.716892 uninterrupted and 1.715952 resumed. Disclose any resumed run, since its pair no longer sees identical data.
- The first step after a resume includes compilation (~20 s instead of ~2 s) and counts in `Total training time`. Subtract the excess from any resumed run.
- Each validation takes roughly 75-80 s for MoE, about 4% extra at every 1,000 steps.
- Test checkpoints deleted.

Re-cost at $4.39 per hour, from measured step times plus 3-4% for validation:

| | GPU-hours | Cost |
|---|---|---|
| Step 1 | ~12 | ~$53 |
| Repeat pair | ~4 | ~$18 |
| Step 2, including the repeat pair | ~30 | ~$132 |
| Steps 0-2, including `CORE` | ~45 | ~$198 |

At a 1.16x slowdown DT is about 16,600 steps (4.6x), shorter than the proposal's 18,600-22,900. Data: about 13.4B usable tokens after cropping (44.7M per shard), enough for every run.

### 2026-12-18 04:29: Step 1 started

- Code frozen at `e451268`. Later commits change only `dev/MOE_LOG.md`.
- Runs use the Appendix A commands exactly. `WANDB_MODE=disabled` is set in the environment of each run, as in the pre-D1 test.
- Order: D1, M1, D2, M2, one at a time. Each one's FA3 line is checked before the next starts. Review after M2.

### 2026-12-18 06:23: D1 done

- D1: total training time 105.99 min (1.77 h), final `val_bpb` 0.799244 at step 3,584 (the run's minimum). Wall-clock 1.89 h including validation and saving (04:30 to 06:23 UTC). One epoch. Checkpoints: step 2,000 deleted, final kept.
- Validation trace: 3.171123 (step 0), 0.917299 (1,000), 0.857093 (2,000), 0.814522 (3,000), 0.799244 (3,584).

### 2026-12-18 06:52: Validity audit before M1

No bug found that invalidates D1 or blocks M1. No code change. Scripts and output in `run_records/audit`.

Checked and clean:

- Split: the validation shard is never trained on, by the models or the tokenizer. `token_bytes` is correct for all 32,768 tokens.
- Validation set: the same rows for every run, including LT at batch 16 (compared the first 640 rows), with no wrap-around.
- Data loader: GPU copies are synchronous, so reused buffers cannot be overwritten early.
- GPU expert path: matches a per-token reference exactly in the forward pass, with balanced and skewed routing. Compiled gradients differ by at most 0.2% (bf16 rounding).
- Causality: changing later tokens leaves earlier logits unchanged, for D1's checkpoint and a random-weight MoE.
- D1 step time is steady: 1,780 ms mean, no step above 1,900 ms (after step 10).

The limits found by the audit are under Known limits.

### 2026-12-18 09:08: M1 done

- M1: total training time 122.14 min (2.04 h), final `val_bpb` 0.784864 at step 3,584 (the run's minimum). Wall-clock 2.17 h (06:58 to 09:08 UTC). One epoch. Last expert imbalance 0.0504 (step 3,500).
- M1 vs D1 at 1x: margin 0.799244 - 0.784864 = 0.0144, clearly above 0.002 (about 7x the threshold). Under the rule, MoE is clearly better at 1x, but Step 1's action depends on 2x (M2 vs D2).
- Validation: M1 0.906869 (1,000), 0.843749 (2,000), 0.799910 (3,000), 0.784864 (3,584). D1 at the same steps: 0.917299, 0.857093, 0.814522, 0.799244.
- Speed: M1 median 2,044 ms per step vs D1 1,780 ms, a slowdown of 1.15x. Consistent with Step 0.
- Checkpoints: step 2,000 deleted, final kept.

### 2026-12-18 09:14: D2 started, M2 queued

- D2 started 09:11 UTC (7,168 steps, 3.76B tokens). M2 is queued in tmux `M2` and starts only if D2 exits with status 0; it waits on `run_records/logs/D2.status`.
- Expected: D2 about 3.6 h, M2 about 4.3 h. Total run time about 8 h.

### 2026-12-18 12:56: D2 done, M2 started

- D2: total training time 211.53 min (3.53 h), final `val_bpb` 0.773089 at step 7,168 (the run's minimum). Wall-clock about 3.72 h (09:11 to 12:54 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- Validation: 3.171123 (0), 0.918890 (1,000), 0.886401 (2,000), 0.861768 (3,000), 0.835090 (4,000), 0.811819 (5,000), 0.791032 (6,000), 0.774852 (7,000), 0.773089 (7,168).
- Checkpoints: 2,000, 4,000 and 6,000 deleted; final kept.
- M2 started 12:55 UTC from the queued wait; log shows step-1 FA3 and training underway.

### 2026-12-18 16:38: Upstream check (corrected 16:41)

- master (`92d63d4`, unchanged since 2026-07-03) is 58 commits past moe3's branch point `4e014d3`. None changes the architecture, hyperparameters, schedule or data pipeline.
- Training-related upstream commits: `a9d0a86` (optimizer classes merged; same math on one GPU), `e02b339` (AdamW math in fp32 for bf16 embeddings; affects dense and MoE alike) and `92d63d4` (FLOP estimate; reporting only).
- Our only needed fix, `2ce972a` (token_bytes from raw token bytes), is on this branch as the cherry-pick `f7e6255`.
- CPU test (reported, not re-run in this checkout): 30 steps of a depth-4 dense model gave identical weights in fp32 and losses within 1e-3 in bf16.
- No rebase.

### 2026-12-18 17:02: Policies: crashes and tests

Decided before any run crashed.

- Crashes. Resume is approximate upstream: the packing buffer isn't saved in checkpoints, so a resumed run sees slightly different data from its pair.
- If a short run (D1, M1, D2, M2, D1b, M1b) crashes, restart it from step 0 and ignore its checkpoints. This keeps each equal-token pair on identical data, and costs at most about 4 GPU-hours.
- If M4, DT or LT crashes, resume it from its last checkpoint with `--resume-from-step`. From Total training time, subtract the first resumed step's time minus the run's median step time, which removes the recompilation. Note the resume in the run's row.
- If a comparison involving a resumed run is too close to call, run its required repeat from step 0.
- Tests. `test_every_parameter_trains` fails on the pod for environment reasons: FA3 is selected for a model on the CPU, and compiling on the CPU needs setuptools, which isn't installed. It doesn't affect training. The test-only fix is to force SDPA in the test and run the optimizer without compiling. It waits until after Step 2, because `tests/` is under the code pin (`e451268`).

### 2026-12-18 17:08: D1T added

- D1T was added after seeing M1, not in the original plan. It is dense, depth 16, given M1's training time: steps 4,128 = M1 total training time (122.14 min) / (D1 total training time 105.99 min / 3,573 steps) + 11. The formula gives 4,128.4, so 4,128, the approved number.
- Command: `python -m scripts.base_train $D16 --num-iterations=4128 --run=D1T --model-tag=D1T`. Margin rule 0.002 and the short-run crash policy apply.
- Comparison: M1 vs D1T at equal time (D1T val_bpb minus M1 val_bpb).
- Queued in tmux `D1T` to start after M2 exits 0. It checks the pin and that the GPU is idle first, and it waits on `run_records/logs/M2.status`.
- The user approved D1T and raised the cap from $80 to $95 (Status updated 17:18 UTC).

### 2026-12-18 17:13: M2 done

- M2: total training time 244.41 min (4.07 h), final `val_bpb` 0.755992 at step 7,168 (the run's minimum). Wall-clock about 4.3 h (12:55 to 17:13 UTC). One epoch, no resume, no crash. Peak 58729.55 MiB (57.4 GiB). FA3 on. Last expert imbalance 0.0525 (step 7,100).
- Validation: 3.171123 (0), 0.908524 (1,000), 0.873241 (2,000), 0.847521 (3,000), 0.819404 (4,000), 0.794624 (5,000), 0.773454 (6,000), 0.757643 (7,000), 0.755992 (7,168).
- M2 vs D2 at 2x: margin 0.773089 - 0.755992 = 0.0171, above the 0.002 threshold, so MoE is clearly better at 2x. Under the Step 1 rule, this points to Step 2. Step 2 is not approved; asking the user before continuing.
- Speed: M2 median 2,042 ms per step vs D2 1,774 ms, a slowdown of about 1.15x. Consistent with M1.
- Checkpoints: 2,000, 4,000 and 6,000 deleted; final kept.

### 2026-12-18 17:24: Step 2 approved

- Step 1 gate: MoE is clearly better at 2x (margin 0.0171), so the Section 6 rule says continue. The user approved Step 2, with a cap of $265 for Steps 0-2. D1T's result will be recorded but does not change this plan.
- Order: D1T (running), D1b, M1b, then the noise and the updated "clearly better" margin (Section 4) recorded here, then M4, then the `DT_STEPS` and `LT_STEPS` calculation recorded here, then DT, LT, and CORE for M4, DT and LT. One job at a time. Stop at the Step 2 gate.
- LT uses depth 20, because the Step 0 slowdown (1.16x) is below 1.5x.
- D1b and M1b are queued in tmux with the Appendix A commands. Each starts only if the run before it exited 0 with FA3 on, the pin check prints nothing, FA3 loads and the GPU is idle. M4 is not queued, because the margin must be recorded first.
- The crash policy below applies.
- Added to the plan by the user after the M1 and M2 expert check: run the same check on M4 when it finishes, before DT starts, with the same thresholds. Stop only on a FAIL; report any WARN.

### 2026-12-18 19:25: D1T done

- D1T: total training time 121.96 min (2.03 h), final `val_bpb` 0.793049 at step 4,128 (the run's minimum). Wall-clock 2.17 h (17:13 to 19:23 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- Training time is 0.1% below M1's 122.14 min, inside the 5% limit.
- M1 vs D1T at equal time: margin 0.793049 - 0.784864 = 0.0082, above 0.002, so MoE is clearly better at M1's training time. Added after seeing M1; it does not change the Step 2 plan.
- Validation: 3.171123 (0), 0.918070 (1,000), 0.865733 (2,000), 0.823943 (3,000), 0.795080 (4,000), 0.793049 (4,128).
- Checkpoints: 2,000 and 4,000 deleted; final kept.

### 2026-12-18 19:25: Expert health check (M1, M2), reviewed 19:33

- Run before D1b at the user's request, with `run_records/expert_check/expert_check.py --tags M1 M2` on the final checkpoints. Measurement only; thresholds were fixed in the script before any result. 4,194,304 validation tokens per model.
- **M1: PASS.** 0 FAIL, 0 WARN.
  - Load CV, layer mean: validation 0.037, training sample 0.041. Worst layer 0.198 (layer 0).
  - Load per expert across all layers: 0.63x to 1.36x the mean.
  - Weakest expert contribution: 0.38x its layer's average. Routed / shared output: 0.17-0.89.
  - Bias flips (max layer) 11.8%. Near-ties (max layer) 12.1%.
  - Specialization (NMI above shuffled baseline): 0.452-0.757. Max expert weight cosine: 0.003.
- **M2: WARN.** 0 FAIL, 3 WARN.
  - Load CV, layer mean: validation 0.047, training sample 0.050. Worst layer 0.298 (layer 0).
  - Load per expert across all layers: 0.47x to 1.58x the mean.
  - Weakest expert contribution: 0.38x its layer's average. Routed / shared output: 0.10-0.92.
  - Bias flips (max layer) 15.5%. Near-ties (max layer) 16.9%.
  - Specialization (NMI above shuffled baseline): 0.469-0.737. Max expert weight cosine: 0.004.
  - WARN layer 0: least-used expert at 0.47x the mean load (warning level 0.5).
  - WARN layer 0: busiest expert at 1.58x the mean load (warning level 1.5).
  - WARN layer 15: routed output is 0.10x the shared expert's (0.097; warning level 0.10).
- Training-sample load CV against the last logged value: M1 0.041 vs 0.050, M2 0.050 vs 0.052. Both are close. The last five logged values range over 0.043-0.069 (M1) and 0.049-0.055 (M2).
- Both flagged layers moved the same way from M1 to M2: layer 0 CV 0.198 to 0.298, with the same experts busiest (1) and least used (2); layer 15 routed / shared 0.17 to 0.10, and layer 14 0.36 to 0.19. These are two runs of different length with the same seed, so a trend with length is suggested, not shown.
- Under the user's rule, any WARN stops the queue, so D1b was held.
- Reviewed by the user: no dead or non-contributing experts. Layer 0's imbalance is expected for MoE in the first layer; no tokens are dropped. Layer 15's routed output shrinking relative to the shared expert (0.17 to 0.10 from M1 to M2; layer 14: 0.36 to 0.19) is a finding, not a fault. Recorded before Step 3 as an expectation: if this holds in M4, MoE in the last layers may help least, which bears on the last-4 and last-8 placements.
- None of the warnings blocks the study. The user resumed the queue, and D1b started 19:31 UTC with FA3 on. The GPU was idle from 19:24 UTC.

### 2026-12-18 20:21: Planned after Step 2 (decided before M4)

- FP8 timing check. After Step 2's runs and before the Step 2 gate decision: time about 100 steps each of dense and MoE at depth 16 with the existing `--fp8` flag. This measures speed only, with no learning comparison and no code change. It tests whether FP8 explains upstream's larger slowdown, and it feeds into the gate decision.
- Reducing MoE overhead (Section 9 speed job). After the Step 2 gate, before Step 3. First, take a per-operation profile of all four parts, sorting and recombining, expert matmuls, other and the optimizer, with forward and backward separate. That includes how much time converting weights to bf16 takes. Then rank possible fixes by expected saving. Rules: bit-identical outputs and gradients, proven by a test against the current code; no custom kernels; any change to code that dense also runs applies to dense too, and both step times are re-measured; a new pin before any Step 3 run. The GPU budget is capped (amount to be set). Step 2's equal-time runs are repeated only if M4 did not beat DT or LT.
- The prototype (added 20:42 UTC) and the speed bench plan (added 22:04 UTC) are under Speed study.

### 2026-12-18 21:27: D1b done, M1b started

- D1b (seed 1, data seed 1): total training time 105.94 min (1.77 h), final `val_bpb` 0.798469 at step 3,584 (the run's minimum). Wall-clock 1.88 h (19:31 to 21:24 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- D1b is 0.0008 below D1 (0.799244), from the seed and data order alone.
- Validation: 3.171513 (0), 0.917168 (1,000), 0.856441 (2,000), 0.813822 (3,000), 0.798469 (3,584).
- Checkpoints: 2,000 deleted; final kept.
- M1b started 21:24 UTC with the same seed and data order. FA3 on.

### 2026-12-18 23:36: M1b done, noise and updated margin

- M1b (seed 1, data seed 1): total training time 122.93 min (2.05 h), final `val_bpb` 0.785239 at step 3,584 (the run's minimum). Wall-clock 2.18 h (21:24 to 23:35 UTC). One epoch, no resume, no crash. Peak 58729.55 MiB (57.4 GiB). FA3 on. Last expert imbalance 0.0618 (step 3,500).
- Noise (Section 4): the MoE-minus-dense gap was 0.01438 for M1 vs D1 and 0.01323 for M1b vs D1b, a change of 0.0012.
- **Updated "clearly better" margin: 0.002.** The change is smaller than 0.002, so the threshold is not raised. Recorded before M4 started.
- The average 1x margin is 0.0138, so MoE is clearly better at 1x in both pairs. Earlier verdicts (M2 vs D2 0.0171, M1 vs D1T 0.0082) stand.
- From the seed and data order alone, dense moved by 0.0008 and MoE by 0.0004. This is one repeat at 1x; noise at 4x may differ.
- Validation: 3.171513 (0), 0.907888 (1,000), 0.844223 (2,000), 0.800195 (3,000), 0.785239 (3,584).
- Checkpoints: 2,000 deleted; final kept.

### 2026-12-18 23:37: M4 started

- M4 started 23:36 UTC (14,336 steps, 7.5B tokens), after the updated margin was recorded and pushed. Pin clean, GPU idle, FA3 on.

### 2026-12-19 01:06: Data coverage for DT and LT (estimate, M4 running)

- On disk: 300 training shards (00000-00299, no gaps) and the validation shard, `shard_06542.parquet`.
- Tokens per shard: M2 used 84.1 shards for 3.758B tokens, so about 44.7M per shard after cropping. The 300 shards hold about 13.4B training tokens. File sizes in the unread shards match the read ones.
- Needs, using M4's projected training time of 494 min (from its first 2,457 steps):

| Run | Steps | Tokens | Tokens with 10% headroom | Shards with headroom |
|---|---|---|---|---|
| DT | ~16,710 | 8.76B | 9.64B | 216 of 300 |
| LT | ~4,570 | 4.79B | 5.27B | 118 of 300 |

- **No download is needed on this estimate.** Both runs stay within one epoch. DT is shorter than the proposal's 18,600-22,900 steps because the measured slowdown (about 1.16x) is below the assumed 1.3-1.6x.
- If shards were ever added (`shard_00300` onward), from reading the code: validation stays `shard_06542`, because it is always the last file by name. M4 and DT use the default data seed (-1), which reads shards in name order, so new shards come after 00299 and the order of the first 300 does not change. This does not hold with `--data-seed` 0 or higher (D1b, M1b): the shuffle depends on the number of shards.
- After M4, before DT: recompute DT's tokens from M4's measured training time, and download only missing shards if short. When DT starts, its step-0 `val_bpb` must equal D1's 3.171123 exactly; if not, stop and tell the user.

### 2026-12-19 08:12: M4 done, expert check, DT and LT lengths

- M4: total training time 491.82 min (8.20 h), final `val_bpb` 0.735353 at step 14,336 (the run's minimum). Wall-clock 8.58 h (23:36 to 08:11 UTC). One epoch, no resume, no crash. Peak 58729.55 MiB (57.4 GiB). FA3 on. Last expert imbalance 0.0635 (step 14,300).
- Logged imbalance ran higher mid-run than in M1 and M2, mostly 0.13-0.18 between steps 5,200 and 7,900, then fell as the learning rate decayed.
- Validation: 3.171123 (0), 0.908750 (1,000), 0.876057 (2,000), 0.863067 (3,000), 0.853955 (4,000), 0.846703 (5,000), 0.832019 (6,000), 0.818881 (7,000), 0.805920 (8,000), 0.793256 (9,000), 0.780263 (10,000), 0.767920 (11,000), 0.756354 (12,000), 0.745989 (13,000), 0.737481 (14,000), 0.735353 (14,336).
- Checkpoints: 2,000 to 14,000 deleted; final kept.

**Expert check on M4: WARN.** 0 FAIL, 5 WARN. Same script and thresholds as M1 and M2. The rule for M4 is to stop only on a FAIL, so the queue continues.

- Load CV, layer mean: validation 0.062, training sample 0.066 (last logged value 0.064). Load per expert across all layers: 0.40x to 1.86x the mean.
- Weakest expert contribution: 0.15x its layer's average. Routed / shared output: 0.07-0.96.
- Bias flips (max layer) 19.9%. Near-ties (max layer) 22.6%. Specialization 0.477-0.757. Max expert weight cosine 0.005.
- WARN layer 0: least-used expert at 0.40x the mean load.
- WARN layer 0: busiest expert at 1.86x the mean load.
- WARN layer 0: load CV 0.403.
- WARN layer 2: expert 4 contributes 0.15x the layer's average expert output. New as a warning; the layer's weakest was 0.38x in M1 and M2.
- WARN layer 15: routed output is 0.07x the shared expert's.

| | M1 | M2 | M4 |
|---|---|---|---|
| Layer 0 load CV | 0.198 | 0.298 | 0.403 |
| Layer 2 weakest contribution | 0.38 | 0.38 | 0.15 |
| Layer 14 routed / shared | 0.36 | 0.19 | 0.28 |
| Layer 15 routed / shared | 0.17 | 0.10 | 0.07 |

- The expectation recorded after M2 holds for layer 15, which keeps falling with run length. It does not hold cleanly for layer 14, which rose from M2 to M4. One seed per length.

**DT and LT lengths** (Appendix A, recorded before either run)

- `t_dense` = 211.53 min x 60 / 7,157 = 1.773341 s
- `DT_STEPS` = 491.82 x 60 / 1.773341 + 11 = 16,651.46, rounded down to **16,651**
- `LT_STEPS` = 491.82 x 60 / 6.501 + 11 = 4,550.18, rounded down to **4,550** (depth 20)
- Tokens: DT 8.73B (9.60B with 10% headroom, 215 of 300 shards), LT 4.77B (5.25B, 118 shards). About 13.4B are on disk, so no download is needed. All 300 training shards and `shard_06542` are present.
- Measured afterwards: DT read 196 shards and LT 107.

### 2026-12-19 08:15: DT started

- DT started 08:13 UTC (16,651 steps). Pin clean, GPU idle, FA3 on. Its step-0 `val_bpb` is 3.171123, exactly equal to D1's.

### 2026-12-19 16:50: DT done, LT started

- DT: total training time 490.10 min (8.17 h), final `val_bpb` 0.751209 at step 16,651 (the run's minimum). Wall-clock 8.53 h (08:13 to 16:45 UTC). One epoch, no resume, no crash. Peak 48188.53 MiB (47.1 GiB). FA3 on.
- Training time is 0.35% below M4's 491.82 min.
- **M4 vs DT at equal time: margin 0.751209 - 0.735353 = 0.0159, above 0.002, so MoE is clearly better.** One pair at this length; no repeat is required.
- Reporting G (Section 6): DT trained on 1.16x M4's tokens (16,651 / 14,336) and did not catch up, so G > 1.16x at this length.
- Validation: 3.171123 (0), 0.919417 (1,000), 0.889398 (2,000), 0.878351 (3,000), 0.871568 (4,000), 0.865763 (5,000), 0.858033 (6,000), 0.845891 (7,000), 0.834527 (8,000), 0.824523 (9,000), 0.814055 (10,000), 0.803430 (11,000), 0.792745 (12,000), 0.782454 (13,000), 0.772652 (14,000), 0.763526 (15,000), 0.755398 (16,000), 0.751209 (16,651).
- Checkpoints: 2,000 to 16,000 deleted; final kept.
- LT started 16:45 UTC (depth 20, 4,550 steps of 1,048,576 tokens). Pin clean, GPU idle, FA3 on. Step-0 `val_bpb` 3.171300; it differs from DT's because the model is a different size.

### 2026-12-20 01:03: LT done, CORE started

- LT (dense, depth 20): total training time 483.10 min (8.05 h), final `val_bpb` 0.741725 at step 4,550 (the run's minimum). 4.77B tokens. Wall-clock 8.26 h (16:45 to 01:01 UTC). One epoch, no resume, no crash. Peak 41661.89 MiB (40.7 GiB). FA3 on.
- **M4 vs LT at equal time: margin 0.741725 - 0.735353 = 0.0064, above 0.002, so MoE is clearly better.** One pair; no repeat is required.
- LT's training time is 1.8% below M4's 491.82 min, because its steps ran faster (about 6.38 s) than the Step 0 measurement that set its length (6.50 s). The gap is about 82 steps, worth about 0.0005 and at most 0.0016 (both estimates; see the limits of the Step 2 gate). Neither changes the verdict.
- Validation: 3.171300 (0), 0.862565 (1,000), 0.819619 (2,000), 0.781497 (3,000), 0.752263 (4,000), 0.741725 (4,550).
- Checkpoints: 2,000 and 4,000 deleted; final kept.
- CORE for M4, DT and LT started 01:01 UTC, one after the other.

### 2026-12-20 02:25: CORE done, FP8 timing check started

- CORE on the final checkpoints, all 22 tasks, 01:01 to 02:22 UTC (1.34 h):

| Run | CORE |
|---|---|
| M4 | 0.2365 |
| DT | 0.2324 |
| LT | 0.2211 |

- Not used for any decision (Section 4). Seven identical upstream runs spanned 0.0165 (0.2512 to 0.2677). M4 vs DT (0.0041) and M4 vs LT (0.0153) are both inside that span. CORE also ranks DT above LT, the reverse of `val_bpb`.
- FP8 timing check started 02:22 UTC: Step 0's timing flags plus `--fp8`, 100 steps each of dense, then MoE. Speed only. FA3 on.

### 2026-12-20 02:34: FP8 timing check done, Step 2 gate

Speed only; no learning comparison. Depth 16, 100 steps each, median over steps after 10, the same method as Step 0. 02:22 to 02:32 UTC. FA3 on. Checkpoints deleted.

| | BF16 (Step 0) ms | FP8 ms | FP8 saves | FP8 peak (GiB) |
|---|---|---|---|---|
| Dense | 1798 | 1658 | 7.8% | 47.9 |
| MoE | 2080 | 2062 | 0.9% | 65.4 |
| **Slowdown** | **1.16** | **1.24** | | |

- FP8 helps dense much more than MoE, so the slowdown rises from 1.16x to 1.24x. FP8 converted 97 linear layers in each model; the routed experts are not linear layers and stay in BF16. This supports FP8 as part of the reason for upstream's larger slowdown.
- Step 2 does not show that MoE wins with FP8 on: it tested G only up to 1.16x. The LT comparison is the more exposed one, since its margin is smaller and LT would probably speed up too (not measured).
- Step 2 gate reached. Evidence, decision and limits are under Results. The GPU was idle from 02:32 UTC.

### 2026-12-20 02:36: MoE speed bench requested

- At the gate, the user asked for the MoE speed bench first. It ran 02:36 to 03:35 UTC; results are under Speed study. Step 3 was not approved.

### 2026-12-20 04:27: Repeats of M4 and LT approved, decision rule fixed

Recorded 04:27 UTC, 2026-12-20, before either run started.

- The user approved repeating M4 and LT with seed 1 on this pod, on the pinned code (`e451268`), one GPU, about $74. Stop and ask if heading past $80.
- M4b: M4's command plus `--seed=1 --data-seed=1`, 14,336 steps. LTb: LT's command plus the same flags, 4,550 steps. Step counts stay as they are, whatever the new step times.
- M4b's step-0 `val_bpb` must equal M1b's 3.171513 exactly; if not, stop. Expert check on M4b; stop only on a FAIL. No CORE for the repeats.

**Decision rule**

- M4 vs LT: average the two margins, (LT - M4) and (LTb - M4b). An average of 0.002 or more: "M4 beats LT" stands. Below 0.002: a tie under Section 7, and the action becomes "Beats DT but not LT: pause for a fresh decision".
- M4b vs DT is an extra comparison only. DT has no repeat, so its verdict stays as it is.
- Noise at 4x: report how far each model moved between seeds, and how far the M4-LT margin moved. If the margin moved by more than 0.002, flag it to the user before anything else.
- Time match: report LTb's training time against M4b's; flag a difference above 5%.

Also approved: the rounding check (speed study, $2) before the repeats, and this rewrite of the log while M4b trains. Step 3 needs the user's go.

### 2026-12-20 04:31: M4b started

- M4b started 04:28 UTC, 14,336 steps. Pin clean, GPU idle, FA3 on. Step-0 `val_bpb` 3.171513, exactly equal to M1b's.
- Data: the shuffled order has room for both runs within one epoch. By file size, M4b needs about as many shards as M4 (169 of 300) and LTb as LT (107 of 300).
- The rounding check ran first, 04:27 to 04:28 UTC. Its result is under Speed study.

### 2026-12-20 13:03: M4b done, expert check FAIL, LTb held

- M4b (seed 1, data seed 1): total training time 489.89 min (8.16 h), final `val_bpb` 0.735640 at step 14,336 (the run's minimum). Wall-clock 8.55 h (04:28 to 13:01 UTC). One epoch, no resume, no crash. Peak 58729.55 MiB (57.4 GiB). FA3 on. Median 2,046 ms per step, none above 2.35 s after step 10. Last expert imbalance 0.0559 (step 14,300).
- M4 vs M4b: 0.735353 and 0.735640, so the seed and data order moved MoE by 0.0003 at 4x (0.0004 at 1x).
- M4b vs DT, extra comparison only: 0.751209 - 0.735640 = 0.0156 (M4 vs DT: 0.0159). Training times 489.89 and 490.10 min.
- Validation: 3.171513 (0), 0.910233 (1,000), 0.877231 (2,000), 0.863625 (3,000), 0.855037 (4,000), 0.848155 (5,000), 0.832388 (6,000), 0.819159 (7,000), 0.806466 (8,000), 0.793673 (9,000), 0.780625 (10,000), 0.768182 (11,000), 0.756749 (12,000), 0.746346 (13,000), 0.737775 (14,000), 0.735640 (14,336).

**Expert check on M4b: FAIL.** 1 FAIL, 2 WARN. Same script and thresholds as before, 13:01 to 13:02 UTC.

- **FAIL layer 1: expert 1 contributes 0.00x the layer's average expert output** (fail level 0.10). Its mean gate is 1.5e-20, so its output is multiplied by practically zero.
- WARN layer 0: 27.8% of tokens within 0.01 of a tie (warning level 25%).
- WARN layer 14: routed output is 0.09x the shared expert's (warning level 0.10).
- Load CV, layer mean: validation 0.052, training sample 0.054. Worst layer 0.275 (layer 0). Load per expert 0.50x to 1.40x the mean.

What the saved check output shows:

- The expert still gets 15.5% of layer 1's tokens, 1.24x its fair share. Its balancing bias (+0.115) selects it when no other expert's score plus bias is higher, and the bias affects selection only, not the gate. In layer 1 those tokens get only the shared expert's output.
- Load is therefore normal, and the logged imbalance cannot show this failure.
- Inferred from the code, not measured: a sigmoid gate this close to zero passes almost no gradient, so the expert probably cannot recover. When it died is not known.
- No other run has a dead expert. The weakest elsewhere: M1 0.38x, M2 0.38x, M4 0.15x (all layer 2), and M4b's next weakest 0.34x (layer 8).
- M4b's final `val_bpb` is close to M4's, so no large cost is visible. One pair of runs cannot separate the expert's effect from seed noise.
- Layer 15's routed / shared output is 0.18 in M4b against 0.07 in M4, and layer 14's is 0.09 against 0.28. In both runs the routed experts add little in one of the last two layers, but not in the same one.

Under the rule (stop only on a FAIL), LTb was not started. All of M4b's checkpoints are kept for now, since the intermediate ones could show when the expert died.

### 2026-12-20 15:09: LTb started

- After the FAIL, the user approved starting LTb with the planned command. M4b stays as a valid result, and the decision rule is unchanged. LTb is dense, so the failure cannot affect it. M4b's intermediate checkpoints are held until the user decides on them.
- LTb started 15:04 UTC, 4,550 steps. Pin clean, GPU idle, FA3 on, data seed 1. Step-0 `val_bpb` 3.171034; there is no earlier seed-1 value at depth 20 to compare it with (3.171300 with seed 42).
- The GPU was idle from 13:02 to 15:04 UTC.

### 2026-12-20 23:20: LTb done, M4 vs LT decided

- LTb (dense, depth 20, seed 1, data seed 1): total training time 482.19 min (8.04 h), final `val_bpb` 0.742129 at step 4,550 (the run's minimum). 4.77B tokens. Wall-clock 8.25 h (15:04 to 23:19 UTC). One epoch, no resume, no crash. Peak 41662.39 MiB (40.7 GiB). FA3 on. Median 6,365 ms per step, none above 6.8 s after step 10.
- Validation: 3.171034 (0), 0.864637 (1,000), 0.820401 (2,000), 0.782150 (3,000), 0.752765 (4,000), 0.742129 (4,550). LT at the same steps: 0.862565, 0.819619, 0.781497, 0.752263, 0.741725.
- Checkpoints: 2,000 and 4,000 deleted; final kept.

**Decision (rule fixed 04:27, 2026-12-20)**

- M4b vs LTb: margin 0.742129 - 0.735640 = 0.0065. M4 vs LT: 0.0064.
- Average of the two margins: 0.0064, above 0.002. **"M4 beats LT" stands.** With M4 vs DT (0.0159), Section 7's action stays "Go to Step 3". Step 3 still needs the user's go.
- Noise at 4x: between seeds, MoE moved by 0.0003 (M4 0.735353, M4b 0.735640) and the larger dense model by 0.0004 (LT 0.741725, LTb 0.742129). The M4-LT margin moved by 0.0001, well under 0.002, so the threshold is not called into question.
- Time match: LTb trained 482.19 min, 1.6% less than M4b's 489.89 (within 5%). Its steps ran at about 6.36 s, against the 6.50 s that set its length, as with LT.
- M4b and LTb together: 16.81 GPU-hours ($73.78), within the approved $74. The GPU was also idle from 13:02 to 15:04 UTC, which is not counted.

### 2026-12-20 23:26: When M4b's expert died; new rule for expert-check FAILs

**Trajectory.** Requested by the user at 17:11 UTC. The same script and thresholds on each of M4b's intermediate checkpoints, oldest first, 23:20 to 23:25 UTC (0.08 GPU-hours, $0.35). Exit 0. "Dead" is the script's FAIL level, a contribution below 0.10x the layer's average expert, fixed before looking. Output: `run_records/expert_check/M4b_steps`.

| Step | Mean gate | Contribution | Token share | Balancing bias | Dead | Weakest expert elsewhere |
|---|---|---|---|---|---|---|
| 2,000 | 0.75 | 1.57x | 0.3% | +0.086 | no | layer 8 expert 0: 0.36x |
| 4,000 | 0.089 | 0.20x | 2.1% | +0.089 | no | layer 6 expert 1: 0.34x |
| 6,000 | 1e-22 | 0.00x | 13.1% | +0.102 | yes | layer 6 expert 1: 0.35x |
| 8,000 | 0 | 0.00x | 0.0% | +0.101 | yes | layer 8 expert 0: 0.29x |
| 10,000 | 0 | 0.00x | 0.0% | +0.113 | yes | layer 8 expert 0: 0.34x |
| 12,000 | 0 | 0.00x | 0.0% | +0.113 | yes | layer 0 expert 3: 0.38x |
| 14,000 | 1e-20 | 0.00x | 14.9% | +0.120 | yes | layer 8 expert 0: 0.37x |
| 14,336 | 1e-20 | 0.00x | 15.5% | +0.115 | yes | layer 8 expert 0: 0.34x |

- **Died between steps 4,000 and 6,000, after starving from the start.** At step 2,000 it already got only 0.3% of tokens (a FAIL on low load, 0.03x the mean). By 4,000 its share was 2.1% and its gate had fallen to 0.089 (contribution 0.20x, a WARN). By 6,000 the gate was 1e-22. Gradual decline, then collapse; checkpoints 2,000 steps apart cannot say how fast the last part was.
- **After death, its tokens swing between it and expert 6.** Expert 1's and expert 6's balancing biases stay within 0.001 (one update step) of each other. When expert 1's is higher (6,000, 14,000, 14,336), it takes 13-16% of tokens and gives them zero output. When expert 6's is higher (8,000-12,000), expert 6 takes them, with a low gate (0.37-0.41 on average, against 0.82-0.99 otherwise). Layer 1's load CV swings with it, 0.04-0.12 against 0.51-0.57, and the training sample agrees with validation each time. Measured at the checkpoints only; how often it flips between them is not known.
- No other expert crossed the FAIL level at any checkpoint. The weakest elsewhere stayed at 0.29-0.38x, mostly layer 8 expert 0.
- Checkpoints: kept 4,000 (the last before death), 6,000 (the first after) and 14,336 (final). Deleted 2,000, 8,000, 10,000, 12,000 and 14,000.

**Rule change (user, 17:11 UTC, from now on including Step 3).** An expert-check FAIL no longer stops the queue. Log it, keep that run's checkpoints, and continue. Stop only if the run itself looks wrong (`val_bpb`, a crash, a resume).

**Known limit added** (user's wording) under Open items and known limits: aux-loss-free balancing hides dead experts.

### 2026-12-21 04:17: Step 3 approved, rules

Recorded before any Step 3 run.

- **Approved by the user:** two partial-MoE runs at M4's length, middle 8 (MID8) and last 8 (LAST8), about $71. Stop and ask if heading past $80. This replaces the proposal's "last 4 + last 8"; the proposal is updated locally with the user's agreement.
- **Why layers 4-11.** Chosen after seeing the expert checks of M1, M2, M4 and M4b, not before: layers 0-2 had the load imbalance and the dead or weak experts (M4b's dead expert in layer 1, M4's 0.15x expert in layer 2), layers 4-11 were the healthiest (routed output 0.65-0.96x the shared expert's), and layers 14-15 had weak routed output (0.07-0.28x).
- **Code.** New pin `997dc75`, the user's commit: `--moe-layers=start:end` puts MoE in layers start to end-1 and dense MLPs elsewhere; with the default (empty) the model is built as before. `git diff --stat e451268 997dc75 -- '*.py'` shows only `nanochat/gpt.py`, `scripts/base_train.py` and `tests/test_step0.py`. `tests/test_step0.py`: 22 passed with the GPU hidden and setuptools added for the run (`uv run --no-sync --with`, environment unchanged); with the GPU visible, the 4 `test_every_parameter_trains` cases fail for the known environment reason. From now on the pin check is against `997dc75`.

**Rules**

- **Commands.** Both runs use M4's exact command: `$D16 $MOE --num-iterations=14336` (seed 42, default data order, device batch 32, 524,288 tokens per step, everything else as M4), plus `--moe-layers=4:12` (MID8) or `--moe-last-n=8` (LAST8). Nothing else changes.
- **Against M4, equal tokens.** Final `val_bpb` of each run against M4's 0.735353.
- **Against dense, equal time.** The proposal's Step 3 section gives no method, so this one is fixed now. Dense's value at a partial run's total training time T comes from the dense curve: final `val_bpb` of the separately trained depth-16 dense runs with seed 42 and default data order, against their total training time. Interpolate linearly in log2(T) between the two runs that bracket T, expected to be D2 (211.53 min, 0.773089) and DT (490.10 min, 0.751209): dense(T) = 0.773089 - 0.021880 x log2(T / 211.53) / log2(490.10 / 211.53), about 0.0181 per doubling. If T is outside the bracket, extrapolate from the nearest pair and say so. Margin = dense(T) - the run's `val_bpb`. Under Section 7's table for partial models, beating the interpolated curve is "promising only"; "demonstrated" would need a dense run trained for T, which is not in the approved plan.
- **Threshold 0.002.** Below it is a tie, and a tie counts as "does not beat". MID8 vs LAST8: a difference under 0.002 means "placement made no measurable difference".
- **One seed per run.** Seed noise at this length, from the repeats: 0.0003 (M4 vs M4b) and 0.0004 (LT vs LTb).
- **Expert checks.** After each run, on its final checkpoint. A FAIL is logged, the run's checkpoints are kept, and the queue continues. Otherwise only final checkpoints are kept.
- **Order.** A 100-step check of the MID8 command (Step 0's partial-check settings: no evaluation, checkpoint deleted after the expert-check label test), then MID8, its expert check, LAST8, its expert check. One GPU job at a time, pin check against `997dc75` clean before each.
- **Step-0 match.** Step 0's last-8 check ran without evaluation, so it has no step-0 `val_bpb`. It logged the step-0 training loss, 10.397326 (seed 42, same batch); LAST8's step-0 loss is compared with it.

### 2026-12-21 04:26: Middle-8 check done, MID8 started

**100-step check of the MID8 command**, 04:19 to 04:22 UTC, with Step 0's partial-check settings (no evaluation). Exit 0, FA3 on.

- The logged config has `moe_layers` "4:12" and `moe_last_n` -1. The expert check on its checkpoint found 8 routers, labelled layers 4-11: the script labels layers by their index in the model, so no fix was needed. Its FAIL and WARN flags after 100 steps are not meaningful. Checkpoint deleted afterwards.
- Median 1,955.8 ms per step after step 10: 4.4% under M4's training median (2,046 ms), not the expected 7%. It matches Step 0's last-8 check (1,950 ms), and the expected 7% came from Step 0's full-MoE time (2,080 ms), which ran slower than M4 did in training. Against that 2,080 ms it is 6.0% under.
- Peak memory 52.3 GiB. Step-0 training loss 10.397326, the same as Step 0's last-8 check.

**MID8 started** 04:23 UTC, 14,336 steps, from the queue: previous step exited 0, pin check against `997dc75` clean, FA3 loads, GPU idle. The command is M4's plus `--moe-layers=4:12` (confirmed in the process list). Step-0 `val_bpb` 3.171123, the same as every depth-16 run with seed 42. Expected about 7.9 h. LAST8 follows automatically, after MID8's expert check, if MID8 exits 0.

### 2026-12-21 06:56: Possible third Step 3 run, rule fixed before MID8 finishes

The user may add a third Step 3 run and will decide after MID8's result. It is **not approved**. It would bring Step 3 to about $107, above the proposal's range. The rule for which layers it would use is fixed now, while MID8 is at step ~3,600 and LAST8 has not started:

- MID8 ties or beats M4 at equal tokens, or beats LAST8 by at least 0.002 once LAST8 is in: the candidate is **last 12** (`--moe-last-n=12`).
- MID8 and LAST8 tie, and both lose to M4 by more than 0.002: the candidate is **last 4** (`--moe-last-n=4`).

Same rules as MID8 and LAST8: M4's exact command plus that one flag, single seed, compared with M4 at equal tokens and with dense(T) at equal time ("promising only"), threshold 0.002, a tie counts as "does not beat", expert check afterwards.

Command if approved: `python -m scripts.base_train $D16 $MOE --num-iterations=14336 --moe-last-n=12 --run=LAST12 --model-tag=LAST12` (or `--moe-last-n=4 --run=LAST4 --model-tag=LAST4`).

Not covered by the rule: MID8 loses to M4 by more than 0.002 while LAST8 beats MID8 by 0.002 or more. In that case no candidate is named, and it goes to the user.

LAST8 still follows MID8 as approved. Nothing else starts.

### 2026-12-21 12:26: MID8 done, expert check PASS, LAST8 started

**MID8** (MoE in layers 4-11), 04:24 to 12:24 UTC. Exit 0, FA3 on, epoch 1 throughout, no resume. Final `val_bpb` 0.742340 at step 14,336 (minimum is the same). Total training time 458.53 min (7.64 h); wall clock 8.01 h. Peak 52.3 GiB. Last imbalance 0.0296 (step 14,300).

- Median step time 1,907.1 ms after step 10: 6.8% under M4's 2,046 ms, as expected from Step 0's numbers. The 100-step check's 4.4% was too low because its median included early steps. Training time 6.8% under M4's (458.53 vs 491.82 min). No step above 3 s (maximum 2,227 ms).
- Against M4 at the same step, MID8 was behind by 0.0044 at 1k, 0.0092 at 4k (largest), then 0.0066-0.0071 from 5k to the end.

**Expert check: PASS**, 0 FAIL, 0 WARN. Load CV 0.026 (validation) and 0.030 (training), worst layer 0.045; load per expert 0.94-1.07x the mean; weakest expert contribution 0.51x its layer's average; routed / shared output 0.77-1.29; bias flips up to 9.8%, near-ties up to 3.5%. Layers labelled 4-11. Report in run_records/expert_check/MID8. Intermediate checkpoints 002000-014000 deleted; 014336 kept.

**Rules** (fixed 04:17, before any Step 3 run):

- MID8 vs M4, equal tokens: 0.742340 vs 0.735353. MID8 is 0.0070 worse, so it **does not beat M4**. That is about 20 times the seed noise at this length (0.0003-0.0004).
- MID8 vs dense at equal time: dense(458.53) = 0.773089 - 0.021880 x log2(458.53 / 211.53) / log2(490.10 / 211.53) = 0.752943, inside the D2-DT bracket. Margin 0.0106, above 0.002: **promising only**, since it is an interpolated curve.
- Context, not a rule: LT (dense, depth 20) reached 0.741725 in 483.10 min, 0.0006 better than MID8 with 5% more time. M4 beat LT by 0.0064.

**Possible third run** (entry "Possible third Step 3 run"): MID8 does not tie or beat M4, so that part of the last-12 condition is not met. The rest (MID8 beats LAST8 by at least 0.002 for last 12; MID8 and LAST8 tie for last 4) needs LAST8. Not approved; nothing started.

**LAST8 started** 12:24 UTC from the chain: MID8 exited 0, pin check against `997dc75` clean, FA3 loads, GPU idle. Command: M4's plus `--moe-last-n=8` (confirmed in the process list; config shows `moe_last_n` 8, `moe_layers` ""). Step-0 `val_bpb` 3.171123, the same as every depth-16 run with seed 42. Step-0 training loss 10.397326, identical to Step 0's last-8 check (same seed and batch; that check logged no `val_bpb`). Expected about 7.6 h, to about 20:10 UTC.

GPU-hours: middle-8 check 0.08 and its expert check 0.01; MID8 8.01 and its expert check 0.01. Step 3 so far 8.11 ($35.60 of about $71).

### 2026-12-21 20:25: LAST8 done, expert check FAIL, Step 3 done, rules applied

**LAST8** (MoE in layers 8-15), 12:24 to 20:23 UTC. Exit 0, FA3 on, epoch 1 throughout, no resume. Final `val_bpb` 0.741053 at step 14,336 (minimum is the same). Total training time 456.81 min (7.61 h); wall clock 7.98 h. Peak 52.3 GiB. Last imbalance 0.0351 (step 14,300). Median step time 1,905.9 ms after step 10, 6.8% under M4's; no step above 3 s (maximum 2,220 ms).

Against M4 at the same step, LAST8 was behind by 0.0029 at 1k, 0.0043-0.0050 from 4k to 9k, then 0.0054-0.0058 from 10k to the end. It was ahead of MID8 at every evaluation from 1k on: 0.0049 at 4k (largest), 0.0021-0.0023 at 6k-7k, then 0.0013-0.0018 from 8k to the end.

**Expert check: FAIL**, 2 FAIL, 2 WARN, all in layer 15. Layers labelled 8-15.

- Layer 15, experts 1 and 6 are dead: mean gate 0.000 and 0.013 (the others 0.60-0.70), contribution 0.00x the layer's average. They still get 10.2% and 14.6% of the tokens, so about a quarter of layer 15's tokens get almost no routed output. Their biases are the two highest in the layer (0.180, 0.177). Same pattern as M4b's layer 1 expert 1 (see Known limits).
- Layer 15's routed output is 0.07x the shared expert's (WARN). Layer 14's is 0.13x (not flagged). Layers 8-13: 0.80-0.97. This matches the weak routed output M4 showed in layers 14-15.
- Layer 15: 28.8% of tokens change expert without the bias (WARN), 22.9% near-ties, load CV 0.101. Layers 8-14 are healthy: CV 0.017-0.034, weakest contribution 0.59-0.73x.
- Under the rule of 2026-12-20, the FAIL is logged and **all of LAST8's checkpoints are kept** (002000-014336). When the experts died is not investigated: that needs the user's go. Report in run_records/expert_check/LAST8.

**Rules** (fixed 04:17, before any Step 3 run; threshold 0.002, a tie counts as "does not beat"):

- **MID8 vs M4**, equal tokens: 0.742340 vs 0.735353. **Does not beat M4** (0.0070 worse).
- **LAST8 vs M4**, equal tokens: 0.741053 vs 0.735353. **Does not beat M4** (0.0057 worse).
- **MID8 vs dense at equal time**: dense(458.53) = 0.752943, margin 0.0106. **LAST8 vs dense at equal time**: dense(456.81) = 0.753041, margin 0.0120. Both inside the D2-DT bracket, both above 0.002: **promising only**, since dense(T) is interpolated and no dense run was trained for these times.
- **MID8 vs LAST8**: LAST8 is 0.0013 better, under 0.002: **placement made no measurable difference.**
- Seed noise at this length is 0.0003 (MoE) and 0.0004 (dense), one sample each. Both runs are single seed. The 0.0013 gap is about 3-4 times that noise but under the threshold set in advance. The 0.0057 and 0.0070 losses to M4 are far above it.
- Context, not a rule: LT (dense, depth 20) reached 0.741725 in 483.10 min. LAST8 is 0.0007 better with 5.4% less time, MID8 0.0006 worse with 5.1% less. Both differences are under 0.002, so neither partial run clearly beats LT, which M4 beat by 0.0064.

**Third-run rule** (entry "Possible third Step 3 run"): MID8 does not tie or beat M4, and does not beat LAST8 by 0.002, so last 12 is not named. MID8 and LAST8 tie, and both lose to M4 by more than 0.002, so **the candidate is last 4** (`--moe-last-n=4`, run LAST4). Not approved. If approved it would be about 7.6 h and $35, taking Step 3 to about $106. Nothing started.

**Cost.** Middle-8 check 0.08 and its expert check 0.01; MID8 8.01 and its expert check 0.01; LAST8 7.98 and its expert check 0.01. Step 3: 16.10 GPU-hours, $70.68 of about $71.

**GPU idle** from 20:24 UTC, nothing queued. Disk: /workspace 44% used.

### 2026-12-21 21:51: User's decisions after Step 3

1. **No last-4 run.** The third-run rule named last 4, and the user declined: the three points on the MoE-layers curve (0, 8 and 16 layers) already show its shape, and last 4 would include layer 15 again. **Step 3 is closed at $70.68.**
2. **Approved: LAST8 checkpoint probe**, the same procedure as M4b's, about $0.50. For layer 15's experts 1 and 6 at every kept checkpoint (2,000 to 14,336): mean gate, token share, routing bias and contribution. When each died, and whether afterwards the two biases trade the unwanted tokens back and forth as M4b's experts 1 and 6 did. Then add it to the dead-expert limit and delete LAST8's intermediate checkpoints, keeping the final one.
3. **Approved: speed session C** after the probe, on `moe-speed` at `bba54e2`. Budget about $9; stop and ask if heading past $12.

### 2026-12-21 21:56: LAST8 checkpoint probe: layer 15's experts 1 and 6 were dead by step 2,000

Same procedure as M4b's: the unchanged expert check on each intermediate checkpoint (2,000 to 14,000) plus the final one, then a script that reads only the JSON. "Dead" is the script's FAIL level, as for M4b: contribution under 0.10x the layer's average. 21:51 to 21:56 UTC, 0.08 GPU-hours ($0.33). Exit 0. Pin check clean before; GPU idle.

| Step | Expert 1: gate / share / bias | Expert 6: gate / share / bias | Share 1 + 6 | Bias 1 - 6 | Layer 15 CV | Routed / shared |
|---|---|---|---|---|---|---|
| 2,000 | 0 / 0.0% / +0.121 | 3e-8 / 24.4% / +0.123 | 24.4% | -0.002 | 0.522 | 0.14 |
| 4,000 | 0.004 / 0.0% / +0.131 | 1e-5 / 20.5% / +0.133 | 20.5% | -0.002 | 0.461 | 0.15 |
| 6,000 | 0.004 / 0.6% / +0.116 | 4e-4 / 23.8% / +0.118 | 24.4% | -0.002 | 0.499 | 0.06 |
| 8,000 | 0.008 / 16.0% / +0.120 | 0.008 / 5.6% / +0.120 | 21.6% | 0.000 | 0.251 | 0.05 |
| 10,000 | 6e-5 / 14.2% / +0.143 | 0.031 / 11.2% / +0.136 | 25.4% | +0.007 | 0.090 | 0.05 |
| 12,000 | 4e-5 / 9.7% / +0.163 | 0.028 / 14.9% / +0.158 | 24.6% | +0.005 | 0.122 | 0.06 |
| 14,000 | 3e-5 / 10.2% / +0.179 | 0.013 / 14.3% / +0.176 | 24.5% | +0.003 | 0.105 | 0.07 |
| 14,336 | 3e-5 / 10.2% / +0.180 | 0.013 / 14.6% / +0.177 | 24.8% | +0.003 | 0.101 | 0.07 |

Contribution is 0.00x (under 1e-14) for both experts at every checkpoint. The other six experts' mean gates are 0.50-0.72 throughout.

- **When they died: before step 2,000, for both.** That is the first kept checkpoint, so the probe cannot say more. At 2,000 expert 1 gets no tokens at all and expert 6 has a gate of 3e-8. Narrowing it down would need a rerun with earlier checkpoints, which is not approved. Unlike M4b, whose expert 1 was alive at 4,000 and dead at 6,000.
- **Do they trade the unwanted tokens? Yes, one block between two dead experts.** Their combined share stays at 20.5-25.4% at every checkpoint, about two experts' fair share (25%), while who holds it changes. At 2,000-6,000 expert 6's bias is 0.002 higher and it takes almost all of the block (20-24%), with expert 1 at 0-0.6%. At 8,000 the biases are equal and expert 1 holds 16.0%. From 10,000 expert 1's bias is 0.003-0.007 higher and the block is split, 10-14% each. The biases stay within 0.007 of each other (seven updates) and are the two highest in the layer, rising from 0.12 to 0.18.
- **Difference from M4b.** In M4b the block swung between a dead expert and a live one (expert 6, gate 0.37-0.41 when holding it), so part of the time those tokens got some routed output. In LAST8 both partners are dead, so about a quarter of layer 15's tokens get no routed output at any checkpoint.
- Layer 15's load CV drops from about 0.5 (2,000-6,000) to about 0.1 (10,000 on) once expert 1 picks up part of the block; the dead experts' tokens make the load look balanced. Layer 15's routed output is 0.05-0.15x the shared expert's throughout; layer 14's was flagged at 0.07-0.08x at 4,000-6,000. No other layer had a FAIL at any checkpoint.
- Measured at the checkpoints only; what happens between them is not known.

Added to the dead-expert note in Known limits. LAST8's intermediate checkpoints 002000-014000 deleted (21 files); 014336 kept. Tables in run_records/expert_check/trajectory_LAST8.md, reports in run_records/expert_check/LAST8_steps.

### 2026-12-21 23:40: Which tokens LAST8's dead experts get (layer 15)

Approved by the user (budget $0.50). LAST8's final checkpoint (step 14,336) in eval mode, over 32 validation sequences of 2,048 tokens (65,536 tokens: the first batch of the expert check's validation loader). A hook on layer 15's router records each token's expert. Loss at a position is the final output's cross-entropy for the next token, so it belongs to the output computed at that token. On `small-scale-moe`, pin check against `997dc75` clean, GPU idle before. 23:39:55 to 23:40:16 UTC, exit 0, about $0.03. Script `run_records/expert_check/routing_tokens_LAST8.py`, output `run_records/expert_check/LAST8_tokens/routing_tokens.json`, log `run_records/logs/routing_tokens_LAST8.log`.

- **Share of the block (experts 1 and 6):** 26.2% (12.7% + 13.5%). The expert check's 4.2M tokens gave 24.8%.
- **Mean position in the 2,048-token row:** block 1,017, live experts 1,026. Since the last document start: block 757, live 737. Position does not separate them.
- **Mean loss on the final output:** block 2.7052 nats, live experts 2.4793, all tokens 2.5384. The block is 0.226 nats higher. The token mix differs (the block is mostly words before a content word), so this does not say the dead experts cause the gap.
- **What the block is:** function words, articles and commas. 3,649 distinct token ids (live: 8,548); the top 30 cover 39.0% of the block (live: 30.0%). Most of these tokens split about evenly between the block and the live experts: ` the` 48% in the block, `,` 47%, ` to` 53%, ` a` 48%. A few lean to the block: ` This` 80%, ` The` 71%, ` if` 67%, ` about`, ` when`, ` these` 62%. Some never or almost never go there: `.`, `\n\n`, `.\n\n`, `\n`, ` have`, ` they`, ` (`, `/` 100% live; ` it` 99%, ` you` and ` in` 96%, ` is` 94%.

Top 30 tokens per group (share of group / share of all tokens / share of that token's occurrences in the group):

| # | Block (experts 1, 6) | | Live experts | |
|---|---|---|---|---|
| 1 | ` the` | 6.85% / 1.79% / 48% | `.` | 3.65% / 2.69% / 100% |
| 2 | `,` | 6.35% / 1.66% / 47% | ` the` | 2.61% / 1.93% / 52% |
| 3 | ` to` | 4.17% / 1.09% / 53% | `,` | 2.59% / 1.91% / 53% |
| 4 | ` a` | 3.08% / 0.81% / 48% | ` of` | 2.12% / 1.57% / 69% |
| 5 | ` of` | 2.63% / 0.69% / 31% | ` and` | 1.82% / 1.35% / 66% |
| 6 | ` and` | 2.61% / 0.68% / 34% | ` in` | 1.51% / 1.12% / 96% |
| 7 | ` that` | 1.59% / 0.42% / 50% | ` is` | 1.48% / 1.09% / 94% |
| 8 | ` can` | 0.98% / 0.26% / 59% | ` to` | 1.34% / 0.99% / 47% |
| 9 | ` for` | 0.82% / 0.22% / 33% | ` a` | 1.17% / 0.86% / 52% |
| 10 | ` on` | 0.80% / 0.21% / 53% | `\n\n` | 1.04% / 0.77% / 100% |
| 11 | ` The` | 0.75% / 0.20% / 71% | `.\n\n` | 0.94% / 0.69% / 100% |
| 12 | ` with` | 0.72% / 0.19% / 35% | ` ` | 0.82% / 0.60% / 92% |
| 13 | ` are` | 0.70% / 0.18% / 27% | ` you` | 0.80% / 0.59% / 96% |
| 14 | ` as` | 0.64% / 0.17% / 38% | ` it` | 0.68% / 0.50% / 99% |
| 15 | ` your` | 0.59% / 0.15% / 53% | ` are` | 0.67% / 0.50% / 73% |
| 16 | ` an` | 0.47% / 0.12% / 55% | ` for` | 0.60% / 0.44% / 67% |
| 17 | ` if` | 0.47% / 0.12% / 67% | ` that` | 0.57% / 0.42% / 50% |
| 18 | ` but` | 0.44% / 0.11% / 61% | `\n` | 0.53% / 0.39% / 100% |
| 19 | ` or` | 0.42% / 0.11% / 24% | ` with` | 0.48% / 0.35% / 65% |
| 20 | ` this` | 0.41% / 0.11% / 44% | ` be` | 0.48% / 0.35% / 79% |
| 21 | `'s` | 0.39% / 0.10% / 24% | ` or` | 0.47% / 0.35% / 76% |
| 22 | ` more` | 0.38% / 0.10% / 46% | ` have` | 0.46% / 0.34% / 100% |
| 23 | ` This` | 0.38% / 0.10% / 80% | `:` | 0.46% / 0.34% / 99% |
| 24 | ` about` | 0.37% / 0.10% / 62% | ` (` | 0.46% / 0.34% / 100% |
| 25 | ` when` | 0.35% / 0.09% / 62% | `'s` | 0.44% / 0.33% / 76% |
| 26 | ` be` | 0.35% / 0.09% / 21% | ` they` | 0.40% / 0.30% / 100% |
| 27 | ` these` | 0.34% / 0.09% / 62% | ` as` | 0.37% / 0.27% / 62% |
| 28 | ` their` | 0.33% / 0.09% / 44% | `/` | 0.36% / 0.26% / 100% |
| 29 | ` by` | 0.33% / 0.09% / 31% | `20` | 0.33% / 0.24% / 99% |
| 30 | ` from` | 0.32% / 0.08% / 26% | ` from` | 0.32% / 0.23% / 74% |

### 2026-12-22 03:01: Step 4 approved; Step 4a set up

- **Step 4, approved by the user on 2026-12-21:** a BF16 equal-time pair at speedrun length (ratio 8, the record's own `base_train` command minus `--fp8`) on 8 H100s, dense vs MoE, with full CORE every 1,000-2,000 steps, so time to GPT-2's CORE (0.256525) is reported alongside equal-time val_bpb. Parts: 4a MoE tuning, 4b 8-GPU setup check, 4c the pair.
- **Step 4a** is Section 9's learning job, changed with the user's approval: only MoE-only settings are tuned and dense gets no trials. Dense's settings were tuned upstream (two autoresearch rounds), and these settings have no dense counterpart. Staged search at depth 12 (half-length screen, full-length promotion), then confirmation at depth 16 against M1 (0.784864). About $150, stop at $170 (enforced by the runner). Protocol: `dev/autoresearch/program.md` on `moe-tune`.
- **Code:** `origin/moe-tune` at `8fd932c` (parent `a07cb1d`). Against `997dc75`, its Python changes touch only `nanochat/gpt.py`, `nanochat/moe.py`, `nanochat/moe_diag.py`, `scripts/base_train.py`, `scripts/moe_trial.py` and `tests/test_moe_tune.py`. `tests/test_step0.py` is unchanged. The other files are `.gitignore` (adds `run_records/` and `.claude/`) and `dev/autoresearch/` (`program.md`, `knobs.json` = `{}`, `claude_settings.json`).
- **`tests/test_moe_tune.py` on the pod** (pytest, and setuptools where stated, added for the run only with `uv run --with`):
  - as given: 10 passed, 4 skipped (CPU `torch.compile` needs setuptools).
  - with setuptools: 10 passed, 4 failed. With the GPU visible, CPU runs pick Flash Attention 3, which has no CPU kernel (the same cause as `test_every_parameter_trains`).
  - with setuptools and the GPU hidden: 11 passed, 3 failed. The failures are the three golden tests (dense, MoE, diagnostics). Losses and biases match exactly; only the parameter checksum differs (dense 37.265526 against the recorded 37.222575; MoE 11.229557 against 11.228675). The pinned code `997dc75` gives the same checksums on this pod as `moe-tune` (37.265526037302294 and 11.22955650822064). So the recorded values depend on the machine, and the defaults reproduce the pin here.
- **Worktree:** `/workspace/nanochat-tune` on a local `moe-tune` branch that tracks origin. The agent's permissions are copied to `.claude/settings.local.json` (ignored). This checkout stays on `small-scale-moe` and pin `997dc75`.
- **Roles:** a second Claude Code session runs Step 4a in the worktree. This session supervises and runs nothing on the GPU until Step 4a ends. Every 3 hours it reads the runner's report and stage notes, checks disk use and pod time, and adds a short entry here.
- **At set-up:** GPU idle (0 MiB); `/workspace` at 126 of 373 GB (34%). The pod has been running since 2026-12-17 23:51.

### 2026-12-22 03:15: Step 4a started

- At the user's request, this session started the tuning agent: tmux session `tune`, in `/workspace/nanochat-tune` with the study's venv active, as `claude --name step4a-tune --remote-control step4a-tune` with the prompt "You are the Step 4a tuning agent. Read dev/autoresearch/program.md and follow it exactly, starting with Setup. Work through the stages without pausing to ask." Permission mode: the default (auto), plus the worktree's allowlist. Two start-up dialogs (renderer, autocompact) were dismissed without changing settings.
- Stage 0's first trial, `s0_moe_half_a` (depth 12, 840 steps), started at 03:12 on the GPU.

### 2026-12-22 03:41: Step 4a check 1

- Stage 0. 1 trial done, `s0_moe_half_a`: val_bpb 0.899952, guardrails PASS, no dead or starved experts, worst imbalance 1.747. `s0_moe_half_b` started at 03:39.
- **Trials take longer than the protocol assumed.** Wall time was 22.9 min against about 17 (training 16.0 min at 1,147 ms per step; the rest is start-up, compilation and evaluation). It is under the 25-minute stop, so Stage 0 goes on. If every trial is about 1.35x the plan, Stages 0-2 cost about $151 instead of about $112 and all stages about $193 instead of about $143, so the $170 stop would come during Stage 3 and Stage 4 would not run (estimate, from one trial).
- Spend: runner $1.68. Pod time since the first trial started (03:12:40) is 0.48 h ($2.09). The difference is the 3.4 minutes between trials plus the running trial.
- Disk: `/workspace` 126 of 373 GB (34%).

### 2026-12-22 04:10: Step 4a budget stop raised to $210

- The user chose a higher stop after check 1's estimate (about $193 for all stages at 23-minute trials): $210, about 48 GPU-hours. With the user's approval, this session edited the tuning worktree for this one change: `BUDGET_USD` in `scripts/moe_trial.py` and the stop line in `program.md`, commit `1cba9ce` on `moe-tune`, pushed. The running trial (`s0_moe_half_b`) keeps the old value. Each trial starts a new runner process, so the next one uses $210.
- The agent was told in its session and confirmed: it checked the diff, and from now on uses `1cba9ce` as the base for every `git reset --hard` to the pin, so the change can't be undone by a reset to `8fd932c`.

### 2026-12-22 04:35: Step 4a, draft of a code stage

- The user asked why the tuning agent can't change code in a controlled way, and asked for a protocol to review after Stage 1. Draft written: `run_records/step4a_stage2c_draft.md` (local, not committed). Not approved; nothing in the worktree changed.
- In short: Stage 2c, at most 12 half-length trials after Stage 2. The agent may edit only `nanochat/moe.py` (router, balancing update, routed/shared mixing), behind one generic `--moe-variant` flag whose default is the pin's path. Before each trial the runner checks the changed files, the dense and default-MoE golden tests (values re-recorded on this pod), and a CPU smoke run. The same keep rule and guardrails apply. At most 2 code variants go to Stage 3, after the user reviews the diffs. About $25. Motivation: no setting reaches the router's own weights (router weight decay is 0), and the dead experts in edge layers.

### 2026-12-22 06:20: Stage 2c approved and in place; stop $230

- **User's decision:** approve Stage 2c as drafted, with budget option (a): the stop rises to $230. Built by this session and put in place without touching any running trial.
- **How it was put in place:**
  - Built on a side branch `moe-tune-2c` in a separate worktree; CPU tests ran at low priority.
  - `moe-tune` was fast-forwarded to it in the tuning worktree at 06:06, after the last Stage 0 trial (`s0_dense_full`, a dense run) had started at 06:01. No Stage 0 trial ran on the new code, and the agent had made no commits.
  - Commit and tag `step4a-2c-base`: `50815e2`, both pushed. The agent's permissions file was copied again. The side worktree was removed; the local branch `moe-tune-2c` is kept.
- **What changed:**
  - `--moe-variant` and `--moe-variant-args`, passed through `GPTConfig` to `MoE` and its router. A dense run refuses them.
  - `VARIANTS` in `nanochat/moe.py`, empty. The empty name is the pin's code path.
  - Runner:
    - `--stage 2c` is accepted.
    - A variant or a changed `moe.py` may run only in Stages 2c, 3 and 4. Stage 2c is capped at 12 trials, and Stage 3 at 2 variant configurations.
    - In Stages 3 and 4, a variant runs only if its `moe.py` hash is in `run_records/step4a_approvals/stage2c_approved.txt` in this checkout, written after the user's review.
    - A code gate runs before such trials, on CPU and uncharged. Only `moe.py` and `knobs.json` may differ from the tag, the tree must be clean (untracked files included), the dense and default-MoE golden tests must pass, and a CPU smoke trial with the knobs must run.
  - Golden values re-recorded on the pod. `program.md`: Stage 2c, Stage 3 picks from 2c, $230. Allowlist: `Edit(nanochat/moe.py)`; every other file in `nanochat/` is denied.
- **Tests on the pod** (CPU, GPU hidden, setuptools for the run): 18 pass.
- **The gate, tested on a temporary branch** with a throwaway variant (branch since deleted):
  - it refuses an uncommitted change;
  - it passes a committed variant, in 4.1 minutes (golden tests and smoke trial);
  - it refuses a committed `gpt.py` change;
  - it fails a variant that alters the default path (the MoE golden and diagnostics tests catch it).
- **The agent was told** and confirmed: it checked `50815e2`, and its reset base is now `50815e2`. It can't run `git tag`, even to read, so it used `git log --decorate`.
- **Stage 0 so far:** `s0_moe_full_b` gave 0.852730 against 0.852752 for `full_a`, so the full-length threshold will be the 0.0005 floor. Both full-length MoE baselines have 2 dead or starved experts and pass the guardrails. Spend: $12.01 after 6 trials.

### 2026-12-22 06:42: Step 4a check 2, Stage 0 done

- **Stage 0 done** at 06:36: 7 trials, $14.57, all guardrails PASS. `STAGE_0.md` written.

  | Baseline | val_bpb (mean) | Spread | Threshold | Step ms | Dead/starved max |
  |---|---|---|---|---|---|
  | d12 half MoE (3 runs) | 0.900037 | 0.000156 | 0.0005 (floor) | 1147.7 | 1 |
  | d12 full MoE (2 runs) | 0.852741 | 0.000022 | 0.0005 (floor) | 1149.6 | 2 |
  | d12 half dense | 0.914032 | | | 972.9 | |
  | d12 full dense | 0.867865 | | | 970.5 | |

- **At depth 12, MoE is ahead of dense at equal steps** by 0.0140 (half length) and 0.0151 (full length), at about 1.18x the step time. Not an equal-time comparison.
- **The agent's notes on dead experts:**
  - they sit in the edge layers again: layer 0 has one dead or starved expert in 3 of 5 MoE baselines and is the most imbalanced layer (max/mean 1.74-1.90);
  - at full length, layer 11 (the last) also loses one, with the lowest routed/shared ratio (0.25 against a mean of about 0.82);
  - the experts aren't collapsing (similarity 0.04-0.13).
- **Stage 1** started at 06:38 (`s1_router_lr_0.0025` first). The agent runs it from a driver script in its own scratchpad. For each of the 42 trials, the script commits `knobs.json`, runs the trial, resets to the commit before it (`50815e2`) and sets status `screen`. It halts on two crashes in a row, a busy GPU, a refused trial or a foreign commit. So `moe-tune`'s HEAD is a short-lived trial commit while a trial runs. This session pushes `moe-tune` only when HEAD is a kept commit, because pushing a trial commit would make the next push non-fast-forward. Origin is at `50815e2`, the Stage 1 base.
- **Spend:** runner $14.57 for 7 trials. Pod time since the first trial started (03:12:40) to Stage 0's end (06:36:14) is 3.39 h ($14.89), 2% above the runner.
- **Disk:** 126 of 373 GB (34%).

### 2026-12-22 09:37: Step 4a check 3, Stage 1 at 8 of 42

- **Spend:** runner $27.52 over 15 trials (7 in Stage 0, 8 in Stage 1); the 16th (`s1_router_init_scale_2.0`) is running. Pod time since the first trial (03:12:40) is 6.41 h ($28.13), 2% above the runner.
- **Stage 1 so far** (half length, threshold 0.0005, against 0.900037):

  | Change | Delta | Verdict |
  |---|---|---|
  | `router_init_scale` 0.5 | -0.000479 | neutral |
  | `router_init_scale` 0.1 | -0.000471 | neutral |
  | `router_lr` 0.0025 | +0.000217 | neutral |
  | `router_beta2` 0.99 | +0.000226 | neutral |
  | `router_lr` 0.01 | +0.000991 | hurts |
  | `router_beta1` 0.9 | +0.001166 | hurts |
  | `router_beta1` 0.9, `beta2` 0.99 | +0.001246 | hurts |
  | `router_lr` 0.02 | +0.003556 | hurts, guardrail FAIL |

  Nothing helps yet. The two smaller router inits are just short of the threshold, so by the rule they're neutral.
- **Disk:** 126 of 373 GB (34%). Watcher running. `moe-tune` not pushed: HEAD is a trial commit; origin stays at `50815e2`.
- **Drafted for the user, not approved:** limit Stage 2 to 20 trials and raise Stage 2c to 30, with the same $230 stop. Widen 2c to the MoE layer's activation, normalization and weight init (two `gpt.py` hooks, MoE layers only), add a 1% parameter/FLOPs guardrail, and let the agent read arxiv papers. If approved, it switches in after Stage 1 (`run_records/step4a_rebalance_draft.md`).

### 2026-12-22 10:12: Step 4a, paper reading during Stage 1

- **The user allowed paper reading during Stage 1 only.** The tuning agent may use the `read-arxiv-paper` skill while trials run, to gather ideas for MoE-layer code changes. No code or knob change follows from a paper in Stage 1.
- **What changed:** the agent's `.claude/settings.local.json` (not tracked by git) at 10:11. Added allows: the skill, WebFetch on arxiv.org, `mkdir`/`curl -sL -o`/`tar -xzf`/`find` limited to `~/.cache/nanochat/knowledge/`, and reading there. Removed: the `curl` deny. Web search stays at its default (not listed). Backup: `run_records/tune_settings.local.json.bak`.
- **The agent was told by tmux message and confirmed.** Summaries go to `run_records/tune/papers/`, not the skill's `./knowledge/`, because an untracked file in the worktree would fail the code gate.
- **The agent will pause after Stage 1** (`STAGE_1.md` written) and wait for this session before Stage 2, for a possible `program.md` update. The pause isn't a stop.
- **The Stage 2/2c draft is still not approved.** Changes since check 3: 2c raised to at most 40 trials (worst case about $222 of $230); expert width fixed; weight-free activations and norms with fixed hyperparameters only; the paper-reading allows to be removed at the switch.

### 2026-12-22 10:30: Step 4a, Stage 2 and 2c changed (approved)

- **The user approved, at the same $230 stop:**
  - Stage 2 capped at 20 trials, enforced by the runner (was at most 35, not enforced).
  - Stage 2c raised to at most 40 trials (was 12) and widened from the router, balancing and routed/shared combine to:
    - the experts' and shared expert's activation (functions without weights only);
    - normalization inside the MoE layer or in place of the RMSNorm in front of it (no learned weights);
    - the MoE layer's weight initialization.
  - Hyperparameters of these are variant arguments. Expert count, top-k and width stay fixed, and no parameters may be added; so gated activations (SwiGLU) are out, since at this width they add 26% to total parameters, 10% to active and about 22% to FLOPs per token.
  - Kept variants stack. No review step: kept variants go on to Stages 3-4 without anyone's go-ahead, and the user decides on adoption after `FINAL.md`.
- **Commit `c6f9d52` on `moe-tune-2c`, tag `step4a-2c-base2`, both pushed.** Built in a side worktree, since removed:
  - `gpt.py`: two hooks that only MoE layers reach. `Block.forward` takes an MoE layer's input norm from `MoE.prenorm` (by default the same RMSNorm), and `init_weights` calls `MoE.init_variant` after the default init (a no-op by default). `ExpertGroup` and `SharedExpert` now hold the variant too.
  - `moe_trial.py`: Stage 2 cap 20; Stage 2c cap 40; the approval check removed; code-gate base `step4a-2c-base2`; a new guardrail requiring total and active parameters and FLOPs per token within 1% of the baseline (parsed from the trial log).
  - `program.md`: Stage 2 and 2c rewritten; the size limit added to the guardrails.
  - `claude_settings.json`: the paper skill denied.
  - Tests: 20 pass on CPU, golden values unchanged, with new tests for the Stage 2 cap, the size guardrail and the hooks (only the MoE layer changes).
- **Worst case about $222 of $230;** if the runner reaches $230 first, the Stage 4 runner-up run is what gets cut. `FINAL.md` expected around 2026-12-24 08:00-10:30 UTC.
- **The agent switches itself, without waiting.** It was told by tmux message and confirmed: after Stage 1's last trial and `STAGE_1.md`, `git reset --hard step4a-2c-base2` (a fast-forward from `50815e2`), re-read `program.md`, continue into Stage 2 with `c6f9d52` as reset base, and keep going without waiting for anyone. The pause asked for at 10:12 is cancelled.
- **When `STAGE_1.md` appears,** this session copies the tracked settings into the agent's live `.claude/settings.local.json`, which removes the paper-reading allows and denies `curl` and the skill again.

### 2026-12-22 12:37: Step 4a check 4, Stage 1 at 15 of 42

- **Spend:** runner $39.22 over 22 trials (7 in Stage 0, 15 in Stage 1); the 16th Stage 1 screen (`moe_balance_coeff` 1e-2) is running. Pod time since the first trial is 9.41 h ($41.31), 5% ($2.09) above the runner: the gaps between trials, about 1.3 minutes each, which the runner doesn't charge.
- **Since check 3:**
  - `router_logit_scale` 0.5: -0.000504, so it **helps**, by 0.000004 over the threshold. It is the first helping setting.
  - `router_init_scale` 2.0 hurts (+0.001331).
  - `router_score` softmax hurts (+0.002902).
  - `router_logit_scale` 2.0 and 4.0 hurt (+0.001495, +0.006030).
  - `moe_balance_coeff` 3e-4 is neutral (-0.000106).
  - `moe_balance_coeff` 3e-3 is a **guardrail FAIL on step time** (1,174 ms against the 1,171 ms limit, 1.02 x 1,148). Its val_bpb was +0.000175, neutral.
- **Pattern so far:** the router prefers smaller logits and smaller init (logit scale 0.5 helps; init 0.1 and 0.5 are just short), and every larger setting hurts.
- **Step-time margin is thin.** Pin-equivalent trials run from 1,138 to 1,174 ms, so the 2% limit (1,171 ms) can be crossed by run-to-run variation. Noted for review, not acted on: the rule stands.
- **Paper reading:** 8 summaries and a ranked `INDEX.md` in `run_records/tune/papers/` (OLMoE, ST-MoE, Default MoE, global-batch balancing, aux-loss-free balancing, DECO, MSSP, quantile balancing). The agent's diagnosis: edge-layer experts are dead, not starved; their gates collapse while the bias keeps their token share, so it favours gate-side ideas over load-side ones.
- **Disk** 126 of 373 GB (34%). Watcher running. `moe-tune` not pushed: HEAD is a trial commit.

### 2026-12-22 15:37: Step 4a check 5, Stage 1 at 23 of 42

- **Spend:** runner $52.29 over 30 trials (7 in Stage 0, 23 in Stage 1); the 24th Stage 1 screen (`moe_routed_scale` 2.0) is running. Pod time 12.41 h ($54.47), 4% ($2.18) above the runner.
- **Since check 4** (all against 0.900037, threshold 0.0005):
  - Balancing changes are neutral: `moe_balance_final_frac` 0.1 (-0.000241) and 0.0 (-0.000004), `moe_balance_rule` proportional (+0.000030).
  - `moe_balance_coeff` 1e-2 hurts (+0.000559).
  - The sequence balance loss is neutral at 1e-4 and 1e-3 (+0.000175, +0.000414) and hurts badly at 1e-2: **+0.021390, with 31 dead or starved experts** (baseline at most 1).
  - `moe_routed_scale` 0.5 hurts (+0.001684).
- **Still one helping setting:** `router_logit_scale` 0.5. Of 23 screens, 1 helps, 11 neutral (one of them a step-time guardrail FAIL), 11 hurt. The pin's balancing looks close to its best; the router prefers smaller logits.
- **Paper reading:** 9 files in `run_records/tune/papers/`.
- **Disk** 126 of 373 GB (34%). Watcher running. `moe-tune` not pushed: HEAD is a trial commit.

### 2026-12-22 17:45: Step 4a, equal-time keep rule and seams for the speed stack (approved)

- **The user approved:** (1) decisions from Stage 2 on use the equal-time delta; (2) the speed stack is adopted for Step 4 and merged after Step 4a, so it must merge cleanly with whatever 2c keeps; (3) wider reading in Stage 1, plus speed ideas for the stack. Same $230 stop.
- **Why:** trials run a fixed 840 steps, but Step 4 compares at equal time. From Stage 0 (MoE half 0.900037, full 0.852741), 1% of step time is worth about 0.0007 of val_bpb, more than the 0.0005 threshold. Step time is precise: the three half baselines ran 1,147.1-1,148.5 ms. The 1,127-1,174 ms spread across Stage 1 comes from the settings, through routing balance and the experts' matmuls. **Correction to check 4:** that spread is not run-to-run variation.
- **Commit `f003824` on `moe-tune-2c`, tag `step4a-2c-base3`, both pushed:**
  - Equal-time delta = delta + k x ln(step_ms / baseline step_ms). k = 0.0682 at depth 12 (Stage 0 half vs full) and 0.0355 at depth 16 (M1 vs M4b). Approximate: the local slope falls with length.
  - The step-time guardrail becomes a 10% cap. `--report` lists both deltas and reclassifies Stage 1 by the equal-time delta. Stage 4: `vs_M1_equal_time` against M1's 2,043.65 ms per step.
  - Stage 2 opens with one check of the new code (`s0_moe_half_base3`, `{}`): within the threshold and 0.5% of the baseline's step time, or `STOPPED.md`.
  - `moe.py` refactor, behaviour unchanged (golden tests): seams for variants (`scores_from_logits`, `route_logits`, `ExpertGroup.act`, `SharedExpert.act`, `MoE.observe`, `MoE.mix`, plus `prenorm` and `init_variant`) around 6 protected blocks, the code the stack replaces (`Linear`, `TopKRouter.select`, `run_experts_*`, `ExpertGroup.forward`, `SharedExpert.forward`, the dispatch block). The code gate refuses any edit inside a protected block.
  - Tests: 22 pass on CPU (new: equal-time delta, protected blocks).
- **Stage 1 by the equal-time delta** (preview on the live results): 5 settings help.

  | Setting | Equal-time | Equal steps | Step ms |
  |---|---|---|---|
  | `router_init_scale` 0.5 | -0.001692 | -0.000479 | 1,127.4 |
  | `moe_routed_scale` 4.0 | -0.001645 | -0.001631 | 1,147.4 |
  | `router_init_scale` 0.1 | -0.001119 | -0.000471 | 1,136.8 |
  | `router_logit_scale` 0.5 | -0.001078 | -0.000504 | 1,138.0 |
  | `moe_routed_scale` 2.0 | -0.000717 | -0.001259 | 1,156.8 |

  Four more go from neutral to hurts, among them `moe_balance_rule` proportional (+0.000624) and `moe_aux_coeff` 1e-3 (+0.001095).
- **Merge check** (`git merge-tree`, nothing checked out): merging `moe-speed` into `f003824` conflicts only in `moe.py`, in 5 places. Three are inside protected blocks, which the stack replaces anyway. Two are adjacent insertions outside them (the variant registry next to the stack's import, `relu2` next to `Permute`); keep both sides. `gpt.py` and `base_train.py` merge automatically. The stack's top1max, router_shared and fused dispatch exist only in the bench script: porting them uses `route_logits`, `select` and `SharedExpert.act`, so kept variants carry over.
- **Agent told by tmux message:** reset to `step4a-2c-base3` (not base2) after `STAGE_1.md`, re-read `program.md`, go on without waiting. It was also asked to:
  - extend reading in Stage 1 to MoE init, weight-free activations and norms, and dead experts with sigmoid top-1 routing;
  - mark out of scope in `INDEX.md` #6 (a learned vector adds parameters) and layer-0-dense (placement is set outside `moe.py`; 3.4% of total parameters; Step 3's MID8 and LAST8 lost to all-MoE by 0.006-0.007);
  - write `papers/STACK_IDEAS.md`, speed ideas for the stack from its code and the speed study, for a speed session after 4a (no code, no GPU).

### 2026-12-22 20:35: Step 4 stack port and Part B code (CPU only; no GPU used)

- **The user approved** Part B of the speed session (about $11-13, stop and ask past $18) and starting the port. GPU runs wait until Step 4a ends (one GPU job at a time).
- **Branch `step4-stack`, `d5c9c34`:** merges `moe-speed` into the Step 4a base `f003824` and ports the stack into `moe.py` behind `--moe-fast`:
  - **Merge:** the 5 conflicts resolved as the merge check predicted. The default path is now the exact dispatch (`Permute`), and the golden tests pass unchanged.
  - **The port:** top-1 by argmax in `TopKRouter.select`; the router's logits from the shared expert's first matmul, via `route_logits` and `SharedExpert.act`; the fused combine. Kept variants carry over.
  - **Port vs bench stack (CPU, eager):** exactly the bench stack's loss, gradients and routing, which is what session C checked on the GPU. It agrees with the default path up to rounding and keeps the tuning settings and seams.
  - **Port vs bench stack (CPU, compiled):** same losses, but weights not bit-identical, because the compiler fuses the two layouts differently. Part A's GPU rounding check covers this.
  - **Approved test fix:** `test_every_parameter_trains` forces SDPA and runs the optimizer eagerly. It passes on CPU without setuptools; the GPU-visible run waits for a free GPU.
  - **Golden runs reset dynamo:** in one process with every other test, the recompile limit had pushed the optimizer to eager and failed 3 golden tests.
  - **Tests:** 98 pass outside the speed-bench file, which is still running.
- **Branch `step4-partb`, `c51c114`, on top:** the three bit-identical ideas from `STACK_IDEAS.md`, each opt-in:
  - `--moe-count-sort`: dispatch by a one-hot cumsum, with no argsort and no histc;
  - `--fused-grad`: the expert weight gradients go straight into an fp32 buffer that starts at -0.0;
  - `--compile-mode=reduce-overhead`: CUDA graphs.
  - `scripts/moe_speed_bench.py --part=partb` times dense, the bench stack, the port and each idea, with the weight cache compiled, and checks bit-identity to the port by deterministic training.
  - **CPU:** count sort and fused grad bit-identical to the port, eager and compiled (bf16, with the fused buffers active); the part runs end to end at depth 2; 6 tests pass.
- **Planned GPU runs, after Step 4a, each to be confirmed before it starts:**
  - Part A: the rounding check of the port against the bench stack, one depth-12 training trial and a depth-16 timing. About $3.50; stop and ask past $6.
  - Part B: `--part=partb` at depth 16 and at depth 24 with the training batch. About $11-13; stop and ask past $18.

### 2026-12-22 20:34: Step 4a check 6, Stage 1 at 36 of 42

- **Spend and pod time:** the runner's spend is $74.93 of $230 after 43 trials (7 in Stage 0, 36 in Stage 1; the 37th, `shared_lr_mult` 2.0, is running). Pod time since the first trial is 17.36 h ($76.22), 1.7% ahead of spend.
- **Files and disk:** no STAGE_1.md or STOPPED.md yet. Disk is at 34% (126 of 373 GB). The watcher is running.
- **Stage 1 results since check 5** (raw delta):
  - hurt: `expert_init_scale` 0.2 (+0.000738), `shared_init_scale` 0.2 (+0.000605), `shared_lr_mult` 1.5 (+0.000876) and 0.5 (+0.002775), `expert_lr_mult` 0.5 (+0.006831);
  - neutral: none;
  - helped: none.
- **Step-time guardrail failures:** two Stage 1 trials failed the base2 runner's 2% step-time guardrail: `shared_init_scale` 1.0 (1184 ms, raw -0.000229) and `moe_balance_coeff` 3e-3 (1174 ms). Base3 relaxes this cap to 10%.
- **CPU contention from this session's tests:** the stack-port tests ran on CPU from about 16:45 to 20:33 (GPU hidden, lowest priority). Over that time, trials took 22.9-25.2 min against 22.5-22.7 min before, about 1-2.5 min and $0.10-0.18 extra each. Step times were 1154-1184 ms against 1147-1167 ms before.
  - `shared_init_scale` 1.0 (1184 ms) ran in that window, so its guardrail failure may be partly this session's doing. Its step-time and equal-time verdicts are suspect.
  - I stopped the remaining test run. No more CPU-heavy work runs while trials run.
- **Branch not pushed:** `moe-tune` was not pushed, because HEAD is the transient trial commit `54fa091`. `origin/moe-tune` stays at `50815e2`.
- **Next:** Stage 1 should end around 22:55.

### 2026-12-22 21:20: Step 4a pause after Stage 1; trials slowed by this session's CPU tests

- **The user decided:**
  - pause Step 4a at the end of Stage 1;
  - use the pause for the speed-bench fixes and the stack's checks, with or without the GPU;
  - rerun every trial this session's CPU-heavy tests affected;
  - then go on to Stage 2.
- **Agent told (21:00):** finish Stage 1's last 4 trials (ending about 22:40), write `run_records/tune/PAUSED.md` and wait. It must not write STAGE_1.md or touch git until the reruns are done. The agent's claim that `moe_balance_coeff` 3e-3 ran near the window is wrong: it ran 11:54-12:17, with no test running.
- **Overlap evidence:** this session's CPU-heavy runs, from the transcript, were 05:56-06:06, 10:17-10:26, 16:43-16:56 and 17:36-20:34 UTC. Each trial's timed steps were matched against those windows. Step medians in the overlap were checked against the same trial's clean steps, and against start-of-run slowdowns in trials that had no overlap.
- **Affected, to rerun (12, Stage 1):**
  - tail of the run: `router_score_softmax` (overlap steps median +20 ms, a 3.8 s step) and `expert_init_scale` 0.8 (+17 ms, steps up to 4.7 s);
  - start of the run: `router_logit_scale` 0.5 (+13 ms, a 1.6 s step), `expert_init_scale` 1.0 (a 5.4 s step) and `shared_lr_mult` 2.0 (first ~130 steps at 1,400-1,480 ms);
  - most or all of the run: `expert_lr_mult` 1.5, and `shared_init_scale` 0.8 and 1.0, `expert_lr_mult` 0.5 and 2.0, `shared_lr_mult` 0.5 and 1.5.
- **Overlapped but not affected:**
  - `shared_init_scale` 0.2: last 1.5 min, no change in its step times.
  - `s0_moe_full_b`: last ~3 min, median unchanged at 1147.5 ms.
  - `s0_dense_full`: first ~5 min, median +0.4%, but no rule uses the dense step time.
- **What CPU load changes:** step times, and through them the 2% step-time guardrail and the equal-time delta, not val_bpb.
- **Cost of the reruns:** about $20 of the runner's spend ($1.65 each). That would take the worst case to about $242, against the $230 stop.
- **During the pause, on the GPU:** `run_records/run_speed_D.sh` on `step4-partb` `792d097` (adds the port as a rounding-check candidate). It refuses unless PAUSED.md exists, no trial is running and the GPU is free.
  - Part A rounding check, determinism part with the stack and the port: about $2.
  - Part B, the `partb` part at depth 16 and at depth 24 with 524,288 tokens: about $8.
  - The stack's d12 half trial (`--moe-fast --cache-weights=compiled`): about $1.70.
  - The GPU-visible `test_step0` and `test_moe_stack`.
  - About 2.7 h in all.
- **On CPU:** the full test suite runs while the rounding check runs. The timing parts wait for it to finish.

### 2026-12-22 21:35: Step 4a stop raised to $250

- **The user decided:** raise the runner's stop from $230 to $250, to cover the 12 reruns (about $20). Without the raise, the worst case of about $242 would pass the stop.
- **Commit:** `3796182` on `moe-tune-2c`, tag `step4a-2c-base4`, pushed. It sets `BUDGET_USD` to 250, and the code base tag moves to base4 so the code gate's diff stays clean. In `program.md`, the check trial becomes `s0_moe_half_base4`. The model code and protected blocks are unchanged from base3.
- **Reruns:** they run on the Stage 1 pin, like the rest of Stage 1. The agent resets to base4, not base3, after them.
- **Step 4 branch:** `step4-stack` was cut from base3 and will take this change when the kept variants are merged.

### 2026-12-22 21:55: Step 4 speed: the stack without its merged router matmul

- **The user asked:** about the stack's inexactness, then approved a flag that leaves out the one piece that rounds differently: the router's logits taken from the shared expert's first matmul. No CPU-heavy work while trials run.
- **The change:** `step4-partb` `b276ff5` adds `--moe-no-router-shared` (`GPTConfig.moe_router_shared`, default True), which keeps the router's own matmul under `--moe-fast`. The bench gets a `port-exact` variant.
  - In the `partb` part it is timed against the port at depth 16 and depth 24.
  - In the determinism part it is a candidate, checked for bit-identity with the pinned code.
- **Not yet checked:** the code parses; the new test (`port-exact` bit-identical to the default path, eager, CPU) is written but not run. It runs during the pause with the other CPU tests.
- **Pause plan:** `run_speed_D.sh` now checks out `b276ff5`, and the determinism part has 3 candidates: stack, port and `port-exact`. This adds about 20 minutes and $1.50 to the pause.

### 2026-12-22 21:37: Step 4a check 7, Stage 1 at 38 of 42

- **Spend and pod time:** the runner's spend is $78.28 after 45 trials (7 in Stage 0, 38 in Stage 1). The 39th, `expert_wd_mult` 0.5, is running. Pod time is 18.41 h ($80.81), 3.2% ahead of spend, most of it the running trial.
- **Files and disk:** no STAGE_1.md, PAUSED.md or STOPPED.md yet. Disk is at 34%. The watcher is running.
- **Results since check 6:**
  - `shared_lr_mult` 2.0: +0.003449, hurts; it is on the rerun list.
  - `expert_wd_mult` 0.0: +0.001981, hurts, at 1148.4 ms. It ran with no CPU load from this session.
- **Next:** 3 trials after this one, so the pause should start about 22:45.
- **Branch not pushed:** `moe-tune` was not pushed, because HEAD is the transient trial commit `b2b4764`.

### 2026-12-22 22:50: Step 4a paused after Stage 1; speed session D started

- **Agent paused:** `PAUSED.md` at 22:49. All 42 Stage 1 trials are done, with $84.83 spent; no trial is running and git is clean at `50815e2`.
- **Last Stage 1 trials** (raw delta):

  | Trial | Delta | Verdict |
  |---|---|---|
  | `expert_wd_mult` 0.5 | +0.000672 | hurts |
  | `expert_wd_mult` 2.0 | +0.000012 | neutral |
  | `expert_momentum_scale` 0.5 | +0.002550 | hurts |
  | `expert_momentum_scale` 2.0 | +0.002311 | hurts |

  None of them overlapped this session's CPU work.
- **Speed session D:** `run_speed_D.sh` started at 22:50 in tmux `speedD`, on `step4-partb` `b276ff5`. The rounding check (determinism part: stack, port, port-exact) runs first.
- **CPU tests alongside it:** the `step4-partb` test suite and base4's `test_moe_tune.py` run during the rounding check, with the GPU hidden. The timing parts wait for them to finish.

### 2026-12-22 23:35: Speed session D, rounding check and CPU tests

- **Rounding check** (determinism part, depth 16, 22:50-23:26, about $2.60; the part's own step timings ran under CPU load and are not used):
  - **Deterministic training:** the pinned code repeats exactly. The stack, the port and `port-exact` have the same losses over 3 steps but not bit-identical weights. Session B found the same for its plain `exact` dispatch, now the default path: torch.compile fuses changed code differently. So no code change is bit-identical in compiled GPU training, `port-exact` included.
  - **Fast path, 50 steps, against the pinned code's own spread** (weights 7.28e-02, loss 8.34e-03; the pass bar is 2x): the stack is 0.94x/0.63x, the port 1.14x/1.73x and `port-exact` 1.03x/1.57x. All three pass, so all three qualify under rule C2.
- **CPU tests** (GPU hidden, during the rounding check):
  - `step4-partb`: 137 pass and 10 skip, including the speed-bench tests that never finished before. The new `port-exact` test passes: bit-identical to the default path in eager CPU training.
  - base4's `test_moe_tune.py`: 22 pass.
- **Timing:** the Part B timing parts started at 23:33 with the machine otherwise quiet.

### 2026-12-23 00:20: Speed session D, Part B at depth 16

`partb` part, depth 16, 524,288 tokens per step, weight cache (compiled) everywhere, 2 processes each (23:33-00:18, about $3.30, no CPU load):

| Version | ms | Spread | MoE/dense | vs port | Bar (1%) | Bit-identical to port (deterministic) |
|---|---|---|---|---|---|---|
| dense | 1784.7 | 3.5 | | | | |
| bench stack | 1984.4 | 1.3 | 1.1119x | | | True |
| port | 1986.5 | 1.0 | 1.1131x | | | |
| port-exact (no merged router matmul) | 1999.9 | 0.4 | 1.1206x | +13.4 | | False |
| port + count sort | 1988.2 | 3.5 | 1.1141x | +1.7 | not met | False |
| port + fused grad | 1981.0 | 0.4 | 1.1100x | -5.5 | not met | True |
| port + CUDA graphs | failed: worker segfault (exit -11) after 59 s, before step 1 | | | | | |
| port + count sort + fused grad | 1983.4 | 5.5 | 1.1114x | -3.1 | not met | True |

- **The port reproduces session C:** it is bit-identical to the bench stack, and dense and the stack match session C to 0.1-0.3%.
- **The merged router matmul is worth 13.4 ms (0.7%)** at depth 16.
- **Count sort is not bit-identical on the GPU**, even though it was on CPU (eager and compiled); count sort with fused grad is. The cause is not known, perhaps the compiler's fusion. It saves nothing at depth 16 either way.
- **CUDA graphs:** not debugged. The crash log ends at model setup.
- **Next:** depth 24 at 524,288 tokens started at 00:18.

### 2026-12-23 01:35: Speed session D, Part B at depth 24

`partb` part, depth 24 at 524,288 tokens (micro-batch 8), weight cache (compiled), 2 processes each (00:18-01:27, about $5.00):

| Version | ms | Spread | MoE/dense | vs port | Bar (1%) | Bit-identical to port (deterministic) |
|---|---|---|---|---|---|---|
| dense | 5133.7 | 0.7 | | | | |
| bench stack | 6023.5 | 3.2 | 1.1733x | | | True |
| port | 6023.9 | 0.8 | 1.1734x | | | |
| port-exact | 6064.9 | 18.6 | 1.1814x | +41.0 | | False |
| port + count sort | 5979.5 | 1.2 | 1.1648x | -44.4 | not met | True |
| port + fused grad | 5897.3 | 4.7 | 1.1487x | -126.6 | **PASS** | False |
| port + CUDA graphs | failed again: segfault (exit -11) after 68 s; its 3-step deterministic run worked | | | | | |
| port + count sort + fused grad | 5860.6 | 8.8 | 1.1416x | -163.3 | **PASS** | True |

- **Bit-identity is not a stable property here:**
  - count sort is identical at depth 24 but not at 16;
  - fused grad is identical at 16 but not at 24;
  - CUDA graphs is identical at 16 but not at 24;
  - count + fused grad is identical at both.

  Losses are identical over 3 steps everywhere. This fits compiler fusion changing rounding when the graph changes, as with session B's `exact`. On CPU, count sort and fused grad are bit-identical to the port.
- **Fused grad helps more at depth 24:** -126.6 ms (2.1%) against -5.5 at depth 16. With count sort, -163.3 ms (2.7%), taking MoE/dense from 1.173x to 1.142x. As the agent's STACK_IDEAS.md predicted, the gain grows with expert parameters times micro-steps.
- **The merged router matmul** is worth 41 ms (0.7%) at depth 24.
- **Depth 24 vs session C:** the stack reproduces session C's 6031.0 ms within 0.1%. Dense (5133.7) is 0.9% below C's 5180, perhaps the weight cache.
- **CUDA graphs:** the step worker crashes within its first minute, during compile or warm-up, so the profiler is probably not the cause; not debugged. The agent estimated about 80 ms at depth 24.

### 2026-12-23 02:00: Speed session D done; Step 4a resumed with the 12 reruns

- **Session D:** `run_speed_D.sh`, 22:50-01:50, 2.99 GPU-hours, $13.13.
  - Part A: rounding check plus the d12 trial plus tests, about $4.80 of the $6 limit.
  - Part B: 23:33-01:27, $8.30 of the $18 limit.
- **The stack's d12 half trial** (`--moe-fast --cache-weights=compiled`, the runner's command):

  | | Stack | Baseline |
  |---|---|---|
  | val_bpb | **0.899908** | 0.900037 (delta -0.000129, within the 0.0005 threshold) |
  | Median step | **1075.8 ms** | 1148 ms (6.3% faster) |
  | Training time | 15.05 min | 16.03 min |
  | val curve (steps 210/420/630) | 1.0939 / 0.9934 / 0.9314 | 1.0971 / 0.9940 / 0.9313 |

- **GPU-visible tests:**
  - `test_step0` passes, including the approved `test_every_parameter_trains` fix.
  - `test_moe_stack` failed 5 tests, all from the test environment:
    - FlashAttention 3 was called on the tests' CPU models;
    - the eager subprocess compiled the optimizer without setuptools;
    - one test's `monkeypatch.undo()` undid the SDPA patch.
  - Fixed in `1a22835` and `d783b56`, test files only. With the GPU visible, 28 pass and 1 is skipped (the compiled CPU check, which needs setuptools); on CPU, 7 pass.
- **Cleanup:** the trial's checkpoint was deleted.
- **Speed-session conclusions, for the Step 4 pin (the user decides):**
  - **The port is safe to adopt.** It is bit-identical to the bench stack on the GPU, passes the rounding check (1.14x/1.73x of the pin's spread) and matches the baseline's val_bpb at d12. It runs 6.3% faster at d12, 1.113x MoE/dense at d16 and 1.173x at d24.
  - **`port-exact`** (no merged router matmul) is not bit-identical either: no compiled change is. It passes the rounding check and costs 13 ms (d16) to 41 ms (d24), about 0.7%.
  - **Fused grad + count sort** passes the timing bar at d24 (-163 ms, 2.7%; MoE/dense 1.173x to 1.142x) but not at d16 (-3 ms). Losses match exactly; bit-identical on CPU and in deterministic GPU training at both depths.
  - **CUDA graphs** crash; not debugged.
- **Step 4a resumed at 01:58.** The agent got the rerun list, the `moe_balance_coeff` correction and the switch to base4. It started `s1_router_score_softmax_rerun`.
  - Deleting files is blocked for the agent, so it added a RESUMED line to PAUSED.md instead.
  - After the reruns: base4, STAGE_1.md, `s0_moe_half_base4`, then Stage 2.

### 2026-12-23 02:01: Step 4a check 8, reruns started

- **Spend and pod time:** the runner's spend is $84.83 of $250 after 49 trials. The runner still prints $230: the Stage 1 code predates base4. Pod time is 22.80 h ($100.10), 2.2% ahead of the runner's spend plus speed session D's $13.13.
- **Progress:** the first rerun, `s1_router_score_softmax_rerun`, is running (started 01:58). No new STAGE file. PAUSED.md is still there, with a RESUMED line.
- **Disk and watcher:** disk is at 34%; the watcher is running.
- **Branch not pushed:** `moe-tune` was not pushed, because HEAD is the transient trial commit `790f95e`.

### 2026-12-23 03:10: Step 4a paused again: tests on CPU and GPU, Muon stacked storage

- **The user decided (02:00):**
  - pause after the trial then running;
  - make every test pass on CPU and on GPU;
  - write STACK_IDEAS #7 (persistent stacked storage for the Muon groups) and check it on CPU and GPU while no trial runs;
  - clean up the old PAUSED.md, which the supervisor deleted at 02:03;
  - push `moe-tune` properly.
- **Agent:** it finished the rerun it had started at 02:42 rather than kill it, which would have left a crash record under the tag. It paused at 03:05.
- **First 3 reruns** (original raw delta in brackets): all three originals are now `discard`.

  | Rerun | Delta | Step | Guardrails |
  |---|---|---|---|
  | `router_score_softmax` | +0.002776 (+0.002902) | 1154.6 ms | FAIL, its own |
  | `router_logit_scale` 0.5 | -0.000495 (-0.000504) | 1152.0 ms | PASS |
  | `expert_init_scale` 0.8 | -0.001814 | 1141.3 ms (originally 1157.3) | PASS |

- **Why `moe-tune` was not pushed:** in Stage 1 its head is a temporary trial commit that the runner resets after each trial. Pushing one would leave the remote ahead of the branch, and the next push would then need a force. The branch itself does not change.
- **New push rule:** push the last kept commit, that is, HEAD, or HEAD~1 when HEAD is a `trial ...` commit. Kept commits form one line, so every push is a fast-forward. `origin/moe-tune` stays at `50815e2` until the agent moves to the next base. That base descends from `50815e2` (checked), so the push will be a fast-forward. No pin moves.
- **Item 2 code** on `step4-partb`, uncommitted until tested: `--muon-stacked` makes each Muon group's parameters views of one stacked tensor, and its gradients accumulate into one buffer that starts each step at -0.0. The step therefore stacks and copies nothing.
  - `DistMuonAdamW`: the reduce_scatter reads that buffer, and the all_gather writes in place into the parameters.
  - fused_grad buffers are moved into the group's buffer.
  - moe_diag now reads fused_grad buffers: before this, the routed experts' gradient norm read 0 under `--fused-grad`, a Part B diagnostics bug.
  - Bench part `mstack`.
- **Tuning base:** gets the `test_every_parameter_trains` fix and the golden-run dynamo reset. That will need a base5 tag, if the tests pass.

### 2026-12-23 07:37: Pause 2 done: every test passes, Muon stacked storage measured (speed session E)

- **Tests:** they now pass both on CPU and with the GPU visible. That is the same behaviour as before; only the test setup changed.

  | Branch | CPU | GPU visible |
  |---|---|---|
  | `step4-partb` `cae9d67` | 138 passed, 12 skipped | 126 passed, 24 skipped |
  | Tuning base5 `bd73e92` | 68 passed, 10 skipped | 74 passed, 4 skipped |

  - Skips: GPU-only tests on CPU; CPU-compile tests where setuptools is absent, as in the training environment; and the gloo case, which lacks an op `DistMuonAdamW` uses. Every other test runs in at least one of the two.
  - Fixes, all in tests (a new `tests/conftest.py`):
    - CPU models use SDPA: FA3 loads when a GPU is visible but has no CPU kernel.
    - Subprocesses get no GPU, so the bench's depth-2 workers run on CPU.
    - These are restored after each test: the MoE forward methods (the bench reassigns them), the compiler settings, deterministic mode, and the fp32 matmul precision. On torch 2.9, setting the precision, even to its current value, rewrites the CPU matmul setting from `none` to `ieee`, which rounds differently. That made the golden runs fail depending on test order.
    - Eager weight-cache workers run without the compiler.
    - The nccl test compiles in-process.
- **One real bug, in the new code:** with `--muon-stacked`, `--fused-grad` and count sort together, backward failed. The main-grad buffers became views of one tensor, and their shared version counter tripped `save_for_backward`'s check. `CachedCastAccum` now keeps its buffer as a plain attribute.
- **Item 2, `--muon-stacked`** (`5d0a620`): each Muon group's parameters are views of one stacked tensor, and the grads accumulate into one buffer, so the step no longer stacks or copies.
  - Eager exactness on CPU: bit-identical, alone and with count sort plus fused grad, for MoE and dense. So is `DistMuonAdamW` with nccl.
  - Speed session E, 05:47-06:42, 0.92 GPU-h, $4.03. Compiled weight cache, ms per step:

    | Depth | Version | Without | With | Saved | Bit-identical |
    |---|---|---|---|---|---|
    | 16 | Dense | 1780.1 | 1780.5 | -0.5 | no, loss diff 9.5e-07 |
    | 16 | Port + count + fgrad | 1979.7 | 1977.7 | +2.1 | no, loss diff 0 |
    | 24, 524,288 tokens | Dense | 5130.6 | 5119.3 | +11.3 (0.2%) | yes |
    | 24, 524,288 tokens | Port + count + fgrad | 5840.7 | 5832.3 | +8.4 (0.1%) | yes |

  - Below the 1% bar at both depths. Bit-identity flips by depth, as with the other options. **Not recommended for the Step 4 pin**; it stays on `step4-partb` behind its flag.
  - The diagnostics fix in the same commit (routed grad norms read 0 under `--fused-grad`) is needed whenever `--fused-grad` is adopted.
- **Tuning base5:** `bd73e92`, tag `step4a-2c-base5`, which descends from `50815e2`.
  - It changes the tests, `CODE_BASE_TAG`, and the check trial's name (`s0_moe_half_base5`).
  - Model code and protected blocks are as at base4.
- **Pause cost:** 03:05-07:37, about 4.5 pod-hours (about $20). That includes session E's $4.03; the GPU was otherwise idle while the CPU tests ran.
- **Next:** the agent gets the go. It runs the 9 reruns, resets to `step4a-2c-base5`, runs the base check, then Stage 2.

### 2026-12-23 07:37: Step 4a resumed

- PAUSED.md deleted and the go sent: the 9 reruns, then a reset to `step4a-2c-base5` (`bd73e92`), STAGE_1.md, the check trial `s0_moe_half_base5`, then Stage 2. The first rerun, `expert_init_scale` 1.0, started at once.
- The agent notes a risk: the check must land within 0.5% of 1,148 ms (at most 1,153.7 ms), but recent trials ran 1,141-1,157 ms. A slow but valid run would trigger the stop rule.
- The `/workspace/nanochat-2c` worktree was removed. Branch `moe-tune-2c` and the tag are on origin.

### 2026-12-23 07:41: Step 4a check

- **Time correction:** the two entries above first said 07:55 and 07:57. Those were estimates. The commits and the rerun's trial commit show 07:37, and the pause cost is corrected to match.
- **Progress:** $89.73 spent, 52 trials, Stage 1 reruns. The rerun `s1_expert_init_scale_1.0_rerun` has been running since 07:37 (4 of 12 reruns). No new STAGE file; no STOPPED.md or FINAL.md.
- **Pod time:** 28.47 h since the first trial, about $124.99. Spend is $106.89: the runner's $89.73, plus session D's $13.13 and session E's $4.03. The gap of about $18 is idle pod time, mostly pause 2 (about 3.6 h with no GPU job).
- **Disk:** 127 GB of 373 GB used (34%). The watcher is running.
- **Pushes:** `moe-tune`'s head is a trial commit, so the push sent the last kept commit, `50815e2`. It was already up to date.

### 2026-12-23 09:37: Step 4a check

- **Progress:** $97.80 spent, 57 trials. Stage 1 reruns: 8 of 12 done, and `expert_lr_mult` 2.0 is running. No STAGE, STOPPED or FINAL file.
- **Reruns since the last check** (delta; step time; original in brackets): every step time is now 1,139-1,144 ms, against 1,154-1,184 ms when the tests were running.

  | Rerun | Delta | Step | Guardrails |
  |---|---|---|---|
  | `expert_init_scale` 1.0 | -0.001908 (-0.001854) | 1141.1 ms (1158.8) | PASS |
  | `shared_init_scale` 0.8 | -0.000514 (-0.000631) | 1140.9 ms (1160.8) | PASS |
  | `shared_init_scale` 1.0 | -0.000207 (-0.000229) | 1142.4 ms (1184.5) | PASS; the original FAILed |
  | `expert_lr_mult` 0.5 | +0.006996 (+0.006831) | 1144.2 ms (1165.7) | PASS |
  | `expert_lr_mult` 1.5 | -0.001172 (-0.001295) | 1139.0 ms (1154.1) | PASS |

- **Pod time:** 30.41 h, about $133.51. Spend is $114.96: the runner's $97.80 plus sessions D and E, $17.16. The gap is about $18.5, unchanged since the last check.
- **Disk:** 34% used. The watcher is running.
- **Pushes:** HEAD is a trial commit; the last kept commit, `50815e2`, was already up to date.

### 2026-12-23 11:00: Stage 1 done, STAGE_1.md; Stage 2 starting on base5

- **The agent finished all 12 reruns.** The last, `expert_lr_mult` 2.0, gave -0.001147 at 1141.6 ms. It then reset to `step4a-2c-base5` (`bd73e92`) and wrote STAGE_1.md at 10:58. Spend: $104.25 of $250 over 61 trials. The check trial `s0_moe_half_base5` started at 10:59.
- **STAGE_1.md, by equal-time delta:**
  - 5 sensitive settings go into the Stage 2 greedy, in this order: `expert_init_scale` 1.0 (-0.00230), `router_init_scale` 0.5 (-0.00169), `expert_lr_mult` 1.5 (-0.00169), `moe_routed_scale` 4.0 (-0.00165), `shared_init_scale` 0.8 (-0.00092).
  - Every router-optimizer, balancing, aux-loss, `shared_lr_mult`, expert WD and momentum change hurts or is neutral, so the pin's values stand.
  - The agent expects the first, third and fourth to overlap: all three enlarge the routed branch early.
- **The agent's caveat:** 1% of step time is worth about 0.00068 of equal-time delta, which is more than the 0.0005 threshold. Settings that change no compute ran between 1,127 and 1,158 ms.
  - Clean reruns reproduced val_bpb within 0.00017, but moved the equal-time delta by up to 0.0024.
  - So Stage 2 keep decisions near the threshold can flip on step-time noise alone. The agent follows the rule as written and will report the equal-step delta next to each decision.
  - Raised with the user.
- **Paper reading ended:** the tracked `dev/autoresearch/claude_settings.json` (base5) was copied into the agent's `.claude/settings.local.json`. It denies `curl` and the arxiv skill. The old file is kept in `run_records/tune_settings_stage1.json`.
- **Pushes:** `moe-tune` pushed to `bd73e92`, fast-forward from `50815e2`. The watcher was re-armed.

### 2026-12-23 12:37: Step 4a check, Stage 2 greedy

- **Progress:** $110.70 spent, 65 trials. No new STAGE file; no STOPPED.md or FINAL.md.
- **Base5 check `s0_moe_half_base5`:** 0.900019 (delta -0.000018) at 1142.8 ms, which is 0.4% faster than 1,147.66, within the 0.5% limit. PASS.
- **Greedy so far:**

  | Trial | Adds | Delta | Eq-time delta | Step | Status |
  |---|---|---|---|---|---|
  | `s2_g1` | `expert_init_scale` 1.0 | -0.001881 | -0.002128 | 1143.5 ms | keep |
  | `s2_g2` | `router_init_scale` 0.5 | -0.001922 | -0.002399 | 1139.7 ms | discard |
  | `s2_g3` | `expert_lr_mult` 1.5 | -0.000955 | -0.001492 | 1138.7 ms | discard |

  - `g2` gains only 0.00027 over the best, below the 0.0005 threshold. At equal steps it is the same (-0.001922 vs -0.001881).
  - `g3` is worse than the best alone, as STAGE_1.md expected from the overlap.
  - `g4` (`moe_routed_scale` 4.0) is running.
- **Pod time:** 33.41 h, about $146.65. Spend is $127.86: the runner's $110.70 plus sessions D and E. The gap is about $18.8, steady.
- **Disk:** 34% used. The watcher is running.
- **Pushes:** `moe-tune` pushed to `73ba560` (`s2_g1`, kept), fast-forward from `bd73e92`.

### 2026-12-23 14:40: Stage 2 keep rule changed to equal steps (user)

- **The user agreed (14:30):** Stage 2 keeps on the equal-step delta, and step time is a guardrail only (the 10% cap). Reason: the caveat in STAGE_1.md. Same-compute trials ran between 1,127 and 1,158 ms, and 1% of step time is worth about 0.0007 of equal-time delta, more than the 0.0005 threshold. Stage 2c, Stage 3 and the winner still use the equal-time delta, because code changes can change the real step time.
- **Base6:** `8866616`, tag `step4a-2c-base6`, built on the current best `s2_g1` (`73ba560`) so that `moe-tune` stays fast-forward.
  - It changes only `program.md` (Stage 2 keep rule; the Stage 2c rule now spelled out) and `CODE_BASE_TAG`.
  - Model code is as at base5, so there is no new check trial and no tests to run. Branch and tag are pushed; the worktree was removed.
- **Stage 2 so far** ($118.75, 70 trials; 8 decided):
  - Rechecked under the new rule, none changes. The best stays `s2_g1` (`expert_init_scale` 1.0, -0.001881).
  - The closest were `g2` (`router_init_scale` 0.5, -0.001922) and `j1` (`moe_balance_final_frac` 0.1, -0.001992): 0.00004 and 0.00011 better, below 0.0005.
  - The rest: `g4` (`moe_routed_scale` 4.0, +0.001792); `g5` (`shared_init_scale` 0.8, +0.000267); `r1` (`expert_init_scale` 1.25, -0.000352); `r2` (0.7, -0.001414); `g3` (`expert_lr_mult` 1.5, -0.000955).
- **The agent was told:** decide `s2_j2` under the new rule, reset to base6 (re-committing knobs only if `j2` is kept), re-read the rules, and carry on. It acknowledged at 14:38 and is updating its decision script.

### 2026-12-23 14:55: Step 4 pin contents decided (user)

- **The Step 4 speed code:** the port in its exact form (`--moe-fast --moe-no-router-shared`), plus count sort (`--moe-count-sort`) and the fused gradient (`--fused-grad` with `--cache-weights`), with the diagnostics fix.
- **Left out:**
  - router_shared: it saves under 1% (13-41 ms) and is the one part of the port that changes routing numerics.
  - CUDA graphs: the worker crashes.
  - Muon stacked storage: saves 0.2% or less.
- **To do before Step 4b:** merge this into the Step 4 pin after 4a, and time count sort and the fused gradient on top of port-exact; they were timed on the regular port (about 30 min of GPU).
- **The user is arranging 8 H100s for 4b and 4c** (set on 2026-12-21). Not yet priced.

### 2026-12-23 14:58: M4b intermediate checkpoints deleted (user)

- At the user's request, M4b's step-4,000 and step-6,000 checkpoints (model, optimizer and meta files) were deleted. That freed 14.6 GB: `/workspace` went from 127 to 120 GB used. Every run now keeps only its final checkpoint.

### 2026-12-23 15:37: Step 4a check

- **Progress:** $123.59 spent, 73 trials. Stage 2: 11 decided and `s2_j5` running (`expert_lr_mult` 1.25), so 12 of 20 used. No new STAGE file; no STOPPED.md or FINAL.md.
- **Since 14:36** (equal-step delta; the gain over the best, `s2_g1` at -0.001881, is in brackets): all three discarded.

  | Trial | Adds | Delta |
  |---|---|---|
  | `j2` | `router_logit_scale` 0.5 | -0.002129 (0.00025) |
  | `j3` | `expert_wd_mult` 2.0 | -0.002175 (0.00029) |
  | `j4` | `router_init_scale` 0.5 and `router_logit_scale` 0.5 | -0.002067 (0.00019) |

  - The old equal-time rule would also have discarded them. `j3` came closest: 0.00049 against 0.0005.
  - Pattern: several additions each gain 0.0002-0.0003, all below the threshold.
- **Pod time:** 36.41 h, about $159.85. Spend is $140.75 (runner plus sessions D and E). The gap is about $19.1, steady.
- **Disk:** 113 GB used (31%). The watcher is running.
- **Pushes:** `moe-tune` stays at `8866616` (base6, the current best's commit). Already up to date.

### 2026-12-23 16:05: Held-out val_bpb added to Step 4c (user)

- **The question (user):** 4a tunes MoE's settings on the same validation shard and tokens that Step 4c reports val_bpb on.
  - It does: the last shard, fixed, and base_train's 80 x 524,288 tokens.
  - The likely bias is small: a large shard, and fresh runs at another size. But it only favours MoE, since dense was not tuned here. CORE is already held out.
- **Decided:** after 4c, score both final checkpoints on one training shard that neither run read. Report it next to the usual val_bpb. PROPOSAL Step 4c updated.
- **`scripts/heldout_eval.py`**, on `step4-partb` (`a96dda3`), for the Step 4 pin:
  - It uses base_train's val loader and `evaluate_bpb`, pointed at the chosen shard.
  - It refuses a shard any given run read, using each checkpoint's data seed and loader position.
  - Checked on the study's checkpoint metadata, loading no model: D1, M1, M4, DT, LT and M4b read 43-196 shards, and 47 shards remain unread by all six (up to `shard_00299`).
  - A full GPU run waits for a free GPU (at the pin build).
- **Caveat:** if a 4c run reads every training shard (a second epoch), no shard is held out, and the script stops. To check when 4c is priced.

### 2026-12-23 17:05: Micro-batch 16 for MoE at depth 24 added to the Step 4 pin work (user)

- **The issue:** at depth 24 (the 4c size), dense fits micro-batch 16 but MoE only 8, about 196 MiB short. Each expert then sees about 2K tokens per matmul instead of about 8K at depth 16, and every per-micro-step overhead is paid twice as often.
- **Estimate** (STACK_IDEAS #1): about 8% faster MoE steps at depth 24, and the MoE / dense gap about 4.6% smaller. The GQA probe showed the same direction (MoE -8.0%, dense -3.4%).
- **The total batch (524,288) stays fixed:** it is a learning setting.
- **Decided:** free the memory as part of the pin build, after 4a. Then check speed and exactness on the GPU. Any candidate that changes `gpt.py` (dense) goes to the user first.

### 2026-12-23 17:20: Stage 2 done, STAGE_2.md

- **Stage 2:** 17 of 20 trials. Spend: $131.71 of $250. The agent stopped 3 early to keep budget for 2c, 3 and 4.
- **Best:** `s2_j7` (`405a69c`), with val_bpb 0.897626 (equal-step -0.002411, equal-time -0.002815). Its settings:
  - `expert_init_scale` 1.0;
  - `expert_wd_mult` 2.0;
  - `router_logit_scale` 0.5;
  - `moe_balance_final_frac` 0.1.
- **How it got there:**
  - Of Stage 1's five helpers, only `expert_init_scale` 1.0 survived. `expert_lr_mult` and `moe_routed_scale` now hurt (they overshoot with the larger init), and `shared_init_scale` 0.8 hurts.
  - The other three settings were neutral alone. Their small gains added up, and `j7` cleared the threshold by 0.00003.
  - The agent flags that margin as well inside the noise: same-seed spread 0.000156; reruns moved up to 0.00017. Stage 3's full-length runs are the real test.
- **Two extra trials, at the user's suggestion to the agent:** `expert_wd_mult` 3.0 hurts (+0.00095), and `router_logit_scale` 0.35 is neutral (+0.00030). So 2.0 and 0.5 stand.
- **Guardrails:** all passed. `j7` has the highest worst-layer imbalance, 2.065 against the cap 2.62.
  - The larger expert init removed the pin's near-dead layer-0 expert: its lowest mean gate rose from 0.11 to 0.33.
  - The last layer's routed / shared ratio stays low (0.44). Stage 2c targets this.
- **Stage 2c:** it keeps on the equal-time delta, so the bar is -0.003315. Under program.md the agent goes on without review; the supervisor reviews kept variants while it works, and the user decides on adoption.
- **Pushes:** `moe-tune` at `405a69c` (up to date). The watcher was re-armed.

### 2026-12-23 18:37: Step 4a check, Stage 2c at 2 trials

- $135.09 spent, 64 + 17 + 2 trials; `s2c_gate_logit_norm` (3rd) at its last step.
- `default_vectors` (dv_alpha 0.15, beta 0.95): +0.003508 equal steps, 1225.87 ms (+7%), guardrails FAIL (3 dead or starved, imbalance 2.684); discarded. `router_zloss` (3e-4): -0.000398, PASS; discarded. Bar -0.003315 equal time.
- Variants are registered in `3b9e9ff` (no variant selected); `moe-tune` stays at `405a69c` until one is kept.
- Pod 39.41 h, $173.00, against $152.25 (runner plus speed sessions D and E); gap $20.75, steady. Disk 31%.

### 2026-12-23 20:15: Stage 2c extended (user)

- 6 variants discarded by 20:06 ($141.67); the agent planned to end Stage 2c after `relu_p2.5` (7 of 40 trials).
- The user had a note typed into the agent's session (tmux `tune`): work through its untried INDEX.md ideas and `program.md` examples, tune and combine the near-misses (`router_wd`, `expert_hidden_rmsnorm`); end Stage 2c when ideas run out, at 40 trials or at $230 spent. Keep rule unchanged; `program.md` not edited.
- $230 leaves $20 for Stage 3 (about $22) and Stage 4 (about $9) under the runner's $250 stop.

### 2026-12-23 20:20: Step 4a stop $265, base7 (user)

- `518c874` (tag `step4a-2c-base7`, branch `moe-tune-2c`, on top of `3b9e9ff`): `BUDGET_USD` 250 -> 265, `CODE_BASE_TAG` base7; `program.md` Stage 2c item 7 (end when ideas run out, at 40 trials or $230), stop text, item 4's tag (said base2). `moe.py` unchanged; checked by compile only (trial running; the runner's code gate runs the golden tests before the next trial).
- Second note typed to the agent: reset to base7 once `relu_p2.5` is discarded and treat it as the current best. The agent acknowledged.

### 2026-12-23 20:25: Stage 2c, agent on base7

- `relu_p2.5`: -0.003178 equal steps but 1171.12 ms (+2%), about -0.0018 equal time; discarded. The agent moved to base7 and queued 17 trials (new code variants first; the stage would reach about 25 trials, $171); the first is a faster relu^2.5 (`relu_impl` mul).
- Third note to the agent (user): it can write new code in the seams; speed up variants that win at equal steps but lose on time, and target diagnosed problems without a paper.

### 2026-12-23 21:25: Stage 2c keeps `relu_p2.5_mul`

- `s2c_relu_p2.5_mul` (`3cef38c`): routed experts use relu(h)^2.5, computed as r * r * sqrt(r) (r = relu(h), sqrt clamped at 1e-12). val_bpb 0.896738, equal steps -0.003299, equal time -0.003635 (bar -0.003315), 1142.02 ms, imbalance 1.799, no dead or starved experts; kept. `routed_shared_min` 0.281 (j7 0.44). The pow version (`relu_p2.5`) was 2% slower and missed. Reviewed: seam-only, pin path unchanged.
- `relu_p3_mul`: -0.001820, discarded. Running: `relu_p2.5_both` (shared expert too). New bar -0.004135 equal time.
- `moe-tune` pushed to `3cef38c` (fast-forward, includes base7). $146.63 spent.

### 2026-12-23 21:37: Step 4a check, Stage 2c at 10 trials

- $148.28 of $265 spent over 88 trials (Stage 2c: 10 trials, 1 kept). `relu_p2.5_both` (shared expert too): -0.002228, discarded. Next, `s2c_r25_gate_floor_0.2` (relu^2.5 plus a gate floor), in the code gate since 21:36.
- Pod 42.41 h, $186.16, against $165.44 (runner plus speed sessions D and E); gap $20.72, steady. Disk 31%. `moe-tune` at `3cef38c`.

### 2026-12-24 00:37: Step 4a check, Stage 2c at 19 trials

- $159.74 of $265 spent over 95 trials (Stage 2c: 19, 1 kept). Since 21:37, 8 variants on relu^2.5, all discarded (equal steps): gate floor -0.002594; last-layer routed boost -0.003296; adaptive bias step -0.003222; gate revive -0.001975 (FAIL, 6 dead or starved); quantile balance -0.001390 (FAIL, 10 dead or starved, imbalance 3.762), rerun with a stride of 8 -0.003274; edge-layer bias step -0.003210. Several tie relu^2.5 (-0.003299); none reaches the bar (-0.004135 equal time). Running: bias decay.
- Pod 45.41 h, $199.33, against $176.90 (runner plus speed sessions D and E); gap $22.43 (+$1.71 since 21:37: code-gate gaps). Disk 31%. `moe-tune` at `3cef38c`.

### 2026-12-24 03:37: Step 4a check, Stage 2c at 26 trials

- $171.13 of $265 spent over 102 trials (Stage 2c: 26, 1 kept). Since 00:37, 7 more on relu^2.5, all discarded (equal steps): bias decay -0.003246; bias clamp -0.003198; router zero init -0.000195 (FAIL, 6 dead or starved, imbalance 3.432); nonzero `w_down` init -0.001160 worse (FAIL, 2); routed/shared normalization -0.003040; global aux -0.003287; router wd 2e-3 -0.003291. Routing and balancing variants tie relu^2.5 (-0.003299); init variants hurt. Running: relu^2.5 plus hidden RMS norm.
- Pod 48.41 h, $212.50, against $188.29; gap $24.21 (+$1.78 in 3 h, code-gate gaps). Disk 31%. `moe-tune` at `3cef38c`.

### 2026-12-24 06:37: Step 4a check, agent waiting for the user

- $182.39 of $265 spent over 109 trials (Stage 2c: 33, 1 kept). Since 03:37 (equal steps): relu^2.5 + hidden RMS norm -0.003627 but 1163.27 ms; leaky ReLU² -0.002302; RMS norm detached -0.003399, with router wd -0.003529; on ReLU² (j7): last-layer boost -0.002509, edge bias step -0.002436, adaptive bias step -0.002270, at 1122-1127 ms. All discarded.
- Host load average fell from about 25 to 8.5 (no CPU work in this container); step times moved by about 20 ms, worth about 0.0015 equal-time delta. `s2c_relu2_edge_bias_step_3` (j7 plus a neutral idea) ranks first among code variants on equal time, -0.003963, from its 1122 ms.
- GPU idle since 06:12: the agent asks the user (in its session) how to fill Stage 3's second code-variant slot: by equal-step delta (`s2c_r25_hrms`), the rule as written (`s2c_relu2_edge_bias_step_3`), or a settings-only configuration; a second question, "Noise keep".
- Pod 51.41 h, $225.68, against $199.55; gap $26.13. Disk 31%. `moe-tune` at `3cef38c`.

### 2026-12-24 07:12: GPU idle an hour

- The watcher fired: GPU idle since 06:12, the agent still waiting on its Stage 3 question to the user. Watcher re-armed.

### 2026-12-24 07:25: Stage 2c done, STAGE_2c.md; Stage 3 running

- STAGE_2c.md (07:24): 31 of 40 trials, $50.68 (total $182.39); ended because the ideas ran out. Kept: `s2c_relu_p2.5_mul` (`3cef38c`), relu^2.5 in the routed experts as r·r·√r: equal steps -0.003299, equal time -0.003635 (j7 -0.002815). Every other idea was neutral, worse, or gained at equal steps and lost on time (hidden RMS norm -0.003627 at 1163 ms).
- User decisions in the agent's session (2026-12-24): a keep also needs an equal-step gain over the best (timing noise; no trial affected); Stage 3 runs both candidates for the second code slot, `s2c_relu2_edge_bias_step_3` (first by equal time) and `s2c_r25_hrms` (first by equal steps). The runner caps code variants in Stage 3 at 2 (`STAGE_3_MAX_VARIANTS`), so the second needs a new base; slot 8 runs last, about 5 h out. If the cap stays, the agent runs `s2c_r25_hrms`.
- Stage 3 base `a4433bf` (the full variant registry on `3cef38c`, knobs unchanged); `s3_1` (relu^2.5, full length) started 07:24. GPU idle 06:12-07:24, about $5.

### 2026-12-24 08:40: Stage 3 code-variant cap 3, base8 (user)

- `f48fc7b` (tag `step4a-2c-base8`, branch `moe-tune-2c`, on top of the Stage 3 base `a4433bf`): `STAGE_3_MAX_VARIANTS` 2 -> 3, `CODE_BASE_TAG` base8; `program.md` Stage 3 gets a ninth trial so both `s2c_r25_hrms` and `s2c_relu2_edge_bias_step_3` run (`s3_1`-`s3_9`), and item 4's tag. `moe.py` unchanged. Checked by compile only (trial running).
- Known: `tests/test_moe_tune.py::test_stage_rules` still expects "at most 2" and fails at base8. The code gate runs only `-k "pin or diagnostics"`, so trials are unaffected; fix it after 4a (with the stale `moe_trial.py` approval comment).
- Fourth note to the agent: cherry-pick base8 when its driver ends after `s3_7` (about 11:30), check the diff from base8 lists only `knobs.json`, then run `s3_8` (`s2c_r25_hrms`) and `s3_9` (`s2c_relu2_edge_bias_step_3`). The agent acknowledged. `s3_2` (j7) running, ends about 08:50.

### 2026-12-24 09:37: Step 4a check, Stage 3 at 3 of 9

- $190.68 of $265 spent over 112 trials. Full length (baseline 0.852741), equal steps / equal time: `s3_1` relu^2.5 0.850709, -0.002032 / -0.003254 (1129.16 ms); `s3_2` j7 0.851203, -0.001538 / -0.002487 (1133.69 ms); `s3_3` j6 0.851058, -0.001683 / -0.001994 (1144.35 ms). All PASS. Gains are smaller than at half length (relu^2.5 -0.003299 equal steps there). `s3_4` (j3) running.
- Step times again vary with host load (1129-1144 ms for the same compute); load average now about 15.
- Pod 54.41 h, $238.85, against $207.84; gap $31.01 (+$4.88 since 06:37: most of it the 06:12-07:24 idle wait). Disk 31%. `moe-tune` pushed to `05ae6bf` (`s3_3`, fast-forward).

### 2026-12-24 12:37: Step 4a check, Stage 3 at 8 of 9

- $204.71 of $265 spent over 117 trials. Full length, equal steps / equal time: `s3_4` j3 -0.001174 / -0.001917; `s3_5` j2 -0.001639 / -0.002142; `s3_6` k2 -0.001540 / -0.002278; `s3_7` j4 -0.001580 / -0.002079; `s3_8` relu^2.5 + hidden RMS norm 0.850283, -0.002458 / -0.001642 (1163.40 ms; best at equal steps, last on time). All PASS. `s3_1` (relu^2.5) still leads on equal time, -0.003254.
- base8 brought in as `3e38912` (cherry-pick; diff from the tag lists only `knobs.json`). `s3_9` (edge bias step on ReLU²) started about 12:35.
- Pod 57.41 h, $252.02, against $221.87; gap $30.15, steady. Disk 31%. `moe-tune` pushed to `dcbefc4` (`s3_8`).

### 2026-12-24 13:16: Stage 3 done, STAGE_3.md; Stage 4 running

- Winner `s3_1` = `s2c_relu_p2.5_mul` (j7 settings plus relu^2.5 in the routed experts): full length val_bpb 0.850709, equal steps -0.002032, equal time -0.003254 (baseline 0.852741, 1149.57 ms), guardrails PASS. Runner-up `s3_2` (j7), -0.002487. 9 trials, $25.13 ($207.52 total).
- `s3_8` (relu^2.5 + hidden RMS norm) has the best val_bpb, 0.850283 (equal steps -0.002458), but its 1163 ms step puts it at -0.001642 equal time. `s3_9` (edge bias step) is j7 at equal steps (-0.001742): its half-length lead was timing.
- Rank check: Spearman 0.758 over 10 configurations (above 0.5). Gains shrink with length (j7 -0.00241 half, -0.00154 full; relu^2.5's lead over j7 0.00089 to 0.00049).
- Timing: same-compute step times 1129-1148 ms (host load 8-39); the winner ran at the fast end. At the baseline's step time its equal-time delta would be about -0.0020, still first among same-compute configurations.
- `s4_winner` (depth 16, full length, against M1) started 13:15, about 2 h. `moe-tune` pushed to `1b15994` (`s3_9`).

### 2026-12-24 15:37: Stage 4 winner not confirmed; runner-up running

- `s4_winner` (`s3_1`, relu^2.5 + j7 settings, depth 16, full length): val_bpb 0.784429, vs M1 -0.000435, vs M1 equal time -0.000318 (2050.41 ms against M1's 2043.65); bar -0.001: **not confirmed**. Guardrails PASS, imbalance 1.969, no dead or starved experts; `routed_shared_min` 0.071 (lowest of any trial). 131.1 min, $9.59.
- Per `program.md`, the agent runs the Stage 3 runner-up `s3_2` (j7, settings only) the same way: `s4_runner_up`, started about 15:31, about 2.2 h.
- $217.11 of $265 over 119 trials. Pod 60.41 h, $265.19, against $234.27; gap $30.92, steady. Disk 31%. `moe-tune` pushed to `05de568`.

### 2026-12-24 17:39: Step 4a done, FINAL.md

- **Recommendation (agent): use the pin's settings for Step 4.** Neither depth-16 run is confirmed (bar -0.001 vs M1 equal time):
  - `s4_winner` (relu^2.5 + j7 settings): val_bpb 0.784429, vs M1 -0.000435, equal time -0.000318, 2050.4 ms;
  - `s4_runner_up` (j7, settings only): 0.784879, +0.000015, equal time +0.000023, 2044.1 ms.
  - Both PASS, no dead experts. M1-M1b seed difference 0.000375.
- **Gains shrink with length and depth** (equal steps): winner -0.0033 (d12 half), -0.0020 (d12 full), -0.0004 (d16); j7 -0.0024, -0.0015, 0.0000. relu^2.5's lead over j7 holds (0.00089, 0.00049, 0.00045), but at d16 it is the whole gain, inside seed noise. The agent's suggested next test, if wanted: a second seed of `s4_winner` and M1 at d16, about $19.
- **Spend:** $226.73 of $265 over 121 trials (Stage 0 $14.57, 1 $89.68 with 12 reruns, 2 $27.46, 2c $50.68, 3 $25.13, 4 $19.21). Pod since the first trial 62.44 h, $274.11, against $243.89 with speed sessions D and E; gap $30.22 (pauses, code gates, the 06:12-07:24 wait).
- **Records:** `run_records/step4a_tune.tar.gz` (5.7 MB: `run_records/tune` with FINAL.md and every STAGE note, results.tsv, trial logs and paper summaries, plus `step4a_arxiv_ids.txt`, the 24 arXiv papers read). The papers' sources (241 MB in `~/.cache/nanochat/knowledge`) are not archived: they can be fetched again from arXiv.
- `moe-tune` pushed to `ee59d36`. Watcher and the 3-hour check stopped. GPU idle; no queued work.
- **Open for the user:** adopting relu^2.5 or not (the recommendation says no); then the Step 4 pin work.

### 2026-12-24 19:20: Step 4 pin work started (user); GPU session 1

- **The user agreed** to use the pin's settings for Step 4 (FINAL.md's recommendation): no tuned settings and no relu^2.5 in the pin. Next steps on one GPU approved, taking care not to repeat work already done.
- **Already done, not repeated:**
  - the `test_every_parameter_trains` fix: on `step4-stack` since 2026-12-22, passing with the GPU visible in session D and in the full suites at `cae9d67` (open item ticked now);
  - rounding check of the stack, the port and port-exact at depth 16 (session D, all PASS); count sort and fused grad timed on the regular port (sessions D and E: E's "port + count + fgrad" is `--moe-fast` with the merged router matmul, not port-exact);
  - heldout_eval's shard logic (CPU, on the study's metas).
- **Still to do:** timing and bit-identity of count sort + fused grad on port-exact; micro-batch 16 for MoE at depth 24; rounding check of the pin at depths 16 and 24; heldout_eval on a GPU; tests; freeze the pin; 4b/4c commands and prices.
- **Micro-batch 16 at depth 24:** the 196 MiB in session C's out-of-memory error was the failing allocation, not the whole shortfall. From session C's peaks (dense micro-batch 16 58.79 GiB; the stack about 25.5 GiB above dense at 2-4 K/V heads), the pin needs about 84 GiB at micro-batch 16 against about 79 GiB usable: about 5 GiB to free.
- **`step4-partb` `d941eb7`** (bench and tests only): `--part=pin` (dense, port-exact, the pin; timing, peak memory, pin vs port-exact by deterministic training); the pin as a rounding-check candidate (`port-exact_cache-compiled_count_fgrad`); `--part=memory` (allocator history; on out of memory, a snapshot of the live blocks by site and size). New tests pass on CPU (`select_candidates`, `live_blocks`); the existing determinism-part test passed alone (16.5 min) after printing F once, without detail, in a combined run that then hit its 20-minute timeout.
- **GPU session 1** (`run_records/run_pin_1.sh`, tmux `pin1`, started 19:19, about 20 min): the memory part at depth 24, micro-batch 16, 524,288 tokens (dense and the pin), then heldout_eval on M1 and D1.

### 2026-12-24 19:35: Pin GPU session 1 done; session 2 started

- **Session 1** (19:19-19:30, 0.17 GPU-h, about $0.76; `run_records/moe_pin`, log `logs/pin_1.log`):
  - **Memory, depth 24, micro-batch 16, 524,288 tokens:** dense fits (peak 58.79 GiB of 79.18). The pin (port-exact + count sort + fused grad) runs out early in step 1, at 78.17 GiB. From the allocator history: step 0 peaks at 72.72 GiB, and the optimizer's state then adds 12.55 GiB (Muon momentum 8.4, AdamW 2.8), so step 1 needs about 85 GiB: **about 6-7 GiB to free.**
  - **What fills it** (step 0's peak, recorded blocks 51.8 GiB): 317 x 96 MiB (T x D bf16, about 13 per layer, 29.7 GiB), 97 x 192 MiB (T x 3,072 bf16, 18.2 GiB), the 2 GiB logits. The compiled forward saves **both the input and the output of relu²** for the shared and the routed experts (4 x 192 MiB per layer): the partitioner does not recompute them. Recomputing relu² from its input in backward would free about 9 GiB.
  - **heldout_eval, first GPU run** (shard_00299, unread by M1 and D1; 41.9M tokens each): M1 0.784075 (val 0.784864), D1 0.798364 (val 0.799244). The held-out shard scores 0.0008-0.0009 lower for both; D1 - M1 is 0.014289 held out against 0.014380 on val. The script works.
- **`step4-partb` `ac90674`** (bench only): `--mem-budgets`, the compiler's `activation_memory_budget` for the pin (below 1.0 the partitioner recomputes the cheapest saved activations); the pin part's printout no longer fails on a missing (CPU) peak, the bug the new pin-part test found.
- **Session 2** (`run_pin_2.sh`, tmux `pin2`, from 19:33, about 15 min): the memory part at depth 24, micro-batch 16, with budgets 0.9, 0.8 and 0.7. If one fits, its speed is timed against micro-batch 8 next.

### 2026-12-24 19:44: Pin session 2 done (micro-batch 16 fits with a memory budget); session 3 started

- **Session 2** (19:33-19:43, about $0.75; `moe_pin/s2`): at depth 24, micro-batch 16, the pin runs out of memory again without a budget (as in session 1). With `activation_memory_budget` 0.9, 0.8 or 0.7 it **fits: peak 66.10 GiB** of 79.18 for all three (dense 58.79). The same peak at every budget suggests one recompute plan, not a scaled one; its speed cost is not known yet.
- **Pin-part test** passes on CPU (9 min) after the printout fix.
- **Session 3** (`run_pin_3.sh`, tmux `pin3`, from 19:43, about 1.5 h, timing only, no CPU work alongside): the pin part (dense, port-exact, the pin; 2 processes each; bit-identity of the pin to port-exact) at depth 24 micro-batch 8; at depth 24 micro-batch 16 with budgets 0.9 and 0.95 (port-exact and the plain pin are expected to run out of memory there); and at depth 16.

### 2026-12-24 20:56: Pin session 3 done (timing); session 4 (rounding check) started

- **Session 3** (19:43-20:52, 1.15 GPU-h, about $5.05; `moe_pin/s3`, log `logs/pin_3.log`; machine otherwise idle, load 10-13). 524,288 tokens per step, compiled weight cache, ms per step (2 processes each):

  | Shape | dense | port-exact | pin | pin vs port-exact | pin / dense |
  |---|---|---|---|---|---|
  | depth 16 (micro-batch 32) | 1780.3 | 1989.3 | 1982.4 | -7.0 (-0.35%) | 1.114x |
  | depth 24, micro-batch 8 | 5122.7 | 6034.1 | 5866.4 | -167.7 (-2.8%) | 1.145x |
  | depth 24, micro-batch 16 | 4968.8 | out of memory | out of memory; with budget 0.9: 5730.7, 0.95: 5729.4 | | 1.153x |

  - Peak memory: depth 16 dense 47.06, MoE 57.23 GiB; depth 24 micro-batch 8 dense 36.76, MoE 59.7; micro-batch 16 dense 58.79, the pin with a budget 66.1.
  - At depth 24, micro-batch 16 saves dense 154 ms (3.0%) and the pin (with the budget) 136 ms (2.3%). The cost of the budget's recomputation can't be measured directly, as the pin without it runs out of memory.
  - **Bit-identity (3 deterministic steps):** at depth 16 the control repeats, and the pin has the same losses as port-exact but not the same weights. At depth 24 (micro-batch 8) the control does not repeat (its second run matches the pin, its first does not). At micro-batch 16 the deterministic runs ran out of memory (no budget there). So bit-identity does not settle it; the rounding check (rule C2) decides, as for the stack and port in session D.
- **Session 4** (`run_pin_4.sh`, tmux `pin4`, from 20:55, about 1 h): the determinism part for the pin (`port-exact_cache-compiled_count_fgrad`) at depths 16 and 24 (micro-batch 8, the part's default).
- **For the user:** how to run MoE at micro-batch 16 at depth 24. A compiler budget needs a `base_train` option (off by default); the alternative is a relu² recompute in `moe.py`; or keep micro-batch 8 (2.3% slower).

### 2026-12-24 21:45: Pin session 4 done: the pin passes the rounding check at depths 16 and 24

- **Session 4** (20:55-21:42, 0.78 GPU-h, about $3.44; `moe_pin/s4`, log `logs/pin_4.log`). Determinism part, candidate `port-exact_cache-compiled_count_fgrad` (the pin):
  - **Depth 16:** the pinned code repeats under deterministic training; the pin has the same losses over 3 steps but not the same weights. Fast path, 50 steps, against the pinned code's own spread (weights 8.40e-02, loss 1.57e-02): weights 0.84x, loss 0.53x. **PASS, qualifies (C2).**
  - **Depth 24** (micro-batch 8): the pinned code repeats; the pin is not bit-identical (loss diff 9.5e-07 over 3 steps). Fast path against the spread (weights 1.33e-01, loss 1.65e-02): weights 0.41x, loss 0.34x. **PASS, qualifies (C2).**
- **User (21:00): build both micro-batch-16 options.** Written on top of `ac90674` (in a separate checkout while session 4 ran), not yet committed:
  - `base_train --activation-memory-budget` (default 1.0 = unchanged) sets the compiler's budget.
  - `base_train --moe-recompute-act` (off by default): the routed and shared experts run under selective activation checkpointing (matmul outputs saved, relu² recomputed in backward). `moe.py` only, no `gpt.py` change; the path with it off is the code as before.
  - Bench options and rounding-check candidates for both. CPU: the recompute is bit-identical, alone and with the pin, eager and compiled (`tests/partb_exactness.py`; the CPU runs the experts' for-loop path, so the GPU's grouped-matmul path is first tested on the GPU). The full CPU suite runs now, while the GPU is idle.
- **Next, session 5** (`run_pin_5.sh`, about 1.5 h): at depth 24, micro-batch 16, memory and timing of the pin with the recompute, the budget 0.9, and both, with dense in the same session; then the rounding check at depth 24 for the recompute and the budget.

### 2026-12-24 21:57: Micro-batch 16 options committed; session 5a (memory) done; 5b (rounding check) started

- **`step4-partb` `f5ceb61`:** `--moe-recompute-act` and `--activation-memory-budget` (both off by default; details in the 21:45 entry), bench options, tests. Session 4 had finished, so `step4-partb` was fast-forwarded to it.
- **Session 5a** (21:43-21:54, about $0.77; `moe_pin/s5a`): memory at depth 24, micro-batch 16:
  - dense fits (58.79 GiB); the pin runs out of memory (as before);
  - **the pin with the recompute: still out of memory** (step 1, 72.9 GiB live, 3.86 GiB reserved but fragmented, failing on a 2 GiB allocation). Its compiled forward saves exactly the 48 relu² outputs fewer (648 buffers vs 696, 9 GiB), as designed, but step 1 needed about 85 GiB;
  - the budget 0.9: fits, peak 66.10 GiB; budget + recompute: fits, peak 66.10 GiB (same plan). The budget also recomputes the relu² outputs, plus about 11 GiB more (attention inputs and norm outputs, among others).
- So the recompute alone is not enough; the budget is the option that fits. Timing (session 5c) decides between the budget alone and the budget with the recompute.
- **Session 5b** (`run_pin_5b.sh`, tmux `pin5b`, from 21:55, about 30 min; the full CPU suite runs alongside, as in session D): rounding check at depth 24 for the pin with the budget 0.9.
- **Session 5c** (timing, about 30 min) follows once the CPU suite is done: dense, the pin with the budget, the recompute, and both, at micro-batch 16.

### 2026-12-24 23:10: The compiler budget fails the rounding check; micro-batch 16 at depth 24 still open

- **Full CPU suite at `f5ceb61`** (GPU hidden): 152 tests, all pass or skip (74 in a first run that hit its 60-min timeout, the other 78 in a second: 76 pass, 2 skip).
- **Session 5b** (21:55-22:25, 0.50 GPU-h, about $2.18; `moe_pin/s5b`): rounding check at depth 24 (micro-batch 8) of the pin with `activation_memory_budget` 0.9:
  - deterministic, 3 steps: the pinned code repeats; the budget changes the loss already at step 0 (10.397916 vs 10.397908) and by 5.1e-04 at step 2;
  - fast path, 50 steps, against the pinned code's spread (weights 1.38e-01, loss 1.54e-02): weights 1.62x, **loss 13.60x: FAIL, does not qualify (C2).**
  - It trains measurably differently: loss at step 10 is 7.862 against 7.996-7.998 for the three reference runs, at step 50 5.901 against 5.908-5.914. The cause is not known. On CPU (tiny model) the budget changes nothing with the pin's settings, and without the weight cache it changes every weight a little (losses by 7e-05), so the CPU does not reproduce it.
- **Session 5c** (timing) started at 23:03 and was stopped by me at once (under a minute): with the budget out, it would only have re-timed options that don't qualify.
- **Where micro-batch 16 stands:** the budget fits but does not qualify; the relu² recompute is exact (CPU) but alone is about 2 GiB short. Without micro-batch 16, the MoE pin runs at micro-batch 8 at depth 24 (5,866.4 ms, qualifies), 2.3% slower than the budget's 5,730.7. Decision with the user.
- Pin-work GPU so far: about 2.9 GPU-h, about $13.

### 2026-12-24 23:55: Recompute extended (user: go ahead); session 6 started

- **User (23:15): extend the relu² recompute to the routed experts' sorted input, then one GPU session; micro-batch 8 if it doesn't fit or qualify.**
- **`step4-partb` `8e15836`:** with `--moe-recompute-act`, the sort of the routed experts' input runs inside the recomputed part, so its sorted copy (one 96 MiB tensor per layer at depth 24, micro-batch 16, 2.25 GiB) is rebuilt in backward. Off by default, path unchanged.
  - CPU: eager bit-identical. Compiled, step 1 is identical and later steps differ by one bf16 ulp: the order in which that input's three gradients (routed, shared, router) are summed changes. (The experts' output projections start at zero, so step 1's routed gradient is exactly 0.) The test now checks the losses there (within 1e-3). Targeted CPU tests pass (37 pass, 2 skip; bench label tests 3 pass).
- **Session 6** (`run_pin_6.sh`, tmux `pin6`, from 23:53): memory at depth 24, micro-batch 16; only if the pin with the recompute fits: timing against dense (the pin part) and the rounding check (C2) at depth 24. About 1.2 h, $5.

### 2026-12-25 00:05: Session 6: still out of memory at micro-batch 16 (fragmentation); fallback to micro-batch 8

- **Session 6** (23:53-23:58, about $0.37; `moe_pin/s6`): memory at depth 24, micro-batch 16. The extended recompute works as designed: the compiled forward saves 24 buffers fewer (624 vs 648), and live memory at the failure is 70.64 GiB (72.89 before). But the pin with the recompute **still runs out of memory** in step 1, on a 2 GiB allocation (the logits) with 1.87 GiB free and **5.89 GiB reserved but unallocated** (expandable segments are on). So it needs about 72.6 GiB of 79.18 but fails on fragmentation. The session stopped at its memory gate; no timing or rounding check ran.
- **Under the agreed fallback, the MoE pin runs at micro-batch 8 at depth 24** (5,866.4 ms per step; passes the rounding check; dense at micro-batch 16, 4,968.8 ms). Both `--moe-recompute-act` and `--activation-memory-budget` stay in the code, off by default and unused by the pin.
- Pin-work GPU, sessions 1-6: about 3.05 GPU-h, about $13.40.

### 2026-12-25 00:25: Expandable segments were never on; with them, the recompute fits at micro-batch 16; session 8 started

- **User (00:10): get micro-batch 16.**
- **Finding: expandable segments have been off in every run of the study.** `base_train` and the bench set `PYTORCH_ALLOC_CONF=expandable_segments:True`, but torch 2.9.1 honours only the old name `PYTORCH_CUDA_ALLOC_CONF`, though it warns that this name is deprecated. Checked on the GPU: with `PYTORCH_ALLOC_CONF` the allocator reports `expandable_segments: False`; with `PYTORCH_CUDA_ALLOC_CONF` it is True. Session 6's snapshot at its failure: 536 segments, largest free block 2,016 MiB against the 2,048 MiB asked. Dense and MoE ran with the same allocator, so the comparisons stand.
- **Session 7** (00:17-00:21, about $0.27; `moe_pin/s7`): memory at depth 24, micro-batch 16, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set outside (no code change; checked in the snapshots): dense 58.77 GiB; the pin still out of memory; **the pin with the recompute fits, peak 72.73 GiB** of 79.18.
- **Session 8** (`run_pin_8.sh`, tmux `pin8`, from 00:21, about 1.2 h, expandable segments on for every run): the pin part at depth 24, micro-batch 16, with the recompute (dense in the same session), then the rounding check (C2) at depth 24 for the pin with the recompute. Host load was high at the start (load average 26).
- To train this way, `base_train` must set `PYTORCH_CUDA_ALLOC_CONF` (a one-line fix; it changes the allocator for dense runs too). For the user, with session 8's results.

### 2026-12-25 01:05: Session 8: micro-batch 16 with the recompute is 4.0% faster than micro-batch 8 and qualifies

- **Session 8** (00:21-00:59, 0.62 GPU-h, about $2.73; `moe_pin/s8`; expandable segments on for every run; load average 9-26):
  - **Timing, depth 24, micro-batch 16, 524,288 tokens:** dense 4,980.2 ms (spread 0.2); **the pin with the recompute 5,629.1 ms** (spread 0.8), 1.130x dense, peak 72.73 GiB. Port-exact and the plain pin run out of memory (expected).
  - Against the pin at micro-batch 8 (session 3, without expandable segments: 5,866.4 ms, 1.145x dense at 5,122.7), that is -237 ms, **-4.0%**; it is also faster than the budget at micro-batch 16 (5,730.7, which does not qualify). Dense at micro-batch 16: 4,980.2 here vs 4,968.8 in session 3 (+0.2%, other load).
  - **Rounding check, depth 24** (micro-batch 8; candidate `port-exact_cache-compiled_count_fgrad_ract`): the pinned code repeats; not bit-identical (loss diff 9.5e-07 over 3 steps, as for the pin without the recompute); fast path against the spread (weights 9.63e-02, loss 2.00e-02): weights 1.07x, loss 1.06x. **PASS, qualifies (C2).**
- **Proposed pin for MoE at depth 24:** the pin plus `--moe-recompute-act`, micro-batch 16. It needs `base_train` to set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (one line; also turns expandable segments on for dense runs, which the 4b runs would then all use). Waiting for the user.
- Pin-work GPU, sessions 1-8: about 3.8 GPU-h, about $16.40.

### 2026-12-25 02:00: Allocator fix committed (user approved); base_train smoke run at depth 24, micro-batch 16 fits

- **User (01:40): approved** setting `PYTORCH_CUDA_ALLOC_CONF`, `--moe-recompute-act` with micro-batch 16 for MoE at depth 24, and a smoke run.
- **`step4-partb` `659a84b`:** `base_train` and the bench also set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (checked on the GPU: the bench's allocator now reports expandable segments on). Applies to dense runs too. CPU: `tests/test_step0.py` 22 pass.
- **Smoke run** (`run_pin_smoke.sh`, 01:51-01:56, about $0.35, log `logs/pin_smoke.log`): `base_train` at depth 24, MoE on all layers (8 experts, top-1), micro-batch 16, 524,288 tokens (accumulation 16), `--moe-fast --moe-no-router-shared --moe-count-sort --cache-weights=compiled --fused-grad --moe-recompute-act`, 20 steps: **peak memory 74,476.71 MiB (72.73 GiB, the bench's figure)**; steps 1-19 at 5,546-5,657 ms (the bench: 5,629.1); loss 10.398 to 7.148; load imbalance 0.2031 at step 0. Its checkpoint (`smoke_d24`, 22 GB) was deleted.
- Pin-work GPU, sessions 1-8 and the smoke run: about 3.9 GPU-h, about $16.75.
- **Next:** freeze the pin; write and price the 4b and 4c commands.

### 2026-12-25 04:38: Step 4b and 4c set (user); full test suite at the pin started

- **Agreed with the user:**
  - MoE runs exactly ratio 8. That is 5,570 steps of 1,048,576 tokens, the automatic batch at depth 24, double the bench's 524,288.
  - Dense is lengthened to MoE's training time, as DT was in Step 2: `D24_STEPS` = M24's training time / 4b's dense ms per step + 11, about 6,300.
  - Full CORE (every example) every 2,000 steps and at the end.
  - The 8-GPU pod attaches this volume, so no setup.
  - Timing noise:
    - both runs on the same pod, back to back, with nothing else running;
    - GPU clocks, temperature and power logged every 30 s;
    - report and ask if D24's training time is more than 5% off M24's.
- **Pin:**
  - `step4-partb` at `659a84b`, tagged `step4-pin` after the full suite passes.
  - MoE in all 24 layers, with port-exact, count sort, fused grad, the compiled cache and `--moe-recompute-act`.
  - Dense: the compiled cache.
  - Both: micro-batch 16, no tuned settings.
- **Commands:** PROPOSAL Step 4 and Appendix A.
  - 4b:
    - dense, 300 steps (gives `t_dense`);
    - MoE, 120 steps, then resumed from step 100;
    - one full CORE on 8 GPUs;
    - heldout_eval.
- **Estimates:** scaled from the one-GPU bench, not measured on 8 GPUs.
  - Dense about 1.30 s per step, MoE about 1.47 s.
  - 4c about 6.8 h on 8 GPUs, about $238 (range $205-280); 4b about $35.
  - The rate is assumed at 8 x $4.39 per hour.
  - Full CORE per evaluation is the largest unknown: about 11-15 min, extrapolated from depth 16.
- **Not yet run on more than one GPU:** fused grad with the distributed optimizer (the gradients are attached in the step's pre-hook, before the reduce-scatter starts), and 8-rank save and resume.
- **Full test suite at `659a84b`** (`run_records/run_pin_tests.sh`, tmux `pintests`): GPU hidden, then visible. Started 04:38.

### 2026-12-25 07:42: Full test suite at the pin: 4 failures with the GPU visible, all from the test setup

- **GPU hidden** (04:38-06:11): 140 passed, 12 skipped, none failed.
- **GPU visible** (06:11-07:42): 147 passed, 1 skipped, 4 failed. This is the first GPU-visible run with setuptools; the earlier ones (`cae9d67`, base5) skipped the CPU-compile tests.
  - `test_moe_tune` golden runs (dense, MoE, diagnostics): **3 failures.**
    - The golden values were recorded on CPU in fp32. With a GPU visible, `COMPUTE_DTYPE` auto-detects bf16, and the tiny CPU models round differently.
    - They fail alone too, and the same way on `moe-tune`. They pass with `NANOCHAT_DTYPE=float32`.
  - `test_dist_muon_stacked_storage_is_bit_identical[nccl]`: **1 failure.**
    - In the full suite, earlier tests use up the compiler's recompile limit for `adamw_step_fused` (8).
    - It passes alone (20 s). Muon stacked storage is not in the pin.
- **No pin code is implicated.**
- **Fixes proposed (tests only, not yet approved):**
  - the golden runs force fp32;
  - the nccl test resets the compiler first.
- GPU time: about 3.1 h of test runs ($13.5 at the pod rate).

### 2026-12-25 08:15: Test fixes (user), diagnoses checked first; final suite started

- **Golden runs:**
  - In one GPU-visible process, patching only `COMPUTE_DTYPE` to fp32 makes the dense and MoE golden runs equal the recorded values exactly; unpatched they differ.
  - What changes is in `gpt.py` and `optim.py`: the embeddings, rotary tables, activations and Muon's orthogonalization go to bf16.
  - **Fix:** `golden_run` patches `COMPUTE_DTYPE` to fp32 in `common`, `gpt`, `optim` and `fp8` for its duration.
- **nccl test:**
  - Running `test_moe_stack.py` alone passes.
  - Running it after `test_moe_speed_bench.py::test_gqa_reaches_the_model_and_trains` (the bench's `build_training`, in-process, which runs only when setuptools is present) reproduces the failure: `adamw_step_fused` hits the recompile limit (8).
  - **Fix:** the test calls `torch._dynamo.reset()` first, as `golden_run` and `test_moe_permute` already do.
- **Targeted reruns, GPU visible:** golden 3 passed; the GQA test then `test_moe_stack.py` 10 passed, 1 skipped (gloo).
- **`step4-partb` `100bcd4`:** tests only; training code identical to `659a84b`. Pushed.
- **Final run** (`run_records/run_pin_tests2.sh`, tmux `pintests2`): the two changed files with the GPU hidden, then the full suite with it visible. About 1.6 h.

### 2026-12-25 09:50: Final suite passes; pin frozen as `step4-pin`

- **Changed files, GPU hidden** (08:13-08:23): 30 passed, 2 skipped (the nccl case needs a GPU; gloo lacks an op).
- **Full suite, GPU visible** (08:23-09:50): 151 passed, 1 skipped (gloo), none failed.
- **Tag `step4-pin`:** `step4-partb` `100bcd4`, pushed. Its training code is identical to `659a84b`. Steps 4b and 4c run from this tag.
- **Pod time for the pin's tests today:** about 5.2 h (04:38-09:50), about $23 at $4.39 per hour.
- GPU idle.

## Speed study

Separate from the study results. Nothing here changes a study run, and none of this code is in the pin. Time and cost so far: 9.42 h, $41.36.

**Rule.** Reject any change that alters model outputs beyond normal rounding (Section 9). Bit-identity is sufficient but not required. Any change to code that dense also runs applies to dense too, and needs a new pin before Step 3.

**Where it stands.** The dispatch rewrite and the weight cache both pass the rounding check. Neither is adopted; that is the user's decision. The rewrite saves about 42 ms per MoE step (2.0%), taking the slowdown from 1.160x to 1.137x. The cache barely moves the BF16 slowdown. Session C: the stack of all of them (fused + top1max + router_shared + compiled cache) qualifies under rules C1 and C2 and takes the depth-16 slowdown from 1.163x (pinned) to 1.108x; at depth 24 and the training batch, from 1.222x (exact) to 1.164x. Not adopted; the user's decision.

### Prototype (recorded 2026-12-18 20:42)

- Prototype on branch `moe-speed` (`eb6deb7`), separate from the study branch and CPU-tested only. Scope: only dispatch, sending tokens to experts, is rewritten. A fully fused version changed results at the rounding level when compiled with bf16, so the return path (combine) is unchanged. Bit-identical to the pinned code on CPU: outputs, gradients, compiled and eager, fp32 and bf16, 6 training steps. Expected saving is about 20 ms per step for the bit-identical version and about 35 ms for the fused one, a slowdown of roughly 1.16x to 1.15-1.14x. `scripts/moe_speed_bench.py` checks bit-identity on GPU and times both versions. Run it after the Step 2 gate, as described in the next item.

### Bench plan (recorded 2026-12-18 22:04)

- MoE speed bench. After the user's Step 2 gate decision and before any Step 3 run. This replaces the earlier rule to run it only from a separate worktree, for this one run.
  1. With no run on the GPU and no tracked changes, in `/workspace/nanochat`: `git fetch origin moe-speed && git checkout moe-speed`. Confirm HEAD starts with `327cf3e`.
  2. In one detached tmux session, with `tee` to `run_records/logs/speed_bench.log`: `python -m scripts.moe_speed_bench && python -m scripts.moe_speed_bench --part=weight-cache`. About 1 hour, budget $8. If it is heading past that, or anything fails, stop and tell the user. No retries with different flags.
  3. Switch back to `small-scale-moe` and confirm the pin check against `e451268` is clean.
  4. Give the user both printed summaries verbatim, including any WARNING. Add an entry here with the results, time and cost, labeled as the speed study, separate from the study results.
  5. Wait for the user's go before starting Step 3.

### MoE speed bench (2026-12-20, 02:36 to 03:35)

Branch `moe-speed` at `327cf3e`, both parts, default flags. 02:36 to 03:35 UTC, 0.98 h, about $4.30. Exit 0. Afterwards back on `small-scale-moe`, pin check clean. No study result changes. Output: `run_records/logs/speed_bench.log`, `run_records/moe_speed`.

Both parts ended with a WARNING: not bit-identical on this machine, do not adopt. The warnings apply a stricter test than the study's rule, so they mean "not yet shown", not "rejected". The rounding check below settles it.

| Bit-identity, one layer | Identical | Max difference |
|---|---|---|
| Dispatch rewrite (exact), eager | Yes | 0 |
| Dispatch rewrite (exact), compiled | **No** | 4.0 |
| Weight cache, MoE BF16, compiled | Yes | 0 |
| Weight cache, MoE with FP8 shared expert, compiled | **No** | 4.0 |
| Weight cache, one FP8 linear layer, compiled | Yes | 0 |

- Three-step training runs cannot settle it: the control (same code twice) also gives different weights. Loss differences were 0 for the dispatch rewrite and at most 2.9e-06 for the cache (control 0 and 9.5e-07).
- The bench's compiled layer checks had no same-code control, and its maximum was absolute, with no scale or tensor name. The rounding check adds both.

| Step time, median ms | Dense | MoE | Slowdown |
|---|---|---|---|
| Current code, BF16 | 1787.1 | 2073.6 | 1.160x |
| Dispatch rewrite (exact), BF16 | 1787.1 | 2031.7 | 1.137x |
| Dispatch rewrite (fused), BF16 | 1787.1 | 2028.2 | 1.135x |
| Exact, BF16, second run | 1790.3 | 2029.0 | 1.133x |
| Exact + cache (eager), BF16 | 1784.6 | 2017.2 | 1.130x |
| Exact + cache (compiled), BF16 | 1779.7 | 2022.6 | 1.136x |
| Exact, FP8 | 1653.9 | 2008.9 | 1.215x |
| Exact + cache (eager), FP8 | 1647.2 | 1985.6 | 1.206x |
| Exact + cache (compiled), FP8 | 1644.4 | 1982.0 | 1.205x |

- The dispatch rewrite saves about 42 ms per step (2.0%), above the expected 20 ms. Sorting and recombining fell from 83.9 to 45.9 ms.
- The cache saves 6.5-11.8 ms on MoE in BF16 and 23.3-26.9 ms in FP8. It also saves 5.7-10.6 ms on dense, so the BF16 slowdown barely moves.

### Rounding check (2026-12-20, 04:27:15 to 04:28:01)

Branch `moe-speed` at `103d4a6`, `python -m scripts.moe_speed_bench --part=rounding`. 46 s, about $0.06 of its $2 budget. Exit 0. Afterwards back on `small-scale-moe`, pin check clean. Output: `run_records/logs/speed_rounding.log`.

A change passes if every tensor differs from the current compiled code by no more than 1.25x the current code's own compiled-vs-eager difference, or a small floor. The limits were fixed in the script before any GPU result.

| Layer | Change | Verdict | Tensors that differ (relative difference vs the current code's own compiled-vs-eager difference) |
|---|---|---|---|
| MoE, BF16 | Dispatch rewrite (exact) | PASS | Input gradient (6.1e-04 vs 7.7e-04); router weight gradient (3.5e-03 vs 3.9e-03) |
| MoE, BF16 | Dispatch rewrite (fused) | PASS | Same two, same values |
| MoE, BF16 | Weight cache, eager and compiled refresh | PASS | None |
| MoE, FP8 shared expert | Weight cache, eager refresh | PASS | Output (5.3e-05 vs 1.4e-02), input gradient (2.1e-04 vs 1.4e-02), shared expert `w_up` gradient (3.5e-04 vs 1.7e-02) |
| MoE, FP8 shared expert | Weight cache, compiled refresh | PASS | None |
| FP8 linear | Weight cache, eager and compiled refresh | PASS | None |

- The current code compiled twice is identical in every case, so the differences come from the changes, not from GPU randomness.
- The bench's maximum of 4.0 is in gradients with values up to 1.2e+03 (router) and 8.1e+02 (`w_up`).
- FP8 scales differ between eager and compiled code for 10 of 67 weights, with no difference in the quantized bytes. That fits the cache differing only with the eager refresh.
- The check covers single layers, not full training.

### Session B (2026-12-20, 23:26 to 23:43): stopped in part 1

Branch `moe-speed` at `77bf759`, plan `dev/MOE_SPEED_PLAN.md` (B1-B6), approved by the user at about 19:10 UTC with a budget of about $14 (stop and ask past $18). The local `moe-speed` branch was 12 commits behind origin with none of its own, so it was pointed at `origin/moe-speed` instead of merged. Started after LTb and the M4b checkpoint check. 16.6 min, 0.28 h, $1.21. Afterwards back on `small-scale-moe`, pin check clean. Log: `run_records/logs/speed_B.log`.

- **B1 (`--part=determinism`) failed, exit 1.** A worker subprocess, deterministic 3-step training for the `expert_loop` candidate, exited with an error. The bench captures worker output, so the error message was not saved. Under the user's rule, nothing was retried and B2-B6 did not run. The trace breakdown, also requested, had no new traces to read.
- What B1 finished before the failure (its report is written only at the end, so these come from the order of the code and its per-step files):
  - Pinned code, depth 16: 2,080.1 ms per step normally, 2,585.4 ms with the deterministic settings (+24.3%). One process each, 30 timed steps.
  - Under the deterministic settings the pinned code repeated itself over 3 training steps: the candidate checks only run when its two hashes match. The hash values and the operator survey were not saved.
  - The `exact`, `fused`, `exact` with compiled cache, `top1max` and `router_shared` deterministic runs completed; their results were not saved.
- Likely cause, not confirmed: `expert_loop` replaces the grouped kernel with a per-expert loop that reads token counts on the host. The CPU tests could not exercise this on a GPU, since on the CPU the pinned code already uses that loop. It may also fail in B3, which times the same variant.
- **Cause found (2026-12-21, 00:08 to 00:09 UTC, 51 s, about $0.06),** approved by the user: the failing worker alone, same config, output kept (`run_records/logs/speed_B_expert_loop.log`). `torch.OutOfMemoryError` in the first backward pass: it tried to allocate 8.00 GiB with 73.26 GiB of 79.18 GiB in use. Depth 16, device batch 32, deterministic settings on. Not tested: whether it also runs out of memory without the deterministic settings (B3's case).

### Session B attempt 2 (2026-12-21, 00:58 to 03:13)

Branch `moe-speed` at `31cd6d6` (the user's fix: `expert_loop` dropped; a failed worker is logged and recorded, and the part goes on). Local branch pointed at `origin/moe-speed` as before. The same six commands, approved by the user. All six exited 0, with no failed item, and the depth-24 baselines did not run out of memory, so no rerun at batch 4. 2.25 h, $9.87; with attempt 1, $11.15 of the $18 cap. Afterwards back on `small-scale-moe`, pin check clean. Logs: `run_records/logs/speed_B2.log`, `speed_B2_breakdown.log`; outputs in `run_records/moe_speed`.

| Part | Headline |
|---|---|
| B1 determinism | With deterministic settings the pinned code repeats bit for bit over 3 steps, at +22.9% step time (FA3 has a deterministic backward; only `histc` has no deterministic version). No candidate is bit-identical to it, though all match its losses exactly over 3 steps. All five pass the 50-step fast path, at 0.57-0.84x the pinned code's own divergence. All qualify under rule C2 |
| B2 rounding | Every candidate and both cache refreshes pass the rounding check and the fp32 accuracy check (worst 1.039x the pinned code's error, the router gradient). `router_shared`'s input gradient exceeds the envelope (3.4e-03 against 7.8e-04) and passes on the relative floor (3.9e-03). `top1max` and `router_shared` route every token as the pinned code does |
| B3 step times, depth 16 | MoE / dense: pinned 1.171x, exact 1.140x, fused 1.133x, top1max 1.133x, router_shared 1.130x, exact + compiled cache 1.126x. Savings against the pinned step: 55-80 ms. All pass rule C1's timing test. Each candidate was timed on top of exact, alone, not combined |
| B4 FP8 by layer, depth 16 | FP8 everywhere saves 7.6% for dense but 0.7% for MoE, so the slowdown rises from 1.139x to 1.224x. In MoE, FP8 on the shared expert saves 48 ms, and on `lm_head` it costs 36 ms (dense: saves 11 ms) |
| B5 FP8 by layer, depth 24 | 131,072 tokens per step. BF16 slowdown 1.304x, FP8 1.410x. FP8 everywhere saves 11.9% for dense and 4.7% for MoE |
| B6 FP8 routed experts | The FP8 expert block is slower than BF16 at both depths (depth 16: 3.66 against 3.52 ms; depth 24: 3.08 against 2.55 ms), with accuracy inside the Float8Linear bar. Predicted cost: +1.1% (depth 16) and +6.9% (depth 24) of the MoE FP8 step. Rule C3 is not met: a negative result |

**Trace breakdown** (`dev/moe_trace_breakdown.py`, kernel time per step, idle gaps between phases excluded):

- Depth 16: dense 1,712.9 ms, pinned MoE 1,990.6, exact 1,951.5. Exact minus dense is +238.5 ms. The routed and shared expert matmuls (325.5 + 282.3) are 56 ms more than dense's MLP (551.7). Then RMSNorm with fused gathers +37, optimizer +37, dispatch and combine +29, router matmuls +22, top-k +19, idle inside phases +19, expert weight casts +18, expert gradient accumulation +15, sort and count +11. Against the pinned code, exact removes about 30 ms of eager backward kernels and 9 ms of dispatch.
- Depth 24: dense 1,285.4 ms, exact 1,677.4, so +392.0 ms. **The optimizer step is the largest single extra cost, +151 ms** (217.6 against 66.6): the MoE's extra parameters, over few tokens per step. Then expert matmuls +58 beyond dense's MLP, expert weight casts +58, expert gradient accumulation +50, pure dtype casts +26, idle inside phases +25.

### Session C (2026-12-21, 21:57 to 23:37)

Branch `moe-speed` at `bba54e2`; the local branch was 2 commits behind origin with none of its own, so it was pointed at `origin/moe-speed` as before. Session B's output folder was moved to `run_records/moe_speed_B2` first, so nothing of B's was overwritten. The five approved commands in order in one tmux session, then the two breakdowns. All exited 0. One failed item, an expected outcome: the stack at micro-batch 16, depth 24, ran out of memory. 1.66 h, $7.29 of about $9 (cap $12). Afterwards back on `small-scale-moe`, pin check against `997dc75` clean. Log `run_records/logs/speed_C.log`; outputs `run_records/moe_speed`; five archives in `run_records/speed_C_archives`, largest 26.4 MB (the depth-24 exact trace is 33.5 MB as gzip, so it was recompressed with xz: 17.1 MB).

`stack` = fused + top1max + router_shared + compiled weight cache. Times are the mean of 2 processes' medians unless stated; spread = max - min.

| Part | Headline |
|---|---|
| S1 rounding | Every candidate, the stack and all cache refreshes pass the rounding check and the fp32 accuracy check (stack worst 1.052x the pinned code's error, the router gradient; limit 1.10x). The stack's input gradient is 3.4e-03 against an envelope of 7.8e-04 and passes on the relative floor (3.9e-03), as `router_shared` did in B. `top1max` and `router_shared` route all 524,288 tokens as the pinned code does |
| S2 determinism | Deterministic settings cost the pinned step +25.0% (2,079.5 to 2,600.1 ms; B: +22.9%). The pinned code repeats bit for bit. The stack is not bit-identical (same losses over 3 deterministic steps) and passes the 50-step fast path: weights 0.94x, loss 0.54x the pinned code's own divergence. Qualifies under rule C2 |
| S3 depth 16 | MoE / dense: pinned 1.1625x, exact 1.1396x, stack 1.1079x. The stack saves 97.6 ms (4.7%) against the pinned step, 97.0 ms beyond the spread: rule C1 PASS. Against exact: 56.8 ms (2.8%). FP8: dense 1,654.5 ms; stack with FP8 everywhere 1.1896x, shared-only 1.1846x dense FP8. Peaks: dense 47.1 GiB, MoE BF16 57.2-57.4, stack FP8 everywhere 65.5, shared-only 54.2 |
| S4 depth 24, training batch | 32 micro-steps of 8 x 2,048. Dense 5,180.3 ms; exact 1.2220x; stack 1.1642x (spread 17.0 ms). FP8: dense 4,537.7 ms; stack FP8 everywhere 1.2482x, shared-only 1.2837x. Peaks: dense 36.8 GiB, MoE 58.0-60.6 |
| S5 depth 24, micro-batch 16 | 1 process, short. Dense fits: 5,017.3 ms (3.1% faster than at 8), peak 58.8 GiB. The stack ran out of memory (79.1 GiB in use, 196 MiB more asked), so no MoE / dense ratio |

**Rules for session C** (fixed before any result):

1. **The stack is adoptable.** Rule C1: rounding and fp32 accuracy PASS (1.052x), and it saves 4.7% of the pinned step, 97.0 ms beyond the larger spread (the bar is 1%, 20.8 ms). Rule C2: passes the fast path. Adoption needs a new pin and is the user's decision.
2. **FP8 scope for MoE.** Depth 16: shared expert only, which beats FP8 everywhere by 8.3 ms, 4.6 ms beyond the larger spread. A small margin, but it is the rule. Depth 24: **FP8 everywhere**; shared-only is 160.9 ms slower.
3. **Depth 24 at the training batch** (no pass or fail). BF16: exact 1.222x, against the estimate of about 1.23x; the stack 1.164x (not estimated; the estimate for exact with the cache was about 1.18x). FP8, MoE's better scope (everywhere, stack) against dense FP8: 1.248x. B's 1.304x at 131,072 tokens per step was inflated, as expected, by per-step costs spread over fewer tokens.
4. **Micro-batch 16 at depth 24** (no pass or fail): dense fits (58.8 GiB) and is 3.1% faster; the stack does not fit, so MoE stays at micro-batch 8.

**Trace breakdown** (kernel time per step, idle gaps between phases excluded):

- Depth 16: dense 1,711.5 ms, stack 1,895.7, so +184.2 (exact was +238.5 in B). The breakdown script files part of the stack's merged router and shared-expert matmul under attention projections (+145.3 against dense; shared expert 142.8 against exact's 282.3 in B), so those are best read together: attention, routed and shared matmuls 909.6 ms against dense's attention and MLP 847.9, +61.7. Then RMSNorm +42.2, optimizer +38.5, idle inside phases +17.8, expert gradient accumulation +15.2, dispatch and combine +12.5, sort and count +11.1, dtype casts +7.7.
- Depth 24 at the training batch: dense 4,981.6 ms, stack 5,786.7, so +805.1. Matmuls (attention, routed, shared against dense's attention and MLP) +203.5. Then **expert gradient accumulation +223.1**, optimizer +158.1, RMSNorm +107.1, pure dtype casts +101.9, idle inside phases +81.4, sort and count +67.4, dispatch and combine +29.8. The optimizer's extra cost is about the same per step as in B (+151 ms) but is now 2.7% of the step, not 9%.

### GQA probe for Step 4 (2026-12-22, 00:36:49 to 00:56:05)

Plan "GQA probe for Step 4" in `dev/MOE_SPEED_PLAN.md`, approved by the user (about $2.60, cap $5). Branch `moe-speed` at `161e525` (local pointed at `origin/moe-speed`; it adds `--kv-heads` to the bench only). GPU idle before, nothing else running. Three commands in order, all exit 0, no failed item. 19.3 min, 0.32 h, $1.41. Afterwards back on `small-scale-moe`, pin check against `997dc75` clean. Log `run_records/logs/speed_GQA.log`.

Depth 24, 524,288 tokens per step, stack with the compiled cache, BF16. One process each, short, no profile, so there is no spread; session C's micro-batch-8 figures are means of 2 processes.

| Key/value heads (of 12) | Micro-batch | Dense ms (peak) | Stack ms (peak) | Stack / dense |
|---|---|---|---|---|
| 12 (session C) | 8 | 5,180.3 (36.8 GiB) | 6,031.0 (60.0 GiB) | 1.164x |
| 12 (session C) | 16 | 5,017.3 (58.8 GiB) | out of memory | - |
| 4 | 16 | 4,569.3 (49.6 GiB) | 5,139.2 (75.1 GiB) | 1.125x |
| 2 | 16 | 4,399.2 (47.2 GiB) | 4,990.3 (72.7 GiB) | 1.134x |
| 2 | 8 | 4,555.9 (28.5 GiB) | 5,421.6 (51.7 GiB) | 1.190x |

- **The stack fits at micro-batch 16 with 4 key/value heads (75.1 GiB of 79.2) and with 2 (72.7 GiB).** With 4 heads about 4 GiB is left.
- GQA alone, micro-batch 8, 2 heads against 12: dense -12.1%, stack -10.1%; MoE / dense rises from 1.164x to 1.190x.
- Micro-batch 16 with 2 heads against 8 with 2 heads: dense -3.4%, stack -8.0%. Halving the micro-steps helps MoE more, as the plan expected.
- Against session C's full-head stack at micro-batch 8 (6,031.0 ms): 4 heads at micro-batch 16 is 14.8% faster, 2 heads 17.3%.
- GQA's effect on loss is not measured. Using it in a study run would need a code change in `base_train` and a new pin; that is the user's decision for Step 4.

## Corrections

Made 2026-12-20 in the rewrite of this log, after checking it against the raw logs. All `val_bpb` values, training times, margins and per-run GPU-hours in the results tables matched.

| # | Item | Before | Now | Why |
|---|---|---|---|---|
| 1 | GPU-hours, Steps 0-2 | ~49.0, about $215 | ~46.5, $204 | The running total rose from 3.2 to 7.6 after M1, a 2.17 h run, which fits M1 being counted twice. Every later total carried that, plus rounding. Recomputed from start and end times |
| 2 | M4's three slow steps | Cause unknown | Likely data loading | They line up with the move from shard 70 to 71 in the `pq` and `rg` fields. Step 6,048 is logged on shard 70's last row group, and 6,049 is the first on shard 71 |
| 3 | Value of LT's missing 1.8% | About 0.0016 | About 0.0005, upper bound 0.0016 (estimates) | 0.0016 used LT's last 550 steps, at the end of the learning-rate decay, where loss drops fastest. A longer run would stretch the whole schedule |
| 4 | Speed bench verdict | Not bit-identical, so neither change can be used under Section 9 | Not yet shown by the bench; both pass the rounding check | The user's rule rejects changes beyond normal rounding. The proposal said that originally; its text was changed to "bit-identical" on 2026-12-18 with the user's agreement, and changed back on 2026-12-20, also with the user's agreement |
| 5 | Speed bench mismatch | Cause not known, no same-code control | Comes from the changes, at rounding level | The rounding check has the control, and it is identical |
| 6 | D1T length formula | Gives 4,129 with rounding | Gives 4,128.4, so 4,128 | Arithmetic. The run used 4,128, so nothing else changes |
| 7 | M1 median step time | 2,046 ms | 2,044 ms | Raw log, median after step 10 (2,043.7). Slowdown still 1.15x |
| 8 | M2 and D2 median step times | About 2,045 and 1,775 ms | 2,042 and 1,774 ms | Raw logs. Slowdown still 1.15x |
| 9 | Usable training tokens (pre-D1 entry) | About 13.6B | About 13.4B | Conflicted with the data coverage entry. M4's 7.52B in 168.1 shards gives 44.7M per shard |
| 10 | CORE, M4 vs LT | 0.0154 | 0.0153 | Unrounded scores: 0.236478 - 0.221133 |
| 11 | Re-cost table dollars (pre-D1 entry) | $17, $131, $197 | $18, $132, $198 | Rounded hours times $4.39. Estimates only |
| 12 | M1 vs D1T note | "The threshold may rise after D1b and M1b" | Removed | Out of date: the threshold stayed at 0.002 |
| 13 | Weight cache savings in BF16 | 6-12 ms | 6.5-11.8 ms on MoE, 5.7-10.6 ms on dense | Same data, stated exactly |

Corrected earlier, before the rewrite:

| When | Item | Before | Now | Why |
|---|---|---|---|---|
| 2026-12-18 04:22 | Step 0 imbalance, partial MoE runs | Read at step 100 | Read at step 0 | Imbalance is read every 100 steps and those runs end at 100 |
| 2026-12-18 16:41 | Tokenizer fix `2ce972a` | Not cherry-picked onto this branch | On this branch as `f7e6255` | The user pointed it out; the patches match |
