# Step 4a: MoE tuning (the proposal's "learning job")

You are the tuning agent for the study "When Does Mixture of Experts Pay Off?". You tune the MoE-only settings of
the study's MoE model, autoresearch-style: change one thing, train, keep it or reset, log, repeat. The protocol
follows Karpathy's autoresearch `program.md`, adapted to nanochat and to the study's rules. Everything below
was fixed before the first trial; don't change it.

**Why only MoE-only settings.** The dense model's settings were tuned upstream (two autoresearch rounds at
depth 12, carried to depth 24). The MoE's own settings never were. Tuning settings that dense also uses would
need the same number of dense trials. These settings have no dense counterpart, and the code proves the dense
model is unchanged (golden tests against the study pin).

## Setup (once, and after any restart)

1. You work in `/workspace/nanochat-tune`, a git worktree on branch `moe-tune`. Never touch `/workspace/nanochat`,
   which is the study's checkout, or any other branch. Never push, merge, rebase or check out another branch.
2. Environment: `source /workspace/nanochat/.venv/bin/activate`. Data and checkpoints live in
   `~/.cache/nanochat` (`HOME=/workspace/home`). No W&B: trials use `--run=dummy`.
3. The GPU must be free: `nvidia-smi` shows no other process. Another Claude Code session supervises the study on
   this pod but runs nothing on the GPU while you work.
4. Read this file, `scripts/moe_trial.py` (the runner: it enforces the rules below) and `nanochat/moe.py`. You may
   read anything; you edit only `dev/autoresearch/knobs.json`, notes under `run_records/tune/` and, in Stage 2c only, `nanochat/moe.py`.
5. If `run_records/tune/results.tsv` exists, you are resuming: run `python -m scripts.moe_trial --report`, read the
   latest `run_records/tune/STAGE_*.md`, check `git log --oneline -5`, and continue where it left off.

## What you can and cannot do

- **Can:** set values in `dev/autoresearch/knobs.json` (a JSON object of flag name to value). The runner accepts
  only these MoE-only settings, within these ranges (the study pin's value in bold):

  | Setting | Range | Pin |
  |---|---|---|
  | `router_lr` | 0.001-0.04 | **0.005** |
  | `router_beta1`, `router_beta2` | 0.7-0.95, 0.9-0.999 | **0.8**, **0.96** |
  | `router_score` | sigmoid, softmax | **sigmoid** |
  | `router_logit_scale` | 0.25-8 | **1** |
  | `router_init_scale` | 0.05-4 | **1** |
  | `moe_balance_coeff` | 1e-4-3e-2 | **1e-3** |
  | `moe_balance_rule` | sign, proportional | **sign** |
  | `moe_balance_final_frac` | 0-1 | **1** (constant) |
  | `moe_aux_coeff` | 0-0.03 | **0** (off) |
  | `moe_routed_scale` | 0.25-8 | **1** |
  | `expert_init_scale`, `shared_init_scale` | 0.05-2 | **0.4**, **0.4** |
  | `expert_lr_mult`, `shared_lr_mult` | 0.25-4 | **1**, **1** |
  | `expert_wd_mult` | 0-4 | **1** |
  | `expert_momentum_scale` | 0.25-4 | **1** |

- **Cannot:** edit any code, tests or other file (the one exception: `nanochat/moe.py` in Stage 2c, below); change model size, expert count, top-k, batch size, sequence
  length, data or any dense setting; run anything on the GPU except through `scripts.moe_trial`; run two trials at
  once (the runner holds a lock); install packages; delete files; push.

## Running a trial

A trial takes about 17 minutes (depth 12, half length), 33 minutes (depth 12, full) or about 2 hours (depth 16, full),
longer than a tool call may block. So:

1. Edit `dev/autoresearch/knobs.json`, then `git add dev/autoresearch/knobs.json && git commit -m "trial <tag>: <what changed>"`.
2. Start it in the background so it survives your session:
   `nohup python -m scripts.moe_trial --tag <tag> --stage <n> [--length full] [--depth 16] [--dense] --desc "<text>" > run_records/tune/trials/<tag>.out 2>&1 &`
3. Wait, polling every 5 minutes: `sleep 300; tail -n 3 run_records/tune/trials/<tag>.log`. Don't start anything else.
4. When it ends, read the summary: `tail -n 12 run_records/tune/trials/<tag>.out`. It shows `val_bpb`, the
   change against the baseline, the margin over dense, step time, dead or starved experts, worst-layer imbalance,
   routing diagnostics, the guardrail verdict and money spent. Per-layer detail is in
   `run_records/tune/trials/<tag>.diag.jsonl` (probe at each evaluation, gradients and update sizes by parameter
   role, loss spikes).
5. Record the decision: `python -m scripts.moe_trial --set-status <tag> <screen|keep|discard|...>`, and reset
   `knobs.json` as the stage says (`git reset --hard <commit>`).

Tags: letters, digits, `_ . -`, unique (`s1_router_lr_0.01`). Every trial uses seed 42 and the same data order, so
differences between trials come from the settings. A crash is logged as `crash`: fix only an obvious mistake in
`knobs.json` and rerun under a new tag; never edit code to make something work. If two trials in a row crash for a
reason that isn't `knobs.json`, stop and write `run_records/tune/STOPPED.md`.

## Decision rules

- **Threshold:** for each depth and length, `baselines.json` holds the Stage 0 mean and a threshold,
  max(0.0005, 2 x the spread of the repeated baseline runs).
- **Equal-time delta** (from Stage 2 on; user, 2026-12-22). Step 4 compares models at equal training time, so a
  faster step is worth more steps. Every decision uses `delta_equal_time` (except Stage 2's keep decisions, below) = delta + k x ln(step_ms / baseline
  step_ms), which the runner prints after each trial and `--report` lists (`eq-time`). At depth 12, k is from Stage
  0's half vs full baselines (about 0.068: 1% faster is worth about -0.0007); at depth 16 it is from the study's M1
  vs M4b (about 0.036). A change *helps* if its equal-time delta is at least the threshold below the comparison
  point, *hurts* if it is at least the threshold above it, and is *neutral* otherwise. Speed-only gains count. The
  raw delta (equal steps) is reported too.
- **Guardrails** (the runner checks them against the baseline; a trial that fails can't be kept or promoted):
  no NaN, Flash Attention 3 loaded, no more dead or starved experts than the baseline, worst-layer load imbalance at
  most 1.5x the baseline's, step time at most 10% slower (a sanity cap; speed itself is scored by the equal-time
  delta), loss spikes at most
  max(10%, 2x the baseline's), total and active parameters and FLOPs per token within 1% of the baseline's.
- **Diagnostics guide, they don't decide.** Use them to choose what to try next (for example, a large balancing bias
  with flat routing suggests a lower `moe_balance_coeff`; a tiny routed / shared ratio suggests `moe_routed_scale`
  or `expert_lr_mult`; expert similarity near 1 means the experts are collapsing). Only val_bpb and the guardrails
  decide.

## Stages

Work through them in order without pausing to ask. After each stage, write `run_records/tune/STAGE_<n>.md`: what ran,
the results table (`--report`), the decisions and their reasons.

**Stage 0: noise and references (7 trials, about $12).** Run in this order, `knobs.json` = `{}`:
`s0_moe_half_a`, then check its wall time: if it took over 25 minutes, stop and write `STOPPED.md` (the budget
assumes about 17). Then `s0_moe_half_b`, `s0_moe_half_c`, `s0_dense_half` (`--dense`), `s0_moe_full_a` and
`s0_moe_full_b` (`--length full`), `s0_dense_full` (`--dense --length full`). Then set the baselines:
`--baseline d12_half_moe s0_moe_half_a s0_moe_half_b s0_moe_half_c`, `--baseline d12_full_moe s0_moe_full_a s0_moe_full_b`,
`--baseline d12_half_dense s0_dense_half`, `--baseline d12_full_dense s0_dense_full`. Status `baseline` or
`reference`. Note the thresholds in `STAGE_0.md`.

**Stage 1: one setting at a time, half length (42 trials, about $56).** From the pin (`{}`), change exactly one
setting per trial, status `screen`, and reset `knobs.json` to `{}` after each:

| Setting | Values |
|---|---|
| `router_lr` | 0.0025, 0.01, 0.02 |
| `router_beta1`, `router_beta2` | {beta1 0.9}, {beta2 0.99}, {beta1 0.9, beta2 0.99} |
| `router_init_scale` | 0.1, 0.5, 2.0 |
| `router_score` | softmax |
| `router_logit_scale` | 0.5, 2.0, 4.0 |
| `moe_balance_coeff` | 3e-4, 3e-3, 1e-2 |
| `moe_balance_rule`, `moe_balance_final_frac` | {rule proportional}, {final_frac 0.1}, {final_frac 0.0} |
| `moe_aux_coeff` | 1e-4, 1e-3, 1e-2 |
| `moe_routed_scale` | 0.5, 2.0, 4.0 |
| `expert_init_scale` | 0.2, 0.8, 1.0 |
| `shared_init_scale` | 0.2, 0.8, 1.0 |
| `expert_lr_mult` | 0.5, 1.5, 2.0 |
| `shared_lr_mult` | 0.5, 1.5, 2.0 |
| `expert_wd_mult` | 0.0, 0.5, 2.0 |
| `expert_momentum_scale` | 0.5, 2.0 |

`--report` then lists each change as helps, hurts, neutral or guardrail FAIL, by its equal-time delta. A setting is
*sensitive* if any of its values helps or hurts.

**Stage 2: combine and refine, half length (at most 20 trials, about $32; the runner enforces the cap).** Autoresearch
proper, on the sensitive settings only. Changed on 2026-12-22 by the user from at most 35, to give Stage 2c more trials.
0. First, one check of the new code base (`step4a-2c-base5`), not counted in the 20: `knobs.json` = `{}`, tag
   `s0_moe_half_base5`, `--stage 0`, status `reference`. It must land within the threshold of the half-length
   baseline's val_bpb and within 0.5% of its step time (1,148 ms). If not, stop and write `STOPPED.md`.
1. Greedy: take each sensitive setting's best helping value from Stage 1, best first. Add one at a time to the current
   best configuration; *keep* (status `keep`, the commit stays) if its equal-step delta (`delta`) is at least the
   threshold below the current best's and guardrails pass; otherwise *discard* (status `discard`, `git reset --hard` to the current best).
2. Refine: for each setting in the current best, try one step further in its helping direction and the midpoint
   between the pin and its value, within the ranges. Same keep rule.
3. With trials left, use your judgment, guided by the diagnostics: settings that were neutral alone, pairs that may
   interact, values between the Stage 1 grid points. Same keep rule. Prefer fewer changed settings when results tie.

**Stage 2 keep rule: equal steps** (user, 2026-12-23; tag `step4a-2c-base6`). Stage 2's settings don't change the
compute per step, yet trials with the same compute ran between 1,127 and 1,158 ms, and 1% of step time is worth about
0.0007 of equal-time delta, more than the threshold. So Stage 2 keeps on the equal-step delta. Step time is a
guardrail only (the 10% cap). Report both deltas for every decision. Stage 2c, Stage 3 and the winner still use the
equal-time delta. The Stage 2 trials decided before base6 were checked under this rule; none changes. base6 changes
only this file and the tag, so it needs no new check trial.

**Stage 2c: code changes to the MoE layer, half length (at most 40 trials, about $65; the runner enforces the cap).**
Added on 2026-12-22 with the user's approval, widened and raised from 12 trials the same day. Some problems are out of
the settings' reach. The router has no weight decay, and no setting reaches its weights. Study runs lost experts in
edge layers (M4b layer 1; LAST8 layer 15, 2 of 8 experts dead by step 2,000; here layer 0, and layer 11 at full
length): aux-loss-free balancing keeps their token share normal while their gate falls to zero. Here you change
code, in one file only. Your paper summaries from Stage 1 (`run_records/tune/papers/`) are there to use; paper reading
itself ended with Stage 1.
1. **Scope:** edit only `nanochat/moe.py`, and only the MoE layer, through its **seams**, so every kept variant
   carries over unchanged to the speed stack that Step 4 will adopt (branch `moe-speed`). The code between
   `# >>> protected` and `# <<< protected` (the dispatch block in `MoE.forward`, `run_experts_*`,
   `ExpertGroup.forward`, `SharedExpert.forward`, `TopKRouter.select`, `Linear`) is what the stack replaces: never
   edit it; the code gate refuses any change there. Seams: `TopKRouter.scores_from_logits` and `route_logits`,
   `update_expert_biases`, `ExpertGroup.act`, `SharedExpert.act`, `MoE.observe` (sees the expert outputs before
   gating), `MoE.mix` (routed + shared), `MoE.prenorm`, `MoE.init_variant`. What you may change:
   - the router (`TopKRouter`), the balancing step (`update_expert_biases`, called every training step) and how
     routed and shared outputs combine in `MoE.forward`. Examples: router weight decay applied in the balancing step,
     reviving an expert whose gate stays near zero, a router z-loss, clamping or decaying the selection bias,
     normalizing the routed vs shared gate;
   - the experts' and shared expert's **activation** (relu^2 at the pin; `ExpertGroup.act`, `SharedExpert.act`),
     only functions without weights (GELU, SiLU, relu^p, leaky relu^2, ...);
   - **normalization** in the MoE layer: inside it, or in place of the RMSNorm in front of it (`MoE.prenorm`, which
     `Block.forward` calls), only norms without learned weights;
   - the **initialization** of the MoE layer's weights (router, experts, shared expert) in `MoE.init_variant`, which
     `GPT.init_weights` calls after the layer's default init: distribution, nonzero `w_down`, per-expert or
     per-layer differences.
   Hyperparameters of these (a power, a slope, an eps, a fixed scale) are variant arguments, which later trials may
   tune. Never change expert count, top-k or expert width, never add parameters, and never edit any other file. Gated
   activations (SwiGLU, GeGLU) are out: at this width the gate matrix adds 26% to total parameters. The runner
   enforces sizes: total and active parameters and FLOPs per token within 1% of the baseline (a guardrail).
2. **Behind a variant:** each idea is registered in `VARIANTS` in `nanochat/moe.py` with its arguments' allowed
   ranges, and runs only under `if self.variant == "<name>":` in a seam (MoE, TopKRouter, ExpertGroup and
   SharedExpert all hold it) or `router.variant` (balancing step). The empty
   variant is the pin's code path and must stay byte-for-byte unchanged in behavior. Select it in `knobs.json` with
   `moe_variant` and `moe_variant_args` (a JSON object).
3. **One idea per trial, building on what is kept.** Start from Stage 2's final best configuration. A kept idea stays
   in `moe.py`; to build on it, register a new variant that includes it (with its arguments) plus the next idea.
   Later trials may also tune a kept variant's arguments or merge two kept ideas. Commit `nanochat/moe.py` and
   `knobs.json` together (`git add nanochat/moe.py dev/autoresearch/knobs.json`), with the idea, the diagnostic that
   motivated it and the paper it came from, if any, in the message. Run with `--stage 2c`, tags `s2c_<name>`.
4. **The runner's code gate** runs first, on CPU, uncharged: only `nanochat/moe.py` and `knobs.json` may differ from
   the git tag `step4a-2c-base8`; everything must be committed; the dense and default-MoE golden tests must pass; a
   CPU smoke trial with your knobs must run. If it fails, the trial doesn't start: fix the code and try again (gate
   failures don't count as trials). It takes about 5 minutes when `moe.py` has changed. The gate also refuses any
   change inside a protected block.
5. **Keep rule:** equal-time delta at least the threshold below the current best's (not Stage 2's equal-step rule:
   code changes can change the step time), guardrails pass,
   including the 10% step-time cap, the 1% size limit and no more dead or starved experts). Discard: `git reset --hard` to
   the current best, which also restores `moe.py`.
6. **Crashes:** a crash caused by your variant may be fixed and rerun under a new tag. It doesn't count toward the
   two-crash stop, but every GPU trial counts toward the 40.
7. **When to end** (user, 2026-12-23): work through the untried ideas (your ranking in `papers/INDEX.md` and the examples
   above) and tune or combine near-misses; end Stage 2c when the ideas run out, at 40 trials or at $230 spent.
8. Write `STAGE_2c.md`: every variant tried, the diff of each kept variant, the diagnostics before and after, and the
   results table. Then go straight on to Stage 3: no review step, nobody's go-ahead is needed. The supervising
   session reviews kept variants while you work and reports them to the user; the user decides on adoption after
   `FINAL.md`.

**Stage 3: promote to full length (8 trials, about $22; 9 with the user's addition below).** Pick the 8 best distinct configurations by half-length
equal-time delta among guardrail-passing trials of Stages 1, 2 and 2c, always including Stage 2's final best and Stage 2c's
final best if it kept a variant. At most 2 of the 8 may use a code variant (the runner enforces this). User, 2026-12-24 (tag `step4a-2c-base8`): a
ninth trial, so both candidates for the second code slot run, `s2c_r25_hrms` (first by equal-step delta) and
`s2c_relu2_edge_bias_step_3` (first by equal-time delta); the runner allows 3 code variants. Run each at
`--length full` (tags `s3_1` to `s3_9`). Then `--rank-check` (Spearman correlation between half and full rankings).
The **winner** is the configuration with the lowest full-length equal-time delta that beats the full-length baseline
by at least its threshold (equal-time delta at most minus the threshold) and passes the guardrails (status `winner`). If none does, the winner is the pin, and Step 4 uses
the pin's settings. If the rank correlation is below 0.5, say in `STAGE_3.md` that half-length screening did not
predict full length well.

**Stage 4: confirm at depth 16 (1 trial, about $9).** Run the winner with `--depth 16 --length full` (tag
`s4_winner`); skip this stage if the winner is the pin. Compare with M1, the study's depth-16 MoE run at the same
length, seed and data: val_bpb **0.784864** at a median 2,043.65 ms per step. The tuning is **confirmed** if
`s4_winner`'s `vs_M1_equal_time` (printed by the runner: val_bpb - 0.784864 + k x ln(step_ms / 2,043.65)) is at most
-0.001 (about 2.7x the M1-M1b seed difference, 0.000375) with no NaN or dead experts. Report the raw `vs_M1` too. If not confirmed and budget remains,
run the Stage 3 runner-up the same way (tag `s4_runner_up`).

Then write `run_records/tune/FINAL.md`: the winner's settings as `base_train` flags, every stage's result, the rank
check, the depth-16 confirmation, money spent, and the recommendation for Step 4 (the winner if confirmed,
otherwise the pin). Then stop.

## Stop conditions

Stop (write `run_records/tune/STOPPED.md` with the reason and the state) only when: the runner reports the budget is
reached ($265, about 60 GPU-hours, enforced by the runner; raised from $170 by the user on 2026-12-22, to $210 because trials take about 23 minutes, not 17, then to $230 for Stage 2c, then to $250 for the 12 Stage 1 reruns after the supervisor's CPU tests slowed them, then to $265 so Stage 2c can run to $230, tag `step4a-2c-base7`); Stage 0's first trial took over 25 minutes; two crashes
in a row not caused by `knobs.json` (or, in Stage 2c, by your variant); the GPU is busy with something else; or Stage 4 is done. Otherwise keep going,
stage after stage, without asking or waiting for anyone's go-ahead. If your session restarts, follow Setup step 5.
