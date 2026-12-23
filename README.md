# NAVSIM ability ladder — what actually caps planning scores?

[![ci](https://github.com/LUOaini1213/navsim-ability-ladder/actions/workflows/ci.yml/badge.svg)](https://github.com/LUOaini1213/navsim-ability-ladder/actions/workflows/ci.yml)

This builds a **ladder of planners with different information and control laws**,
scores them on the same metric cache, and investigates the gaps. Rule-based
rungs are descriptive comparisons, not pure causal information interventions;
the learned factorial holds the architecture/training recipe fixed. It asks
the two questions
the ladder sets up: *which slot can a learned component actually fill*, and *does
imitation loss rank models the same way as the planning metric*.

The study now runs on the full **`navtest` split: 12,146 scenes, 136 logs**, with
the learned models trained on **navtrain (103,288 scenes, 1,192 logs)**, three
seeds per cell. An earlier version used the 563-scene `warmup_test_e2e` split;
it is kept below, because one of its conclusions **reversed** once both the
training data and the evaluation split grew, and that reversal is itself a result.

Every simulation score comes from per-scene CSVs written by NAVSIM's own
`run_pdm_score.py`; the open-loop training losses come from the training runs and
are archived next to them in `results/navtest/cells.csv` and
`results/navtest/openloop.csv`. The analysis scripts only read those files — they
never re-run an evaluation, so nothing here can drift from the raw output. The CSVs
were checked the other way as well: every agent on the 563-scene split was scored
again from the code in this repository and reproduces its file ([re-running every
agent](#re-running-every-agent)). **All of it is in this repository**, so every
table and confidence interval reproduces from a plain clone with no dataset, no
devkit and no GPU:

```bash
python -m unittest discover -s tests -p test_reports_reproduce.py -v  # archived v1 reports only, byte-for-byte
python analysis/analyze_navtest.py                   # -> results/navtest/*.md   (12,146 scenes, 56 runs)
python analysis/analyze_openloop_csv.py              # -> results/navtest/openloop_summary.md
python analysis/analyze_ci.py                        # -> results/ci_report.md   (the 563-scene study)
python analysis/analyze_navtest.py --check README.md # the navtest numbers below, recomputed
python analysis/make_summary.py --check README.md    # the 563-scene numbers below, recomputed
python analysis/failure_taxonomy_verify.py readme README.md   # the failure-taxonomy numbers below
python analysis/analyze_openloop_csv.py --check README.md   # the rank correlations below, recomputed
```

The complete newer test suite is a different check: some tests import the ML
runtime or use the local controlled-study inputs. Its environment and execution
constraints are in [the reproducibility guide](docs/REPRODUCIBILITY.md). Rebuilding
the archived reports does not reproduce the new controlled experiments.

**The pipeline reproduces the published baselines.** On the same cache, in
percent: ConstantVelocity 20.7 (paper 20.6), the official EgoStatusMLP
checkpoints 65.5 / 67.4 / 66.3 (paper 66.4 ± 0.9), Human 94.6 (paper 94.8).
TransFuser (paper 83.9) was **not** run — it needs the sensor blobs, which are
not downloaded here — so it is quoted, never reproduced.

## The ladder on navtest

**2026-10-09 statistical audit:** [log-cluster intervals](results/navtest/clustered.md)
account for dependence among scenes in the same recording. The dropout contrast
and rule-path versus full-pose comparison include zero under this analysis.
Treat the scene-bootstrap claims below as historical exploratory results; see
the [research audit](docs/RESEARCH_STATUS.md) for revised claims and implementation
limitations. Reproduce with `python analysis/analyze_clustered.py`.

The 136 segmented logs come from **44 original driving sessions**.
[Session-cluster intervals](results/navtest/session_clustered.md) are the more
conservative sensitivity analysis: the boxes-without-map effect now includes
zero, while the negative boxes-with-map interaction remains. Reproduce with
`python analysis/analyze_clustered.py --cluster session`.
The [v2 execution record](docs/EXECUTION_STATUS.md) separates completed audits
from the controlled experiments, which are **infrastructure only**: core training
finished, every evaluation and scoring process was stopped on 2026-10-09, and
they produced no PDMS result ([status](results/mechanism_v2/README.md)).
The [paper plan](docs/PAPER_PLAN_2026-10-09.md) and
[closest-prior review](docs/CLOSEST_PRIOR_REVIEW.md) define the narrower controlled
question. This study's implementation-v2 label does not mean NAVSIM benchmark v2.

12,146 scenes, one metric cache. `Priv*` and `Human` consume ground truth or map
privilege: they are **privileged references, not deployable competitors** (the
rule-based variants are not guaranteed upper bounds). Full sub-scores, failure rates
and paired intervals in [`results/navtest/ladder.md`](results/navtest/ladder.md).

| agent | what it sees | PDMS | DAC |
|---|---|---:|---:|
| ConstantVelocity | speed only | 0.207 | 0.578 |
| Kinematic rule | v, a, driving command | 0.489 | 0.635 |
| PrivBrake rule | + GT boxes | 0.529 | 0.702 |
| EgoStatusMLP (official, seed 0) | learned kinematics, blind | 0.655 | 0.773 |
| EgoStatusMLP (official, seed 1) | learned kinematics, blind | 0.674 | 0.793 |
| EgoStatusMLP (official, seed 2) | learned kinematics, blind | 0.663 | 0.782 |
| PrivMap rule, IDM speed | + GT map centerline | 0.775 | 0.926 |
| PrivMapKin rule | + GT map centerline | 0.785 | 0.930 |
| PrivGTPathKin | logged path, rule speed | 0.796 | 0.946 |
| PrivMapGTSpd | GT map path, human speed | 0.835 | 0.927 |
| Human | logged future | 0.946 | 1.000 |

**1. These rule-planner changes have a roughly sevenfold difference in score gain.**
On the kinematic rung, adding the on-route centerline is **+0.296 [+0.288,
+0.305]**; adding ground-truth detection boxes and a brake is **+0.040 [+0.034,
+0.044]**. The map buys drivable-area compliance (DAC +0.295); the boxes buy
collision avoidance (NC +0.065) and hand back progress (EP −0.042).
Information and control law change together here; the ratio is not a causal
value of map versus object information.

**2. Past the map, speed and path headroom look comparable; the as-scored gap is
mostly a comfort artefact.** With the path fixed to the centerline, swapping the
rule speed law for the human speed profile is **+0.049 [+0.045, +0.053]**. With
the speed fixed, swapping the centerline for the logged path is **+0.010 [+0.003,
+0.017]** as scored, but `PrivGTPathKin` resamples the logged poses at the wrong
timing and loses comfort (0.761 against 0.972 for PrivMapKin), which carries 2/12
of the score. Scoring comfort as perfect on both sides of each swap, the logged
path is worth +0.047 [+0.040, +0.054] and the human speed +0.049 [+0.045, +0.053]
(both rows in [`ladder.md`](results/navtest/ladder.md)). The intervals overlap, so
this ladder does not show that the remaining headroom is speed rather than
geometry; fixing the resampling and rescoring `PrivGTPathKin` would settle it.

## What a learned trajectory model is allowed to see

A 2×2 factorial: one MLP per cell regresses the eight future poses from ego
kinematics (8 dims), optionally the centerline (20×4) and optionally the nearest
eight selected current GT boxes plus the lead gap (8×11 + 2). The selected categories
are vehicle, pedestrian, bicycle and generic_object; the last is not in upstream
AGENT_TYPES, and bicycle/generic objects share zero vehicle/pedestrian indicators.
This is not complete dynamic perception. Three seeds each, trained on
navtrain, checkpoint = last epoch (never selected by validation loss). Per-seed
values and every interval: [`results/navtest/factorial.md`](results/navtest/factorial.md).

| inputs | mean open-loop val L1 | PDMS |
|---|---:|---:|
| kin | 0.382 | 0.642 |
| kin+agents | 0.381 | 0.659 |
| kin+map | 0.290 | 0.823 |
| kin+map+agents | 0.295 | 0.782 |

**3. Ground-truth perception is not a free input.** The map effect is large in
every seed (+0.163 to +0.209). The box effect on its own is not significant in
two seeds of three — and once the model already has the map it is **negative in
all three**: −0.044, −0.031, −0.047, every scene-level bootstrap interval
excluding zero. The failure taxonomy below adds two caveats: clustered by
driving session, seed 1's interval reaches zero ([−0.064, +0.000]); and
Singapore's 1,914 scenes, from only two sessions, carry 54% of the penalty —
without Singapore it is −0.022 and seed 1 is no longer significant. The
open-loop loss barely moves (0.290 → 0.295), so this is invisible to the
training objective. Encoding, optimization and additional lead
features remain competing explanations; this comparison does not isolate a
capacity mechanism. In the taxonomy the cost shows up as more drivable-area and
TTC failures, not slower plans.

**4. The ground-truth centerline alone puts a small MLP in TransFuser's range
(privileged input, not a deployable planner).** `kin+map` is given the ground-truth
on-route centerline, so like the `Priv*` rungs it is a reference, not a result. With the
fixed recipe it averages 0.823 over three seeds, against TransFuser's published
0.839 (quoted, not reproduced) — from an 88-dimensional input and three hidden
layers. The best of the seven regularisation settings reaches 0.841, but all seven
were scored on navtest itself, so that number is a test-set selection, not an
estimate. The claim is not that the MLP is better; it is that, for this score, a
ground-truth centerline gets a planner without any sensor input most of the way.

## Who draws the path, who paces it

The rule path is the centerline; the rule speed is a constant-acceleration law.
`ds` models predict only progress along the rule path. Full table and per-seed
intervals: [`results/navtest/path_speed.md`](results/navtest/path_speed.md).

| path | speed | PDMS |
|---|---|---:|
| rule (map centerline) | rule (kinematic) | 0.785 |
| rule (map centerline) | learned, blind | 0.805 |
| rule (map centerline) | learned, sees map | 0.817 |
| learned (sees map) | rule (kinematic) | 0.806 |
| learned (sees map) | learned | 0.823 |
| rule (map centerline) | human (upper bound) | 0.835 |

**5. The speed effect reproduces across seeds; the path effect does not.** Every
delta below is b − a, the convention used throughout
[`results/navtest/path_speed.md`](results/navtest/path_speed.md). Pacing a
hand-drawn line beats the hand speed law in every seed (+0.028, +0.033, +0.032,
all three intervals excluding zero) and recovers about two thirds of the distance
to the human speed profile. Letting the model draw the line instead is unstable
in direction. With the speed learned, the swap is +0.004 (interval spans zero),
−0.008 and +0.022 — the last two intervals both exclude zero and point opposite
ways; averaged over the seeds and resampled by log, rule path minus learned path
is −0.006 [−0.018, +0.006] ([log-cluster intervals](results/navtest/clustered.md)).
With the speed held to the rule, the only comparison in which nothing but the
path changes, it is +0.002 (spans zero), +0.021 and +0.039: two of three
significantly positive, three-seed mean 0.806 against the rule path's 0.785. So
the honest reading is that one seed's path result does not survive the next
seed's, not that the learned path cannot help. Giving the speed model the GT
boxes as well changes nothing or hurts slightly.

## How far can you trust the open-loop loss?

Same architecture, same data, seed 0, only the regularisation changes. The
checkpoint is always the last epoch, so validation L1 is what a loss-based
selection would see. [`results/navtest/regularisation.md`](results/navtest/regularisation.md).

| regularisation | open-loop val L1 | ΔL1 | PDMS | ΔPDMS vs baseline |
|---|---:|---:|---:|---|
| none (baseline) | 0.3184 | — | 0.818 | — |
| wd 1e-4 | 0.2866 | −0.032 | 0.841 | **+0.024 [+0.019, +0.028]** |
| wd 1e-3 | 0.3099 | −0.009 | 0.822 | +0.004 [−0.001, +0.010] |
| wd 1e-2 | 0.3646 | +0.046 | 0.721 | −0.097 [−0.104, −0.090] |
| dropout 0.2 | 0.2945 | −0.024 | 0.805 | **−0.012 [−0.018, −0.007]** |
| dropout 0.2 + wd 1e-3 | 0.3347 | +0.016 | 0.762 | −0.056 [−0.062, −0.049] |
| hidden 128 | 0.2992 | −0.019 | 0.819 | +0.002 [−0.004, +0.007] |

![Open-loop average displacement error against PDMS for all 45 learned runs, coloured by which inputs the model saw. The input groups separate cleanly; within the map-conditioned group the ordering is noisy.](results/navtest/openloop.png)

**6. The open-loop loss is a coarse filter, not a selection criterion.** It is
not useless: over the nine map-conditioned runs, rank correlation between navtest
displacement error and PDMS is −0.83, and it correctly flags the models that
heavy regularisation broke. Flagging them is most of what it does. Drop the worst
run and the correlation is −0.76; drop the two that heavy regularisation broke and
the seven that remain give −0.64, weakening monotonically as the broken runs go.
Among those seven (ADE 0.70–0.82, PDMS 0.805–0.841) it also inverts in places:
dropout 0.2 fits better than the unregularised baseline (ADE 0.768 vs 0.820) and
scores worse (0.805 vs 0.818). Two regularisers that improve validation L1 by
comparable amounts — wd 1e-4 by 0.032, dropout 0.2 by 0.024 — move the score +0.024
and −0.012, both scene-level intervals excluding zero. Resampling whole logs keeps
the weight-decay gain (+0.024 [+0.013, +0.034]) but not the dropout loss (−0.012
[−0.030, +0.003]; [log-cluster intervals](results/navtest/clustered.md)), so the
opposite signs are only established at the scene level. And *within* a run the
per-scene correlation between displacement error and PDMS never exceeds 0.38 in
magnitude, so the loss does not tell you which scenes will fail either. Every figure
in this paragraph is recomputed from the committed CSV in
[`results/navtest/openloop_summary.md`](results/navtest/openloop_summary.md), which
`analysis/analyze_openloop_csv.py` regenerates and the tests rebuild.

## What changed when the split changed

| conclusion | 563-scene warmup | navtest, 12,146 |
|---|---|---|
| map ≫ GT boxes | held, no intervals | held, +0.296 vs +0.040, intervals tight |
| **a learned model given the map cannot use it** | **held: 0.527 vs hand rule 0.730** | **reversed: 0.823 vs 0.785** |
| rule path + learned speed | +0.033, interval spanned zero | +0.028 to +0.033, significant in all seeds |
| open-loop loss vs score | one anecdote | 7-point sweep: ranks broken models, not competitive ones |
| dropping IDM, swapping the logged path | intervals spanned zero | both significant |
| boxes × map interaction | not answerable | significantly negative, all seeds |

The reversal is the honest headline. On 563 scenes with ~3,000 training samples,
the learned map model lost to the hand-written follower by 0.203 and the write-up
concluded that the bottleneck was inductive bias. With 98,318 training samples —
the navtrain split is 103,288 scenes, of which 4,970 are held out for validation
(`results/navtest/cells.csv`, columns `n_train` / `n_val`) — and the same
architecture, the same model beats that follower by 0.038. Training data and
evaluation split changed together, so the reversal is not attributed to either
one; what it does show is that the old conclusion was stated as if it were a
statement about the method.

## Where the planners fail

Pre-registered in [`docs/FAILURE_TAXONOMY.md`](docs/FAILURE_TAXONOMY.md) before
any rate was computed; tables and commands in
[`results/failure_taxonomy/`](results/failure_taxonomy/README.md). Every navtest
scene gets eight features with fixed bins (city, speed, command, lead vehicle,
junction, curvature, lane change, stop-and-go); failure rates and the headline
effects are broken down by each, with log- and session-clustered bootstrap
intervals.

- **The map gain is a free-flow effect, not a turn effect.** Scenes without a
  lead vehicle carry 53% of the learned map gain (+0.181 overall), and in fast
  scenes it is +0.419. It is not larger on curved routes (pre-registered H1:
  +0.017 [−0.014, +0.048], not supported). It works through drivable-area
  compliance: the DAC failure rate drops by 16.3 points.
- **The box penalty shows up as more drivable-area and TTC failures, not slower
  plans, and it is concentrated.** Adding boxes to the map
  model (−0.041) adds drivable-area failures (+3.3 points) and TTC failures
  (+2.3 points), but not slower plans (−0.2 points). Singapore's 1,914 scenes,
  from two sessions, carry 54% of it; without Singapore it is −0.022 and seed 1
  is no longer significant, while the map × boxes interaction survives (−0.059).
- **Clustering changes verdicts.** 11 of 104 category-level intervals change
  verdict between a scene-level bootstrap and the clustered ones, which are a
  median 2.1× wider.
- **Root causes.** 120 failures (24 per stratum, at most one per log), re-scored
  with the unchanged scorer, reproduce the committed scores to 5e-07. DAC is the
  first failure in 78 of them; when the plan first leaves the road it is a median
  0.63 m from the human path, and none of those corners lies on a mapped lane
  that the drivable area misses.

Caveats: features are tested one at a time and are correlated; `lane_change` and
`stop_go` use the logged future; and navtest had already shaped earlier
hypotheses here, so "confirmatory" only means "specified in advance".

## Scope and limitations

- **NAVSIM's PDM score is non-reactive simulation**, not closed loop: other
  agents replay their logs and do not respond. Nothing here is a closed-loop
  result, and the text says "simulation score" throughout.
- `NC` and `DAC` enter the score multiplicatively, so an input that fixes route
  adherence is structurally favoured. That is part of why the map effect is large.
- **The privileged rungs are not deployable.** GT map and GT boxes are analysis
  instruments; an online-mapping version is future work, not a claim made here.
- The learned models are MLPs. The official EgoStatusMLP (0.664 mean) beats our
  matching `kin` cell (0.642); the training recipes differ and we did not tune.
- `PrivGTPathKin` scores comfort 0.761 — an artefact of resampling logged poses
  at the wrong timing, not a property of the logged path. Claim 2 therefore
  quotes the path and speed swaps with comfort neutralised as well.
- Single benchmark, NAVSIM v1.1. EPDMS and the v2 two-stage splits are not run.
- The scoring formula was never modified. Windows portability fixes (packaging
  scope, POSIX file locks, cache-path splitting, subnormal floats) touched
  neither the metric nor any upstream agent — see [`docs/WINDOWS.md`](docs/WINDOWS.md).

---

# The earlier study: 563 scenes (`warmup_test_e2e`)

Kept because the reversal above only means something next to it. Thirteen agents
were scored: the nine rungs, the learned `MapMLP`, and three variants
(`MapMLP-reg`, `SpeedMLP`, `SpeedMLP` at 200 epochs). All thirteen are in
`results/`; the tables here show the rungs plus the variants that changed a
conclusion.

## The ladder (563 scenes, same metric cache)

| agent | what it sees | deployable | PDMS | DAC |
|---|---|---|---:|---:|
| ConstantVelocity | speed only | yes | 0.233 | 0.643 |
| Kinematic | v, a, driving command | yes | 0.580 | 0.737 |
| PrivBrake | GT boxes, no map | no | 0.593 | 0.785 |
| EgoStatusMLP | learned, blind | yes | 0.640 | 0.806 |
| MapMLP | learned, sees centerline | no | 0.548 | 0.798 |
| PrivMap | map centerline + IDM | no | 0.786 | 0.934 |
| PrivMapKin | map centerline + kinematic | no | 0.802 | 0.950 |
| **SpeedMLP** | **map centerline + learned speed** | no | **0.806** | **0.964** |
| PrivGTPathKin | logged path + kinematic | no | 0.833 | 0.973 |
| PrivMapGTSpd | map centerline + human speed | no | 0.866 | 0.950 |
| Human | logged future | no | 0.945 | 0.998 |

`Priv*` and `Human` consume ground truth or map privilege. They are **upper
bounds, not results**. Learned rows on this split are contaminated (see below);
their clean numbers are in the next table.

## What the ladder says

**Most of ConstantVelocity's pain is kinematics, not model capacity.**
Adding acceleration and command yaw alone moves PDMS 0.233 → 0.580 and cuts the
NC failure rate from 39% to 12%. Fix the motion model before reaching for a net.

**Perception boxes do not close the gap; the map does.**
GT detection boxes plus a brake reach only 0.593 (DAC 0.785), +0.013 over the
kinematic rule with an interval that spans zero. Swapping in the on-route lane
centerline moves DAC 0.737 → 0.950. *(This one held on navtest, with much tighter
intervals.)*

**Giving a learned model the map is not the same as it using the map.**
`MapMLP` is trained on the *identical* centerline features the hand-written
follower consumes, and asked to regress the whole trajectory. On the clean split
it scores 0.527 against the hand rule's 0.730 — **+0.203, 95% CI [+0.118,
+0.291]** in favour of the hand rule. *(This one reversed once the model was trained on
navtrain and scored on navtest. Training data and test split changed together, so
the reversal does not say which of the two was the bottleneck.)*

**Open-loop imitation quality is not simulation safety.**
The blind MLP has a low open-loop L1 and still gets zeroed by DAC on 90 of 563
scenes. A multiplicative safety metric does not care how close your trajectory
looked.

![One of the 90 DAC failures: progress vs time (left) and the local x-y plan (right) for the human trajectory (black), ConstantVelocity (blue, dashed) and the blind EgoStatusMLP (red). The MLP matches the human progress almost exactly but under-turns laterally; that path leaves the drivable area and DAC multiplies the scene score to zero.](results/figures/traj_warmup_fail_DAC_dace7f508e4b5070.png)

*One of the 90: the blind MLP keeps up with the human in progress (left) and still loses the scene, because it under-turns by a few decimetres (right) and the drivable-area check is multiplicative. NC and TTC failure examples are in `results/figures/`.*

## Putting a learned part back in: three attempts

Three ways of fixing `MapMLP`, all trained on the same 51 train logs and scored
on the same 135 held-out scenes (`results/clean_ladder.md`).

| variant | what the model predicts | open-loop val L1 | PDMS, clean n=135 | vs hand rule PrivMapKin (0.730) |
|---|---|---:|---:|---|
| MapMLP | whole xyθ trajectory | 0.99 | 0.527 | −0.203 [−0.291, −0.118] |
| MapMLP-reg (h128, dropout 0.2, wd 1e-3) | whole xyθ trajectory | 0.65 | 0.425 | −0.305 [−0.396, −0.215] |
| **SpeedMLP** | **only progress along the hand-drawn centerline** | 0.76 | **0.763** | **+0.033 [−0.016, +0.083]** |
| SpeedMLP, 200 epochs | same | 0.65 | 0.747 | +0.017 |
| PrivMapGTSpd (human speed, upper bound) | — | — | 0.809 | +0.079 |

**The decomposition works; more capacity and more regularisation do not.**
Asked to draw the whole line, the learned model loses to the hand rule by 0.2.
Asked only to *pace* a line the rule has drawn, it matches the rule (0.763 vs
0.730, CI spans zero) with fewer drivable-area failures. *(On navtest the same
decomposition is significant in all three seeds.)*

**Lower open-loop loss made the simulation score worse, twice.**
Regularising `MapMLP` cut its open-loop val L1 from 0.99 to 0.65 and cut its
PDMS from 0.527 to 0.425 (−0.102, CI [−0.182, −0.024]). Training `SpeedMLP` for
200 epochs instead of 80 cut L1 from 0.76 to 0.65 and moved PDMS from 0.763 to
0.747 (CI spans zero). *(The navtest sweep replaces these two anecdotes with a
seven-point curve.)*

See `results/lab_notes.md` for the original write-up and
`results/ci_report.md` / `results/clean_ladder.md` for every CI.

## Contamination, and how it is handled

The `mini` dataset ships 64 logs and **62 of them are the `warmup_test_e2e`
logs**. Any model trained on `mini` therefore has seen 428 of the 563 evaluation
scenes. Retraining on "mini minus warmup" is not an option — two logs would
remain.

So rather than quietly reporting a contaminated number, every agent is
re-scored on the same held-out val logs (`results/clean_ladder.md`, n=135). The
non-learned agents have no training set, so this only changes what the learned
rows mean — and it makes them directly comparable to the rest.

**The cost is stated honestly.** At n=135 several effects that separated on 563
scenes no longer do: dropping IDM (+0.012), swapping in the logged path (+0.039),
and the speed-vs-geometry difference-in-differences (+0.041) all have CIs spanning
zero. They are reported as suggestive, not established. GT boxes go the other way:
+0.013 with an interval spanning zero on all 563 scenes, +0.058 [+0.024, +0.098]
on the 135 held-out ones, so at this size the box effect is not settled in either
direction. *(navtest has no such problem: navtrain and navtest share no logs, and
there the boxes add +0.040 [+0.034, +0.044].)*

## Re-running every agent

On 2026-09-24 every agent on the 563-scene split was scored a second time from the
code in this repository, with the exact hydra overrides of its canonical run
([`results/rerun_check.md`](results/rerun_check.md)). Twelve of the 13 reproduce
their committed per-scene CSV bit for bit. `SpeedMLP` matches in 562 of 563
scenes; in the last one its ego progress differs by 8.3e-11, identically in two
re-runs, with the agent, its checkpoint and every library unchanged since the
original run: a float-level difference in the network's CPU inference, far below
the three decimals anything here is reported to. `tests/test_rerun_check.py` holds
every committed CSV to the fingerprint of those re-runs on each push.

This settles the one discrepancy an earlier version of this README left open.
`privileged_brake_mini` had been scored twice on 2026-08-20 with different results
(PDMS 0.602 / DAC 0.766, then 0.593 / 0.785), and the reports used the first. The
two runs did not come from identical code: hydra's `code/` folder, which had been
read as a code snapshot, holds only the config files, and the agent file was saved
at 12:54:58, after the first run wrote its CSV and before the second started. Both
runs were sequential, so the parallel scorer was never involved. The current agent
reproduces the second run in every scene, sequentially (twice), with a 6-thread
pool and with a 6-process pool, so every report now uses it; the first is kept as
`privileged_brake_mini_superseded.csv`
([`results/brake_rerun_diff.md`](results/brake_rerun_diff.md)). Two statements
about this split moved with it, both corrected above: on all 563 scenes the boxes'
gain over the kinematic rule no longer separates from zero, and on the 135
held-out scenes it does.

The selection rules changed too. The workspace-side scripts used to take an
agent's first run (`ladder_io`) or its best-scoring run (`analyze_pdm`); both now
read the run pinned in `results/per_scene/MANIFEST.md`. The navtest runs were
executed once each, on another machine, and are not covered by this check.

---

## What is and is not in this repository

| In the repo | Not in the repo |
|---|---|
| every agent and its hydra config (`agents/`, `configs/`) | the NAVSIM / nuplan devkits, the OpenScene logs, the maps (upstream licences) |
| per-scene PDM scores: 13 agents × 563 scenes and **56 runs × 12,146 scenes** (`results/*/per_scene/`) | the metric caches, the frozen feature files, the trained checkpoints |
| the analysis scripts and tests that regenerate every report from those CSVs | the sensor blobs — no camera / LiDAR agent was run |
| the reports, the figures, and the training metadata of all 27 cells (`results/navtest/cells.csv`) | anything that needs a GPU |

## Layout

```
agents/     kinematic, privileged brake / centerline, MapMLP, SpeedMLP,
            ladder_features.py (the shared input blocks), ladder_mlp_agent.py (every navtest cell)
configs/    matching hydra configs (paths via ${oc.env:NAVSIM_EXP_ROOT})
analysis/   ladder_io.py (shared loading + bootstrap)
            analyze_navtest.py   navtest tables, from results/navtest/per_scene
            analyze_openloop_csv.py   the rank correlations, from results/navtest/openloop.csv
            analyze_ci.py, analyze_clean_ladder.py, make_summary.py   the 563-scene study
            build_features.py, train_ladder.py   navtrain feature extraction and cell training
            analyze_openloop.py (writes that CSV in the workspace), summarize_pdm.py,
            export_per_scene.py   workspace-side tools: they need the devkit and the features
            failure_taxonomy_{core,features,analyze,cases,verify}.py   the pre-registered failure taxonomy
tests/      bootstrap sanity; every report regenerates byte for byte from the committed CSVs
scripts/    bash runners for caching, scoring and training + env.sh; the older PowerShell runners
results/    per_scene/ (563), navtest/ (12,146) and failure_taxonomy/: CSVs, reports, figures
docs/       WINDOWS.md — the four portability fixes and two CPU performance traps
            FAILURE_TAXONOMY.md — the taxonomy's pre-registration and its deviations
```

## Reproducing

This repository holds only original work. It is **not** a runnable checkout: the
NAVSIM devkit, the nuplan devkit, the OpenScene logs and the maps are all
upstream and separately licensed.

Nothing below is needed to check a number in this README — the analysis scripts
read the committed per-scene CSVs when no workspace is configured, which is what
CI does on every push.

1. Install NAVSIM v1.1; download the maps, the `test` (navtest) and `trainval`
   (navtrain) log metadata. Sensor blobs are not needed for anything here.
2. Copy `agents/*.py` into `navsim/navsim/agents/` and `configs/*.yaml` into
   `navsim/navsim/planning/script/config/common/agent/`.
3. `source scripts/env.sh` after pointing it at your workspace.
4. Build the cache and score the rule ladder:
   `scripts/run_metric_cache.sh navtest 6` then `scripts/run_ladder_rules.sh navtest 5`.
5. Freeze the features and train the 27 cells (CPU is fine):
   `python analysis/build_features.py --split navtrain --workers 5` then
   `scripts/train_cells.sh "0 1 2" 40`.
6. Score them: `scripts/run_ladder_learned.sh navtest 6`.
7. `python analysis/export_per_scene.py --split navtest` copies the per-scene
   CSVs back into `results/navtest/per_scene/`, and
   `python analysis/analyze_navtest.py` rebuilds every table from them.

Wall-clock on a 20-thread CPU with no GPU: metric cache 71 min, rule ladder
1.3 h, feature extraction 78 min, 27 cells 2 h, 45 scoring runs 6.7 h.

## Licence

MIT for the code in this repository. The NAVSIM and nuplan devkits are
Apache-2.0 upstream; the OpenScene/nuPlan data is under its own licence and is
not redistributed here.
