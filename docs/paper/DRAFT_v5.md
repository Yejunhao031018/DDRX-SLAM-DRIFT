# Recovering LiDAR Map Localization from Out-of-Basin Pose Priors

**Target:** IEEE Robotics and Automation Letters (RA-L) — conference target IROS 2027
**Draft v6** — 2026-12-09. Method-oriented rewrite. The v5 latency framing was
falsified by our own A1 measurements (§I): latency does not reach the prior in
the deployed architecture, and a causal constant-velocity extrapolation removes
the translational channel anyway. The motivation is therefore recast onto the
**prior itself** — a missing or grossly wrong initial pose, whose *attitude*
component is what breaks registration. Numbers from `a3_final_newmetric.json`,
`a1_extrap.json`, `a1_yaw.json`, `a1_yawstep.json`, `a1_coarse.json`,
`a2_roc.json`, `a5_ablation.json`, `a5_z_*.json`.

---

## Abstract

LiDAR map localization registers each scan to a prior map from an initial pose assumed inside the registration's *convergence basin*—a few decimetres to a metre in translation and, we measure, under one degree in yaw. It fails for reasons unrelated to the clock: an external `initialpose` can be off by hundreds of metres, and a reset after tracking loss hands over a frozen pose. The problem is not latency: the deployed output carries no pipeline delay into the prior, the recordings are synchronised to 1.4 ms, and a *causal* constant-velocity predictor collapses a 100 ms translational staleness from a median 0.54 m to 0.011 m—yet leaves the *attitude* channel at a 90th-percentile residual of 0.82°, at the basin edge. We therefore recast robustness as *registration recovery*: a batched distance-field search scores every translation–yaw seed in one vectorised nearest-neighbour query—no gradient descent, hence no wrong minimum—and one point-to-plane refinement restores metric accuracy. On 69 clean frames this holds the large-offset failure rate at 4–12% over 0.5–3.0 m against 16–100% for single-start ICP, at ~62 ms/frame, flat in offset. The binding constraint is grid **quantisation**, not the search range; the final grid's half-step must fit the refinement basin of its own dimension. A **two-signal acceptance test** (inlier ratio and refinement RMS) turns silent mis-registration into detectable rejection (82% accepted, 1.0% false accepts). The method is speed-bounded (0% failure below 4 m/s, ~30% above), and its vertical axis is a map-frame convention, not a search artefact.

---

## I. Introduction

A LiDAR map-localization system registers the latest scan to a prior map, starting from an initial pose. That starting pose is almost never exactly right, and the registration backend tolerates it only within a finite **convergence basin**. Outside that basin, point-to-plane ICP does not merely slow down: it locks onto a **wrong local minimum** and returns a confident, incorrect pose — worse than an obvious failure, because downstream fusion has no reason to distrust it.

The usual story is that latency puts the prior outside the basin: the scan is 100 ms old, at 30 m/s the vehicle has moved 3 m, and registration fails. **We tested that story and it does not hold on our system.** Three measurements, reported here rather than buried, defeat it. (i) *Architecture.* The deployed pipeline emits `T_map_cinit · T_cb`, where `T_cb` comes from the LIO estimator on its own continuous time base and already compensates its motion; a pipeline delay therefore does not enter the prior as a displacement of `v·δ` at all. (ii) *Data.* Our recordings carry `cloud_registered` and `aft_mapped_to_init` timestamps a median 1.4 ms apart (p99 4.0 ms); a genuine "100 ms delay" is not present to test on. (iii) *Compensation.* Injecting a true delay and predicting the prior forward with a **causal** constant-velocity model — using only past poses — removes the translational channel almost completely: at δ = 100 ms the median xy error drops from 0.539 m to 0.011 m, and even at 12–40 m/s from 1.62 m to 0.042 m. Any paper that motivates itself with "delay ⇒ 3 m ⇒ failure" is, on hardware like ours, motivating itself with a number that a five-line predictor already erases.

What the predictor does **not** erase is the **attitude** channel. Constant-velocity extrapolation assumes a constant turn rate, and the turn-rate derivative is not observable from the poses the predictor is allowed to see. At δ = 100 ms the yaw residual after extrapolation is 0.19° median, **0.82° at p90 and 2.68° at p99**; we measure the yaw basin of a single point-to-plane refinement at **0.86°** (50% failure, with translation exactly correct). So even perfect translational prediction leaves a large fraction of frames at or beyond the edge, and the tail well outside it. Translation you can predict; attitude you cannot; and attitude is where a degree is enough to fail.

The triggers that actually occur are not clocks at all. A manually or externally supplied `initialpose` is the obvious one — on our recorded sessions it was wrong by 0.09, 5.8, 12, and in three cases 267 / 372 / 420 m, with the start heading 178° off. A reset after tracking loss is another: the frozen pose keeps drifting with velocity, so the prior handed back is stale by `v · t_freeze` and, if the vehicle turned while lost, by an arbitrary yaw. These are **prior** failures — missing, grossly wrong, or attitude-wrong — and they are the regime this paper addresses.

**This paper** treats them as a *registration-recovery* problem. We measure the basin directly — offsetting the prior by a known amount with no timing involved, and recording whether the backend returns to nominal accuracy — and find that it is a distribution, not a constant (median near 1 m, lower tail below 0.5 m), so it cannot be tabulated offline: the basin at a place on one pass does not predict the basin there on the next (ICC −0.22 along, −0.50 lateral). It can, however, be *sensed in frame* by the registration itself. We exploit exactly that: search a coarse grid of initial poses with a gradient-free distance-field score, pick the best seed, and refine once. The cost is one vectorised nearest-neighbour query over all seeds plus one refinement, which fits a 10 Hz budget.

**Contributions.**

1. **A falsified motivation and its replacement.** We show with our own measurements that latency neither reaches the prior in the deployed architecture nor survives causal prediction in translation, and that the irreducible failure is the **attitude** channel, which exceeds a measured 0.86° basin at its 90th percentile. This reframes the task from "estimate the delay" (unobservable, and already compensated) to "recover from an out-of-basin prior" (solvable).

2. **A batched distance-field seed search + single refinement.** Instead of K independent ICP runs — 3300× the per-candidate price — or an offline basin field (whose premise we falsify, §III), we score all seeds of a coarse translation–yaw grid in **one** vectorised nearest-neighbour query, then run a single point-to-plane refinement. This holds the large-offset failure rate at 4–12% over 0.5–3.0 m at ~62 ms/frame.

3. **A half-step rule on both grids.** The constraint is grid quantisation, not range: on the final grid before refinement, a step's *half-step* must fit inside the basin **of its own dimension** (~0.7° in yaw, 0.85 m median in translation). Halving the 2.5° yaw step drops attitude-induced failure from 40% to 12% at no time cost. But in a wide recovery window the same rule inverts the diagnosis: with *zero* yaw error the window still fails 19% and refining yaw makes it worse — the 1.5 m translation step is at fault, and 1.0 m cuts failure from 29% to 8%.

4. **An acceptance test that makes failure detectable.** A pose is accepted only when both the inlier ratio and the RMS residual pass; at `inlier ≥ 0.90, rms ≤ 0.12` the accepted set has a 1.0% false-accept rate. This converts "confidently wrong" into "reject and retry", the necessary condition for a safety-relevant system.

5. **Honest boundaries, reported as results.** The method is speed-bounded (measured), its vertical axis is a map-convention issue rather than a search issue (measured and fixed), and the height mode is a configuration choice with a large, quantified effect.

The remainder is organised as a pipeline: §II setup and protocol; §III why the basin cannot be tabulated offline but the problem is still tractable; §IV the recovery method; §V the acceptance test; §VI the vertical-axis finding; §VII ablation, timing and limits; §VIII relation to prior work; §IX limitations; §X conclusion.

---

## II. Experimental Setup and Protocol

**Platform.** Livox MID-360 (non-repetitive scan, 10 Hz) with onboard IMU, on a vehicle driven on a closed circuit. We localize against a prior map built by FAST-LIVO2; `/cloud_registered` is already in the world frame (verified against the prior map at 0.09 m median nearest-neighbour), and `/aft_mapped_to_init` supplies the LIO pose. The prior map `loc_robust_1123_222906` has 1.67 M points at 0.25 m voxels; its stored normal fields are identically zero, so normals are recomputed by PCA (k = 12) and cached. Registration is single-stage point-to-plane ICP with correspondence gate `max_dist = 0.4` m and 30 iterations — the backend we optimize and evaluate against throughout. All timings are wall-clock on an AMD Ryzen 9 8945HX (32 threads), every method using the same 16-worker pool.

**Primary dataset.** `loc_robust.bag`, 304 s, 2763 frames, speed p50 5.3 m/s, p90 6.8, p99 28.5, max 29.1 m/s. Baseline (zero-offset) error p50 0.020 m at the deployed 0.25 m map, measured in the body frame (§II-C). We report on the 69-frame clean subset (`base < 0.12` m) and show the full 78 frames where relevant.

**One protocol everywhere — relative failure.** A frame fails if the offset moves the error more than 0.10 m above that frame's *own* zero-offset error:
$$\text{fail} := e(d) - e(0) > 0.10\ \text{m}, \qquad \text{base} := e(0) < 0.12\ \text{m}.$$
The relative criterion is essential: an absolute threshold couples the failure event to the baseline noise, which differs severalfold across sessions and maps, and produces spurious "site effects". Where a large absolute displacement is the quantity of interest (the closed-loop replay of §VI), we state so explicitly and use an absolute criterion.

**Error is measured in the body frame.** We define the registration error as the rigid displacement of the scan *in its own frame*,
$$\Delta T = T_{\text{est}}^{-1} T_{\text{true}}, \qquad e := \lVert \Delta T_{t} \rVert,$$
not as $T_{\text{est}} T_{\text{true}}^{-1}$. The two agree for translation but not for rotation: the translation block of $T_{\text{est}} T_{\text{true}}^{-1}$ contains a lever term $(I - R_a R_b^{\top})\, t_b$ that grows linearly with the distance of the pose from the map origin. On our 340 m circuit a 0.05° attitude residual becomes a 0.3 m phantom translation. Measuring in the body frame removes this artefact; it reclassifies 11 of 78 frames from "unclean baseline" to clean (58 → 69), and we use the corrected 69 throughout.

**Baselines are calibrated.** NDT is tuned, not defaulted: 9 configurations (voxel, covariance regularisation, 6- vs 3-DOF) over 78 frames × 7 offsets select 1.0 m, λ_min = 0.50, (r_z, t_x, t_y); the library defaults fail 97.6%, an artefact we do not report as a baseline. Scan Context is built from 691 real scan frames and returns `xy` plus absolute yaw, taking `z` and roll/pitch from the query prior: it is a **no-prior-pose** line, so we report it separately rather than compare it with the prior-based rows. Where the comparison *is* apples-to-apples — same SC seed, different backend — a single ICP fails 37.7% and our search 23.2% (+10/−0 frames, exact p = 1.95×10⁻³).

**Two perturbation protocols.**
- *Offset injection* (for the recovery experiments): displace the initial-guess translation by a fixed along-track/lateral magnitude `d ∈ [0.5, 3.0]` m and a yaw offset, with **no delay in the pipeline**, then run the normal registration and measure the recovered error. This isolates the geometric problem from timing and from speed, and is the controlled instrument we rely on for accuracy claims.
- *Delay injection* (for the falsification, §II-B): initialise at the ground-truth pose at `t_k + δ`, separating translation (T), rotation (R) and both (F), to show the physical origin of the offset and how it splits into two channels — and, with a causal predictor, how much of each channel survives.

### A. The prior does not carry pipeline latency

Three facts, each measured, establish that latency is not what breaks the prior.
(i) *Architecture.* The deployed pipeline publishes `T_map_cinit · T_cb`: `T_cb` is the LIO estimate on its own continuous time base, already motion-compensated, so a pipeline delay does not enter the prior as `v·δ`.
(ii) *Data.* `cloud_registered` and `aft_mapped_to_init` carry timestamps a median 1.4 ms apart (p90 2.7, p99 4.0, max 84.8 ms over 2769 frames); the recording has no 100 ms delay to test on.
(iii) *Magnitude.* The measured end-to-end lag is ≈ −7 ms — the prior is, if anything, slightly ahead.

We therefore quantify the two channels by *injection* and ask how much a causal predictor recovers.

### B. Causal prediction erases translation but not attitude

We inject a delay `δ` and reconstruct the prior two ways: *stale* (the pose at `t_k` used at `t_k + δ`) and *causal CV* (all available poses up to `t_k`, backward-difference velocity, constant-velocity extrapolation). We never use the forward difference at `t_k`, which would peek at the answer. Over 24 496 samples:

| δ | stale xy p50 / p90 | causal-CV xy p50 / p90 | stale yaw p90 / p99 | causal-CV yaw p90 / p99 |
|---|---|---|---|---|
| 100 ms | 0.539 / 1.414 m | **0.011 / 0.043 m** | 1.49° / 3.04° | **0.82° / 2.68°** |
| 200 ms | 1.077 / 2.824 m | **0.024 / 0.099 m** | 2.81° / 5.80° | **1.49° / 4.62°** |

Translation is, for practical purposes, solved by a predictor: even in the 12–40 m/s band where the stale offset is 1.62 m median, the CV residual is 0.042 m. Attitude is not: the predictor assumes a constant turn rate, and its derivative is unobservable from the poses the predictor may see, so the yaw residual keeps a heavy tail (p99 2.68° at 100 ms). Delay is thus **not** the story; the attitude of the prior is.

### C. The attitude channel is the one that breaks registration

We measure the yaw basin of a single point-to-plane refinement directly, holding translation exactly at ground truth and injecting only yaw, on 87 clean frames:

| injected yaw | 0.25° | 0.5° | 0.75° | 1.0° |
|---|---|---|---|---|
| pure ICP fail | 8% | 21% | 43% | 60% |

The 50%-failure knee is **0.86°** (0.67° with a concurrent 0.5 m translation). Compare §II-B: the causal-CV yaw residual already has a 90th percentile of 0.82° and a 99th of 2.68° at 100 ms. So even ideal translational prediction leaves a substantial fraction of frames at the basin edge and a tail far outside it. Attitude, not translation, is where a small prior error becomes a registration failure.

**Gross prior errors are the direct trigger.** The failures we actually saw come from the prior, not the clock. On our recorded sessions `/initialpose` was off by 0.09, 5.84, 11.99, and in three cases 266.6 / 372.2 / 419.5 m — the last with a start heading 178° from truth (the message declares `frame_id: map` but carries another session's world frame). A tracking-loss reset produces the same class of error, with the frozen pose drifting by `v · t_freeze` and, if the vehicle turned while lost, by an arbitrary yaw. Injecting these magnitudes on 87 clean frames, with **pure translation** (yaw = 0) along the heading, pure ICP fails 2 / 21 / 91 / 100 / 100% at d = 0.5 / 1 / 2 / 4 / 8 m; adding just **5° of yaw at d = 0.5 m** takes it to 99% (median error 1.19 m). The two channels differ by an order of magnitude in what they cost the backend, and attitude is the expensive one.

**Reproducibility.** Fixed random seeds throughout; every failure rate is reported with a **frame-clustered bootstrap 95% CI** (samples on one frame are not independent, so sample-level CIs understate variance). Code, the exact subset and the JSON result files accompany the paper.

---

## III. Why the Problem is Geometric, and Why the Basin Cannot Be Tabulated

**The offset is a basin exit.** Offsetting the initial guess by `d` and recording recovery (relative failure, §II) on the **69 clean frames** (body-frame error, §II-C) gives, for the pure-ICP baseline,

| offset `d` (m) | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|
| pure ICP fail | 16% | 43% | 72% | 91% | 99% | 100% |
| NDT (tuned, §II) fail | 28% | 39% | 64% | 81% | 88% | 94% |
| K-ICP, K=9 fail | 17% | 29% | 14% | 0% | 16% | 42% |
| K-ICP, K=15 fail | 16% | 16% | 0% | 16% | 16% | 0% |
| **ours fail** | **6%** | **9%** | **10%** | **4%** | **9%** | **12%** |
| ours err. p50 (m) | 0.019 | 0.018 | 0.020 | 0.019 | 0.020 | 0.020 |

The transition is sharp around 1 m: inside, ICP absorbs the offset; outside, it lands in a wrong minimum. The K-ICP zeros are lattice-phase coincidences, not capability (§IV). This is the whole problem, and it is why "slow down" or "predict better" is only a partial answer — the failure is a threshold, not a gradual degradation.

**The basin is a distribution.** Probing with a fine offset ladder (24 offsets, 0.1–2.4 m, along-track and lateral separately) on 574 frames yields, for the per-frame 50%-recovery radius ρ,

| channel | q10 | q25 | q50 | q75 | q90 |
|---|---|---|---|---|---|
| along-track | 0.15 | 0.55 | 1.15 | 1.55 | 2.15 |
| lateral | 0.15 | 0.45 | 0.95 | 1.85 | 2.25 |

The median (~1 m) matches the transition above, but the lower tail is four times smaller — there are specific places where even a 0.2 m offset loses registration. A single constant is therefore wrong by up to 4× at those places.

**The basin is not a place attribute, so it cannot be built offline.** The natural shortcut is to build a basin field once and look it up online. We tested the premise directly: 82 revisit pairs (same place, median 0.97 m apart, median 23 s apart) give `Pearson r = −0.19` (along) and `−0.44` (lateral), and intraclass correlation `ICC = −0.22 / −0.50` — the basin at a place on one pass does **not** predict the basin there on the next. The orientation of approach is a significant mediator (`|Δρ|` vs heading difference, Spearman `+0.33`, `p = 0.003`): the same place approached from a different heading has a different basin. An offline field would have to be indexed by position *and* orientation, which is unbounded. **This negative result is what rules out the "probe once, tabulate" design** and forces an in-frame method.

**But the basin is locally predictable in-frame — cheaply.** Using only the recovery behaviour at small offsets to predict recovery at a larger one is highly informative (AUC 0.90 / 0.89 / 0.94 for targets 0.5 / 1.0 / 1.5 m), whereas speed predicts it at AUC 0.67, and the zero-offset residual, point count and speed together reach cross-validated `R² = 0.037` for `log ρ`. The basin cannot be read off any cheap static signal, but it *can* be sensed by the registration itself. That is the licence for §IV: search the initial guess over a coarse grid, let the distance field rank seeds, and refine the best one.

---

## IV. The Recovery Method

**Design constraint: cost domination, not prohibition.** Refining from a prior costs 62 ms (p50) here. We priced multi-start ICP honestly on 16 cores with a persistent pool: K=15 seeds at 1.5 m cost 230 ms, K=21 at 1.0 m 372 ms, and only K=39 at 0.5 m reaches 0% failure, at 499 ms — 8× our whole 62 ms pipeline, 29× the budget in CPU. Coarser lattices fail by seed *phase*, not by frame (on-seed offsets 0%, halfway 12–16%, the same ~11 frames), so no fixed lattice guarantees an in-basin seed for an unknown offset. The decisive reason is per-candidate price: a distance-field score costs ~22 μs (one batched query over all 650 candidates) against 73 ms per ICP — **3300×**. We therefore pay for 650 gradient-free search candidates and one refinement; multi-start ICP pays the ICP price K times.

**Batched distance-field seed search.** For a scan with `M` points, we enumerate a coarse grid of candidate transforms — translation `(dx, dy)` over `±range` at step `h`, and yaw offsets over `±yaw_range` at `yaw_step` — **rotating about the pose's own frame** (not the map origin; see §VII), giving `C` candidates. Rather than query the map KD-tree once per candidate, we stack all `C·M` transformed points and issue a **single** `tree.query(..., workers=-1)`; the per-candidate score is the mean truncated nearest-neighbour distance. This is a vectorised distance-field correlation: it evaluates all seeds at once and picks the minimum-cost seed with no iterative dynamics. Empirically the batched query is 20–22× faster than the serial loop that a naive implementation uses, and re-uses one prebuilt tree. A key implementation coupling: the scoring kernel width must scale with the grid step, `σ_eff = max(σ, 1.5·h)`; if `σ` is fixed while `h` is coarse, the true solution falls between grid nodes and is scored as if absent — a defect we found and fixed (§VII).

**Single refinement.** The selected seed initialises one point-to-plane refinement at the fine map resolution (0.25 m map, 0.10 m scan voxel). Because the seed is already inside the basin, this refinement converges to metric accuracy; it is the only gradient step in the pipeline, and it is the source of the final precision, not of the robustness.

**A two-stage grid.** We use a coarse pass (`±3` m, `h = 1.0`, yaw `±6°/3°`) followed by a fine pass (`±1` m, `h = 0.25`, yaw `±3°/1.5°`) and then refinement. The coarse pass is what recovers out-of-basin starts; the fine pass removes its residual before refinement. The passes obey different rules: a *non-final* grid only needs to land inside the next stage's radius (the coarse 1.5° half-step sits inside the fine pass's ±3°), whereas the *final* grid must fit the basin itself (1.5° marginally fails it, hence 1.25° tracking).

**Result (69 clean frames, body-frame error, relative criterion).**

| offset `d` (m) | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|
| pure ICP fail | 16% | 43% | 72% | 91% | 99% | 100% |
| **this method fail** | **6%** | **9%** | **10%** | **4%** | **9%** | **12%** |

The failure rate is flat in the offset — the method does not degrade as the displacement grows, which is the desired property: it converts a threshold failure into a bounded residual. Recovered-error median stays at 0.018–0.020 m across the whole range, against a 0.018 m baseline — i.e. recovery is complete, not merely bounded. Every interval overlaps its neighbours, so we claim flatness, not a trend. The 78-frame run also includes 9 frames whose baseline is itself wrong (`base ≥ 0.12` m, i.e. LIO has drifted): on those the method's failure rate is 67 / 44 / 56 / 33% at 1.5 / 2.0 / 2.5 / 3.0 m against pure ICP's 56 / 67 / 67 / 78%. It helps from 2.0 m on and not below, so we report it as a partial effect on drifted frames rather than a headline win.

> **What the method does not do at 0.5 m.** At 0.5 m the offset is already inside the ICP basin (16% failure), so the search adds little (6% versus 16%); the value of the method is in the **>1 m** regime, and we report it as such rather than claiming uniform improvement.

**The half-step rule on both grids.** A search can only localise the truth to within half a grid step, and whatever residual remains must be absorbed downstream. With another search stage, the rule is "half-step ≤ next stage's radius"; on the final grid before refinement, it is "half-step ≤ refinement basin". Each dimension has its own basin — ~0.7° in yaw (§II-C) and 0.85 m median in translation, taken as the smaller of the two horizontal radii (§III). Violate the rule and the search "succeeds" while the pose stays wrong.

**Yaw.** We isolate this on a dense sweep of 2738 clean frames, fixing the offset at `d = 0.5 m, Δyaw = 1.0°` — exactly between two grid nodes, so the quantisation residual is maximal — with the range fixed at ±5° and only the step varied:

| yaw step | fail (95% CI) | err p50 / p90 | residual yaw p50 / p90 | time |
|---|---|---|---|---|
| 2.5° | **40%** (38–41) | 0.019 / 2.501 m | 0.02° / 0.54° | 63 ms |
| 1.25° | **12%** (11–13) | 0.012 / 0.740 m | 0.01° / 0.09° | 63 ms |
| 0.625° | 13% (11–14) | 0.012 / 0.867 m | 0.01° / 0.10° | 70 ms |

The failure rate falls by a factor of 3.3 when the step is halved, then saturates: the plateau sits where the half-step (≈0.6°) first fits inside the refinement basin (~0.7°). At 2.5° the worst-case quantisation residual is 1.25°, nearly twice the basin, so the refinement cannot absorb it; at 1.25° and below the residual is inside the basin at every grid point, which is exactly the saturation. Spearman(step, fail) = +0.269, p = 10⁻¹³⁵. In this narrow window yaw is nearly free: the batched query is dominated by the translation grid, so doubling yaw resolution leaves the time at 63 ms. That is a property of the *window*, not of yaw — in the wide window below, yaw resolution costs in proportion to the candidate count. What carries over is the rule, not the cost: **half-step ≤ refinement yaw basin** (step ≤ 2× basin), applied in our deployment by moving the tracking step from 2.5° to 1.25°.

**Translation — and why the yaw-only story is wrong.** The table above invites the reading that yaw is *the* bottleneck. We tested that in the wide recovery window (±5 m, ±15°, translation step 1.5 m) with `d = 2 m` over 90 clean frames, sweeping yaw at five non-nodal offsets. The negative control refutes it: with *zero* yaw error the window already fails 19%, and *refining* yaw to 1.25° raises that to 29% — a denser grid offers more chances to pick a wrong but equally-scored peak. Fixing zero yaw error and sweeping translation isolates the cause: 1.5 m has a half-step of 0.75 m, exceeding the translation basin on 47% of 574 probe frames (29% once the half-step is 0.5 m, i.e. step 1 m); the measured 29 / 8 / 6% sits below that bound. The sweep (median error 0.010–0.013 m, inlier 1.00) gives 1.5 / 1.0 / 0.5 m → 29% (CI 20–38) / 8% (2–13) / 6% (1–10) failure at 210 / 252 / 632 ms. Cutting to 1.0 m removes 21 points of failure for 42 ms; 0.5 m buys 2 more points for 2.5× the time, so we stop at 1.0 m.

With the translation grid fixed, the yaw rule does hold here too (7.5 / 3.75 / 2.5 / 1.25° → 42 / 35 / 23 / 17%), but a single fine yaw grid costs 254 ms. A two-stage yaw grid — 7.5° to locate the peak, then 1.25° over a ±5° neighbourhood — matches the single fine grid's 17% at 114 ms, so that is what we deploy. Both changes are in the released configuration.

---

## V. Acceptance: Turning Silent Failure into a Detected One

A recovery method that still fails 4–12% of the time is only useful if the residual failures are **detectable**. The dangerous case is not a pose that is obviously wrong; it is a pose that is wrong by 1–3 m while reporting a high inlier ratio. We therefore ask: which online signal separates correct from incorrect registrations, and at what operating point?

**Data.** 96 frames with `base < 0.12` m, each perturbed by 12 random offsets (0.2–3.0 m, yaw ±8°) → **1152 registrations**, 946 successful (82.1%) under the relative criterion.

**Signal comparison (AUC for "correct").**

| signal | AUC | usable? |
|---|---|---|
| distance-field peak score `s1` | 0.509 | no |
| peak sharpness `s1/s2` | 0.723 | weak |
| improvement over initial guess | 0.552 | no |
| **refinement inlier ratio** | **0.931** | yes |
| **refinement RMS residual** | **0.989** | yes |
| post-convergence field score | 0.968 | yes |

Two lessons. The search-time peak score `s1` is **useless** (AUC 0.51) — and this is diagnostic, not disappointing: once the search is correct, nearly every sample gets a high peak, so peak height no longer separates right from wrong. The discriminating signal is what the *refinement* leaves behind — the residual.

**The confidently-wrong problem, quantified.** Of the failures, 110 have `inlier ≥ 0.9` yet are wrong (median error 0.90 m). Error falls monotonically with inlier but too slowly to be safe on its own:

| inlier band | n | median error |
|---|---|---|
| [0, 0.5) | 20 | 7.86 m |
| [0.5, 0.8) | 46 | 2.02 m |
| [0.8, 0.95) | 39 | 2.01 m |
| [0.95, 0.99) | 44 | 1.40 m |
| [0.99, 1.0] | 57 | 0.46 m |

An inlier gate alone therefore accepts a dangerous tail.

**Operating point.** Combining the two complementary signals,

| rule | accept rate | false-accept | true success missed | accepted-set err p95 |
|---|---|---|---|---|
| `inlier ≥ 0.90` | 91.6% | 10.4% | 1 | 0.91 m |
| **`rms ≤ 0.12`** | **82.1%** | **1.0%** | **9** | **0.112 m** |
| **`inlier ≥ 0.90` ∧ `rms ≤ 0.12`** | **82.1%** | **1.0%** | **9** | **0.112 m** |

The residual threshold is sharp because the underlying distributions nearly touch: successful frames have `rms` p99 = 0.1193; failed frames median 0.166, and 0.131 even within the confidently-wrong subset (`inlier ≥ 0.9`). Moving the gate by 0.005 m in either direction costs a factor of three in false-accept (up to 3.1%) or discards 94 correct results. `rms ≤ 0.12` alone catches **101 of 110** confidently-wrong poses.

**Calibration, stated honestly.** `0.12` is not a universal constant. It is coupled to the map voxel (0.25 m), the gate (`0.4` m), the iteration count and the scene scale, and it sits at the same order as the baseline precision (0.056 m). It must be recalibrated for a different backend, map resolution or site. The transferable statement is the *relative* one: `rms_thresh ≈ 1.05 × rms_success_p99`. What transfers without qualification is the structure — accept only when a residual-based test passes, because the inlier ratio does not.

---

## VI. The Vertical Axis Is a Map Convention, Not a Search Problem

During closed-loop replay we found a class of catastrophic failures in which the recovered pose was tens to hundreds of metres off in `z` while the horizontal pose was correct. A careful frame-identity check ("distance to nearest map point < 1 m") established that the map poses `lidar_poses.txt` are `T_map_body` while the LIO pose `/aft_mapped_to_init` is `T_cinit_body`, so the composition `T_map_cinit = T_map_body · T_cb^{-1}` has `z ≡ 0` (range −0.84…1.00 m) — **the map-to-LIO vertical offset is a constant convention, not a state**. The localization code could constrain the vertical axis in three ways. We first isolate this choice: 92 frames, 3-DOF point-to-plane refinement, no search in the loop, so the only variable is the `z` prior:

| vertical mode | claim it enforces | bad frames (`e > 0.12`) |
|---|---|---|
| oracle (true `z`) | truth | 5 / 92 |
| **anchor** (`T_map_cinit.z ≈ 0`) | the map convention | **19 / 92** |
| plane (`T_map_cinit.z = −T_cb.z`) | follow the body height | **84 / 92** |

The `plane` mode is catastrophic because `T_cb.z` drifts along the 298 m map: the Spearman correlation between `|T_cb.z|` and the resulting baseline error is 0.989 (`p = 7×10^{-76}`). The deployed `auto` mode fell back to `plane` on "bad height/spread" checks, which is exactly the wrong fallback — this was a real bug in the online code, now fixed to fall back to `anchor`.

**A refined vertical mode removes most of the rest.** Locking `z` at the convention (`anchor`) is correct but rigid; real per-frame `T_map_cinit.z` varies within ±0.8 m (93% of frames within ±0.5 m). Allowing the refinement to adjust `z` within ±1.0 m around the anchored value (`refine` mode) keeps the correct convention while absorbing that variation, and costs nothing extra in the search. Re-running the same 92 frames **end to end** (correlative search + refinement, i.e. the deployed path) gives:

| mode | bad frames (92) | closed-loop LOST (2769) |
|---|---|---|
| anchor | 20 (22%) | 0 |
| **refine** | **8 (9%)** | **0** |
| plane | 84 (91%) | 829 |
| oracle | 6 (7%) | — |

End-to-end `anchor` is one frame worse than the isolated 19 above (tk = 138.6, where the search itself moves the pose); the comparison that matters is within-row, and it is stable.

Closed-loop replay over 2769 frames confirms the mechanism: `anchor` and `refine` track with 0 LOST frames and inlier 0.99, whereas `plane` loses 829 frames at inlier 0.46. Of the 20 end-to-end `anchor` failures, an oracle criterion (does it succeed when given the true `z`?) splits them into **14 that are pure `z`** (12/14 then recovered by `refine`; the two survivors have `true_tz` at +0.73 and +0.96 m, at or beyond the ±1.0 m allowance) and **6 that are data-degenerate** (in the deep-drift tail at 282–304 s, where even the oracle fails; not solvable in the registration layer).

**Why this belongs in a paper about latency.** The vertical axis is the one direction the delay displacement `d ≈ v·δ` does *not* excite in steady driving (vertical velocity is small: p50 0.09, p90 0.40 m/s, with a 5% tail near 4 m/s). Its failures look like search failures but are configuration failures, and conflating them would let a reviewer attribute a 4× error difference to the wrong cause. We report it as a separate, independently-verified finding rather than fold it into the method's accuracy.

---

## VII. Ablation, Timing, and the Two Implementation Defects

**Component ablation (100 samples, 20 frames spanning 1.3–6.8 m/s).** Each configuration is run on the *same* fixed frames and offsets; the search calls the deployed `correlative_align` so there is no reimplementation skew.

| configuration | failure rate | 95% CI | err median |
|---|---|---|---|
| pure ICP (no search) | 87% | [78, 95] | 3.68 m |
| fine search only (±1/0.25/±3°) | 63% | [48, 78] | 1.55 m |
| coarse search (±3/1.0/±6°) + refine | 45% | [28, 63] | 0.11 m |
| **full (coarse + fine + refine)** | **23%** | **[12, 36]** | **0.08 m** |

The ordering is monotone, and the pure-ICP and full intervals do not overlap — the gain over the baseline is statistically solid. The coarse pass does the heavy lifting (it brings the ±3 m offset into the refinement basin); the fine pass removes the grid residual. (Adjacent intervals overlap, so we do not claim the intermediate steps are individually significant at n = 100.)

**The failure rate is set by speed, not by offset.** Splitting the same 100 samples by vehicle speed:

| speed band | n | failure rate |
|---|---|---|
| 1–2 m/s | 15 | **0%** |
| 2–4 m/s | 10 | **0%** |
| 4–6 m/s | 60 | 30% |
| 6–7 m/s | 15 | 33% |

Below 4 m/s the method never fails; above it, roughly a third fail. The baseline error is similar in both bands (median 0.070 vs 0.066 m), so this is not "slow frames are cleaner data" — and since these offsets are injected, it is not a delay effect either. The residual failures concentrate in long straight sections where along-track geometry is genuinely ambiguous (consistent with the established unidentifiability of along-track motion). **This is the honest operating envelope of the method: it is a mid-to-low-speed recovery, and we say so.**

**Parameter robustness.** After fixing the two defects below, most parameters are flat: step 0.5–1.5 all give 23%, range ≥ 2 m gives 22–24%, map voxel ≥ 0.25 gives 22–23%. Two settings matter and must be respected: **yaw coverage ≥ 6°** (±0° gives 45% — the yaw component of the offset is real, not noise) and **scoring points ≥ 100** (50 points give 36%). Step 2.0 m degrades (32%), consistent with the kernel-width coupling below.

**Timing.** Search 14.5 ms + refinement 47.9 ms ≈ **62 ms/frame**, 62% of a 100 ms (10 Hz) budget, and independent of offset magnitude. On the same 16 cores, NDT costs 82 ms per iteration and Scan-Context retrieval 7.6 ms (plus one refinement and an offline database pass); the K-fold ICP prices are above. The refinement is a fixed cost of metric registration; the search adds ~15 ms to buy out-of-basin recovery, and refining the yaw grid by 2× (see §IV) leaves the total unchanged because the batched query is dominated by the translation grid. Profiling the naive alternatives: prebuilding a KD-tree per query (Open3D-style) costs 870 ms; using `distance_upper_bound` to prune shrinks the basin artificially; the batched `workers=-1` query is the single largest speedup (8× over single-threaded).

**Two defects we found and fixed — reported because they are common.** (i) *Yaw about the map origin.* A naive candidate parameterisation rotates the pose about the world origin, `p' = R_z·(R_0·s + t_0)`. When the pose is far from the origin (median `|t_0| = 24.5` m here), an 8° yaw shifts the cloud by `2|t_0|sin(4°) ≈ 3.4` m — the entire search grid — so the grid contains no correctly-rotated candidate and the optimizer settles on a fixed pseudo-solution. Rotating about the pose's own frame, `p' = R_z·(R_0·s) + t_0 + (dx, dy, 0)`, removes the lever arm and nearly halves the failure rate (20.1% → 9.7%, paired). This is a low-cost, reproducible correctness fix for any correlative matcher operating far from the map origin. (ii) *Kernel width not coupled to step.* Fixing `σ` while the grid step `h` is coarse makes the true solution, which falls between nodes, score as absent; coupling `σ_eff = max(σ, 1.5·h)` removes the artefact and flattens the step sensitivity. Both are the kind of "engineering correctness" finding that silently biases benchmark numbers, and both were responsible for inflated failure rates in an earlier version of our own results.

---

## VIII. Relation to Prior Work

A closely related system is a multimodal asynchronous-fusion localizer for autonomous racing (TMECH 2026) that fuses LiDAR, GNSS and IMU on a Dallara EAV25 at Yas Marina (2.9 km, 20–70 m/s). It *compensates* delay — motion models, buffers, IMU-aided deskewing — but does not address the case where compensation is imperfect and the initial guess is already outside the basin. Our recovery step is complementary: it is what to run when the compensated guess is still wrong. Their reported +77% lateral error when switching is disabled is consistent with an uncorrected attitude/lateral component surviving a purely translational correction — the same "the guess is out of the basin" regime we target.

A close parallel is a recent LiDAR-centric relocalization system for high-speed racing on a known track (Yas Marina, up to 70 m/s, mean registration < 20 ms on 150 k points) that attacks the stale prior at the systems level: a GNSS-disciplined unified time base, GPU-accelerated deskewing, hash-based local-map retrieval and redundancy-aware sensor selection [26]. Our work is complementary rather than competing — they shrink the error before registration; we recover the pose when that is insufficient. Their 0.765 m mean GNSS-relative deviation is the same order as our ~1 m translational basin median, i.e. exactly the regime where shrinking alone stops being enough. The distinction matters for our framing: we showed (§II-A) that a pipeline delay does not generally reach the prior on our platform, so the residual problem they and we both face is not the clock but the prior.

Correlative (distance-field) scan matching is the Cartographer lineage; we adopt its core idea — score many hypotheses against a distance field without gradient descent — but for a different purpose (recovering an out-of-basin prior, not loop closure / submap alignment) and with a different engineering (one batched query, one refinement, no multi-resolution submaps). Multi-hypothesis / multi-start ICP and global registration (Go-ICP, TEASER) are the alternative to a grid search; we price K-fold refinement explicitly in §IV and report the grid search as the cheaper robust option at this budget. The delay-observability literature [arXiv:2605.13266, arXiv:2607.03699] shows the delay is not identifiable under the constant-velocity motion that dominates racing — a result we rely on, since it is one more reason not to build on delay estimation; our method does not estimate the delay at all, it recovers from the geometric consequence, and we additionally quantify that a causal predictor makes the translational consequence small to begin with.

---

## IX. Limitations

- **Speed-bounded.** Measured failure is ~0% below 4 m/s and ~30% above it; the method is not claimed to solve high-speed, long-straight ambiguity. Closing that gap needs temporal or multi-sensor constraints, not a better single-frame search.
- **Attitude recovery is quantised.** Our rule (a step's half-step ≤ the refinement basin) needs that basin, which is backend-dependent; a backend with a wider yaw basin would admit coarser steps but we did not measure it. The residual 12% at the operating point is structural ambiguity, not a tuning gap.
- **Basin is backend-dependent.** All numbers are conditional on single-stage point-to-plane at `max_dist = 0.4`. A coarse-to-fine backend would widen the basin and change the absolute failure rates; the *method* (search + refine + accept) is backend-agnostic.
- **`rms ≤ 0.12` needs recalibration** for a different map/backend/site; only the relative form `≈ 1.05 × rms_success_p99` is transferable.
- **Vertical axis depends on map convention.** We handle it for maps built by the same LIO (`T_map_cinit.z ≈ 0`); a map from an independent source would need the convention re-established, and the `poll`/anchor choice re-validated.
- **One platform, one primary site.** The cross-site transfer of the *method* is argued by construction, not measured on a second full map here; we flag this as the main external-validity gap.
- **Prior error sources are studied by injection.** The `/initialpose` gross errors are real (0.09–420 m, up to 178° yaw); their magnitudes are injected into clean scans rather than replayed live, because the recordings contain no matching loss-and-reset sequence.
- **In-sweep motion distortion** is not modelled; where it dominates (high speed), the static offset probe and a live replay would diverge, and the method inherits that divergence.

---

## X. Conclusion

The robustness of LiDAR map localization is limited by the *prior*, not by the clock. We tested the latency story on our own system and it failed three ways: the deployed architecture does not carry a pipeline delay into the prior, the recordings are synchronised to 1.4 ms, and a causal constant-velocity predictor that sees only the past collapses a 100 ms translational staleness from 0.54 m to 0.011 m median. What survives prediction is the *attitude* channel — a 90th-percentile yaw residual of 0.82° against a measured refinement basin of 0.86° — and what triggers failure in practice is a missing or grossly wrong prior (`/initialpose` off by up to 420 m, or by 178° of heading). We therefore treat the problem as **registration recovery from an out-of-basin prior** and give a four-part solution: a batched distance-field search that selects an in-basin seed without gradient descent; one point-to-plane refinement for metric accuracy; a **half-step rule** (a step's half-step must fit the refinement basin of its own dimension), worth a factor of 3.3 in yaw at no time cost and 21 points of translation failure in the wide window; and an acceptance test that makes the remaining failures detectable. The method holds the large-offset failure rate at 4–12% over 0.5–3.0 m at ~62 ms/frame, and accepts 82% of registrations at a 1.0% false-accept rate. We report where it stops — speed-bounded above 4 m/s, along-track ambiguous on straights — and a vertical-axis finding that a naive reading would have mis-attributed to the search. The lesson is that robustness comes from *where you start the registration, at what angular resolution, and how you verify it* — not from a perfect clock, and not even from a perfect predictor.

---

## Appendix A: Frame-Identity and a Pooling Artefact

**Frame identity first.** A `T_map_body` vs `T_map_cinit` confusion reversed one of our conclusions before we checked it with a falsifiable test (nearest-map-point distance < 1 m resolves which transform the pose file stores). We recommend this check as a prerequisite for any basin or delay analysis on a new dataset; a single frame label can invert a result.

**A pooling artefact.** Pooling all delays and fitting `P(fail) = σ(k(vδ − ρ))` gives `ρ = 0.70` m and a "33× steeper" rotation channel — both artefacts. The pooled `ρ` is biased low because a long delay at low speed and a short delay at high speed are not equivalent when high-speed frames carry in-sweep distortion; and `k` for the two channels has different units. Comparing dimensionless steepness `k' = kρ` gives 4.66 / 2.43 / 2.45; a Cochran Q test rejects a shared value (`Q = 10.26`, dof 2, `p = 0.006`). Only the *median* of the basin distribution is shared across regimes; a pooled logistic has no physical width.

**Two negative results that shaped the design.** (i) The Hessian of the registration cost does not predict failure (partial correlation +0.044, AUC 0.554, LOO `R² < 0`): it measures the converged solution, whereas failure is decided by the basin around the *initial guess*. (ii) The basin is not predictable from the residual, point count or speed (AUC 0.54 for "basin < 0.5 m", joint `R² = 0.037`): the probe is the measurement.

---

## Figure / Table Plan

Final layout is **7 pages, 5 figures, 7 tables** (LaTeX: `docs/paper/latex/main.tex`).
Figures are regenerated from JSON by `experiments/report/make_paper_figs.py` — no
number in any figure is hand-copied.

| Item | Content | Source |
|---|---|---|
| Fig. 1 | Basin distribution (along/lat ECDF) | `a4_robust.json` |
| Fig. 2 | Recovery vs offset: pure ICP vs this method | `a3_final_newmetric.json` |
| Fig. 3 | Acceptance: (a) rms histograms, (b) ROC rms/inlier/peak | `a2_roc.json` |
| Fig. 4 | Vertical mode: (a) bad frames, (b) closed-loop LOST | `a5_z_refine.json`, `a5_z_closedloop.json` |
| Fig. 5 | Speed-stratified failure rate | `a5_ablation.json` |
| Table I | Recovery vs offset | `a3_final_newmetric.json` |
| Table II | Basin quantiles | `a4_robust.json` |
| Table III | Signal AUC | `a2_roc.json` |
| Table IV | Inlier band vs error | `a2_roc.json` |
| Table V | Acceptance operating point | `a2_roc.json` |
| Table VI | Vertical mode, isolated (no search) | `a5_z_correct.json` |
| Table VII | Vertical mode end-to-end + LOST; ablation | `a5_z_refine.json`, `a5_ablation.json` |

**Two statistics must never be mixed.** Table VI (isolated, 19/92) and
Table VII (end-to-end, 20/92) differ by one frame because the search itself
moves tk=138.6; each table states which path produced it.

**Dropped from v4.** Fig. 6 (timing) and the speed table were removed to stay
within 7 pages: timing now lives only in the text, speed only in Fig. 5.

---

## Figure Captions

**Fig. 1.** The convergence basin is a distribution. Empirical CDF of the
per-frame 50%-recovery radius along-track (solid) and lateral (dashed), 574
frames. Median near 1 m, lower tail ~0.2 m.

**Fig. 2.** Recovery from an injected offset with no delay in the loop. Pure
single-start ICP fails 16% → 100% over 0.5–3.0 m (grey); the batched search +
single refinement holds 4–12% (blue). Flatness in offset is the point.

**Fig. 3.** Acceptance. (a) Refinement RMS residual separates correct from
incorrect registrations (n=1152). (b) ROC: RMS (AUC 0.989) dominates the
inlier ratio (0.931); the search-time peak score is at chance (0.509).

**Fig. 4.** The vertical axis is a map convention. (a) End-to-end bad-frame
rate over 92 frames: oracle 7%, refine 9%, anchor 22%, plane 91%. (b)
Closed-loop LOST over 2769 frames: anchor/refine 0 vs plane 829.

**Fig. 5.** Failure is set by speed, not offset: 0% below 4 m/s, ~30% above,
on the same 100 samples; baseline error is similar in both bands.

---

## References

[1] P. J. Besl and N. D. McKay, "A method for registration of 3-D shapes," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 14, no. 2, pp. 239–256, 1992.

[2] Y. Chen and G. Medioni, "Object modelling by registration of multiple range images," *Image Vis. Comput.*, vol. 10, no. 3, pp. 145–155, 1992.

[3] S. Rusinkiewicz and M. Levoy, "Efficient variants of the ICP algorithm," in *Proc. Int. Conf. 3-D Digital Imaging and Modeling (3DIM)*, 2001, pp. 145–152.

[4] A. Segal, D. Haehnel, and S. Thrun, "Generalized-ICP," in *Proc. Robot.: Sci. Syst. (RSS)*, 2009.

[5] P. Biber and W. Strasser, "The normal distributions transform: A new approach to laser scan matching," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2003, pp. 2743–2748.

[6] F. Pomerleau, F. Colas, R. Siegwart, and S. Magnenat, "Comparing ICP variants on real-world data sets," *Auton. Robots*, vol. 34, no. 3, pp. 133–148, 2013.

[7] J. Zhang and S. Singh, "LOAM: Lidar odometry and mapping in real-time," in *Proc. Robot.: Sci. Syst. (RSS)*, 2014.

[8] T. Shan and B. Englot, "LeGO-LOAM: Lightweight and ground-optimized lidar odometry and mapping on variable terrain," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2018, pp. 4758–4765.

[9] T. Shan, B. Englot, D. Meyers, W. Wang, C. Ratti, and D. Rus, "LIO-SAM: Tightly-coupled lidar inertial odometry via smoothing and mapping," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2020, pp. 5135–5142.

[10] W. Xu, Y. Cai, D. He, J. Lin, and F. Zhang, "FAST-LIO2: Fast direct LiDAR-inertial odometry," *IEEE Trans. Robot.*, vol. 38, no. 4, pp. 2053–2073, 2022.

[11] C. Zheng *et al.*, "FAST-LIVO2: Fast, direct LiDAR-inertial-visual odometry," *IEEE Trans. Robot.*, vol. 41, pp. 326–346, 2025.

[12] I. Vizzo, T. Guadagnino, B. Mersch, L. Wiesmann, J. Behley, and C. Stachniss, "KISS-ICP: In defense of point-to-point ICP — simple, accurate, and robust registration if done the right way," *IEEE Robot. Autom. Lett.*, vol. 8, no. 2, pp. 1029–1036, 2023.

[13] W. Hess, D. Kohler, H. Rapp, and D. Andor, "Real-time loop closure in 2D LIDAR SLAM," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2016, pp. 1271–1278.

[14] J. Yang, H. Li, D. Campbell, and Y. Jia, "Go-ICP: A globally optimal solution to 3D ICP point-set registration," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 38, no. 11, pp. 2241–2254, 2016.

[15] H. Yang, J. Shi, and L. Carlone, "TEASER: Fast and certifiable point cloud registration," *IEEE Trans. Robot.*, vol. 37, no. 2, pp. 314–333, 2021.

[16] Y. Bar-Shalom, "Update with out-of-sequence measurements in tracking: Exact solution," *IEEE Trans. Aerosp. Electron. Syst.*, vol. 38, no. 3, pp. 769–777, 2002.

[17] P. Furgale, T. D. Barfoot, and G. Sibley, "Continuous-time batch estimation using temporal basis functions," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2012, pp. 2088–2095.

[18] S. Anderson and T. D. Barfoot, "Full STEAM ahead: Exactly sparse Gaussian process regression for batch continuous-time trajectory estimation on SE(3)," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2015, pp. 157–164.

[19] S. Thrun, W. Burgard, and D. Fox, *Probabilistic Robotics*. Cambridge, MA, USA: MIT Press, 2005.

[20] J. Betz *et al.*, "Autonomous vehicles on the edge: A survey on autonomous vehicle racing," *IEEE Open J. Intell. Transp. Syst.*, vol. 3, pp. 458–488, 2022.

[21] P. R. Wurman *et al.*, "Autonomous racing with the Indy Autonomous Challenge," *Field Robotics*, vol. 2, pp. 1–25, 2022.

[22] G. Delama, M. Scheiber, Y. Ge, T. Hamel, S. Weiss, and R. Mahony, "Galilean state estimation for inertial navigation systems with unknown time delay," arXiv:2605.13266, 2026.

[23] J. Kelly, P. T. Kyaw, and M. Giamou, "Lost in time? Continuous symmetry and identifiability in aided inertial navigation with unknown measurement delays," in *Proc. IEEE Int. Conf. Multisensor Fusion Integr. (MFI)*, 2026, arXiv:2607.03699.

[24] M. Klemp *et al.*, "A2RL V$_{\text{max}}$: The A2RL autonomous racing dataset for long-range, high-speed perception and multi-vehicle interaction," arXiv:2607.17813, 2026.

[25] "Delay-aware multimodal asynchronous fusion for localization in autonomous racing," *IEEE/ASME Trans. Mech.*, 2026.

[26] R. Peng, T. Wang, T. Zhang, Y. Cai, X. Ning, M. Fu, R. Jin, and Y. Yang, "Real-time and robust LiDAR-centric localization system for high-speed autonomous racing," *IEEE Trans. Instrum. Meas.*, vol. 75, 2026, art. 8513215.
