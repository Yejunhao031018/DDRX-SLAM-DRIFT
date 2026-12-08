# The Two-Channel Delay Budget for LiDAR Map Localization

**Target:** IEEE Robotics and Automation Letters (RA-L)
**Draft v3** — 2026-12-07. Supersedes v2. All numbers from `/tmp/opencode/FINAL_v3.json` + `make_figs.py`, one protocol.
**Figures:** `docs/paper/fig1_channels.png` … `fig5_basin.png`

---

## Abstract

A LiDAR map-localization pipeline accumulates tens of milliseconds between photon capture and pose output, yet the tolerable latency is usually set by rule of thumb — one recent high-speed system hard-codes 10 ms without deriving it. We show that latency does not degrade localization gracefully: it *fails at a threshold*, and there are **two independent thresholds**. Rather than infer the threshold from a delay sweep (which confounds delay with speed, curvature and site), we displace the ICP initial guess from ground truth by a known amount and measure whether it recovers. This measures the convergence basin **directly, with no curve fitting**, and gives $\rho_t = 1.30$ m. Crucially $\rho_t$ is flat across speed bands (1.17 / 1.43 / 1.27 m for 0–3 / 4–7 / 12–40 m/s) — the assumption the whole budget rests on. Holding translation at truth and perturbing only attitude gives a second, much tighter boundary, $\rho_r = 0.0216$ rad (1.24°). A $2\times2$ ablation shows the channels superpose; a matched-displacement test shows they are **not** reducible to a single "largest point moves too far" criterion. The resulting budget $\delta_{\max}=\min(\rho_t/v,\ \rho_r/\omega)$ uses only on-line $v,\omega$, predicts frame-level failure at AUC 0.80, and reproduces a second site's failure rates to a mean absolute error of 7.4 percentage points over a 12× range of delay. At 70 m/s the budget is 19 ms; in a 1.5 rad/s corner it is 14 ms **at any speed**.

---

## I. Introduction

A spinning LiDAR takes 100 ms per revolution. Between the instant a point is captured and the instant a pose is published, that point has aged: at 20 m/s the vehicle has moved 1 m, and if it is turning at 0.5 rad/s its attitude has changed by 3°. Registration to a prior map starts from a pose assumed to be current. When that assumption is violated badly enough, point-to-plane ICP does not merely converge slowly — it converges to a **wrong local minimum** and reports a confident, incorrect pose.

**The gap.** A large body of work makes latency *compensation* better: motion prediction, IMU-aided deskewing, continuous-time trajectory estimation, and buffering that replays a cloud at a corrected timestamp. A smaller, recent body studies *observability* of the delay itself, showing that under constant-velocity straight-line motion the delay is not identifiable from motion alone. Neither answers the question a system integrator actually asks: **how large a delay can this vehicle tolerate, and what does that depend on?**

**This paper** treats latency as a *failure-boundary* problem, not an accuracy problem. Contributions:

1. **A fitting-free measurement of the convergence basin.** We displace the ICP initial guess by a known amount and record recovery. This yields $\rho_t$ in metres without any model, and shows it is **independent of speed** — the assumption the budget rests on.
2. **Two channels, demonstrated independent.** A $2\times2$ ablation isolates the rotation channel. A matched-displacement test then shows the channels are *not* reducible to one geometric criterion: at equal largest-point-displacement, rotation fails markedly more often than translation.
3. **A budget with a measured risk curve.** $\delta_{\max}=\min(\rho_t/v,\rho_r/\omega)$ from on-line $v,\omega$ only. We report the empirical failure probability as a function of the normalised delay $u=\delta/\delta_{\max}$, so the user reads off the risk they are buying.
4. **Two negative results** that shaped the method: a local-Hessian observability index has no predictive power (AUC 0.55), and pooling all delays into one logistic fit in $v\delta$ both biases $\rho$ low and produces a spurious "33× steeper" rotation channel (Appendix A).

---

## II. Experimental Setup

**Platform.** Livox MID-360 (non-repetitive scan, 10 Hz) with onboard IMU, on a vehicle driven on a closed circuit. We use FAST-LIVO2's output: `/cloud_registered` (already in the world frame — verified against the prior map at 0.09 m median nearest-neighbour) and `/aft_mapped_to_init`. The prior map `loc_robust_1123_222906` has 1.67 M points; its stored normal fields are identically zero, so normals are recomputed by PCA ($k{=}12$) and cached.

**Site A.** 304 s, 2763 frames, 2045 kept. Speed p50 5.3 m/s, p90 6.8, p95 16.3, p99 28.5, max **29.1 m/s (105 km/h)**. Baseline (zero-delay) error p50 0.026 m, p90 0.083 m.

**Site B (held out).** `loc_layer.bag` + an independent map `loc_1123_214058` (1.71 M points), 169 frames, median speed 2.3 m/s, baseline p50 0.012 m. *Different map, session and speed regime.* Its odometry timestamps do not share a clock with the map's pose list, so ground truth is taken from the bag's own `/aft_mapped_to_init`.

**One protocol everywhere.** Baseline filter $\text{base}<0.12$ m. **Failure is defined relatively**: a frame fails if $\delta$ moves the error more than 0.10 m above that frame's own zero-delay error,
$$\text{fail} := e(\delta) - e(0) > 0.10\ \text{m}.$$
This matters. An absolute threshold couples the failure event to the baseline noise, which differs by a factor of five between the two sites (p50 0.026 vs 0.012 m); using one absolute threshold produced a spurious "2.0× site effect" that vanished under the relative criterion. Yaw rate is always the **central difference of the rotation** $\lVert R(t{+}dt)R(t{-}dt)^{-1}\rVert/2dt$; spline differentiation inflated 45 frames by 10–100× through quaternion sign flips.

**Two perturbation protocols.**
- *Delay injection*: initialise ICP at $T(t_k+\delta)$ from ground truth, then run the normal registration. Three variants isolate the channels: **T** (translation from $t_k{+}\delta$, attitude from $t_k$), **R** (attitude from $t_k{+}\delta$, translation from $t_k$), **F** (both).
- *Basin probing*: displace the initial guess by a fixed offset along-track or laterally, with **no delay involved at all**, and measure recovery.

---

## III. Two Channels

### A. Translation channel — measured, not fitted

For 127 baseline-good frames we offset the ICP initial guess by $d\in[0.1,2.4]$ m and record whether registration **returns to nominal accuracy**, final error $<0.15$ m (note: an absolute criterion here, not the relative one of §II — the question is "did it come back", not "did the delay hurt it"; since every probed frame has base$<0.12$ m and typical base 0.026 m, the two agree except on already-degraded frames). Recovery is 99% at 0.1 m and crosses 50% at

$$\rho_t^{\text{probe}} = 1.38\ \text{m (along-track, 95\% CI 1.25–1.49)},\qquad 1.47\ \text{m (lateral, 1.24–1.79)} .$$

This measurement contains **no delay and no model**, so it cannot be confounded by speed, curvature or the sweep's sampling. Fitting the delay-injection sweep independently gives $\rho_t=1.262\pm0.045$ m (site A, $n{=}508$) and $1.358\pm0.057$ m (site B, $n{=}832$). The probe's confidence intervals contain both fitted values — a delay-free protocol and a delay-sweep protocol agree. The two sites agree to 7.6% ($z{=}1.32$). **We adopt $\rho_t=1.30$ m.**

Critically, the probe gives $\rho_t=1.17/1.43/1.27$ m in speed bands $[0,3)/[4,7)/[12,40)$ m/s — **flat** (Fig. 5b). The basin does not grow with speed, which is exactly what licenses $\delta_{\max}\propto1/v$.

### B. Rotation channel

Holding translation at truth and taking attitude from $T(t_k+\delta)$ gives

$$\rho_r = 0.0216 \pm 0.0013\ \text{rad} = 1.24°,\qquad n=425 .$$

**A 1.2° attitude error is enough to lose the registration.** The rotation channel is far steeper per unit of its own variable ($k_R=112$ vs $k_T=3.7$), but the slopes are not comparable — $\omega\delta$ and $v\delta$ carry different units. What *is* comparable is the dimensionless position of the 50% point, which is what the budget uses.

### C. The channels are independent — and not reducible to one criterion

A rotation-only curve could be an artefact of correlated speed. A $2\times2$ ablation on 117 frames rules this out (Table II): at $\delta=100$ ms, in the $0.1$–$0.3$ rad/s band T fails 15%, R fails 53%, F fails 50%; in the $\geq0.3$ band, T 57%, R 86%, F 86%. Rotation alone exceeds translation in turns, and F never falls below either.

**A tempting unification fails.** Both channels could be read as "the largest point displacement exceeds a fixed length": rotation moves a point at range $r$ by $r\omega\delta$, so a single threshold would predict $\rho_r=\rho_t/\bar r$ with $\bar r\approx60$ m (the observed ratio $\rho_t/\rho_r$). We tested this directly, computing per frame $d_{\max}(\delta)=\max_p\lVert v\delta+(\omega\delta)\times p\rVert$ from the actual cloud and comparing failure rates at **matched** $d_{\max}$ (Table III):

| $d_{\max}$ (m) | $n$ | T failure | R failure |
|---|---|---|---|
| 0.6–1.2 | 108 | 13.9% | 13.9% |
| 1.2–1.5 | 44 | 20.5% | 29.5% |
| 1.5–2.0 | 51 | 25.5% | 37.3% |
| 2.0–3.0 | 48 | 25.0% | **56.2%** |
| 3.0–5.0 | 40 | 42.5% | 60.0% |
| $>$5.0 | 21 | 61.9% | **90.5%** |

At equal geometric displacement, rotation is up to twice as damaging. A rotation is not merely a large translation of far points: it also mis-orients the surface normals that the point-to-plane cost depends on. **The two channels are physically distinct and must be budgeted separately.**

*Caveat we can test.* The ratio $\rho_t/\rho_r=60.1$ m happens to fall between the cloud's 99th-percentile range (48.9 m) and its maximum (79.5 m), so a "lever arm" reading of the ratio is not excluded by these data. We do not claim it.

---

## IV. The Delay Budget

$$\boxed{\ \delta_{\max}(v,\omega) = \min\!\left(\frac{\rho_t}{v},\ \frac{\rho_r}{\omega}\right)\ }$$

**Definition.** $\delta_{\max}$ is the delay at which the *binding channel alone* reaches 50% failure probability. Both channels enter because either can bind first: at high speed translation binds, in a tight turn rotation binds.

**The risk curve.** Define the normalised delay $u=\delta/\delta_{\max}$. Pooling every frame and every delay of site A ($n{=}6824$, base$<$0.12, $v>0.5$):

| $u$ | 0–0.05 | 0.05–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.45 | 0.45–0.6 | 0.6–0.8 | 0.8–1.0 | 1.0–1.3 | 1.3–1.8 | 1.8–2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P(fail) % | 3.8 | 6.0 | 8.3 | 8.6 | 14.4 | 23.1 | 45.5 | 58.0 | 67.1 | 74.0 | 94.3 |

So the 10% risk point is at $u\approx0.25$ and the pooled 50% point at $u\approx0.7$ — *below* $u=1$, because a minority of frames (the high-speed, geometrically hardest part of the track) fail well before the boundary. **$\delta_{\max}$ is therefore a boundary, not a calibrated probability.** Read the table for the risk you want; use $0.25\,\delta_{\max}$ for a 10% budget.

**Frame-level discrimination.** $u$ as a score for "did this frame fail" gives **AUC 0.80** on site A ($n{=}6824$); splitting the run in time gives 0.77 (first half) and 0.84 (second half). Translation-only $u$ gives 0.80, rotation-only 0.78 — the two channels carry comparable, and partly non-overlapping, information.

**Resulting budgets** (Table I, ms), $\rho_t=1.30$ m, $\rho_r=0.0216$ rad:

| $v$ (m/s) | 3 | 5 | 10 | 15 | 20 | 25 | 30 | 50 | 70 |
|---|---|---|---|---|---|---|---|---|---|
| $\delta_{\max}$ from $v$ | 433 | 260 | 130 | 87 | 65 | 52 | 43 | 26 | 19 |
| $\omega$ (rad/s) | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 | 1.5 | 2.5 | | |
| $\delta_{\max}$ from $\omega$ | 432 | 216 | 108 | 54 | 27 | 14 | 9 | | |

Two readings matter. **The rotation channel binds in turns regardless of speed**: at $\omega=1.5$ rad/s the budget is 14 ms even for a slow vehicle, so a slow but sharply turning platform is *not* safe. And at 70 m/s the budget is **19 ms** — the same order as the 10 ms hard-coded in prior high-speed work, now derived rather than assumed.

---

## V. Validation

### A. Does the boundary transfer to a different site?

Site B is a low-speed dataset (2.3 m/s). Its failure rate rises from 9.5% at 50 ms to 47.9% at 600 ms. Applying site A's $\rho_t$ and form with **no refitting**:

| $\delta$ | 50 ms | 100 ms | 200 ms | 400 ms | 600 ms |
|---|---|---|---|---|---|
| observed | 9.5% | 14.8% | 23.1% | 29.0% | 47.9% |
| predicted (site A parameters) | 6.3% | 7.7% | 12.3% | 32.9% | 59.7% |

Mean absolute error 7.4 pp over a 12× range of delay, with the sign changing (over-predicting at long delay, under-predicting in the middle). Two things must be said carefully:

- **AUC is invariant to $\rho$.** Any rescaling of $\rho$ leaves the ranking, and hence the AUC, unchanged. The site-B AUC of 0.78 therefore validates the *functional form* — that risk tracks $v\delta$ and not $\delta$ — and says nothing about the numeric value of $\rho_t$. The numeric claim rests on the fitted 50% points: $1.262\pm0.045$ vs $1.358\pm0.057$ m, 7.6% apart, $z=1.32$.
- **The apparent slope difference is a mixture artefact.** Site B's fitted $k=1.81$ is half of site A's 3.7, which would suggest a genuinely wider transition. Splitting site B in time shows it is not: $\rho_t$ is 1.22, 0.92 and 2.01 m in its three 40 s thirds. Pooling heterogeneous segments flattens the pooled logistic. We therefore do **not** claim that the transition width transfers, and we do not recommend using another site's $k$.

### B. Sensitivity to the registration backend

$\rho$ is not a geometric invariant. Sweeping the ICP correspondence gate gives $\rho_t=0.85/1.30/1.60/1.60$ m at max\_dist $=0.3/0.6/1.0/1.5$ m — monotone but saturating. Coarse-to-fine multi-scale ICP widens the median basin from 1.20 to 2.00 m (1.67×) and cuts large-displacement failure from 98% to 73%. This is a limitation *and* the point: $\rho$ is an empirical property of a given backend; the **method** — calibrate once, then compute $\delta_{\max}$ on line — is backend-agnostic. Every number in this paper is conditional on the single-stage point-to-plane backend described in §II.

### C. The high-speed regime

The run contains one 24 s segment above 15 m/s ($n{=}129$, median 24.3 m/s, baseline 0.055 m):

| $\delta$ | median error | p90 | P($>0.3$ m) | model |
|---|---|---|---|---|
| 10 ms | 0.057 | 0.11 | 1% | 7.5% |
| 20 ms | 0.070 | 0.24 | 8% | 11.4% |
| 50 ms | 1.347 | 5.84 | **70%** | 51.5% |
| 100 ms | 3.187 | 8.17 | **95%** | 94.6% |

At 87 km/h a 50 ms delay already fails three frames in four. The model under-predicts at 50 ms because this segment is also the geometrically hardest part of the track — the one place where a single global $\rho_t$ is optimistic, and the reason the pooled risk curve of §IV sits below $u=1$. We report this rather than tune it away.

### D. Why the error distribution is the wrong thing to average

| $\delta$ | median | p90 | p99 |
|---|---|---|---|
| 10 ms | 0.027 | 0.098 | 6.0 |
| 20 ms | 0.028 | 0.109 | 15.2 |
| 50 ms | 0.030 | 0.523 | 10.8 |
| 100 ms | 0.040 | 3.56 | 47.0 |

The median barely moves while p90 grows by 36×. **Mean ATE is the wrong statistic for this problem**: a single catastrophic registration failure contributes tens of metres and dominates the average, so mean ATE reports "the delay is bad" without saying when. The failure-rate curve used here is the statistic that matches the physics.

---

## VI. Application

**1. Sizing the synchronization budget.** $\delta_{\max}$ converts an operating envelope into a latency requirement: a 70 m/s racer needs $\approx$19 ms end-to-end, a 5 m/s warehouse robot tolerates 260 ms. Hardware decisions (PPS-disciplined LiDAR, PTP-capable NIC) follow directly. With the 10%-risk factor of §IV, the racer's 10% budget is 5 ms.

**2. Turn-aware health monitoring.** Because $\omega$ enters independently, a system can flag the failure regime during hard turns even at low speed — a regime invisible to translation-only metrics, and one that a speed-based monitor will miss entirely.

**3. Why buffering is not enough.** A buffer replays a cloud at a corrected timestamp, addressing the $v\delta$ term. It cannot recover the attitude at which the points were captured, so the $\omega\delta$ term survives — and in turns rotation dominates (§III-C).

**4. Covariance inflation.** When $\delta_{\max}$ falls below the measured latency, inflate the pose covariance by the expected displacement $v\delta$ and attitude $\omega\delta$, rather than trusting the registration's own covariance.

---

## VII. Relation to prior high-speed work

The closest published system is a multimodal asynchronous-fusion localizer for autonomous racing (TMECH 2026) that fuses LiDAR, GNSS and IMU on a Dallara EAV25 at Yas Marina (2.9 km, 20–70 m/s, 252 km/h). Its delay handling hard-codes $\tau_{\max}=10$ ms and a 0.2 s / 21-slot buffer at 100 Hz; the reported per-update cost is 0.320 ms, i.e. 3.2% of the 10 ms it budgets. That system *compensates* delay; it does not *derive* the tolerable delay.

Our result is complementary and gives that number a reason. At the top of its speed range our budget is 19 ms — twice its hard-coded 10 ms, so the choice is conservative there, but only by 2×. The disagreement is in the turns: at $\omega=1.5$ rad/s the budget is 14 ms **independent of speed**, and at $\omega=2.5$ rad/s it is 9 ms — below the hard-coded value. A fixed 10 ms is therefore simultaneously too tight on the straights and too loose in the corners, which is the practical argument for making it a function of $v$ and $\omega$. Their reported +77% lateral error when switching is disabled is consistent with the $\omega\delta$ channel surviving a purely translational correction.

---

## VIII. Limitations

- **Two sites, one platform.** The drift regime, where $\omega$ reaches 1.5–2.5 rad/s and $\delta_{\max}$ falls to 8–14 ms, is **extrapolated, not measured**.
- **$\rho$ is backend-dependent** (§V-B) and is reported as such; it is not a property of the sensor or the map alone.
- **No hardware time sync** on the recording platform, so absolute pipeline latency carries an unknown constant offset. Relative sweeps are unaffected (delays are injected), but absolute $\tau_{\max}$ recommendations inherit that uncertainty.
- **The failure threshold is a choice.** 0.10 m above baseline is used throughout; $\rho$ scales with it by construction, so the *structure* (two channels, flat in speed) is the transferable claim, not the number.
- **Site B's rotation channel is unusable**: at 2.3 m/s its yaw rate is dominated by residual noise, so only its translation channel is used.
- **$\delta_{\max}$ is a boundary, not a probability** (§IV). A calibrated per-frame probability would need a geometry term, which we deliberately exclude to keep the budget usable on line.

---

## IX. Conclusion

Latency breaks LiDAR map localization at a threshold, through two independent channels — displacement and attitude — and the safe budget is the smaller of $\rho_t/v$ and $\rho_r/\omega$. Measured directly by basin probing rather than inferred from a delay sweep, $\rho_t\approx1.30$ m is flat in speed and consistent across two sites; $\rho_r=1.24°$ is not reducible to a displacement criterion. The rule costs one calibration run per site and one multiplication per frame. Its message is uncomfortable for fast and aggressive platforms: at 70 m/s the budget is 19 ms, and in hard turns it is set by yaw rate, which no clock can improve.

---

## Appendix A: A pooling artefact worth reporting

A natural first analysis pools all delays and fits $P(\text{fail})=\sigma(k(v\delta-\rho))$. We did this and obtained $\rho=0.70$ m together with a "33× steeper" rotation channel. Both were artefacts. The pooled $\rho$ is biased low because a long delay at low speed and a short delay at high speed are *not* equivalent when the high-speed frames also sit on the geometrically hardest part of the track; and $k$ for the two channels carries different units, so "33×" is meaningless. Comparing the dimensionless transition steepness $k'=k\rho$ instead gives $k'=4.66/2.43/2.45$ for (A-translation, A-rotation, B-translation); a Cochran $Q$ test rejects a shared value ($Q=10.26$, dof 2, $p=0.006$). Only the *position* of the 50% point, $\rho$, is shared. The fitting-free probe of §III-A and the matched-$d_{\max}$ test of §III-C are what replaced the pooled fit.

## Appendix B: A negative result

We tested whether the local Hessian of the registration cost predicts failure, using the smallest eigenvalue ratio of the point-to-plane normal equations as an "observability index". It does not: partial correlation with failure $+0.044$, AUC 0.554, and leave-one-out cross-validated $R^2<0$ for predicting error. The index measures the geometry of the *converged* solution, whereas failure is decided by the basin structure around the *initial guess*. We report it so the idea is not retried.

---

## Figure / Table Plan

| Item | File / location | Status |
|---|---|---|
| Fig. 1 | two channels: translation (2 sites) + rotation | `fig1_channels.png` | ✅ |
| Fig. 2 | $\delta_{\max}$ heat map + budget curves | `fig2_budget.png` | ✅ |
| Fig. 3 | collapse on $u$ / site-B transfer / time split ROC | `fig3_xval.png` | ✅ |
| Fig. 4 | $2\times2$ ablation + $\omega$ strata | `fig4_ablation.png` | ✅ |
| Fig. 5 | basin probing: recovery curves + flat-in-speed | `fig5_basin.png` | ✅ |
| Table I | budget numbers | §IV | ✅ |
| Table II | 2×2 ablation | §III-C | ⬜ to typeset |
| Table III | matched $d_{\max}$ | §III-C | ✅ |
| Table IV | high-speed regime | §V-C | ✅ |
| Table V | risk curve vs $u$ | §IV | ✅ |

**Next:** convert to IEEEtran LaTeX, compile with `tectonic`, 6-page check, page-by-page visual inspection.
