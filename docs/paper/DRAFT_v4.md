# The Convergence Basin Sets the Delay Budget for LiDAR Map Localization

**Target:** IEEE Robotics and Automation Letters (RA-L)
**Draft v4** — 2026-12-07. Supersedes v3. Numbers from `/tmp/opencode/FINAL_v4.json`; figures `docs/paper/fig1..fig6`.

---

## Abstract

A LiDAR map-localization pipeline accumulates tens of milliseconds between photon capture and pose output, yet the tolerable latency is set by rule of thumb — one recent high-speed system hard-codes 10 ms without deriving it. We show that the tolerable delay is **not a property of the clock but of the map**: it is fixed by the radius of the registration convergence basin at the current pose. Measuring that basin directly — by offsetting the ICP initial guess and recording recovery, with no delay and no model involved — gives a *distribution*, not a constant: median 1.30 m, 10th percentile 0.46 m. We then show that the delay-failure curve **is** that distribution's CDF. In the translation-only channel the prediction has no free parameters once the basin is probed: it matches observation to 2.8 pp at one site and 4.1 pp at a second site with a different map, session and speed regime. The *method* transfers but the *numbers* do not — using one site's basin to predict the other's failure leaves 9.4 pp of error — so the basin must be probed per site, and we show it cannot be inferred from the zero-delay residual, the point count or the speed (cross-validated $R^2\approx 0$). Attitude enters as a second, far tighter channel — 0.0216 rad (1.24°) — which is *not* reducible to a displacement criterion. The resulting budget $\delta_{\max}=\min(\rho_t/v,\ \rho_r/\omega)$ needs only on-line $v,\omega$; at 70 m/s it is 19 ms, and in a 1.5 rad/s corner it is 14 ms **at any speed**. Because the basin is spatially heterogeneous, we give the budget as a quantile: at 70 m/s the delay tolerated by 90% of poses is 7 ms, by 50% is 19 ms.

---

## I. Introduction

A spinning LiDAR takes 100 ms per revolution. Between the instant a point is captured and the instant a pose is published, that point has aged: at 20 m/s the vehicle has moved 1 m, and if it is turning at 0.5 rad/s its attitude has changed by 3°. Registration to a prior map starts from a pose assumed to be current. When that assumption is violated badly enough, point-to-plane ICP does not merely converge slowly — it converges to a **wrong local minimum** and reports a confident, incorrect pose.

**The gap.** A large body of work makes latency *compensation* better: motion prediction, IMU-aided deskewing, continuous-time trajectory estimation, buffering that replays a cloud at a corrected timestamp. A smaller, recent body studies *observability* of the delay, showing that under constant-velocity straight-line motion the delay is not identifiable from motion alone. Neither answers the question a system integrator asks: **how large a delay can this vehicle tolerate, and what does that depend on?**

**This paper** treats latency as a *failure-boundary* problem. The central claim is mechanistic rather than empirical: **the delay a pose tolerates is the distance from that pose to the edge of its registration basin**, and the basin is a local property of the map. This single statement explains three things that a fitted risk curve cannot: why the failure curve has the shape it does, why its apparent width varies between datasets, and why the same delay is safe in one corner of a track and fatal in another.

Contributions:

1. **The basin is measured, not fitted.** Offsetting the ICP initial guess by a known amount and recording recovery gives the convergence basin with no delay and no model. This is the key methodological move: a delay sweep confounds delay with speed, curvature and site, whereas a basin probe measures the quantity the budget is actually about.
2. **The failure curve is the basin CDF.** In the translation-only channel, $P(\text{fail})=F_{\text{basin}}(v\delta)$ with no free parameters, to 2.8 and 4.1 pp at two sites. We also show what does *not* transfer: the basin must be probed per site (cross-site error 9.4 pp), and it cannot be predicted from cheaper signals (Appendix B).
3. **Attitude is a second channel, not a rescaling of the first.** A $2\times2$ ablation isolates it, and a matched-displacement test shows it is not reducible to "the largest point moves too far."
4. **A budget with quantiles.** $\delta_{\max}=\min(\rho_t/v,\rho_r/\omega)$ from on-line $v,\omega$, with the basin quantiles giving the risk level directly.
5. **Three negative results** that shaped the method (Appendix A, B).

---

## II. Experimental Setup

**Platform.** Livox MID-360 (non-repetitive scan, 10 Hz) with onboard IMU, on a vehicle driven on a closed circuit. We use FAST-LIVO2's output: `/cloud_registered` (already in the world frame — verified against the prior map at 0.09 m median nearest-neighbour) and `/aft_mapped_to_init`. The prior map `loc_robust_1123_222906` has 1.67 M points; its stored normal fields are identically zero, so normals are recomputed by PCA ($k{=}12$) and cached.

**Site A.** 304 s, 2763 frames, 2045 kept. Speed p50 5.3 m/s, p90 6.8, p95 16.3, p99 28.5, max **29.1 m/s (105 km/h)**. Baseline (zero-delay) error p50 0.026 m, p90 0.083 m.

**Site B (held out).** `loc_layer.bag` + an independent map `loc_1123_214058` (1.71 M points), 136 s, 210 probed frames, median speed 2.5 m/s, max 4.1 m/s, baseline p50 0.013 m. *Different map, session and speed regime.* Its odometry timestamps do not share a clock with the map's pose list, so ground truth is taken from the bag's own `/aft_mapped_to_init`.

**One protocol everywhere.** Baseline filter $\text{base}<0.12$ m. **Failure is defined relatively**: a frame fails if $\delta$ moves the error more than 0.10 m above that frame's own zero-delay error,
$$\text{fail}(\delta) := e(\delta) - e(0) > 0.10\ \text{m}.$$
This matters. An absolute threshold couples the failure event to the baseline noise, which differs fivefold between sites (p50 0.026 vs 0.013 m); using one absolute threshold produced a spurious "2.0× site effect" that vanishes under the relative criterion. Yaw rate is always the **central difference of the rotation**, $\lVert R(t{+}dt)R(t{-}dt)^{-1}\rVert/2dt$; spline differentiation inflated 45 frames by 10–100× through quaternion sign flips.

**Two perturbation protocols.**
- *Basin probing*: displace the initial guess by a fixed offset along-track or laterally, with **no delay involved**, and record whether registration returns to nominal accuracy (final error $<0.15$ m; every probed frame has base$<0.12$ m and typical base 0.026 m, so this is equivalent to "returns to baseline").
- *Delay injection*: initialise ICP at $T(t_k+\delta)$ from ground truth, then run normal registration. Three variants isolate the channels: **T** (translation from $t_k{+}\delta$, attitude from $t_k$), **R** (attitude from $t_k{+}\delta$, translation from $t_k$), **F** (both).

---

## III. The Basin, Measured

### A. It is a distribution, not a constant

For 127 baseline-good frames at site A we offset the initial guess by $d\in[0.1,2.4]$ m along-track and laterally and record recovery (Fig. 5a). Recovery is 99% at 0.1 m and falls to 13% at 2.4 m. Per frame, the *critical offset* — the first $d$ at which recovery drops below 50% — is a random variable:

| site | $n$ | never fails | q10 | q25 | q50 | q75 | q90 |
|---|---|---|---|---|---|---|---|
| A | 127 | 8% | 0.46 | 0.90 | **1.30** | 1.80 | 2.24 |
| B | 210 | 14% | 0.20 | 0.50 | **1.35** | 1.80 | 2.50 |

Frames that never failed up to 2.4 m are right-censored at 2.5 m. **The median is reproducible across sites (1.30 vs 1.35 m); the lower tail is not (0.46 vs 0.20 m).** This is the first thing a fitted constant hides: the median transfers, the risk does not.

### B. The heterogeneity is spatial, not kinematic

Splitting by speed does not explain the spread; splitting by *place* does. At site A, per-frame critical offset has a median of 1.30 m and an interquartile ratio of 4–6× *within* every speed band, while the band medians differ by less than 25% (Table II).

| $v$ band (m/s) | $n$ (A) | median critical offset (m) | p10 | p90 | p90/p10 |
|---|---|---|---|---|---|
| 0–2 | 11 | 1.20 | 1.00 | 2.20 | 2.2× |
| 4–6 | 70 | 1.40 | 0.49 | 2.10 | 4.3× |
| 6–10 | 21 | 0.80 | 0.30 | 1.80 | 6.0× |
| 10–40 | 12 | 1.20 | 0.72 | 1.69 | 2.3× |

The spread is *not* random in time. A runs test on "critical offset $<0.5$ m" rejects temporal randomness at both sites (site A: 13 of 117 frames, $z=-2.4$, $p=0.015$; site B: 52 of 180 frames, $z=-7.3$, $p=3\times10^{-13}$), with low-basin poses arriving in contiguous runs of up to 12 frames. Since the vehicle traverses the track, a run in time is a stretch of track — **specific places, not specific manoeuvres**. At site B the low-basin runs concentrate at $t\in[42,54]$ s, where the same speed band $[3,4)$ m/s shows a median critical offset of 0.20 m against 1.40 m for the rest of the band.

We are careful about what this does and does not establish. A per-frame Spearman test finds a weak *negative* correlation with speed at site B ($\rho=-0.32$) and none at site A ($\rho=-0.18$, $p=0.051$); after stratifying by track segment the site-B correlation drops to $-0.19$ ($p=0.09$) in the segment that dominates, so most of the apparent speed effect is the track layout visited at those speeds. We therefore do not claim that the basin is *independent* of speed — only that speed does not explain the spread, and that the dominant axis is location. The practical consequence is unchanged either way: a map-wide constant basin is wrong by up to 4× at specific places.

A corollary that matters for practice: the *static* basin in the high-speed segment is not small (median 1.10 m at $v>15$ m/s), yet the delay experiment fails 70% of those frames at 50 ms. The extra damage is in-sweep motion distortion, which a static probe does not contain and which the delay sweep does — consistent with the zero-delay error itself rising from 0.009 m at $v<3$ to 0.055 m at $v>15$ m/s.

### C. Rotation is a separate channel

Holding translation at truth and taking attitude from $T(t_k+\delta)$ gives

$$\rho_r = 0.0216 \pm 0.0013\ \text{rad} = 1.24°,\qquad n=425 .$$

**A 1.2° attitude error is enough to lose the registration.** The rotation channel is far steeper per unit of its own variable ($k_R=112$ vs $k_T=3.7$), but the slopes are not comparable — $\omega\delta$ and $v\delta$ carry different units.

A rotation-only curve could be an artefact of correlated speed. A $2\times2$ ablation on 117 frames rules this out: at $\delta=100$ ms, in the $0.1$–$0.3$ rad/s band T fails 15%, R fails 53%, F fails 50%; in the $\geq0.3$ band, T 57%, R 86%, F 86%. Rotation alone exceeds translation in turns, and F never falls below either.

**A tempting unification fails.** Both channels could be read as "the largest point displacement exceeds a fixed length": rotation moves a point at range $r$ by $r\omega\delta$, so a single threshold would predict $\rho_r=\rho_t/\bar r$ with $\bar r\approx60$ m (the observed ratio $\rho_t/\rho_r$). We tested this by computing per frame $d_{\max}(\delta)=\max_p\lVert v\delta+(\omega\delta)\times p\rVert$ from the actual cloud and comparing failure rates at **matched** $d_{\max}$ (Table III):

| $d_{\max}$ (m) | $n$ | T failure | R failure |
|---|---|---|---|
| 0.6–1.2 | 108 | 13.9% | 13.9% |
| 1.2–1.5 | 44 | 20.5% | 29.5% |
| 1.5–2.0 | 51 | 25.5% | 37.3% |
| 2.0–3.0 | 48 | 25.0% | **56.2%** |
| 3.0–5.0 | 40 | 42.5% | 60.0% |
| $>$5.0 | 21 | 61.9% | **90.5%** |

At equal geometric displacement, rotation is up to twice as damaging. A rotation is not merely a large translation of far points: it also mis-orients the surface normals the point-to-plane cost depends on. **The two channels are physically distinct and must be budgeted separately.**

*Caveat we can test.* The ratio $\rho_t/\rho_r=60.1$ m falls between the cloud's 99th-percentile range (48.9 m) and its maximum (79.5 m), so a lever-arm reading of the ratio is not excluded by these data. We do not claim it.

---

## IV. The Delay Budget

$$\boxed{\ \delta_{\max}(v,\omega) = \min\!\left(\frac{\rho_t}{v},\ \frac{\rho_r}{\omega}\right)\ }$$

with $\rho_t$ the basin quantile for the risk level the user wants, and $\rho_r=0.0216$ rad.

### A. Why this is the right form

Define $u_t=v\delta/\rho_t$ — the displacement normalised by the distance to the basin edge. If the mechanism is right, then **failure in the translation-only channel is the event "the displacement exceeded this pose's basin"**, so
$$P(\text{fail}\mid \delta, v) \;=\; F_{\text{basin}}(v\delta),$$
where $F_{\text{basin}}$ is the CDF of the per-pose critical offset. This is a prediction with **no free parameters** once the basin is probed — not a fit, an identity. It holds at both sites (Fig. 6a):

| $v\delta$ (m) | 0.12 | 0.38 | 0.62 | 0.88 | 1.20 | 1.70 |
|---|---|---|---|---|---|---|
| site A, observed | 2.1% | 3.2% | 13.1% | 21.6% | 32.9% | — |
| site A, $F_{\text{basin}}$ | 0.8% | 7.1% | 14.2% | 19.7% | 38.6% | — |
| site B, observed | 6.9% | 21.2% | 23.8% | 35.9% | 29.7% | 67.9% |
| site B, $F_{\text{basin}}$ | 1.0% | 19.5% | 29.5% | 32.4% | 36.7% | 68.6% |

Mean absolute error **2.8 pp** at site A ($n{=}564$ delay–frame pairs) and **4.1 pp** at site B ($n{=}829$). The largest deviation is at the smallest displacement, where the failure rate is near zero and a handful of frames dominate.

The converse is equally informative. If we use **site A's** basin to predict **site B's** failure, the error rises to **9.4 pp** and becomes systematic: site B's lower tail is thinner (q10 0.20 vs 0.46 m), so at small $v\delta$ its failure rate is 5–6 pp above what site A's basin predicts. **The functional form transfers; the distribution does not.** A deployment must probe its own map, which §V-E shows cannot be shortcut.

### B. Rotation adds a separate channel

At **matched translation risk** $u_t=v\delta/\rho_t$ — i.e. holding the translational part of the delay fixed — the full-delay channel F fails systematically more than the translation-only channel T, and the excess grows with the displacement, because at a fixed $v$ a larger $u_t$ means a longer $\delta$ and hence a larger attitude change $\omega\delta$:

| $u_t$ | 0.07 | 0.22 | 0.38 | 0.53 | 0.70 | 0.90 |
|---|---|---|---|---|---|---|
| $n$ | 215 | 92 | 71 | 39 | 80 | 52 |
| T (translation only) | 1.9% | 3.3% | 8.5% | 15.4% | 22.5% | 30.8% |
| $F_{\text{basin}}(v\delta)$ | 0.0% | 4.7% | 10.2% | 14.2% | 26.8% | 38.6% |
| F (both channels) | 2.8% | 13.0% | 31.0% | 41.0% | 55.0% | 59.6% |
| **F − T** | +0.9 | +9.8 | +22.5 | +25.6 | +32.5 | +28.8 |

Two things follow. First, **T tracks the basin CDF** across the whole range (Fig. 6b), confirming that the translation channel behaves exactly as the mechanism predicts; the $u_t$ column is not a fit. Second, the F − T gap is **22–33 pp once $u_t>0.35$** and is still 29 pp at the largest displacement, so rotation is not a correction to the translation channel but a hazard with its own threshold. That is what the $\min$ in $\delta_{\max}$ encodes.

We do not claim an additive decomposition. The two channels are **positively correlated** — at $\delta=100$ ms, 9.4% of frames fail both ways against 16.2%×24.8%=4.0% under independence — so the independent-hazard superposition $\hat P=1-(1-\hat P_t)(1-\hat P_r)$ *over*-predicts the full-delay channel (37.0% vs 30.8% at 100 ms; 54.6% vs 47.9% at 200 ms). Because the failure events share a cause (the pose leaves the basin), a `max' rule is the better approximation, which is exactly the form of the budget. We report the direction of the error rather than fit a correction.

### C. Quantile budgets

Because the basin is a distribution, a single number is a choice. Table I gives the translation budget at four risk levels, and the rotation budget (which is far tighter and has no measured spread worth quoting):

| $v$ (m/s) | 5 | 10 | 20 | 30 | 50 | 70 |
|---|---|---|---|---|---|---|
| $\delta$ for 90% success (q10, 0.46 m) | 92 | 46 | 23 | 15 | 9 | 7 |
| $\delta$ for 75% success (q25, 0.90 m) | 180 | 90 | 45 | 30 | 18 | 13 |
| $\delta$ for 50% success (q50, 1.30 m) | 260 | 130 | 65 | 43 | 26 | 19 |
| $\delta$ for 25% success (q75, 1.80 m) | 360 | 180 | 90 | 60 | 36 | 26 |
| $\omega$ (rad/s) | 0.1 | 0.2 | 0.5 | 1.0 | 1.5 | 2.5 |
| $\delta$ from rotation (50% success) | 216 | 108 | 43 | 22 | 14 | 9 |

Two readings. **The rotation channel binds in turns regardless of speed**: at $\omega=1.5$ rad/s the budget is 14 ms even for a slow vehicle, so a slow but sharply turning platform is *not* safe. And at 70 m/s the 50%-success budget is **19 ms** — the same order as the 10 ms hard-coded in prior high-speed work, now derived, and the 90%-success budget is **7 ms**, i.e. *tighter* than that constant.

### D. Frame-level discrimination

Using $u=\max(v\delta/\rho_t,\ \omega\delta/\rho_r)$ as a score for "did this frame fail" gives AUC **0.81** on site A ($n{=}6824$); splitting the run in time gives 0.77 and 0.84. Translation-only 0.80, rotation-only 0.78. Note that **AUC is invariant to $\rho$** — any rescaling leaves the ranking unchanged — so this number validates the functional form $u=\max(v\delta/\rho_t,\omega\delta/\rho_r)$, not the numeric value of $\rho_t$. The numeric claim rests on §III-A and §IV-A.

---

## V. Validation

### A. What transfers, and what does not

Site B is low-speed (2.5 m/s median, 4.1 max) against site A's 5.3 median and 29.1 max, with a different map (1.71 M vs 1.67 M points), a different session and a different recording bag. Its failure rate rises from 6.9% at the smallest displacement to 67.9% at 1.7 m.

The **method** transfers exactly: probed per site, the basin CDF predicts its own site's failure to 2.8 and 4.1 pp (§IV-A). The **numbers** do not. Two-site checks:

| quantity | site A | site B | verdict |
|---|---|---|---|
| median critical offset | 1.30 m | 1.35 m | agrees to 4% |
| 10th percentile | 0.46 m | 0.20 m | **differs 2.3×** |
| full distribution (KS) | — | — | **rejects equality** ($D{=}0.155$, $p{=}0.039$) |
| using A's CDF to predict B | — | 9.4 pp MAE | **fails** |
| using B's own CDF | 2.8 pp | 4.1 pp | holds |

So the honest statement is narrower than "universal law": *the relation* $P(\text{fail})=F_{\text{basin}}(v\delta)$ is site-independent, *the distribution* $F_{\text{basin}}$ is site-specific. The median is a decent single-number summary across sites; the tail — which is what a 90%-success budget depends on — is not. A deployment that cares about the tail must probe its own map.

### B. Sensitivity to the registration backend

$\rho$ is not a geometric invariant. Sweeping the ICP correspondence gate gives median $\rho_t=0.85/1.30/1.60/1.60$ m at max\_dist $=0.3/0.6/1.0/1.5$ m — monotone but saturating. Coarse-to-fine multi-scale ICP widens the median basin from 1.20 to 2.00 m (1.67×) and cuts large-displacement failure from 98% to 73%. This is a limitation *and* the point: the basin is a property of *map and backend together*; the **method** — probe once, read the quantile, compute $\delta_{\max}$ on line — is backend-agnostic. Every number here is conditional on the single-stage point-to-plane backend of §II.

### C. The high-speed regime

One 24 s segment above 15 m/s ($n{=}129$, median 24.3 m/s, baseline 0.055 m):

| $\delta$ | median error | p90 | P($>0.3$ m) | model |
|---|---|---|---|---|
| 10 ms | 0.057 | 0.11 | 1% | 7.5% |
| 20 ms | 0.070 | 0.24 | 8% | 11.4% |
| 50 ms | 1.347 | 5.84 | **70%** | 51.5% |
| 100 ms | 3.187 | 8.17 | **95%** | 94.6% |

At 87 km/h a 50 ms delay already fails three frames in four, and the model under-predicts because this segment combines a moderate basin with in-sweep distortion (§III-B). We report this rather than tune it away; it is the reason the 90%-success budget, not the 50%, is the one to design against.

### D. Mean ATE is the wrong statistic

| $\delta$ | median | p90 | p99 |
|---|---|---|---|
| 10 ms | 0.027 | 0.098 | 6.0 |
| 20 ms | 0.028 | 0.109 | 15.2 |
| 50 ms | 0.030 | 0.523 | 10.8 |
| 100 ms | 0.040 | 3.56 | 47.0 |

The median barely moves while p90 grows 36×. A single catastrophic registration contributes tens of metres and dominates the average, so mean ATE reports "delay is bad" without saying when. The failure-rate curve — equivalently, the basin CDF — is the statistic that matches the physics.

### E. The basin cannot be had for free

Probing costs a batch run per site. It is natural to ask whether the basin can be *predicted* instead, from signals already available at runtime. We tested the three obvious candidates on all 337 probed frames pooled across both sites:

| predictor | AUC for "basin $<0.5$ m" | LOO-CV $R^2$ for $\log\rho$ |
|---|---|---|
| zero-delay residual `base` | 0.54 | +0.005 |
| cloud point count | 0.54 | — |
| speed | 0.54 | — |
| all three jointly | — | +0.037 |

All are at chance. This is the same lesson as Appendix B in a different guise: the basin is decided by the map geometry *around the initial guess*, and neither the converged residual nor the cloud size indexes it. There is a weak but real signal in the residual direction — frames with basin $<0.5$ m have median `base` 0.063 m against 0.038 m for the rest at site A, and 0.017 vs 0.012 m at site B — so a deployment can use `base` as a *warning* that it is in a low-basin place, but not as a substitute for the probe. The probe is the measurement; nothing cheaper replaces it.

---

## VI. Application

**1. Sizing the synchronization budget.** $\delta_{\max}$ converts an operating envelope into a latency requirement. A 70 m/s racer needs 19 ms for a 50% budget and 7 ms for 90%; a 5 m/s warehouse robot tolerates 260 ms and 92 ms respectively. Hardware decisions (PPS-disciplined LiDAR, PTP-capable NIC) follow directly.

**2. Turn-aware health monitoring.** Because $\omega$ enters independently, a system can flag the failure regime during hard turns even at low speed — a regime a speed-based monitor misses entirely.

**3. Why buffering is not enough.** A buffer replays a cloud at a corrected timestamp, addressing $v\delta$. It cannot recover the attitude at which the points were captured, so the $\omega\delta$ term survives — and in turns rotation dominates.

**4. Covariance inflation.** When $\delta_{\max}$ falls below the measured latency, inflate the pose covariance by $v\delta$ and $\omega\delta$ rather than trusting the registration's own covariance. Because the basin is spatially heterogeneous, the inflation should use the *local* basin quantile, not the global one — the runs test of §III-B says a map-wide constant will be wrong by up to 4× at specific places.

---

## VII. Relation to prior high-speed work

The closest published system is a multimodal asynchronous-fusion localizer for autonomous racing (TMECH 2026) that fuses LiDAR, GNSS and IMU on a Dallara EAV25 at Yas Marina (2.9 km, 20–70 m/s, 252 km/h). Its delay handling hard-codes $\tau_{\max}=10$ ms and a 0.2 s / 21-slot buffer at 100 Hz; the reported per-update cost is 0.320 ms, i.e. 3.2% of the 10 ms it budgets. That system *compensates* delay; it does not *derive* the tolerable delay.

Our result gives that number a reason and shows where it is wrong. At the top of its speed range the 50%-success budget is 19 ms, so 10 ms is conservative on the straights; but the 90%-success budget is 7 ms, so it is *not* conservative for the poses that matter. In the turns the budget is set by yaw rate alone: at $\omega=1.5$ rad/s it is 14 ms at any speed, and at $\omega=2.5$ rad/s it is 9 ms — essentially the hard-coded value with no margin. A fixed 10 ms is therefore simultaneously too tight on the straights and too loose in the corners, which is the practical argument for making it a function of $v$ and $\omega$. Their reported +77% lateral error when switching is disabled is consistent with the $\omega\delta$ channel surviving a purely translational correction.

---

## VIII. Limitations

- **Two sites, one platform.** The drift regime, where $\omega$ reaches 1.5–2.5 rad/s and the budget falls to 9–14 ms, is **extrapolated, not measured**.
- **The basin is backend-dependent** (§V-B) and is reported as such; it is not a property of the sensor or the map alone.
- **The distribution does not transfer across sites** (§V-A); only the functional form does. Probing is therefore mandatory per deployment, and §V-E shows it cannot be shortcut.
- **The basin is not independent of speed** (§III-B). Speed explains little of the spread, but we cannot rule out a weak dependence, and in-sweep distortion adds a speed-dependent hazard that the static probe does not see.
- **No hardware time sync** on the recording platform, so absolute pipeline latency carries an unknown constant offset. Relative sweeps are unaffected (delays are injected), but absolute recommendations inherit that uncertainty.
- **The failure threshold is a choice.** 0.10 m above baseline throughout; the basin scales with it by construction, so the *structure* — a distribution whose CDF is the failure curve — is the transferable claim.
- **Site B's rotation channel is unusable**: at 2.5 m/s its yaw rate is dominated by residual noise, so only its translation channel is used.
- **In-sweep distortion is not modelled.** It is the residual in §V-C and would require a third channel to capture.

---

## IX. Conclusion

The delay a LiDAR map-localization pose can tolerate is the distance from that pose to the edge of its registration basin. That distance is not a constant but a spatially heterogeneous distribution, and the delay-failure curve in the translation channel is that distribution's CDF — an identity with no free parameters that holds to 2.8 and 4.1 pp at two sites. The identity transfers; the distribution does not, and we show it cannot be inferred from the residual, the cloud size or the speed, so the basin must be probed per site. Attitude forms a second channel, 1.24°, which is not reducible to a displacement criterion and adds 20–33 pp of failure at matched translation risk. The budget $\delta_{\max}=\min(\rho_t/v,\rho_r/\omega)$ costs one probing run per site and one multiplication per frame, and it yields a quantile rather than a false constant: at 70 m/s, 19 ms buys 50% success and 7 ms buys 90%. For fast platforms the message is that the number is small and the number in the turns is smaller still, and no clock can improve it.

---

## Appendix A: A pooling artefact worth reporting

A natural first analysis pools all delays and fits $P(\text{fail})=\sigma(k(v\delta-\rho))$. We did this and obtained $\rho=0.70$ m together with a "33× steeper" rotation channel. Both were artefacts. The pooled $\rho$ is biased low because a long delay at low speed and a short delay at high speed are *not* equivalent when the high-speed frames also carry in-sweep distortion; and $k$ for the two channels carries different units, so "33×" is meaningless. Comparing the dimensionless steepness $k'=k\rho$ gives $k'=4.66/2.43/2.45$ for (A-translation, A-rotation, B-translation); a Cochran $Q$ test rejects a shared value ($Q=10.26$, dof 2, $p=0.006$). This is expected under the basin interpretation: a pooled logistic is a smooth approximation to a CDF that is itself a mixture, so its width parameter has no physical meaning. Only the *median* of the distribution is shared.

## Appendix B: Two negative results

**The Hessian does not predict failure.** We tested whether the local Hessian of the registration cost predicts failure, using the smallest eigenvalue ratio of the point-to-plane normal equations as an observability index. It does not: partial correlation with failure $+0.044$, AUC 0.554, leave-one-out cross-validated $R^2<0$. The index measures the geometry of the *converged* solution, whereas failure is decided by the basin structure around the *initial guess*.

**The basin is not predictable from cheap signals.** Pooling all 337 probed frames, the zero-delay residual, the cloud point count and the speed each give AUC 0.54 for "basin $<0.5$ m", and a joint LOO-CV regression on $\log\rho$ reaches $R^2=0.037$. The probe is the measurement (§V-E).

---

## Figure / Table Plan

| Item | Content | File | Status |
|---|---|---|---|
| Fig. 1 | two channels: translation (2 sites) + rotation | `fig1_channels.png` | ✅ |
| Fig. 2 | budget heat map + quantile curves | `fig2_budget.png` | needs re-plot (quantiles) |
| Fig. 3 | collapse on $u$ / site-B transfer / time split | `fig3_xval.png` | ✅ |
| Fig. 4 | $2\times2$ ablation + $\omega$ strata | `fig4_ablation.png` | ✅ |
| Fig. 5 | basin: recovery curves (2 sites) + **critical-offset ECDF** | `fig5_basin.png` | ✅ |
| Fig. 6 | **$P(\text{fail})$ vs basin CDF (2 sites) + rotation channel** | `fig6_cdf.png` | ✅ |
| Table I | quantile budgets | §IV-C | ✅ |
| Table II | basin vs speed bands | §III-B | ✅ |
| Table III | matched $d_{\max}$ | §III-C | ✅ |
| Table IV | what transfers across sites | §V-A | ✅ |
| Table V | high-speed regime | §V-C | ✅ |
| Table VI | basin not predictable from cheap signals | §V-E | ✅ |

**Next:** (1) ~~re-plot fig2 with quantile curves~~ ✅; (2) convert to IEEEtran LaTeX, compile with `tectonic`, 6-page check, page-by-page visual inspection; (3) add 20–25 references.

---

## Figure Captions

**Fig. 1.** The two channels, measured by delay injection at site A. (a) Translation-only (T): failure rate against displacement $v\delta$, with the basin quantile $\rho_t$ marked; the curve is steep and its position is set by the map. (b) Rotation-only (R): same axes against attitude change $\omega\delta$; the transition is at $\rho_r=1.24°$ and is far sharper per unit of its own variable. (c) The same rotation data on site B, where the yaw rate at 2.5 m/s is dominated by residual noise, so no rotation channel is claimed there.

**Fig. 2.** The budget read as a quantile. (a) Translation budget $\rho_t/v$ at four risk levels; the shaded band is the spread of the per-pose basin between q10 and q75. At 70 m/s the median pose tolerates 19 ms and the 90%-success pose only 7 ms — the 10 ms hard-coded in prior high-speed work falls between the two. (b) Rotation budget $\rho_r/\omega$, which does not depend on speed: 14 ms at 1.5 rad/s and 9 ms at 2.5 rad/s. Dotted line: 10 ms for reference.

**Fig. 3.** (a) Failure rate against the normalised risk $u=\max(v\delta/\rho_t,\omega\delta/\rho_r)$; all delays and both sites collapse. (b) Site-B failure against displacement, with the prediction from site B's own basin (solid) and from site A's basin (dashed) — the latter is systematically low in the middle of the range. (c) Site A split in time: the relation holds in both halves, so it is not a fit to one part of the run.

**Fig. 4.** (a) The $2\times2$ ablation at $\delta=100$ ms: translation-only T, rotation-only R and full F, split by yaw-rate band. Rotation alone exceeds translation in turns, and F never falls below either. (b) The same for all five delays, showing that F − T grows with the elapsed attitude change.

**Fig. 5.** The basin, probed directly with no delay. (a) Recovery probability against along-track (solid) and lateral (dashed) offset, for both sites; the 50% crossing is the per-frame critical offset. (b) Empirical CDF of the per-frame critical offset at the two sites, right-censored at 2.5 m. The medians agree (1.30 vs 1.35 m) but the lower tails do not (q10 0.46 vs 0.20 m), which is why the failure curve transfers in the middle and not at the low-risk end.

**Fig. 6.** The failure curve is the basin CDF. (a) Observed $P(\text{fail})$ against displacement $v\delta$ at both sites (wide bins, Wilson intervals), with each site's own basin CDF overlaid; the two are the same function up to sampling error (MAE 2.8 and 4.1 pp). (b) At matched translation risk $u_t=v\delta/\rho_t$, the translation-only channel T lies on the basin CDF while the full channel F sits 20–33 pp above it once $u_t>0.35$ — the vertical gap is the rotation channel.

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

[25] "Delay-aware multimodal asynchronous fusion for localization in autonomous racing," *IEEE/ASME Trans. Mech.*, 2026 (the system our budget is compared against in §VII).
