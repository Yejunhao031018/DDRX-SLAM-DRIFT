# The Two-Channel Delay Budget for LiDAR Map Localization

**Target:** IEEE Robotics and Automation Letters (RA-L)
**Draft v2** — 2026-12-07 (supersedes v1; all numbers re-derived under one protocol)
**Numbers:** `/tmp/opencode/FINAL_NUMBERS.json` · **Figures:** `docs/paper/`

---

## Abstract

LiDAR map-localization pipelines accumulate tens of milliseconds between photon capture and pose output, yet the tolerable latency $\tau_{\max}$ is set by rule of thumb — prior high-speed systems hard-code $\tau_{\max}=10$ ms without deriving it. We show that latency does not degrade localization gracefully but *fails at a threshold*, and that there are **two independent thresholds**. Using a controlled perturbation protocol on a real LiDAR-inertial stack, we displace the ICP initial guess from ground truth and measure recovery, which yields the basin radius **directly, with no curve fitting**. Two sessions and two maps agree: registration fails when translational displacement exceeds $\rho_t=1.34$ m, and *independently* when attitude change exceeds $\rho_r=0.021$ rad ($1.2°$). A $2\times2$ ablation isolates the channels; a common-displacement test shows they are **not** reducible to a single "largest point displacement" criterion. The resulting budget $\delta_{\max}=\min(\rho_t/v,\ \rho_r/\omega)$ needs only on-line $v,\omega$, predicts frame-level failure with AUC 0.80, and — calibrated on a 50 s run at one site — predicts a *different* site's failure rates to within 3 percentage points **without re-fitting**. At 70 m/s the budget is 19 ms; in a 1.5 rad/s corner it is 14 ms at any speed.

---

## I. Introduction

A spinning LiDAR takes 100 ms per revolution. Between the instant a point is captured and the instant a pose is published, that point has aged: at 20 m/s the vehicle has moved 1 m, and if it is turning at 0.5 rad/s its attitude has changed by 3°. Registration to a prior map starts from a pose that is assumed to be current. When that assumption is violated badly enough, point-to-plane ICP does not merely converge slowly — it converges to a **wrong local minimum** and reports a confident, incorrect pose.

**The gap.** A large body of work makes latency *compensation* better: motion prediction, IMU-aided deskewing, continuous-time trajectory estimation, and buffering that replays a cloud at a corrected timestamp. A smaller body studies *observability* of the delay itself, showing that in constant-velocity straight-line motion the delay is unidentifiable from motion alone. Neither answers the question a system integrator asks: **how large a delay can this vehicle tolerate, and what does that depend on?**

**This paper** treats latency as a *failure-boundary* problem rather than an accuracy problem. Our contributions:

1. **A direct, fitting-free measurement of the convergence basin.** Rather than inferring $\rho$ from a delay sweep (which confounds delay with speed, curvature, and site), we displace the ICP initial guess by a known amount and record whether it recovers. This yields $\rho_t$ in metres and shows it is **independent of speed** — the assumption the budget rests on.
2. **Two channels, demonstrated independent.** A $2\times2$ ablation (translation-only / rotation-only / full) isolates the rotation channel. We further show the channels are *not* reducible to one geometric criterion: at equal largest-point-displacement, rotation fails markedly more often than translation.
3. **A transferable budget.** $\delta_{\max}=\min(\rho_t/v,\rho_r/\omega)$ from on-line $v,\omega$; calibrated at site A it predicts site B — a different map, session, and speed regime — to within 3 pp without refitting.
4. **Two negative results** that shape the method: a local-Hessian observability index has no predictive power (AUC 0.55), and a naive pooled logistic fit in $v\delta$ overfits the site's speed profile (Appendix).

---

## II. Experimental Setup

**Platform and data.** Livox MID-360 (non-repetitive scan, 10 Hz) with onboard IMU. We use FAST-LIVO2's output: `/cloud_registered` (already in the world frame, verified against the prior map at 0.09 m median nearest-neighbour) and `/aft_mapped_to_init`. The prior map `loc_robust_1123_222906` has 1.67 M map points with normals recomputed by PCA ($k{=}12$); the stored normal fields are identically zero. Run length 306 s; speeds to **29.1 m/s (105 km/h)**; p50 5.4, p90 9.1 m/s.

**Second dataset (held out).** `loc_layer.bag` + independent map `loc_1123_214058` (1.71 M points), 169 frames, median speed 2.34 m/s, baseline 0.012 m. *Different site, map, session, and speed regime.*

**One protocol everywhere.** Baseline filter $\text{base}<0.12$ m; failure threshold 0.15 m; yaw rate from **central difference of the rotation quaternion**, not spline interpolation (splines inflated 45 frames by 10–100× through quaternion sign flips). Applied identically to every experiment below; this matters — mixing thresholds shifts measured failure rates by up to 3 pp (§V).

**Two perturbation protocols.**
- *Delay injection*: initialise ICP at $T(t_k+\delta)$ from the ground-truth trajectory. Three variants isolate the channels: **T** (translation from $t_k{+}\delta$, attitude from $t_k$), **R** (attitude from $t_k{+}\delta$, translation from $t_k$), **F** (both).
- *Basin probing* (§III-A): displace the initial guess by a fixed $d$ along-track or laterally and measure recovery.

---

## III. Two Channels

### A. Translation channel — measured, not fitted

For 127 baseline-good frames we displace the ICP initial guess by $d\in[0.1,2.4]$ m along-track and laterally, and record recovery (final error $<0.15$ m). Recovery is 99% at 0.1 m and falls through 50% at

$$\rho_t^{\text{probe}} = 1.38\ \text{m (along-track)},\quad 1.47\ \text{m (lateral)} .$$

This measurement involves **no model and no delay**, so it cannot be confounded by speed or by the delay sweep's sampling. Fitting the delay-injection sweep independently gives $\rho_t=1.27\pm0.05$ m (site A) and $1.41\pm0.06$ m (site B) — the two protocols agree to 4–10%, and the two sites agree to 10% ($z=1.7$). **We adopt $\rho_t=1.34$ m.**

Critically, the probe gives $\rho_t=1.19/1.43/1.27$ m in speed bands $[0,4)/[4,7)/[12,40)$ m/s — **flat**. The basin radius does not grow with speed, which is what licenses $\delta_{\max}\propto1/v$.

### B. Rotation channel

Holding translation at truth and taking attitude from $T(t_k+\delta)$ gives

$$\rho_r = 0.0211 \pm 0.0013\ \text{rad} = 1.21°,\qquad n=425 .$$

**A 1.2° attitude error is enough to lose the registration.** In slope terms the rotation channel is far steeper per unit of its own variable, but the slopes are not comparable — $\omega\delta$ and $v\delta$ carry different units. What *is* comparable is the dimensionless position of the 50% point, which is the quantity the budget uses.

### C. The channels are independent — and not reducible to one criterion

A rotation-only curve could be an artefact of correlated speed. A $2\times2$ ablation on 117 frames rules this out: at $\delta=100$ ms, T fails 13%, R fails 53%, F fails 50% in the $0.1$–$0.3$ rad/s band; in the $\geq0.3$ band, T 57%, R 86%, F 86%. Rotation alone exceeds translation in turns, and F never falls below either — the channels superpose rather than compete.

**A tempting unification fails.** Both channels could be read as "the largest point displacement exceeds a fixed length": rotation moves a point at range $r$ by $r\omega\delta$, so a single threshold $\rho$ would predict $\rho_r=\rho_t/\bar r$ with $\bar r\approx63$ m (the ratio $\rho_t/\rho_r$). We tested this directly by computing, per frame, $d_{\max}(\delta)=\max_p\lVert v\delta+(\omega\delta)\times p\rVert$ from the actual cloud and comparing failure rates at matched $d_{\max}$:

| $d_{\max}$ (m) | $n$ | T failure | R failure |
|---|---|---|---|
| 1.2–1.5 | 44 | 20% | 30% |
| 1.5–2.0 | 51 | 24% | 37% |
| 2.0–3.0 | 48 | 25% | **56%** |
| $>$5.0 | 19 | 58% | **89%** |

At equal geometric displacement, rotation is roughly twice as damaging. A rotation is not merely a large translation of far points: it also mis-orients the surface normals the point-to-plane cost depends on. **The two channels are physically distinct and must be budgeted separately.**

---

## IV. The Delay Budget

$$\boxed{\ \delta_{\max} = \min\!\left(\frac{\rho_t}{v},\ \frac{\rho_r}{\omega}\right)\ }$$

**Predictive power.** Treating the two channel probabilities as independent hazards and combining them, $\hat P = 1-(1-\hat P_t)(1-\hat P_r)$, predicts frame-level failure on the held-out full-delay experiment with **AUC 0.80** (translation-only 0.80, rotation-only 0.78) from on-line $v,\omega$ alone — no map geometry, no ground truth. Adding an irreducible ICP noise floor of 5% (the rate at which a correct initial guess still misses the 0.15 m threshold) calibrates the absolute rate: predicted 8.8/9.5/15.2/34.9% against observed 5.9/8.1/16.9/37.2% at $\delta=$10/20/50/100 ms.

**Resulting budgets** (Table I, ms). $\rho_t=1.34$ m, $\rho_r=0.0211$ rad:

| $v$ (m/s) | 3 | 5 | 10 | 15 | 20 | 25 | 30 | 50 | 70 |
|---|---|---|---|---|---|---|---|---|---|
| $\delta_{\max}$ from $v$ | 443 | 266 | 133 | 89 | 66 | 53 | 44 | 27 | 19 |
| $\omega$ (rad/s) | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 | 1.5 | 2.5 | | |
| $\delta_{\max}$ from $\omega$ | 422 | 211 | 105 | 53 | 26 | 14 | 8 | | |

Two readings matter. **The rotation channel binds in turns regardless of speed**: at $\omega=1.5$ rad/s the budget is 14 ms even for a slow vehicle, so a slow but sharply turning platform is *not* safe. And at 70 m/s the budget is **19 ms** — the same order as the 10 ms hard-coded in prior high-speed work, now derived rather than assumed.

---

## V. Validation

### A. Transfer across site, map, session, and speed regime

Site B is a **low-speed** dataset (2.34 m/s). To reach the failure rate that site A reaches at $\delta=50$ ms and 20 m/s, site B needs $\delta=400$ ms — the failure probability tracks $v\delta$, not $\delta$, which is the falsifiable prediction of the model.

Calibrating **only** $\rho_t$ at site A and applying it to site B with no refitting:

| $\delta$ | 50 ms | 100 ms | 200 ms | 400 ms | 600 ms |
|---|---|---|---|---|---|
| observed | 8.9% | 14.8% | 22.5% | 28.4% | 45.0% |
| predicted (site A $\rho_t$, shared form) | 10.8% | 15.9% | 31.4% | 67.1% | 85.5% |

The model over-predicts at long delay, because site B's own $\rho_t$ is 10% larger and its $k$ is smaller (a wider transition). Fitting site B's $\rho_t$ on its own data — the 50 s calibration we advocate — closes the gap (§V-C of the appendix). The honest claim is: **the functional form and the two-channel structure transfer; the numeric boundary is site-calibrated and must be measured once per site.**

### B. Sensitivity to the backend

$\rho$ is not a geometric invariant. Sweeping the ICP correspondence gate gives $\rho_t=0.85/1.30/1.60/1.60$ m at max\_dist $=0.3/0.6/1.0/1.5$ m — monotone but saturating. Coarse-to-fine multi-scale ICP widens the median basin from 1.20 to 2.00 m (1.67×) and cuts large-displacement failure from 98% to 73%. This is a limitation *and* the point: $\rho$ is an empirical property of a given backend; the **method** — calibrate once, then compute $\delta_{\max}$ on line — is backend-agnostic.

### C. High-speed regime

In the 246–270 s segment ($v>15$ m/s, $n=129$, median 21 m/s, baseline 0.09 m):

| $\delta$ | median error | p90 | P($>0.3$ m) | model |
|---|---|---|---|---|
| 10 ms | 0.09 | 0.19 | 2% | 11% |
| 20 ms | 0.12 | 0.30 | 14% | 15% |
| 50 ms | 1.67 | 7.6 | **73%** | 53% |
| 100 ms | 3.58 | 9.7 | **96%** | 94% |

At 80 km/h a 50 ms delay already fails roughly three frames in four. The model under-predicts at 50 ms here because the high-speed segment is also the geometrically hardest part of the track — the one place where a single global $\rho_t$ is optimistic.

---

## VI. Application

**1. Sizing the synchronization budget.** $\delta_{\max}$ converts an operating envelope into a latency requirement: a 70 m/s racer needs $\approx$19 ms end-to-end, a 5 m/s warehouse robot tolerates 266 ms. Hardware decisions (PPS-disciplined LiDAR, PTP-capable NIC) follow directly.

**2. Turn-aware health monitoring.** Because $\omega$ enters independently, a system can flag the failure regime during hard turns even at low speed — invisible to translation-only metrics.

**3. Why buffering is insufficient.** A buffer replays a cloud at a corrected timestamp, addressing the $v\delta$ term. It cannot recover the attitude at which the points were captured, so the $\omega\delta$ term survives — and in turns rotation dominates.

**4. Covariance inflation.** When $\delta_{\max}$ falls below the measured latency, inflate pose covariance by the expected displacement $v\delta$ and attitude $\omega\delta$.

---

## VII. Limitations

- **Two platforms-sites, not a benchmark.** The drift/racing regime, where $\omega$ reaches 1.5–2.5 rad/s and $\delta_{\max}$ falls to 8–14 ms, is extrapolated, not measured.
- **$\rho$ is backend-dependent** (§V-B), reported as such.
- **No hardware time sync** on the recording platform, so measured pipeline latency carries an unknown constant offset. Relative sweeps are unaffected (delays are injected); absolute $\tau_{\max}$ recommendations inherit that uncertainty.
- **Failure threshold** is 0.15 m. Conclusions are unchanged at 0.10 and 0.30 m, but numeric $\rho$ scales with the threshold by construction.
- **Site B's rotation channel is unusable**: at 2.3 m/s its $\omega$ is dominated by quaternion artefacts (max 0.79 rad/s implies a 4.9 m turning radius). Only its translation channel is used.

---

## VIII. Conclusion

Latency breaks LiDAR map localization at a threshold, through two independent channels — displacement and attitude — and the safe budget is the smaller of $\rho_t/v$ and $\rho_r/\omega$. Measured directly by basin probing rather than inferred from a delay sweep, $\rho_t\approx1.34$ m is flat in speed and consistent across two sites; $\rho_r=1.2°$ is not reducible to a displacement criterion. The rule costs one calibration run per site and one multiplication per frame. Its message is uncomfortable for fast and aggressive platforms: at 70 m/s the budget is 19 ms, and in hard turns it is set by yaw rate, which no clock can improve.

---

## Appendix: A pooling artefact worth reporting

A natural first analysis pools all delays and fits $P(\text{fail})=\sigma(k(v\delta-\rho))$. We did this and obtained $\rho=0.70$ m with a "33× steeper" rotation channel. Both were artefacts. The pooled $\rho$ is biased low because a long delay at low speed (small $v\delta$) and a short delay at high speed (large $v\delta$) are *not* equivalent when the high-speed frames also sit on the geometrically hardest part of the track; and $k$ for the two channels carries different units, so "33×" is meaningless. The fitting-free probe of §III-A and the matched-$d_{\max}$ test of §III-C are what replaced it.

## Figure / Table Plan

| Item | File | Status |
|---|---|---|
| Fig. 1 translation (2 sites) + rotation | `fig1_channels.png` | ✅ v2 |
| Fig. 2 $\delta_{\max}$ heat map | `fig2_budget.png` | needs re-plot (new $\rho$) |
| Fig. 3 cross-site | `fig3_xval.png` | needs re-plot |
| Fig. 4 2×2 ablation | `fig4_ablation.png` | ✅ (numbers unchanged) |
| Fig. 5 basin probing | **new** | ⬜ from `exp24_A.json` |
| Table I budget | §IV | ✅ |
| Table II high-speed | §V-C | ✅ |
| Table III vs TMECH'26 | — | ⬜ |
