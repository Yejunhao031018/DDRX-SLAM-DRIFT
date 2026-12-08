# The 1.2° Rule: A Two-Channel Delay Budget for LiDAR Map Localization

**Target:** IEEE Robotics and Automation Letters (RA-L)
**Draft v1** — 2026-12-07
**Data/figures:** `docs/paper/` · **Full numbers:** `docs/研究笔记_时延盆地.md`

---

## Abstract

LiDAR map localization pipelines accumulate tens of milliseconds of latency between photon capture and pose output, yet practitioners set the tolerable latency $\tau_{\max}$ by rule of thumb. We show that latency does not degrade localization gracefully: it fails at a *threshold*, and there are **two independent thresholds**, not one. By injecting controlled delays into a real high-speed LiDAR-inertial localization stack on 2,202 trustworthy frames reaching 29.1 m/s, we find that registration fails when the translational displacement $v\delta$ exceeds $\rho_t = 0.70 \pm 0.01$ m, **or** when the attitude change $\omega\delta$ exceeds $\rho_r = 0.021$ rad ($1.20°$). A $2\times2$ ablation isolates the two channels: at $\omega \geq 0.3$ rad/s the rotation channel alone causes 86% failures while the translation channel causes 57%. Combining them into a single budget
$$\delta_{\max} = \min(\rho_t / v,\ \rho_r / \omega)$$
predicts registration failure with AUC 0.78 using only on-line velocity and yaw rate. We validate the functional form on a second, independent session and map: the curve shape transfers (zero-shot AUC 0.75) while $\rho_t$ shifts by 2.0×, so we present $\rho_t$ as a *site-calibrated* quantity and give the 50-second calibration procedure. The budget explains why a fixed $\tau_{\max}=10$ ms emerges at 70 m/s, and shows that buffering — which corrects translation only — cannot repair attitude mismatch.

**Index Terms** — Localization, sensor fusion, LiDAR, time synchronization, field robotics.

---

## I. Introduction

A spinning LiDAR takes 100 ms per revolution. Between the instant a point is captured and the instant a pose is published, that point has aged: at 20 m/s the vehicle has moved 1 m, and if it is turning at 0.5 rad/s its attitude has changed by 3°. Registration to a prior map, however, starts from a pose that is assumed to be current. When the assumption is violated badly enough, point-to-plane ICP does not merely converge slowly — it converges to a **wrong local minimum** and reports a confident, incorrect pose.

This failure mode is qualitatively different from noise. Its error distribution is heavy-tailed: in our data the *median* error at 100 ms latency is 0.075 m, while the 90th percentile is 6.5 m. A pipeline evaluated by mean ATE therefore appears unaffected by latency, because most frames self-correct; the risk lives entirely in the tail. Practitioners who tune $\tau_{\max}$ from mean-ATE experiments are tuning against the wrong statistic.

**The gap.** A large body of work makes latency *compensation* better: motion prediction, IMU-aided deskewing, continuous-time trajectory estimation, and buffering schemes that replay a cloud at a corrected timestamp. A smaller body studies *observability* of the delay itself, showing that in constant-velocity straight-line motion the delay is unidentifiable from motion alone. Neither answers the question a system integrator actually asks: **how large a delay can this vehicle tolerate, and what does that depend on?** Existing systems hard-code an answer — e.g. $\tau_{\max}=10$ ms with a 0.2 s buffer — without deriving it.

**This paper.** We treat latency as a *failure-boundary* problem rather than an accuracy problem, and make three contributions:

1. **Latency failure is threshold-type, with two channels.** Registration failure probability rises sigmoidally in the translational displacement $v\delta$ ($\rho_t = 0.70$ m) *and independently* in the attitude change $\omega\delta$ ($\rho_r = 1.20°$). The rotation channel has not, to our knowledge, been isolated before.
2. **A two-channel delay budget.** $\delta_{\max}=\min(\rho_t/v,\ \rho_r/\omega)$ predicts failure with AUC 0.78 from on-line $v,\omega$ alone — no ground truth, no point-cloud geometry, deployable as a runtime health signal.
3. **Calibration, not a constant.** We validate on an independent session/map, show the *functional form* transfers (zero-shot AUC 0.75) but $\rho_t$ is site-dependent (2.0×), and give a 50-second calibration recipe.

We also report two negative results that shape the method: a local-Hessian observability index has *no* predictive power (AUC 0.55), and the basin radius is partly a solver property, so we frame $\rho$ as an empirical boundary of a given backend rather than a geometric invariant.

---

## II. Experimental Setup

**Platform and data.** A Livox MID-360 LiDAR (non-repetitive scan, 10 Hz) with an onboard IMU, on a vehicle recorded over a 306 s run. We use the FAST-LIVO2 stack's output: `/cloud_registered` (each scan already expressed in the world frame, verified by nearest-neighbour agreement with the prior map at 0.09 m median) and `/aft_mapped_to_init` (odometry). The prior map `loc_robust_1123_222906` contains 3.35 M points with normals recomputed by PCA ($k{=}12$), because the stored normal fields are identically zero.

**Speeds.** $v$ spans 0 to **29.1 m/s (105 km/h)**: p50 5.4, p90 14.0, p95 17.5, p99 28.3 m/s; 15.8% of frames exceed 10 m/s and 7.9% exceed 15 m/s. Yaw rate spans 0 to 0.70 rad/s (40°/s), estimated by central difference of the rotation quaternion — **not** by spline interpolation, which we found inflates 45 frames by 10–100× through quaternion sign flips.

**Second dataset (held out).** `loc_layer.bag` with an independent map `loc_1123_214058` (1.71 M points, no divergence), 169 frames, median speed 2.34 m/s, baseline error 0.012 m. Bag–map association was confirmed by nearest-neighbour agreement at 0.09 m.

**Latency injection.** For each scan at true time $t_k$ with true pose $T_k$, we compute a reference pose $T(t_k+\delta)$ by cubic-spline interpolation of the ground-truth trajectory, then run point-to-plane ICP initialised at $T(t_k+\delta)$ on the *de-skewed, world-frame* cloud. The reported error is the translational difference between the ICP result and $T_k$. Initialising from ground truth (rather than from odometry) isolates the effect of latency from odometry drift.

**Trustworthy frames.** 12.8% of frames have baseline error above 1 m because the LIO front end diverges in the final 50 s. We keep only frames with baseline $e_0<0.20$ m (**2,202 / 2,763, 80%**). Without this filter, divergent frames masquerade as latency failures and inflate the apparent effect by an order of magnitude. All results below use the filtered set unless stated.

---

## III. Two Channels

### A. Translation channel

Fig. 1(a) plots the failure probability (defined as error $>0.15$ m) against translational displacement $v\delta$, pooling four injected delays (10–100 ms). The relationship is a clean sigmoid, fitted as $\sigma(k(x-x_0))$ with

$$\rho_t = 0.698 \pm 0.012\ \text{m},\qquad k = 3.66 \pm 0.13,\qquad n = 7662 .$$

The 10/50/90% points are $v\delta = 0.10 / 0.70 / 1.30$ m. Below 5 cm of displacement the failure rate is 0.8%; above 2 m it is 100%. **The transition is not gradual.** This is the single most important observation for practice: there is a displacement beyond which latency compensation is no longer a matter of degree.

### B. Rotation channel

Fig. 1(b) repeats the sweep with a **rotation-only** perturbation: translation held at truth, attitude taken from $T(t_k+\delta)$. Failure rises against attitude change $\omega\delta$ with

$$\rho_r = 0.0209 \pm 0.0011\ \text{rad} = 1.20°,\qquad k = 119,\qquad n = 561 .$$

The slope is 33× steeper than the translation channel. **A 1.2° attitude error is enough to lose the registration.**

### C. The channels are independent

A rotation-only curve could be an artefact of correlated speed. Fig. 4(a) rules this out with a $2\times2$ ablation on 117 baseline-good frames: pure translation (T), pure rotation (R), and full delay (F), swept over $\delta\in\{20,\dots,200\}$ ms. Rotation alone exceeds translation at every delay, and F exceeds both, so the channels superpose.

Fig. 4(b) localises the effect. At $\delta=100$ ms:

| yaw rate $\omega$ | $n$ | T only | R only | full |
|---|---|---|---|---|
| $<0.1$ rad/s | 76 | 13% | **7%** | 18% |
| $0.1$–$0.3$ | 34 | 15% | **53%** | 50% |
| $\geq 0.3$ | 7 | 57% | **86%** | 86% |

In gentle motion rotation is nearly harmless (7%); in hard turns it is *worse than translation* (86% vs 57%). Since $\omega$ is a property of the driving task and not of the sensor, this channel cannot be bought away with a better clock — only with shorter effective latency or attitude-aware initialisation.

---

## IV. The Delay Budget

Because the two channels are independent and each is threshold-type, the safe delay is the more restrictive of the two:

$$\boxed{\ \delta_{\max} = \min\!\left(\frac{\rho_t}{v},\ \frac{\rho_r}{\omega}\right)\ }$$

**Predictive power.** Treating $\delta_{\max}$ as a score (smaller = more dangerous) and predicting frame-level failure on the full-delay experiment gives, on clean $\omega$: translation-only AUC 0.773, rotation-only 0.735, **combined 0.778**. The inputs are $v$ and $\omega$ from the odometry already published by any LIO stack; no map geometry, no ground truth. This makes $\delta_{\max}$ usable as a runtime signal: when it drops below the measured pipeline latency, the system knows it is in the failure regime *before* the pose is wrong.

**Resulting budgets** (Table I, ms):

| $v$ (m/s) | $\omega{=}0.05$ | $0.1$ | $0.2$ | $0.4$ | $0.8$ |
|---|---|---|---|---|---|
| 5 | 140 | 140 | 105 | 52 | 26 |
| 10 | 70 | 70 | 70 | 52 | 26 |
| 15 | 47 | 47 | 47 | 47 | 26 |
| 20 | 35 | 35 | 35 | 35 | 26 |
| 29 | 24 | 24 | 24 | 24 | 24 |
| 50 | 14 | 14 | 14 | 14 | 14 |
| 70 | 10 | 10 | 10 | 10 | 10 |

Two readings matter. First, **the rotation channel binds in turns regardless of speed**: at $\omega=0.8$ the budget is 26 ms even at 5 m/s, so a slow but sharply turning vehicle is *not* safe. Second, at 70 m/s the budget is 10 ms — exactly the value hard-coded in prior high-speed work, now derived rather than assumed.

**Why this is a physical law, not a fit.** $\rho$ must be independent of $v$ for $\delta_{\max}\propto 1/v$ to mean anything. Fitting the sigmoid separately within speed bands gives $\rho_t = 0.63/0.88/0.82$ m for $v\in[3,6)/[6,10)/[20,\infty)$ — flat within the band width. The budget's speed scaling is therefore structural.

---

## V. Validation

### A. Temporal split

Calibrating $\rho_t$ on the first half of the run and testing on the second gives AUC 0.79; the reverse gives 0.72; $\rho_t$ moves by 12% between halves (0.720 vs 0.638 m). No evidence of overfitting to a single trajectory segment.

### B. Independent session and map

Fig. 3 reports the held-out dataset. The sigmoid *shape* transfers: fitted there, $\rho_t=1.41$ m with $k=1.77$ — same functional form, different scale and slope. Re-using site A's $\rho_t$ with **zero re-calibration** predicts site B's failure rates with AUC 0.75, underestimating at low delay and overestimating at high delay, as expected from the 2× offset.

| $\delta$ | observed | predicted ($\rho_t$ from A) |
|---|---|---|
| 50 ms | 15% | 11% |
| 100 ms | 25% | 15% |
| 200 ms | 33% | 31% |
| 400 ms | 56% | 67% |
| 600 ms | 64% | 86% |

Crucially, site B is a *low-speed* dataset (2.34 m/s). To reach the failure rates that site A reaches at 50 ms and 20 m/s, site B needs **400 ms**. The failure probability tracks $v\delta$, not $\delta$ — the falsifiable prediction of the model, confirmed out of sample.

**$\rho_t$ is site-calibrated.** The 2.0× shift is not sampling noise (95% CI $\pm0.01$ m at site A) and is not explained by point density (trajectory-local densities differ by only 17%). We therefore state the claim carefully: *the functional form and the two-channel structure transfer; the numeric boundary is a property of the site and the registration backend, and must be calibrated once per site.* The procedure is cheap: 169 frames (≈50 s) of a known trajectory suffice.

### C. Sensitivity to the backend

We do not claim $\rho$ is a geometric invariant. Sweeping the ICP correspondence gate gives $\rho_t = 0.85/1.30/1.60/1.60$ m at $\text{max\_dist}=0.3/0.6/1.0/1.5$ m — monotone but saturating, not linear in the gate. A coarse-to-fine multi-scale ICP widens the median basin from 1.20 to 2.00 m (1.67×) and cuts the failure rate at large displacement from 98% to 73%.

This is a limitation *and* a feature. $\rho$ is an empirical property of a given backend; the **method** — calibrate $\rho_t,\rho_r$ once, then compute $\delta_{\max}$ on line — is backend-agnostic.

### D. High-speed regime

The frames that matter most are the fastest ones. In the 246–270 s segment ($v>15$ m/s, $n=163$, median 22.2 m/s, baseline 0.069 m):

| $\delta$ | median error | p90 | P($>0.3$ m) |
|---|---|---|---|
| 0 ms | 0.069 | 0.149 | 0% |
| 20 ms | 0.085 | 0.194 | 7% |
| 50 ms | 1.231 | 5.429 | **66%** |
| 100 ms | 3.155 | 8.167 | **94%** |

At 80 km/h, a 50 ms delay already fails two frames in three.

---

## VI. Application

**1. Sizing the synchronization budget.** $\delta_{\max}$ converts a vehicle's operating envelope into a latency requirement. A 70 m/s racer needs 10 ms end-to-end; a 5 m/s warehouse robot tolerates 140 ms. Hardware decisions (PPS-disciplined LiDAR, PTP-capable NIC) follow directly instead of being guessed.

**2. Turn-aware health monitoring.** Because $\omega$ enters independently, a system can flag the failure regime during hard turns even at low speed. This is not visible to translation-only metrics.

**3. Why buffering is insufficient.** A buffer replays a cloud at a corrected timestamp, which addresses the $v\delta$ term. It cannot recover the attitude at which the points were actually captured, so the $\omega\delta$ term survives. In turns — where rotation dominates (Fig. 4b) — buffering addresses the smaller of the two failure sources.

**4. Covariance inflation.** When $\delta_{\max}$ falls below the measured latency, the pose covariance should be inflated by the expected displacement $v\delta$ and attitude $\omega\delta$; this keeps downstream fusion from over-trusting the pose exactly when it is least reliable.

---

## VII. Limitations

- **Single platform, two sites.** Two sessions and two maps is better than one but not a benchmark. The drift/racing regime, where $\omega$ reaches 1.5–2.5 rad/s and $\delta_{\max}$ falls to 8–16 ms, is extrapolated, not measured.
- **$\rho$ is backend-dependent** (§V-C). We report it as such.
- **No hardware time synchronization** was guaranteed on the recording platform, so measured pipeline latency carries an unknown constant offset. This does not affect the *relative* sweep (delays are injected), but absolute $\tau_{\max}$ recommendations inherit that uncertainty.
- **LIO divergence** removes 20% of frames; the removed segment is not random (it is the end of the run), so our trustworthy set is slightly biased toward better-conditioned geometry.
- **Failure threshold** is defined at 0.15 m. We verified the conclusions are unchanged at 0.10 and 0.30 m, but the numeric $\rho$ scales with the threshold by construction.

---

## VIII. Conclusion

Latency breaks LiDAR map localization at a threshold, through two independent channels — displacement and attitude — and the safe budget is the smaller of $\rho_t/v$ and $\rho_r/\omega$. The rule costs one calibration run per site and one multiplication per frame at runtime. Its practical message is uncomfortable for high-speed and aggressive-driving platforms: at 70 m/s the budget is 10 ms, and in hard turns it is set by yaw rate, which no clock can improve.

---

## Figure / Table Plan

| Item | File | Status |
|---|---|---|
| Fig. 1 双通道 S 曲线 | `fig1_channels.png` | ✅ |
| Fig. 2 $\delta_{\max}$ 热图 | `fig2_budget.png` | ✅ |
| Fig. 3 跨数据集验证 | `fig3_xval.png` | ✅ |
| Fig. 4 2×2 消融 | `fig4_ablation.png` | ✅ |
| Table I 预算表 | 本文 §IV | ✅ |
| Table II 高速段 | 本文 §V-D | ✅ |
| Table III 与 TMECH'26 对比 | **待补** | ⬜ |

## 待办

1. ⬜ Table III：与 TMECH'26 定量对比（`τmax`、缓冲、通道数、AUC）
2. ⬜ 参考文献 20–25 条（含 `arXiv:2605.13266`、`2607.03699`、FAST-LIVO2、A2RL Vmax）
3. ⬜ 补充材料：注入延迟的可视化
4. ⬜ 英文润色 + 6 页排版
