#!/usr/bin/env python3
"""BCR 转向"在线探测"的可行性检验（用已有恢复曲线，零额外 ICP）。

问：只用少数小偏移探测，能否推断出【更大的盆地是否可达】？

若可以 -> 在线探测有信息量，K 可自适应，方法成立。
若不可以 -> "在线测盆再定 K" 的成本 = 直接跑多假设，方法退化。

数据：a4_robust.json，每帧 rec_along/rec_lat 在 24 个偏移 0.1..2.4 的 0/1。
"""
import numpy as np, json, sys
from sklearn.metrics import roc_auc_score

IN = sys.argv[1] if len(sys.argv) > 1 else "experiments/a4/a4_robust.json"
d = json.load(open(IN)); rows = d["rows"]; OFFS = np.array(d["offs"])

def rho50(recs, offs=OFFS):
    pr = np.array(recs, float)
    idx = np.where(pr <= 0.5)[0]
    if len(idx) == 0: return 2.5
    j = idx[0]
    if j == 0: return float(offs[0])
    f = (pr[j-1]-0.5)/(pr[j-1]-pr[j]+1e-9)
    return float(offs[j-1] + f*(offs[j]-offs[j-1]))

print(f"n frames = {len(rows)}")

for tag in ("along", "lat"):
    R = np.array([r[f"rec_{tag}"] for r in rows])        # (N, 24)
    rho = np.array([rho50(r) for r in R])
    sp  = np.array([r["speed"] for r in rows])

    print(f"\n{'='*66}\n### {tag}\n{'='*66}")
    # 每个偏移的全局恢复率
    print("全局恢复率 by offset:")
    print("  " + "  ".join(f"{o:.1f}:{R[:,i].mean()*100:3.0f}%" for i,o in enumerate(OFFS)))

    # --- 检验 1: 稀疏探测能否预测"大盆地可达" ---
    # 目标: 盆地 >= 1.0m (即 1.0m 处能恢复) —— 这是 BCR 关心的"够不够覆盖延迟位移"
    for target_off in (0.5, 1.0, 1.5):
        ti = int(np.argmin(np.abs(OFFS - target_off)))
        y = R[:, ti]                                   # 该偏移是否恢复
        # 只用比 target 更小的偏移做预测
        pred_idx = np.where(OFFS < target_off - 1e-6)[0]
        # 特征1: 最大已恢复偏移 (即小偏移的盆地)
        maxrec = np.array([OFFS[:ti][R[i,:ti] > 0.5].max() if (R[i,:ti] > 0.5).any() else 0.0
                           for i in range(len(R))])
        # 特征2: 小偏移恢复率
        rate = R[:, pred_idx].mean(1)
        # 只看 target 本身有意义的样本（排除两端地板）
        ok = (y.sum() > 20) and ((1-y).sum() > 20)
        if not ok:
            print(f"  [target {target_off}m] 恢复率={y.mean()*100:.0f}%，样本不平衡，跳过 AUC")
            continue
        auc1 = roc_auc_score(y, maxrec)
        auc2 = roc_auc_score(y, rate)
        print(f"  [预测 {target_off:.1f}m 处是否恢复]  基础率={y.mean()*100:.0f}%  "
              f"AUC(小盆地最大恢复偏移)={auc1:.3f}  AUC(小偏移恢复率)={auc2:.3f}")

    # --- 检验 2: 单纯用速度能否预测盆地（若可以，连探测都不用） ---
    y_big = (rho >= 1.0).astype(int)
    if y_big.sum() > 20 and (1-y_big).sum() > 20:
        print(f"  [速度直接预测盆地>=1.0m] AUC={roc_auc_score(y_big, -sp):.3f}"
              f"  (负号=高速盆地小)  基础率={y_big.mean()*100:.0f}%")

    # --- 检验 3: 盆地>0.1 的帧里，恢复曲线是不是"单调台阶"还是"乱跳" ---
    # 若单调（一旦不恢复就不再恢复），说明盆地概念干净
    mono = 0; nonmono = 0
    for i in range(len(R)):
        rr = R[i]
        # 找第一次掉到0的位置，之后应保持0
        below = rr <= 0.5
        if not below.any(): continue
        j = np.argmax(below)
        if (rr[j:] <= 0.5).all(): mono += 1
        else: nonmono += 1
    print(f"  [恢复曲线单调性] 一旦失败后保持失败: {mono}  失败后又恢复: {nonmono}  "
          f"({mono/(mono+nonmono)*100:.0f}% 单调)")

    # --- 检验 4: 盆地分布与 BCR 的实际需求 ---
    q10, q25, q50 = np.percentile(rho,10), np.percentile(rho,25), np.median(rho)
    print(f"  [BCR 需求] rho q10={q10:.2f} q25={q25:.2f} q50={q50:.2f}")
    print(f"    若保守用 q10={q10:.2f}m 做种子间距(eta=0.5 -> 间距 {0.5*q10:.2f}m):")
    for v in (10, 20, 30):
        for dt in (0.05, 0.1, 0.2):
            disp = v*dt
            K = int(np.ceil(disp/(0.5*q10)))
            # 沿航向只需一维种子; 平面 2D 要 K^2 如果是网格
            print(f"      v={v:2d} dt={dt*1000:3.0f}ms 位移={disp:.2f}m -> 1D种子 K={K:3d}  (平面网格约 {K*K:4d})")
