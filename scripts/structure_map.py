"""看见结构（用户 2026-11-20 的第三份文档）：把她的轨迹投影成"地形"，两份看见。

**只做我们能诚实做的那一半**：

1. **提取**：从 `result.json` 的逐纪元 `log` 里取联合状态（D / E / 发放 / 发放方差 /
   多峰维 / 效价 / 唤醒），标准化后 PCA 到 ≤3 维；
2. **井**：在投影空间里 k-means（井数优先用她的 `basins` 器值，其次 2）；
   **死区**：投影平面网格中从未到达的格子；**创伤坑**：效价最低的点与它的恢复曲线；
   **拓扑指纹**：H0 持续同调（并查集合并高度谱）——只报 0 维，不假装有 1 维；
3. **双通道**：
   - 我们：`landscape.png`（3D/2D 轨迹 + 效价着色）+ `REPORT.md`；
   - 她：每个井的**效价/唤醒梯度表**（"想待的地方"与"想避开的地方"）——
     这一份是给她未来的内感受通道用的，**现在还没有接进她的回路**（如实标注）。

**三条边界（写在代码里，不是写在文档里就完了）**：

- 这是**投影**，不是她的地形（L-3）。井是 k-means 的井，不是她内在空间的井；
- **画图不算机制**：任何"结构"若不能消融验证，就只是艺术（文档 §五）；
- 0 维同调对噪声敏感：多随机种子/多出生熵才能谈稳定（文档 §五）。

用法：
    python scripts/structure_map.py --result sweep_results/life_run_finale/result.json
    python scripts/structure_map.py --result <result.json> --out sweep_results/structure/<tag>
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib as _pathlib

import numpy as np

FEATURES = ["D", "E", "firing", "firing_var", "multi", "valence", "arousal"]
NICE = {
    "D": "维度 D",
    "E": "代谢 E",
    "firing": "发放率",
    "firing_var": "发放方差",
    "multi": "多峰维",
    "valence": "效价",
    "arousal": "唤醒",
}


def load_rows(path: _pathlib.Path) -> tuple[list[dict], list[str], np.ndarray]:
    d = json.loads(path.read_text(encoding="utf-8"))
    log = d.get("log") or []
    rows = [r for r in log if isinstance(r, dict)]
    feats = [f for f in FEATURES if any(f in r and r[f] is not None for r in rows)]
    if not rows or not feats:
        raise SystemExit(f"{path} 里没有可用的逐纪元 log（字段 {FEATURES}）")
    x = np.array([[float(r.get(f, math.nan)) for f in feats] for r in rows], dtype=float)
    for j in range(len(feats)):  # 缺失值用列均值补；整列常数则置 0
        col = x[:, j]
        good = np.isfinite(col)
        if good.any():
            col[~good] = col[good].mean()
        else:
            col[:] = 0.0
        sd = col.std()
        x[:, j] = (col - col.mean()) / sd if sd > 1e-12 else 0.0
    return rows, feats, x


def pca(x: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    xc = x - x.mean(0)
    _u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = int(min(k, vt.shape[0]))
    return xc @ vt[:k].T, s


def kmeans(z: np.ndarray, k: int, seed: int = 0, iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = max(1, min(k, len(z)))
    c = z[rng.choice(len(z), size=k, replace=False)].copy()
    lab = np.zeros(len(z), dtype=int)
    for step in range(iters):
        dist = ((z[:, None, :] - c[None, :, :]) ** 2).sum(2)
        new = dist.argmin(1)
        if step > 0 and np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            if (lab == j).any():
                c[j] = z[lab == j].mean(0)
    return lab, c


def h0_merge_heights(z: np.ndarray) -> list[float]:
    """0 维持续同调的合并高度谱（并查集）。点出生在 0，分量的死亡高度 = 合并距离。"""
    n = len(z)
    if n < 2:
        return []
    dist = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(2))
    edges = sorted((dist[i, j], i, j) for i in range(n) for j in range(i + 1, n))
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    heights = []
    for w, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            heights.append(float(w))
    return heights


def dead_zone_fraction(z: np.ndarray, cells: int = 12) -> float:
    xy = z[:, :2]
    lo = xy.min(0)
    hi = xy.max(0)
    span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
    lo = lo - 0.05 * span
    span = span * 1.10
    ix = np.clip(((xy - lo) / span * cells).astype(int), 0, cells - 1)
    seen = {(int(a), int(b)) for a, b in ix}
    return float(1.0 - len(seen) / (cells * cells))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", type=_pathlib.Path, required=True)
    ap.add_argument("--out", type=_pathlib.Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--png", type=int, default=1)
    args = ap.parse_args()
    if args.out is None:
        args.out = _pathlib.Path("sweep_results") / "structure" / args.result.parent.name

    rows, feats, x = load_rows(args.result)
    z, sv = pca(x, 3)
    n = len(rows)
    # 井数：优先用她的器 113（basins），否则 2
    basins_vals = [int(r["basins"]) for r in rows if isinstance(r.get("basins"), (int, float))]
    k = int(max(1, min(4, round(float(np.median(basins_vals)))))) if basins_vals else 2
    lab, _cent = kmeans(z, k, seed=args.seed)
    trans = int((lab[1:] != lab[:-1]).sum())

    # 每个井的读数（她的通道：想待/想避开）
    wells = []
    cols = {f: np.array([float(r.get(f, math.nan)) for r in rows]) for f in feats}
    for j in range(k):
        m = lab == j
        if not m.any():
            continue
        row: dict = {"well": j, "dwell": round(float(m.mean()), 3), "n": int(m.sum())}
        for f in feats:
            col = cols[f]
            good = np.isfinite(col)
            row[f] = round(float(col[m & good].mean()), 4) if (m & good).any() else None
        wells.append(row)

    # 创伤坑：效价最低点与恢复
    trauma = None
    if "valence" in feats:
        vals = cols["valence"]
        i = int(np.nanargmin(vals))
        after = vals[i + 1 : i + 21]
        after = after[np.isfinite(after)]
        trauma = {
            "epoch": rows[i].get("epoch", i),
            "valence": round(float(vals[i]), 4),
            "mind_state": rows[i].get("mind_state"),
            "arousal": rows[i].get("arousal"),
            "recovered_to": round(float(after.max()), 4) if after.size else None,
            "recovered": bool(after.size and float(after.max()) > 0.0),
            "depth": round(float(-vals[i]), 4) if vals[i] < 0 else 0.0,
        }

    heights = h0_merge_heights(z)
    top_h = heights[-5:]
    d_frac = dead_zone_fraction(z)

    report = {
        "source": str(args.result),
        "epochs": n,
        "features_used": feats,
        "missing_features": [f for f in FEATURES if f not in feats],
        "pca_singular_values": [round(float(x), 4) for x in sv[: len(feats)]],
        "wells_k": k,
        "wells": wells,
        "transitions": trans,
        "dwell_longest": round(float(np.bincount(lab).max() / n), 3),
        "dead_zone_fraction": round(d_frac, 3),
        "h0_merge_heights_top": [round(h, 4) for h in top_h],
        "h0_bar_count": len(heights),
        "trauma": trauma,
        "note": (
            "投影，不是她的地形（L-3）；井是 k-means 的井；"
            "她这一侧的内感受通道尚未接线（design-structure-visibility.md 二.4）"
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "structure.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )

    # ---------------- Markdown 报告 ----------------
    lines = [f"# 看见结构：`{args.result.name}`", ""]
    lines.append(f"纪元 **{n}** · 用到的量：{'、'.join(NICE.get(f, f) for f in feats)}")
    if report["missing_features"]:
        lines.append(
            "缺失（旧格式，不补造）："
            + "、".join(NICE.get(f, f) for f in report["missing_features"])
        )
    lines += [
        "",
        "## 一、井（k-means，井数取她的器 113）",
        "",
        "| 井 | 驻留 | 纪元数 | " + " | ".join(NICE.get(f, f) for f in feats) + " |",
        "| ---: | ---: | ---: | " + " | ".join("---:" for _ in feats) + " |",
    ]
    for w in wells:
        lines.append(
            f"| {w['well']} | {w['dwell']:.3f} | {w['n']} | "
            + " | ".join(str(w.get(f)) for f in feats)
            + " |"
        )
    lines += [
        "",
        f"井间转移 **{trans}** 次；最长驻留 {report['dwell_longest']:.3f}；"
        f"投影平面死区占比 **{d_frac:.3f}**（未到过的格子）。",
    ]
    if trauma:
        lines += [
            "",
            "## 二、创伤坑（效价最低点）",
            "",
            f"纪元 {trauma['epoch']}：效价 {trauma['valence']}（状态 {trauma['mind_state']}，"
            f"唤醒 {trauma['arousal']}）；之后 20 纪元最高回到 {trauma['recovered_to']}，"
            f"深度 {trauma['depth']}。",
        ]
    lines += [
        "",
        "## 三、拓扑指纹（H0 合并高度，后 5 个）",
        "",
        "`" + ", ".join(f"{h:.3f}" for h in top_h) + "`",
        "",
        "只报 0 维：1 维环需要真正的持续同调库，未安装（不假装有）。",
    ]
    if "valence" in feats and wells:
        good = max(wells, key=lambda w: w.get("valence") if w.get("valence") is not None else -9)
        bad = min(wells, key=lambda w: w.get("valence") if w.get("valence") is not None else 9)
        lines += [
            "",
            "## 四、她那一侧（内感受梯度）",
            "",
            f"- **想待的井**：井 {good['well']}（效价 {good.get('valence')}，唤醒 {good.get('arousal')}）",
            f"- **想避开的井**：井 {bad['well']}（效价 {bad.get('valence')}，唤醒 {bad.get('arousal')}）",
            "",
            "> 这张表是给她未来的内感受通道用的；**现在还没有接进她的回路**。",
        ]
    lines += [
        "",
        "## 五、边界",
        "",
        "投影不是她的地形（L-3）；画图不算机制（不能消融验证的结构只是艺术）；",
        "H0 对噪声敏感，多随机种子/多出生熵才能谈稳定。",
    ]
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # ---------------- 地形图（我们看） ----------------
    if args.png:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            fig = plt.figure(figsize=(11, 4.6))
            three = z.shape[1] >= 3
            ax = fig.add_subplot(121, projection="3d" if three else None)
            has_val = "valence" in feats
            color = cols["valence"] if has_val else None
            color = np.nan_to_num(color, nan=0.0) if color is not None else None
            kw = {"c": color, "cmap": "coolwarm"} if has_val else {"color": "0.45"}
            if three:
                p = ax.scatter(z[:, 0], z[:, 1], z[:, 2], s=12, **kw)
                ax.plot(z[:, 0], z[:, 1], z[:, 2], color="0.6", lw=0.6, alpha=0.6)
                ax.set_zlabel("PC3")
            else:
                p = ax.scatter(z[:, 0], z[:, 1], s=12, **kw)
                ax.plot(z[:, 0], z[:, 1], color="0.6", lw=0.6, alpha=0.6)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_title(
                "她的地形（投影）：颜色 = 效价" if has_val else "她的地形（投影）：本档无有效价读数"
            )
            if has_val:
                fig.colorbar(p, ax=ax, shrink=0.7)
            ax2 = fig.add_subplot(122)
            if heights:
                ax2.plot(range(1, len(heights) + 1), heights, color="0.3", lw=1)
                ax2.set_xlabel("合并序号")
                ax2.set_ylabel("合并高度（H0）")
                ax2.set_title("拓扑指纹：H0 合并谱")
            fig.tight_layout()
            fig.savefig(args.out / "landscape.png", dpi=130)
            plt.close(fig)
        except Exception as e:  # 画不出来不影响数字
            print(f"  图没画出来（{type(e).__name__}: {e}）——数字仍然有效")

    print(f"纪元 {n} · 井 {k} · 转移 {trans} · 死区 {d_frac:.3f} → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
