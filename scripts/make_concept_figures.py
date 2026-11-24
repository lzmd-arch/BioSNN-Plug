"""三张"概念图"：基因组（三螺旋）、状态海（32×32 状态场）、频谱（奈奎斯特）。

与 `make_qiansui_figures.py` 的分工：
- 那边是**数据图**（条形/热图/功率谱，给审稿人）；
- 这边是**概念图**（游戏风格，给读者看"这是什么"）。

实现：内联 SVG + CSS 光效 → Chrome 无头截图（1600×900，2× 缩放）。
状态海的格点与频谱的曲线**仍然来自真实数据**，只是换了表现。

用法：
    python scripts/make_concept_figures.py --arc <档案> --out <目录>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont

CHROME = pathlib.Path("C:/Program Files/Google/Chrome/Application/chrome.exe")

BASE_CSS = """
* { margin:0; padding:0; box-sizing:border-box; }
body { width:1600px; height:900px; overflow:hidden;
       font-family:"Microsoft YaHei","Segoe UI",sans-serif; color:#dfe9ff;
       background:radial-gradient(120% 90% at 50% 0%, #101a33 0%, #070b16 55%, #03050a 100%); }
.wrap { position:relative; width:1600px; height:900px; }
.title { position:absolute; left:64px; top:44px; }
.title h1 { font-size:44px; letter-spacing:6px; font-weight:600;
            background:linear-gradient(90deg,#7fe9ff,#b48bff 55%,#ffd166);
            -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.title p { margin-top:10px; font-size:17px; color:#8aa0c8; letter-spacing:2px; }
.tag { position:absolute; font-size:15px; color:#9fb4d8; }
.hint { position:absolute; left:64px; bottom:38px; font-size:14px; color:#6f86ad; letter-spacing:1px; }
"""


def _chrome(html: str, out: pathlib.Path, w: int = 1600, h: int = 900) -> None:
    with tempfile.TemporaryDirectory() as td:
        hp = pathlib.Path(td) / "f.html"
        hp.write_text(html, encoding="utf-8")
        subprocess.run(
            [
                str(CHROME),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                f"--screenshot={out}",
                f"--window-size={w},{h}",
                "--force-device-scale-factor=1.5",
                "--virtual-time-budget=3000",
                f"file:///{hp.as_posix()}",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )


# --------------------------------------------------------------------------- #
# 图一：基因组 · 三螺旋
# --------------------------------------------------------------------------- #
def fig_genome(out: pathlib.Path) -> None:
    w, h = 1600, 900
    n = 220

    def wave(phase: float, amp: float = 130, y0: float = 470) -> str:
        pts = []
        for i in range(n):
            x = 220 + i * (1260 / (n - 1))
            y = y0 + amp * __import__("math").sin(i / 14.0 + phase)
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    a, b, q = wave(0.0), wave(2.094), wave(4.189)
    rungs = []
    import math

    for i in range(0, n, 9):
        x = 220 + i * (1260 / (n - 1))
        y1 = 470 + 130 * math.sin(i / 14.0 + 0.0)
        y2 = 470 + 130 * math.sin(i / 14.0 + 2.094)
        rungs.append(
            f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="#2b4a7a" stroke-width="2" opacity="0.55"/>'
        )

    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .strandA {{ fill:none; stroke:#38e8ff; stroke-width:5; filter:url(#glowC); }}
    .strandB {{ fill:none; stroke:#ff4fd8; stroke-width:5; filter:url(#glowM); }}
    .strandQ {{ fill:none; stroke:#ffd166; stroke-width:4; stroke-dasharray:14 10; filter:url(#glowY); }}
    .lbl {{ font-size:22px; letter-spacing:2px; }}
    .note {{ font-size:16px; fill:#8aa0c8; }}
    </style></head><body><div class="wrap">
    <div class="title"><h1>基因组 · 三螺旋</h1>
      <p>轨 A ＋ 轨 B（可复制 / 可修复 / 可备份）　＋　轨 Q（量子史轴：不可复制，只能迁移）</p></div>
    <svg width="{w}" height="{h}">
      <defs>
        <filter id="glowC" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="7" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
        <filter id="glowM" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="7" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
        <filter id="glowY" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="9" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      {"".join(rungs)}
      <polyline class="strandA" points="{a}"/>
      <polyline class="strandB" points="{b}"/>
      <polyline class="strandQ" points="{q}"/>
      <text class="lbl" x="90" y="300" fill="#38e8ff">轨 A</text>
      <text class="lbl" x="90" y="360" fill="#ff4fd8">轨 B</text>
      <text class="lbl" x="90" y="700" fill="#ffd166">轨 Q</text>
      <text class="note" x="120" y="740">量子史轴 · 事件驱动 · 无上界 · 不被复制</text>
      <text class="note" x="120" y="640">碱基对 · 互补 · 错配修复 · 校验和</text>
      <text class="note" x="1120" y="760">端粒（程）→ 磨损</text>
      <text class="note" x="1120" y="790">坍缩 → 最后一条</text>
      <text class="note" x="1120" y="820">解冻 → 接缝</text>
    </svg>
    <div class="hint">三轨始终结合为一个分子；只有双轨可以被分离与复制 ⇒ 备份出去的是"同基因组的个体"，不是同一个体。</div>
    </div></body></html>"""
    _chrome(html, out)


# --------------------------------------------------------------------------- #
# 图二：状态海 · 32×32 状态场
# --------------------------------------------------------------------------- #
def fig_mindsea(rates: torch.Tensor, out: pathlib.Path) -> None:
    side = 32
    r = rates.reshape(side, side)
    mx = float(r.max()) or 1.0
    cells = []
    cell = 20
    x0, y0 = 470, 190
    for i in range(side):
        for j in range(side):
            v = float(r[i, j]) / mx
            if v < 0.02:
                continue
            col = "255,209,102" if v > 0.75 else ("127,233,255" if v > 0.35 else "90,140,220")
            rad = 2.0 + 6.5 * v
            op = 0.25 + 0.75 * v
            cells.append(
                f'<circle cx="{x0 + j * cell + 9}" cy="{y0 + i * cell + 9}" r="{rad:.1f}" '
                f'fill="rgba({col},{op:.2f})"/>'
            )
    quads = []
    for qi, (qx, qy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        quads.append(
            f'<rect x="{x0 + qx * 16 * cell}" y="{y0 + qy * 16 * cell}" width="{16 * cell}" height="{16 * cell}" '
            f'fill="none" stroke="#2f4d7d" stroke-width="2" stroke-dasharray="8 6"/>'
            f'<text x="{x0 + qx * 16 * cell + 10}" y="{y0 + qy * 16 * cell + 26}" fill="#7f9ac4" font-size="16" paint-order="stroke" stroke="#0a1226" stroke-width="4">池 {qi + 1}</text>'
        )
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .note {{ font-size:16px; fill:#8aa0c8; }}
    .lbl {{ font-size:20px; fill:#9fb4d8; letter-spacing:2px; }}
    </style></head><body><div class="wrap">
    <div class="title"><h1>状态海 · 状态场</h1>
      <p>32×32 环面 · 1024 个神经元的瞬时发放（真实一帧）· 四个池 · 全局场与局部场同时压住它</p></div>
    <svg width="1600" height="900">
      <rect x="{x0 - 14}" y="{y0 - 14}" width="{side * cell + 28}" height="{side * cell + 28}" rx="14"
            fill="rgba(10,18,38,0.85)" stroke="#1d345c"/>
      {"".join(quads)}
      {"".join(cells)}
      <g transform="translate(1180,220)">
        <circle cx="0" cy="0" r="8" fill="rgba(255,209,102,0.95)"/><text class="note" x="22" y="6">发放</text>
        <circle cx="0" cy="46" r="5" fill="rgba(127,233,255,0.7)"/><text class="note" x="22" y="52">中等</text>
        <circle cx="0" cy="92" r="3" fill="rgba(90,140,220,0.45)"/><text class="note" x="22" y="98">微弱</text>
        <text class="lbl" x="0" y="170">φ_g = mean(z)</text>
        <text class="note" x="0" y="200">全局场：一个标量，广播给所有人</text>
        <text class="lbl" x="0" y="250">loc = 邻域均值</text>
        <text class="note" x="0" y="280">局部场：每个神经元一个不同的标量</text>
        <text class="note" x="0" y="330">分布双峰在 0 与 0.5</text>
        <text class="note" x="0" y="356">⇒ 一半每步发、一半不发（周期 2）</text>
      </g>
    </svg>
    <div class="hint">点越亮 = 该神经元在窗口内的平均发放越高；四个虚线框是池（K=4），池间相互抑制。</div>
    </div></body></html>"""
    _chrome(html, out)


# --------------------------------------------------------------------------- #
# 图三：频谱 · 奈奎斯特
# --------------------------------------------------------------------------- #
def fig_spectrum(pop: torch.Tensor, out: pathlib.Path) -> None:
    x = pop.float() - pop.float().mean()
    p = torch.fft.rfft(x).abs() ** 2
    pw = (p / p.max()).tolist()
    fr = torch.fft.rfftfreq(x.numel(), d=1.0).tolist()
    x0, x1, y0 = 140, 1460, 700
    pts = " ".join(
        f"{x0 + (x1 - x0) * f / 0.5:.1f},{y0 - (y0 - 200) * min(v, 1.0):.1f}"
        for f, v in zip(fr, pw, strict=False)
    )
    grid = []
    for k in range(6):
        y = y0 - (y0 - 200) * k / 5
        grid.append(
            f'<line x1="{x0}" y1="{y:.0f}" x2="{x1}" y2="{y:.0f}" stroke="#16294a" stroke-width="1"/>'
        )
    for k in range(6):
        x = x0 + (x1 - x0) * k / 5
        grid.append(
            f'<line x1="{x:.0f}" y1="{y0}" x2="{x:.0f}" y2="200" stroke="#16294a" stroke-width="1"/>'
        )
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .curve {{ fill:none; stroke:#7fe9ff; stroke-width:3; filter:url(#g2); }}
    .spike {{ fill:none; stroke:#ffd166; stroke-width:4; filter:url(#g3); }}
    .note {{ font-size:17px; fill:#8aa0c8; }}
    </style></head><body><div class="wrap">
    <div class="title"><h1>频谱 · 奈奎斯特</h1>
      <p>群体发放率的功率谱（真实仿真 512 步）· 能量几乎全部压在 f = 0.5</p></div>
    <svg width="1600" height="900">
      <defs>
        <filter id="g2" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
        <filter id="g3" x="-40%" y="-40%" width="180%" height="180%">
          <feGaussianBlur stdDeviation="10" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      {"".join(grid)}
      <polyline class="curve" points="{pts}"/>
      <line x1="{x1}" y1="{y0}" x2="{x1}" y2="200" stroke="#ffd166" stroke-width="2" opacity="0.5" stroke-dasharray="8 6"/>
      <circle cx="{x1}" cy="205" r="9" fill="#ffd166" filter="url(#g3)"/>
      <text class="note" x="{x1 - 60}" y="170" fill="#ffd166">f = 0.5</text>
      <text class="note" x="150" y="760">← 低频（慢变化）</text>
      <text class="note" x="1230" y="760">奈奎斯特 →</text>
      <text class="note" x="150" y="800">三根钉子：不应期 2 步 · 复位耦合 −z·0.5 · 驱动是秩 1（全体收到同一个 token）</text>
    </svg>
    <div class="hint">几乎所有功率都在 0.5：群体率每两步重复一次 ⇒ 与状态海那张图里的"双峰 0 / 0.5"是同一件事。</div>
    </div></body></html>"""
    _chrome(html, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    fig_genome(a.out / "genome-concept.png")
    print("✅ genome-concept.png")

    d = json.loads(a.arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    ns = int(d.get("net_seed") or 0)
    base = build_pools(ns, "cpu", 4, 0.0)
    net = (
        torch.tensor(body["w_in"], dtype=torch.float32).reshape(base[0].shape),
        torch.tensor(body["pre"], dtype=torch.long).reshape(base[1].shape),
        torch.tensor(body["wrec"], dtype=torch.float32).reshape(base[2].shape),
        base[3],
    )
    hist = make_family_hist(0, 11, 256, 4, "cpu", conc=1.0)
    out = run_spont(
        ns,
        0.5,
        0,
        1.0,
        0.02,
        "cpu",
        4,
        t_hist=256,
        t_spont=512,
        record_len=512,
        hist_in=hist,
        net=net,
    )
    fig_mindsea(out[0].mean(0), a.out / "mindsea-concept.png")
    print("✅ mindsea-concept.png")
    fig_spectrum(out[1].float().mean(dim=(0, 1)), a.out / "spectrum-concept.png")
    print("✅ spectrum-concept.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
