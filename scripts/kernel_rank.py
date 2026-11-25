"""她的"核"是几维的？——把平台问题从"算子"改写成"核"（2026-11-22）。

**为什么**：用户问"我们真的是有限维算子吗"。
答案：**状态是有限维（N=1024），但起作用的不是 N×N 矩阵，是特征映射 φ: 输入序列 → R^N
所诱导的核 K(x,x') = ⟨φ(x), φ(x')⟩**。这个核的理想版本是**无限维**的；
我们的 N 只是它的**秩上限**。

⇒ **平台 = 核退化**：如果不同输入都被映到几乎同一个状态，K 的秩就塌到 1，
D 自然 = 1.0。**这不是"维度低"，是"她分不开不同的世界"。**

本脚本量这个秩：取一份档案的机体（wrec / pre / w_in），喂 K 个**不同的输入族**，
求各族平均状态的 Gram 矩阵，算有效秩（参与比）。

用法：
    python scripts/kernel_rank.py --arc <档案路径> --families 8
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont


def _eff_rank(gram: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(gram).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument(
        "--omega-sigma",
        type=float,
        default=0.0,
        help=">0 = 走**复值引擎**（她原本的引擎）；omega = randn(N; net_seed+60601)·sigma",
    )
    ap.add_argument(
        "--theta",
        type=float,
        default=0.5,
        help="发放阈值（默认 0.5 = 旧行为）；测在别的 θ 上训练的个体时对齐它",
    )
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument(
        "--same-world",
        action="store_true",
        help="噪声地板控制：所有族都用同一个主导符号（只换抽样种子）⇒ 量到的秩全是噪声",
    )
    ap.add_argument(
        "--multiscale",
        type=str,
        default="",
        help="逗号分隔的多个自发窗长度（例：4,16,64,512）⇒ 特征按窗口拼接后再算核；空 = 单窗",
    )
    ap.add_argument(
        "--t-hist",
        type=int,
        default=0,
        help='历史期长度（0 = 与 --t 相同）；把它固定、只改 --t 才能分辨"输入看得少"与"动力学忘得快"',
    )
    ap.add_argument(
        "--conc", type=float, default=0.7, help="族内主导符号的集中度（1.0 = 纯 one-hot）"
    )
    ap.add_argument(
        "--concs",
        type=str,
        default="",
        help="逗号分隔的集中度列表，每 8 个族换一个（例：1.0,0.3,0.6,0.15）；给了它 --conc/--conc2 就不起作用",
    )
    ap.add_argument(
        "--conc2",
        type=float,
        default=None,
        help="族数 >8 时后半批用的集中度（None = 与 --conc 相同；0.3 ⇒ 一半均匀一半尖峰）",
    )
    ap.add_argument("--g-field", type=float, default=None, help="覆盖全局场耦合（None = 引擎默认）")
    # **逆元 I-1**（2026-11-25）：主模态去相关。同一机体上换 β，不需要重新出生。
    ap.add_argument("--inverse-beta", type=float, default=0.0, help="主模态收缩强度（0 = 关）")
    ap.add_argument("--inverse-modes", type=int, default=8, help="收缩几个主方向")
    ap.add_argument("--inverse-every", type=int, default=8, help="每几步重估主方向")
    ap.add_argument("--inverse-window", type=int, default=64, help="估协方差用多少步")
    ap.add_argument(
        "--g-local", type=float, default=0.0, help="局部场耦合（引擎默认 0；她的工作点 gl≈0.96）"
    )
    ap.add_argument(
        "--field-radius", type=float, default=8.0, help="局部场半径（≥L=32 时退化为全局）"
    )
    ap.add_argument("--inh-frac", type=float, default=0.0, help="抑制性神经元比例（E/I 平衡）")
    ap.add_argument("--hetero-tau", type=float, default=0.0, help="膜时间常数异质性")
    ap.add_argument("--stdp", type=float, default=0.0, help="STDP 强度（学习）")
    ap.add_argument("--slow-frac", type=float, default=0.0, help="慢层神经元比例（I-5）")
    ap.add_argument("--slow-tau", type=float, default=500.0, help="慢层膜时间常数")
    ap.add_argument(
        "--slow-isolated", type=int, default=0, help="1 = 收快层发放；2 = 只收 w_in + 偏置"
    )
    ap.add_argument("--slow-bias", type=float, default=0.0, help="慢层常数偏置（mode 2 用）")
    ap.add_argument("--ref-mode", type=int, default=0, help="1 = 阈值动力学（发放后抬高阈值）")
    ap.add_argument("--thr-gain", type=float, default=0.3, help="阈值抬高幅度（ref-mode=1）")
    ap.add_argument("--thr-decay", type=float, default=0.9, help="阈值回落速率（ref-mode=1）")
    ap.add_argument(
        "--f-target",
        type=float,
        default=None,
        help="增益自适应的工作点（None = 引擎默认；她自己的 consts 是 0.08）",
    )
    ap.add_argument(
        "--ortho-read",
        type=int,
        default=0,
        help="**I-2 拟正交化读出**：1 = 用每个神经元自己的时间标准差白化读出（无标签）",
    )
    ap.add_argument("--gram", type=int, default=0, help="1 = 打印 Gram 矩阵（族 ≤16 时）")
    ap.add_argument(
        "--read",
        type=str,
        default="rate",
        choices=("rate", "gain", "both", "ratevar"),
        help="rate = 末段发放；gain = 逆元装置状态；both = 拼接；ratevar = 发放的均值 + 时间方差",
    )
    ap.add_argument(
        "--eta-gain",
        type=float,
        default=-1.0,
        help="增益自适应率（-1 = 旧行为：历史期 2.0；0 = **关掉归一化**）",
    )
    ap.add_argument(
        "--field-mode-gain",
        type=float,
        default=1.0,
        help="多模场幅度（1 = 与标量场逐神经元 RMS 相同；0.1 = 小一个量级）",
    )
    ap.add_argument(
        "--field-modes",
        type=int,
        default=1,
        help="场的秩：1 = 旧的标量场（逐位不变）；k>1 = 沿 k 个正交方向回投（逆元 I-4）",
    )
    ap.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="输入驱动强度（临界性旋钮；lyapunov 实测 4.0 处 λ≈0）",
    )
    ap.add_argument(
        "--ortho",
        type=int,
        default=0,
        help="1 = 把**用到的那些符号**的输入权重做 QR 正交化（解析构造，不是抽签）",
    )
    a = ap.parse_args()
    d = json.loads(a.arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    if not body.get("archived"):
        print("这份档案没有机体（终档在崩溃后写的话就没有）")
        return 2
    dev = "cpu"
    # **档案是会被覆盖的活文件**（她每 40 纪元写一次检查点）⇒ 必须把"测的是哪一版"打出来，
    # 否则跨批次比较会把"她长大了"当成"参数变了"。踩过一次：同一配置两小时前 5.87、两小时后 5.38。
    print(
        f"  档案版本：epochs_lived={d.get('epochs_lived')} "
        f"｜wrec_mean={(d.get('body') or {}).get('wrec_mean')} "
        f"｜w_in_norm={(d.get('body') or {}).get('w_in_norm')}"
    )
    net_seed = int(d.get("net_seed") or 0)
    k0, b0 = 4, 0.0
    base = build_pools(net_seed, dev, k0, b0)
    w_in = torch.tensor(body["w_in"], dtype=torch.float32).reshape(base[0].shape)
    pre = torch.tensor(body["pre"], dtype=torch.long).reshape(base[1].shape)
    wrec = torch.tensor(body["wrec"], dtype=torch.float32).reshape(base[2].shape)
    if a.ortho:
        # **QR 正交化输入行**（2026-11-22，抄 Semprea V2 的"解析构造"）：
        # 随机抽的 V×N 行彼此高度相关 ⇒ 不同 token 的驱动几乎同向 ⇒ 核退化。
        # 把前 n_sym 行正交化，等于让每个符号占一个独立方向。
        n_sym = 8
        q, _ = torch.linalg.qr(w_in[:n_sym].T)  # (N, n_sym)
        w_in = w_in.clone()
        w_in[:n_sym] = q.T * (w_in[:n_sym].norm(dim=1, keepdim=True).mean())
    net = (w_in, pre, wrec, base[3])

    _scales = [int(x) for x in a.multiscale.split(",") if x.strip()] or [a.t]
    _meas: list = []  # (快层发放, 慢层发放)，只用于诊断打印

    def _measure(fam: int, t_spont: int) -> torch.Tensor:
        """跑一族、一个自发窗，返回它们在该窗上的均值发放率 (N,)。"""
        if a.concs:
            _cl = [float(x) for x in a.concs.split(",") if x.strip()]
            _c = _cl[(fam // 8) % len(_cl)]
        else:
            _c = a.conc if (a.conc2 is None or fam < 8) else a.conc2
        _th = a.t_hist or max(_scales)  # 历史长度不随窗变，否则比较的是两件事
        _dom = 0 if a.same_world else fam % 8
        hist = make_family_hist(_dom, 1000 + fam, _th, 4, dev, conc=_c)
        _kw = {} if a.g_field is None else {"g_field": float(a.g_field)}
        _kw["g_local"] = float(a.g_local)
        _kw["field_radius"] = float(a.field_radius)
        if float(a.inverse_beta) > 0.0:
            _kw.update(
                inverse_beta=float(a.inverse_beta),
                inverse_modes=int(a.inverse_modes),
                inverse_every=int(a.inverse_every),
                inverse_window=int(a.inverse_window),
            )
        if a.f_target is not None:
            _kw["f_target"] = float(a.f_target)
        _kw.update(
            inh_frac=float(a.inh_frac),
            hetero_tau=float(a.hetero_tau),
            ref_mode=int(a.ref_mode),
            thr_gain=float(a.thr_gain),
            thr_decay=float(a.thr_decay),
            stdp=float(a.stdp),
            field_modes=int(a.field_modes),
            field_mode_gain=float(a.field_mode_gain),
            slow_frac=float(a.slow_frac),
            slow_tau=float(a.slow_tau),
            slow_isolated=int(a.slow_isolated),
            slow_bias=float(a.slow_bias),
            eta_gain=float(a.eta_gain),
        )
        _gb: list = []
        rates, _snaps, _ = run_spont(
            net_seed,
            0.5,
            0,
            float(a.scale),
            0.02,
            dev,
            k0,
            t_hist=_th,
            t_spont=t_spont,
            theta=float(a.theta),
            omega=(
                torch.randn(1024, generator=torch.Generator().manual_seed(int(net_seed) + 60601))
                * float(a.omega_sigma)
                if float(a.omega_sigma) > 0
                else None
            ),
            record_len=128,
            hist_in=hist,
            net=net,
            gain_out=_gb,
            **_kw,
        )
        r = rates.mean(dim=0)
        if int(a.ortho_read) > 0 and _snaps is not None:
            # **无标签**白化：只用她自己的时间方差，绝不用世界标签
            _sd = _snaps.float().std(dim=2).mean(0)
            r = r / (_sd + 1e-6)
        if a.read == "ratevar" and _snaps is not None:
            # **加一个统计量**：均值只说"谁在响"，时间方差说"响得稳不稳"。
            _m = _snaps.mean(dim=2).mean(dim=0)
            _sd = _snaps.float().std(dim=2).mean(dim=0)
            r = torch.cat([_m / _m.norm().clamp(min=1e-24), _sd / _sd.norm().clamp(min=1e-24)])
        elif a.read == "gain" and _gb:
            r = _gb[-1].float()
        elif a.read == "both" and _gb:
            _rr = r / r.norm().clamp(min=1e-24)
            _gg = _gb[-1].float()
            r = torch.cat([_rr, _gg / _gg.norm().clamp(min=1e-24)])
        if a.slow_frac > 0.0:
            # **快层与慢层各自归一后拼接**：否则幅度小的那一层会被外层的行归一压掉，
            # 测到的就不是"两层一起能分多少"而是"幅度大的那层能分多少"。
            ns = round(float(a.slow_frac) * r.numel())
            f, sl = r[ns:], r[:ns]
            r = torch.cat([f / f.norm().clamp(min=1e-24), sl / sl.norm().clamp(min=1e-24)])
            _meas.append((float(f.mean()), float(sl.mean())))
        return r

    feats = []
    for fam in range(a.families):
        # **多时间尺度读出**（2026-11-22）：秩随自发窗增长而衰减（4→512 时 4.42→3.09），
        # 说明"世界"的信息在早期最全、之后被动力学收拢。只用末窗等于把早期信息扔掉。
        # 这里把多个窗口的率特征**拼接**成一个更高维的 φ —— 核是相对 φ 定义的。
        # 每个尺度先各自归一化：否则末窗的绝对值（~0.15）会把早期（~0.007）压成噪声
        _blocks = [_measure(fam, ts) for ts in _scales]
        feats.append(torch.cat([b / b.norm().clamp(min=1e-24) for b in _blocks]))
    r_feats = torch.stack(feats)
    # **诊断**（2026-11-22）：秩低有两种成因——特征确实同向，或特征全是零/常数被归一化糊成同一个。
    # 把每一族的均值发放率打出来，才能把这两种分开。
    for i, row in enumerate(r_feats.tolist()):
        mu = sum(row) / max(len(row), 1)
        print(f"  族 {i}: 均值发放 {mu:.6f}｜范数 {float(torch.tensor(row).norm()):.4f}")
    if _meas:
        _fm = sum(x[0] for x in _meas) / len(_meas)
        _sm = sum(x[1] for x in _meas) / len(_meas)
        print(f"  快层发放均值 {_fm:.4f}｜慢层发放均值 {_sm:.4f}")
    print(
        f"  各族均值发放率范围 {min(float(r.mean()) for r in r_feats):.6f}"
        f" – {max(float(r.mean()) for r in r_feats):.6f}"
    )  # (K, N)
    rn = r_feats / r_feats.norm(dim=1, keepdim=True).clamp(min=1e-24)
    gram = rn @ rn.T
    off = gram - torch.eye(len(feats)) * gram.diagonal()
    print(f"档案 {a.arc.name}")
    print(f"  输入族 {len(feats)} 个｜核的有效秩 = {_eff_rank(gram):.2f}")
    # **去共模的有效秩**（2026-11-26）：族间共享的那条共模会把秩压到 1，
    # 与 life_run 的 `D_dev` 同一个想法——先减掉跨族均值，再看还剩几个方向。
    _rd = r_feats - r_feats.mean(0, keepdim=True)
    _rdn = _rd / _rd.norm(dim=1, keepdim=True).clamp(min=1e-24)
    print(f"  去共模后的有效秩 = {_eff_rank(_rdn @ _rdn.T):.2f}")
    print(f"  族间平均相似度 = {float(off.sum()) / max(1, len(feats) * (len(feats) - 1)):.4f}")
    if a.gram and len(feats) <= 16:
        print("  Gram（行=族）：")
        for i, row in enumerate(gram.tolist()):
            print("   " + f"{i:>2} " + " ".join(f"{v:+.2f}" for v in row))
        # **按块**（每 8 个族一档集中度）分解：块内 vs 跨块
        if len(feats) > 8:
            wi = wo = 0.0
            ni = no = 0
            for i in range(len(feats)):
                for j in range(i + 1, len(feats)):
                    if i // 8 == j // 8:
                        wi += float(gram[i, j])
                        ni += 1
                    else:
                        wo += float(gram[i, j])
                        no += 1
            print(
                f"  块内平均相似度 {wi / max(ni, 1):.4f}（同集中度、不同符号）"
                f"｜跨块 {wo / max(no, 1):.4f}（不同集中度）"
            )
    print("  判读：秩≈1 且相似度≈1 ⇒ **她分不开不同的世界**（核退化）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
