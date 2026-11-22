"""`D=1.0` 是不是相位锁定的读数伪影（AMEND-10）。

同一具机体、同一批输入族，比较三种读出的核有效秩：

    A = 整窗平均（现行口径）
    B/C = 只取偶数相 / 只取奇数相
    D = [B|C] 各块先归一后拼接（相位分辨）

用法：
    python scripts/phase_readout.py --arc <档案> --g-local 0.166
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from scripts.hist_families import make_family_hist
from scripts.m6_pools import N, V, pool_id, run_spont


def _eff_rank(feats: torch.Tensor) -> float:
    """`feats` 形状 (F, d)；先按行归一，再算 Gram 的有效秩。"""
    rn = feats / feats.norm(dim=1, keepdim=True).clamp(min=1e-24)
    gram = rn @ rn.T
    ev = torch.linalg.eigvalsh(gram).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def _rank(x: torch.Tensor) -> torch.Tensor:
    """平均秩（并列取平均），用于 Spearman。"""
    order = torch.argsort(x)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(len(x), dtype=torch.float32)
    return ranks


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra, rb = _rank(a), _rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float((ra.norm() * rb.norm()).clamp(min=1e-24))
    return float((ra * rb).sum()) / den


def _load(arc: pathlib.Path, dev: str):
    d = json.loads(arc.read_text(encoding="utf-8"))
    body = d.get("body") or {}
    if not body.get("archived"):
        raise SystemExit(f"{arc.name} 没有机体")
    deg = int(body["deg"])
    net = (
        torch.tensor(body["w_in"], dtype=torch.float32).reshape(V, N).to(dev),
        torch.tensor(body["pre"], dtype=torch.long).reshape(N, deg).to(dev),
        torch.tensor(body["wrec"], dtype=torch.float32).reshape(N, deg).to(dev),
        pool_id(dev, 4),
    )
    return d, net


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--t", type=int, default=512)
    ap.add_argument("--record-len", type=int, default=128)
    ap.add_argument("--conc", type=float, default=0.7)
    ap.add_argument("--g-local", type=float, default=0.0)
    ap.add_argument("--g-field", type=float, default=None)
    ap.add_argument("--hetero-tau", type=float, default=0.0, help="膜时间常数异质性（AMEND-11）")
    ap.add_argument("--ref-mode", type=int, default=0, help="1 = 阈值动力学（AMEND-12）")
    ap.add_argument("--thr-gain", type=float, default=0.3)
    ap.add_argument("--thr-decay", type=float, default=0.9)
    ap.add_argument("--dev", type=str, default="cpu")
    a = ap.parse_args()

    d, net = _load(a.arc, a.dev)
    print(
        f"机体 {a.arc.name}｜epochs_lived={d.get('epochs_lived')}"
        f"｜t={a.t}｜record_len={a.record_len}｜gl={a.g_local}"
    )
    kw: dict = {
        "g_local": float(a.g_local),
        "inh_frac": 0.0,
        "hetero_tau": float(a.hetero_tau),
        "ref_mode": int(a.ref_mode),
        "thr_gain": float(a.thr_gain),
        "thr_decay": float(a.thr_decay),
    }
    if a.g_field is not None:
        kw["g_field"] = float(a.g_field)

    fa, fb, fc = [], [], []
    _snaps_all = []
    for fam in range(a.families):
        hist = make_family_hist(fam % 8, 1000 + fam, a.t, 4, a.dev, conc=a.conc)
        _rates, snaps, _ = run_spont(
            0,
            0.5,
            0,
            1.0,
            0.02,
            a.dev,
            4,
            t_hist=a.t,
            t_spont=a.t,
            record_len=a.record_len,
            hist_in=hist,
            net=net,
            **kw,
        )
        s = snaps.float()  # (B, N, T)
        _snaps_all.append(s)
        fa.append(s.mean(dim=(0, 2)))
        fb.append(s[:, :, 0::2].mean(dim=(0, 2)))
        fc.append(s[:, :, 1::2].mean(dim=(0, 2)))

    A = torch.stack(fa)
    Bk = torch.stack(fb)
    Ck = torch.stack(fc)
    D_read = torch.cat(
        [
            Bk / Bk.norm(dim=1, keepdim=True).clamp(min=1e-24),
            Ck / Ck.norm(dim=1, keepdim=True).clamp(min=1e-24),
        ],
        dim=1,
    )
    pop = torch.stack([s.mean(dim=(0, 1)) for s in _snaps_all])  # (F, T)
    x = pop - pop.mean(dim=1, keepdim=True)
    pw = torch.fft.rfft(x, dim=1).abs() ** 2
    fr = torch.fft.rfftfreq(x.shape[1], d=1.0)
    mean_pw = pw.mean(dim=0)
    mean_pw[0] = 0.0  # 去掉 DC
    f_peak = float(fr[int(mean_pw.argmax())])

    # 相位偏好：每族每神经元的 (奇相均值 − 偶相均值)，再算跨族 Spearman 一致性
    prefs = []
    for s_ in _snaps_all:
        prefs.append(s_[:, :, 1::2].mean(dim=(0, 2)) - s_[:, :, 0::2].mean(dim=(0, 2)))
    cors = []
    for i in range(len(prefs)):
        for j in range(i + 1, len(prefs)):
            cors.append(_spearman(prefs[i], prefs[j]))
    cors.sort()
    consist = cors[len(cors) // 2] if cors else float("nan")

    rA = _eff_rank(A)
    rE = _eff_rank(Bk)
    rO = _eff_rank(Ck)
    rD = _eff_rank(D_read)
    print(f"  A 整窗平均     秩 = {rA:.2f}")
    print(f"  B 偶数相       秩 = {rE:.2f}")
    print(f"  C 奇数相       秩 = {rO:.2f}")
    print(f"  D [B|C] 拼接   秩 = {rD:.2f}")
    print(f"  群体发放谱峰 f_peak = {f_peak:.3f}")
    print(f"  跨族相位偏好一致性 C = {consist:.3f}")
    if consist >= 0.8:
        print("  DES-6：相位指派与输入无关 ⇒ 二相锁定是结构性的（应由逐神经元不应期异质来解）")
    elif consist <= 0.3:
        print("  DES-7：相位随输入变 ⇒ 锁定另有来源")
    else:
        print("  DES-8：部分依赖输入（0.3 < C < 0.8）")
    dlt = rD - rA
    print(f"  PH 判定：D − A = {dlt:+.2f} ⇒ ", end="")
    if dlt >= 0.30:
        print("相位伪影（D=1 至少部分来自整窗平均）")
    else:
        print("不是伪影（D=1 是真实的秩塌）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
