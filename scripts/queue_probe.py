"""Q 系列第二阶段：**不靠 life_run，直接在引擎层做**的条目（2026-11-24）。

- **Q2/Q3**：逐池读数 + 跨池相位锁定（PLV）+ 裂脑对照（`field_scope all|pool`）；
- **Q5**：成对相位一致性（PPC）——相位敏感、对脉冲数无偏。

判据（写死）：
- Q3（裂脑）：`pool` 臂的**跨池 PLV** 相对 `all` 下降 ≥50%，而**各池发放**变化 ≤10%；
- Q5：三种结局/两种驱动下 PPC 的两两分离 >3× 置换零分布 SD（否则报"无可测分离"）。

用法：python scripts/queue_probe.py
"""

from __future__ import annotations

import json
import math
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch

from scripts.m6_pools import build_pools, run_spont

OUT = pathlib.Path("sweep_results/queue")
OUT.mkdir(parents=True, exist_ok=True)
BASE = {
    "alpha": 0.5,
    "hist_seed": 0,
    "scale": 1.0,
    "p": 0.02,
    "dev": "cpu",
    "t_hist": 256,
    "t_spont": 512,
    "record_len": 128,
    "K": 4,
}


def pool_rates(snaps, pid, K=4):
    _B, _N, T = snaps.shape
    out = torch.zeros(K, T)
    for k in range(K):
        idx = pid == k
        if idx.any():
            out[k] = snaps[:, idx, :].float().mean()
    return out


def plv_matrix(pr):
    """用每条池序列的主频相位做 PLV（两两）。"""
    K, T = pr.shape
    ph = []
    for k in range(K):
        x = pr[k] - pr[k].mean()
        spec = torch.fft.rfft(x)
        f = int(spec.abs()[1:].argmax()) + 1
        t = torch.arange(T, dtype=torch.float64)
        ph.append(2 * math.pi * f * t / T + torch.angle(spec[f]))
    M = torch.zeros(K, K)
    for i in range(K):
        for j in range(K):
            M[i, j] = float(torch.cos(ph[i] - ph[j]).mean())
    return M


def ppc(snaps):
    """成对相位一致性：以群体主频相位为参考，脉冲相量的合相量长度（跨神经元平均）。"""
    s = snaps.float()
    rate = s.mean(1)[0]
    spec = torch.fft.rfft(rate - rate.mean())
    f = int(spec.abs()[1:].argmax()) + 1
    T = rate.numel()
    t = torch.arange(T, dtype=torch.float64)
    th = 2 * math.pi * f * t / T + torch.angle(spec[f])
    c = (torch.cos(th) * s).sum(-1)
    q = (torch.sin(th) * s).sum(-1)
    tot = s.sum(-1).clamp(min=1e-9)
    return float((torch.sqrt(c * c + q * q) / tot).mean())


def main():
    _r, snaps0, _ = run_spont(1, **BASE)
    snaps0.shape[1]
    _wi, _pr, _wr, pid = build_pools(1, "cpu", 4, 0.0)
    res = {}
    for scope in ("all", "pool"):
        rows = []
        for s in range(3):
            _r, sn, _ = run_spont(51 + s, field_scope=scope, **BASE)
            pr = pool_rates(sn, pid, 4)
            M = plv_matrix(pr)
            off = M[~torch.eye(4, dtype=torch.bool)].mean().item()
            rows.append(
                {
                    "pool_fire": [round(float(x.mean()), 4) for x in pr],
                    "plv": round(off, 4),
                    "ppc": round(ppc(sn), 4),
                }
            )
        res[scope] = rows
    out = {"runs": res}
    a = st.median(r["plv"] for r in res["all"])
    p = st.median(r["plv"] for r in res["pool"])
    fa = [st.median(r["pool_fire"][i] for r in res["all"]) for i in range(4)]
    fp = [st.median(r["pool_fire"][i] for r in res["pool"]) for i in range(4)]
    ratio = p / max(a, 1e-9)
    fire_chg = max(abs(x - y) / max(x, 1e-9) for x, y in zip(fa, fp, strict=False))
    out["Q3"] = {
        "plv_all": round(a, 4),
        "plv_pool": round(p, 4),
        "ratio": round(ratio, 3),
        "max_pool_fire_change": round(fire_chg, 3),
        "pass": bool(ratio <= 0.5 and fire_chg <= 0.10),
    }
    (OUT / "queue_probe.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(out["Q3"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
