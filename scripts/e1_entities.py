"""E-1 探针：**实体需要竞争吗？**（H-21 / design-entities-oscillation.md）

同一基因组、同一输入，只改两件：
- `K`（池数 = 实体数）；
- 池间**相互抑制** `pool_cross` 与**各自疲劳** `pool_fat`（引擎新参数，默认 0）。

读四个数：
1. **主导切换率**（每步哪个池最强、多久换一次）；
2. **主导驻留**（平均连续步数）；
3. **群体的谱峰**（f=0.5 是 Nyquist 不应期交替；实体竞争应给出别的频率）；
4. **池间相关**（负相关 = 竞争；正相关 = 一起动）。

判据见 `research/sel/design-entities-oscillation.md` 的 E1-1..E1-3（先写死，后跑）。
**本探针只出数，不判决。**

用法：
    python scripts/e1_entities.py --net-seed 31 --arms base,entities,strong
"""

from __future__ import annotations

import argparse
import sys

import torch

sys.path.insert(0, ".")

from scripts.hist_families import make_family_hist
from scripts.life_run import (
    NET_STRIDE,
    PER_FAM,
    REC,
    T_HIST,
    clamp_p_long,
    cloud_bc,
    expand_dim,
)
from scripts.m6_pools import build_pools, run_spont
from scripts.silicon_genome import birth, engine_params_regulated, express


def _params(seg):
    if len(express(seg)) >= 106:
        return engine_params_regulated(seg)
    from scripts.silicon_genome import engine_params

    return engine_params(seg)


def _run(
    dev, net_seed, n_ent, cross, fat, pool_rho, fr, gf, gl, ht, ip, ft, pp, toks, plong, own=0.0
):
    net = build_pools(net_seed, dev, n_ent, 0.0, p_long=clamp_p_long(plong))
    out = run_spont(
        net_seed,
        0.5,
        0,
        0.7,
        pp,
        dev,
        n_ent,
        0.0,
        0.0,
        -1.0,
        hist_in=toks,
        net=net,
        record_len=REC,
        field_radius=fr,
        g_field=gf,
        g_local=gl,
        hetero_tau=ht,
        i_pace=ip,
        f_target=ft,
        pool_cross=cross,
        pool_fat=fat,
        pool_fat_rho=pool_rho,
        pool_own=own,
    )
    rates, snaps = out[0], out[1]  # (B,N), (B,N,T)
    pid = net[3]
    tlen = snaps.shape[2]
    series = torch.stack([snaps[:, pid == k].mean(1) for k in range(n_ent)], dim=-1)  # (B,T,K)
    dom = series.argmax(-1)  # (B,T)
    switches = (dom[:, 1:] != dom[:, :-1]).float().mean(1)
    # 平均驻留：连续同主导的游程长度
    dwell = []
    for b in range(dom.shape[0]):
        runs, cur = [], 1
        for t in range(1, tlen):
            if dom[b, t] == dom[b, t - 1]:
                cur += 1
            else:
                runs.append(cur)
                cur = 1
        runs.append(cur)
        dwell.append(sum(runs) / len(runs))
    pop = snaps.mean(1)  # (B,T)
    x = pop - pop.mean(1, keepdim=True)
    spec = torch.fft.rfft(x, dim=1).abs() ** 2
    spec = spec[:, 1:].mean(0)
    f_peak = float(torch.argmax(spec) + 1) / tlen
    if n_ent > 1:
        ss = series.mean(0)  # (T,K)
        ss = ss - ss.mean(0, keepdim=True)
        sd = ss.std(0) + 1e-9
        cc = (ss / sd).T @ (ss / sd) / tlen
        off = cc[~torch.eye(n_ent, dtype=torch.bool, device=cc.device)].mean()
        pool_corr = float(off)
    else:
        pool_corr = float("nan")
    return {
        "firing": float(rates.mean()),
        "D": float(expand_dim(rates)),
        "multi": int(cloud_bc(snaps)[0]),
        "f_peak": f_peak,
        "switch_rate": float(switches.mean()),
        "dwell": float(sum(dwell) / len(dwell)),
        "pool_corr": pool_corr,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net-seed", type=int, default=31)
    ap.add_argument("--arms", default="base,entities,strong")
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--ent", default="")  # 形如 "0.2/0.9,0.5/0.99"：cross/fat 的因子 × rho
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seg = birth(args.net_seed, n_organs=123, telomere_repeats=60)
    p = _params(seg)
    fr = int(p.get("field_radius", 8))
    gf = float(p.get("g_field", 1.0))
    gl = float(p.get("g_local", 0.0))
    ht = float(p.get("hetero_tau", 0.0))
    ip = float(p.get("i_pace", 0.5))
    ft = float(p.get("f_target", 0.08))
    pp = float(p.get("p_pace", 0.02))
    plong = float(p.get("p_long", 0.0))
    toks = make_family_hist(0, args.net_seed * NET_STRIDE, T_HIST, PER_FAM, dev)
    print(
        f"种子 {args.net_seed} · 设备 {dev} · field_radius={fr} g_field={gf:.3f} g_local={gl:.3f}"
    )
    print(
        f"{'臂':<10}{'K':>2}{'cross':>7}{'fat':>6}{'firing':>9}{'D':>7}{'multi':>6}"
        f"{'f_peak':>8}{'switch':>8}{'dwell':>7}{'pool_corr':>10}"
    )
    for arm in args.arms.split(","):
        arm = arm.strip()
        if arm == "base":
            n_ent, cross, fat = 1, 0.0, 0.0
        elif arm == "k4":
            n_ent, cross, fat = 4, 0.0, 0.0
        elif arm == "entities":
            n_ent, cross, fat = 4, 0.5, 0.5
        elif arm == "strong":
            n_ent, cross, fat = 4, 1.5, 1.5
        elif arm.startswith("own:"):
            # `own:<own>/<cross>/<rho>`
            _o, _c, _rho = arm[4:].split("/")
            r = _run(
                dev,
                args.net_seed,
                4,
                float(_c),
                float(_c),
                float(_rho),
                fr,
                gf,
                gl,
                ht,
                ip,
                ft,
                pp,
                toks,
                plong,
                own=float(_o),
            )
            print(
                f"{arm:<16}{4:>2}{float(_c):>7.1f}{float(_c):>6.1f}{r['firing']:>9.4f}{r['D']:>7.2f}"
                f"{r['multi']:>6}{r['f_peak']:>8.3f}{r['switch_rate']:>8.3f}{r['dwell']:>7.2f}"
                f"{r['pool_corr']:>10.3f}"
            )
            continue
        elif arm.startswith("ent:"):
            # `ent:<g>/<rho>`：cross=fat=g，疲劳时间常数 rho
            _g, _rho = arm[4:].split("/")
            n_ent, cross, fat = 4, float(_g), float(_g)
            r = _run(
                dev,
                args.net_seed,
                n_ent,
                cross,
                fat,
                float(_rho),
                fr,
                gf,
                gl,
                ht,
                ip,
                ft,
                pp,
                toks,
                plong,
            )
            print(
                f"{arm:<10}{n_ent:>2}{cross:>7.1f}{fat:>6.1f}{r['firing']:>9.4f}{r['D']:>7.2f}"
                f"{r['multi']:>6}{r['f_peak']:>8.3f}{r['switch_rate']:>8.3f}{r['dwell']:>7.2f}"
                f"{r['pool_corr']:>10.3f}"
            )
            continue
        else:
            raise SystemExit(f"未知臂 {arm}")
        r = _run(
            dev, args.net_seed, n_ent, cross, fat, 0.9, fr, gf, gl, ht, ip, ft, pp, toks, plong
        )
        print(
            f"{arm:<10}{n_ent:>2}{cross:>7.1f}{fat:>6.1f}{r['firing']:>9.4f}{r['D']:>7.2f}"
            f"{r['multi']:>6}{r['f_peak']:>8.3f}{r['switch_rate']:>8.3f}{r['dwell']:>7.2f}"
            f"{r['pool_corr']:>10.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
