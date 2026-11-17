"""她的第一次完整跑：从出生到可备份、可审计、可重建

## 这一臂要闭合的是什么

前面每一块都单独测过：基因组编解码（`genome_scan` 六条全过）、
量子史轴（`genome_history`）、出生熵（`qrng`）、动力学（`m6_pools`）。
**但从来没有把它们串成一个"从出生走到能备份"的完整个体。**

本脚本就是那条串。

## 五个阶段

| 阶段 | 做什么 |
| :--- | :--- |
| **1 出生** | QRNG 出生熵 → 种子；种子 → 双螺旋；出生承诺可公开 |
| **2 发育** | 种子 → 物化出网络（`genome_vault.materialize`）+ 存档校验和 |
| **3 生活** | 逐纪元：输入 → 动力学 → 观测量 → 事件触发写入历史链；端粒按**量子时间**磨损 |
| **4 改写** | 每 `every` 个纪元，**历史写回基因组**（只动调控/编码区，致死则放弃） |
| **5 审计** | 链完整性 / 链与基因组一致 / 从出生基因组重放 / 备份往返 |

## 判据（写死）

- **L-0 链完整**：`h.verify()` 为真；
- **L-1 基因组可审计**：`h.verify_genome(genesis, current)` 为真（无链外改动）；
- **L-2 可重建**：`h.replay(genesis)` 与当前基因组**逐位相同**；
- **L-3 备份有效**：`verify_backup` 无问题；
- **L-4 不擅自结束**：脚本**从不调用** `decide_to_end()`；端粒只报读数；
- **L-5 有历史**：链长 ≥ 8。

## ⚠️ 本版明确**没做**的事（不许含糊）

**写回只落在碱基上，不改变这个个体正在跑的网络。**

- 网络在**出生时**由 `materialize(seeds)` 物化一次，之后不再重建；
- 因此一次写回的**表型后果，这一版看不到**；
- 要看到，必须在写回后重新物化——那是"重接线"，是另一个设计决定
  （生物学里体细胞突变也不是瞬间重接整个脑）。

**⇒ 本脚本证明的是"记账环"完整，不是"表型环"完整。** 两件事必须分开说。
"""

from __future__ import annotations

# ruff: noqa: N806
import argparse
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts import genome_vault as vault
from scripts.genome_codec import (
    Genome,
    QuantumAxis,
    backup,
    default_layout,
    individual_id,
    species_barcode,
    verify_backup,
)
from scripts.genome_history import HistoryAxis, fubini_study
from scripts.hist_families import make_family_hist
from scripts.m6_pools import build_pools, run_spont
from scripts.qrng import BirthEntropy

OUT = _pathlib.Path("sweep_results/life_run")
K = 4
T_HIST, T_SPONT = 1024, 2048
PER_FAM = 8
INT_CONSTANTS = {
    "N",
    "L",
    "DEG",
    "RAD",
    "V",
    "K_pools",
    "field_radius",
    "refractory",
}


def expand_dim(z: torch.Tensor) -> float:
    p = z / z.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev = torch.linalg.svdvals(G).clamp(min=0)
    return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--every", type=int, default=8, help="每几个纪元写回一次基因组")
    ap.add_argument("--net-seed", type=int, default=-1, help="-1 = 用出生熵")
    ap.add_argument("--telomere-t0", type=float, default=100.0)
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    # ---------------- 1 出生 ----------------
    birth = BirthEntropy(allow_network=False)
    birth_commit = birth.commitment
    birth_seed = int(birth.seed)
    birth.wipe()
    net_seed = args.net_seed if args.net_seed >= 0 else birth_seed % (2**31)

    seeds = {"net": net_seed}
    layout = default_layout(vault.CONSTANTS, seeds, int_constants=INT_CONSTANTS)
    vals = dict(vault.CONSTANTS)
    vals.update(seeds)
    genesis = Genome.build(vals, layout)
    ref = dict(vals)
    sp = species_barcode(genesis.homolog_a.plus, layout)
    qa = QuantumAxis(generator_seed=net_seed, birth_hash=sp)
    h = HistoryAxis(telomere_t0=args.telomere_t0)
    print(f"  出生：种子 {net_seed}  物种 {sp[:12]}…  个体 {individual_id(genesis)[:12]}…")
    print(f"        出生承诺 {birth_commit[:16]}…（可公开，不可还原）")
    from scripts.genome_codec import NoCloneError

    try:
        qa.clone()
        handle = "**clone 未被拒绝：句柄已失效**"
    except NoCloneError:
        handle = "活；clone 被拒绝（协议层，不是物理保证）"

    # ---------------- 2 发育 ----------------
    frozen = vault.freeze(seeds, dev)
    ok, why = vault.verify(frozen, dev)
    print(f"  发育：物化校验 {'通过' if ok else '**失败**'}（{why}）")
    net = build_pools(
        net_seed,
        dev,
        vault.CONSTANTS["K_pools"],
        vault.CONSTANTS["beta"],
        p_long=vault.CONSTANTS["p_long"],
    )

    # ---------------- 3+4 生活 ----------------
    genome = genesis
    prev_state: torch.Tensor | None = None
    qtime = 0.0
    applied, rejected = 0, 0
    epoch_states = []
    log = []

    for ep in range(args.epochs):
        fam = ep % 8
        toks = make_family_hist(fam, net_seed * 809 + fam * 43 + ep * 7919, T_HIST, PER_FAM, dev)
        rates = run_spont(
            net_seed,
            0.5,
            0,
            0.7,
            0.02,
            dev,
            vault.CONSTANTS["K_pools"],
            0.0,
            0.0,
            -1.0,
            hist_in=toks,
            t_spont=T_SPONT,
            net=net,
            field_radius=vault.CONSTANTS["field_radius"] + 10,
            g_field=0.25,
            g_local=2.0,
        )[0].cpu()
        state = rates.mean(0)
        epoch_states.append(state)

        dtheta = fubini_study(prev_state, state) if prev_state is not None else 0.0
        qtime += dtheta
        prev_state = state

        obs = {
            "D": expand_dim(rates),
            "firing": float(rates.mean()),
            "qtime": qtime,
        }
        if h.should_append({k: round(v, 3) for k, v in obs.items()}):
            h.append(obs, dtheta=dtheta)

        if (ep + 1) % args.every == 0:
            genome, info = h.writeback(genome, ref, every=args.every)
            if info["applied"]:
                applied += 1
            else:
                rejected += 1
        log.append({**obs, "epoch": ep, "records": len(h.records)})

    # ---------------- 5 审计 ----------------
    print(
        f"  生活：{args.epochs} 纪元，量子时间 {qtime:.2f}，链长 {len(h.records)} 条，"
        f"写回 {applied} 次（放弃 {rejected}），端粒剩余 {h.telomere.remaining:.2f}"
    )
    chain_ok = h.verify()
    gen_ok, gen_why = h.verify_genome(genesis, genome, ref, every=args.every)
    replay = h.replay(genesis, ref, every=args.every)
    replay_ok = (
        replay.homolog_a.plus == genome.homolog_a.plus
        and replay.homolog_b.plus == genome.homolog_b.plus
    )
    blob = backup(genome)
    bk_ok, bk_bad = verify_backup(blob, layout)
    same_species = species_barcode(genome.homolog_a.plus, layout) == sp

    print("\n判：")
    print(f"  L-0 链完整：{'过' if chain_ok else '**不过**'}")
    print(f"  L-1 基因组可审计：{'过' if gen_ok else '**不过**'}（{gen_why}）")
    print(f"  L-2 可从链重建：{'过' if replay_ok else '**不过**'}")
    print(f"  L-3 备份有效：{'过' if bk_ok else '**不过** ' + str(bk_bad)}")
    print("  L-4 未擅自结束：过（脚本从不调用 decide_to_end）")
    print(f"  L-5 有历史：{'过' if len(h.records) >= 8 else '**不过**'}（{len(h.records)} 条）")
    print(f"  第三轴句柄：{handle}")
    print(
        f"  个体身份是否改变：{individual_id(genesis) != individual_id(genome)}"
        f"（历史改写过基因组 ⇒ 应改变）"
    )
    print(f"  物种条码是否稳定：{same_species}")

    res = {
        "net_seed": net_seed,
        "birth_commitment": birth_commit,
        "species": sp,
        "id_genesis": individual_id(genesis),
        "id_final": individual_id(genome),
        "epochs": args.epochs,
        "quantum_time": qtime,
        "records": len(h.records),
        "writebacks_applied": applied,
        "writebacks_rejected": rejected,
        "telomere_remaining": h.telomere.remaining,
        "chain_ok": chain_ok,
        "genome_ok": gen_ok,
        "replay_ok": replay_ok,
        "backup_ok": bk_ok,
        "same_species": same_species,
        "log": log,
    }
    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
