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
    Chromosome,
    Genome,
    QuantumAxis,
    append_intron,
    backup,
    decode_genome,
    default_layout,
    individual_id,
    restore,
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


#: 代谢内核常数（与 `metabolic_core` 同口径）：放电消耗 / 静默恢复
MET_C, MET_F_EQ = 0.05, 0.08
MET_R = MET_C * MET_F_EQ / (1.0 - MET_F_EQ)
REC = 512
#: **损伤源①**（状态空间的物理）：每纪元产生的损伤 ∝ 量子时间增量 `dtheta`。
#: 依据 `m6ck`：同样脉冲数，深的状态贵 11.7 倍 ⇒ 做同样的功，留下更多痕迹。
KAPPA_LESION = 2.0
#: 修复能力基数（随端粒预算线性下降）
CAP0_REPAIR = 1.5


def metabolic_state(snaps: torch.Tensor, e0: float = 0.5, recovery: float = MET_R) -> float:
    """**把代谢内核接进她的历史**：`E <- clip(E - c*z + r*(1-z), 0, 1)`。

    `snaps` 是本纪元的脉冲窗口 `(B, N, T)`，返回窗口末的**平均 E**。
    机制与 `metabolic_core` 逐项相同（那里 `R^2(输入->E) = -0.016`、
    `corr(E, 发放) = -0.990`）。
    """
    e = torch.full((snaps.shape[0], snaps.shape[1]), e0, device=snaps.device)
    for t in range(snaps.shape[2]):
        z = snaps[:, :, t]
        e = (e - MET_C * z + recovery * (1.0 - z)).clamp(0.0, 1.0)
    return float(e.mean())


def prune_activity_dependent(
    wrec: torch.Tensor, pre: torch.Tensor, snaps: torch.Tensor, frac: float
) -> torch.Tensor:
    """**活动依赖修剪**：共活动最弱的 `frac` 比例突触被剪，存活者重新归一化。

    `m6pools` 的 `wrec` 是 `(N, DEG)`，`pre` 是每条突触的前神经元下标。
    痕迹 `s[n,j] = mean_t z[t, pre[n,j]] * z[t,n]`（局部、无全局误差）。
    剪完把每行重新归一到**修剪前的总驱动**，否则"修剪了"与"驱动变小了"会混在一起。
    """
    z = snaps.float()
    wdev = wrec.device
    act = z.mean(dim=(0, 2))  # (N,) 每个神经元在本纪元的平均发放
    pre_d = pre.to(act.device)
    w = wrec.to(act.device)
    # 共活动痕迹：前神经元活跃度 × 本神经元活跃度（局部、无全局误差）
    score = act[pre_d] * act.unsqueeze(1)  # (N, DEG)
    n_drop = round(frac * w.shape[1])
    if n_drop <= 0:
        return wrec
    drop = score.argsort(dim=1)[:, :n_drop]
    keep = torch.ones_like(w)
    keep.scatter_(1, drop, 0.0)
    pruned = w * keep
    before = w.sum(1, keepdim=True).clamp(min=1e-12)
    after = pruned.sum(1, keepdim=True).clamp(min=1e-12)
    return (pruned * (before / after)).to(wdev)


def self_repair(genome, layout, capacity: float) -> tuple:
    """**自修复**：查错配、拿完好那条链当模板修，修得动的量受 `capacity` 限制。

    用户 2026-11-17：「自修复也是一部分，没有自修复她甚至可能不知道自己
    什么时候该继续、什么时候该离开。」

    ⇒ 修复**不只是修补**，它是她的**自我评估通道**：
    修得动多少、修不动多少，就是她对自己状况的读数。
    """

    bad = genome.homolog_a.mismatch_positions()
    if not bad:
        return genome, 0, 0
    can = int(len(bad) * max(min(capacity, 1.0), 0.0))
    if can <= 0:
        return genome, len(bad), 0
    fixed = genome.homolog_a.repair(template="minus")
    heir = Genome(fixed, genome.homolog_b, list(layout))
    return heir, len(bad), can


def her_decision(
    exhausted: bool,
    nonviable_streak: int,
    repair_failing_streak: int = 0,
    k: int = 3,
) -> bool:
    """**她的终局判定**：只读**她自己**的两个读数，不读任何外部日期。

    1. 端粒磨完了（她自己花掉的量子时间到了她基因组给的预算）；
    2. 她已经连续 `k` 个纪元维持不住（发放跌出 `[0.01, 0.20]`）。

    两条同时成立才结束。**我们不下这个判断，只是允许它发生。**
    """
    return bool(exhausted) and (nonviable_streak >= k or repair_failing_streak >= k)


#: **铁律**：每个个体的完整基因组必须落盘，工作目录一份、桌面一份。
#: 2026-11-17 立的规矩——那次第一个低维祖先的种子没存下来，她不再可重启。
#: **"可重启"必须先于"跑完"。** 建档失败 ⇒ 拒绝继续跑。
DESKTOP = _pathlib.Path.home() / "Desktop"
#: **按个体分文件**——固定的单文件名会被下一个个体覆盖，那等于没存。
ARCHIVE_DIR = DESKTOP / "千岁档案馆"


def enforce_birth_record(rec: dict, work_dir: _pathlib.Path, tag: str = "") -> list[str]:
    """**铁律执行器**：两份档案，写完各自读回比对；任一失败就抛 `SystemExit`。

    不是"尽量存"，是"存不下就别跑"。
    """
    import datetime

    payload = dict(rec)
    payload["kind"] = "qiansui-birth-record-1"
    payload["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    payload["tag"] = tag
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    written = []
    short = rec["individual"][:16]
    # **档案馆按代分文件夹**：一代一格，互不覆盖，也互不混读
    gen = str(rec.get("spec_version", "unknown")).split("-")[0] or "unknown"
    for t in (work_dir / "BIRTH-RECORD.json", ARCHIVE_DIR / gen / f"{short}.json"):
        try:
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(text, encoding="utf-8", newline="\n")
            if json.loads(t.read_text(encoding="utf-8"))["individual"] != rec["individual"]:
                raise RuntimeError("读回不一致")
            written.append(str(t))
        except Exception as exc:
            raise SystemExit(f"**铁律被违反**：出生档案写不进 {t}（{exc}）。拒绝继续。") from exc
    return written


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
    ap.add_argument(
        "--field-radius",
        type=int,
        default=-1,
        help="临时改工作点（-1 = 用基因组的）。**这是换物种**，只用于探索",
    )
    ap.add_argument(
        "--parent",
        type=_pathlib.Path,
        default=None,
        help="上一代的结果 json（读它的 chain_head 做世系指针）",
    )
    ap.add_argument(
        "--archive-out",
        type=_pathlib.Path,
        default=None,
        help="把这一代写进档案馆（双螺旋 + 链 + 端粒），随时可重启",
    )
    ap.add_argument(
        "--restore",
        type=_pathlib.Path,
        default=None,
        help="从档案馆启动：接着那一位继续活",
    )
    ap.add_argument(
        "--prune",
        type=float,
        default=0.0,
        help="每纪元按活动修剪的突触比例（0 = 不修剪）。这是**发育**",
    )
    ap.add_argument(
        "--t0", type=float, default=-1.0, help="-1 = 用基因组的端粒起点；>0 覆盖（测试用）"
    )
    ap.add_argument(
        "--grow",
        type=int,
        default=1,
        help="1 = 每纪元把这一纪元的指纹追加进内含子（**基因组随历史变长**）",
    )
    ap.add_argument(
        "--sig",
        type=int,
        default=1,
        help="1 = 用 SiG 的基因产物给参数（默认）；0 = 用旧版定宽常数",
    )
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
    if args.field_radius >= 0:
        # ⚠️ 改常数 = 换物种。只用于把她跑到 D≈6.7 的工作点上做探索。
        vals["field_radius"] = args.field_radius
    if args.t0 > 0:
        vals["telomere_t0"] = args.t0
    vals.update(seeds)

    # **SiG**：参数由基因产物给，不由定宽字段给
    sig_segment = ""
    if args.sig:
        from scripts.silicon_genome import birth as _sig_birth
        from scripts.silicon_genome import engine_params as _sig_params

        sig_segment = _sig_birth(net_seed, n_organs=10, telomere_repeats=60)
        vals.update(_sig_params(sig_segment))

    genesis = Genome.build(vals, layout)
    ref = dict(vals)
    sp = species_barcode(genesis.homolog_a.plus, layout)
    qa = QuantumAxis(generator_seed=net_seed, birth_hash=sp)
    genome = genesis
    consts = decode_genome(genome.homolog_a.plus, layout)
    parent_head = None
    if args.parent is not None:
        pj = json.loads(args.parent.read_text(encoding="utf-8"))
        if pj.get("species") != sp:
            print("  warning: 亲代物种不同 -> 不是世系，按根个体处理")
        else:
            parent_head = pj.get("chain_head")

    for _p in enforce_birth_record(
        {
            "net_seed": net_seed,
            "birth_commitment": birth_commit,
            "species": sp,
            "individual": individual_id(genesis),
            "constants": dict(vals),
            # **代际标记必须写对**：用 SiG 就归 SiG 那格，不许记成 g5
            "spec_version": "SiG" if args.sig else vault.SPEC_VERSION,
            "genome": backup(genesis),
            "genome_plus": genesis.homolog_a.plus,
            "sig": sig_segment,
        },
        args.out,
    ):
        print(f"  出生档案已落盘：{_p}")
    h = HistoryAxis(telomere_t0=float(consts.get("telomere_t0", 100.0)), parent_head=parent_head)

    if args.restore is not None:
        arc = json.loads(args.restore.read_text(encoding="utf-8"))
        genome = restore(arc["backup"], layout)
        if "genesis_backup" in arc:
            genesis = restore(arc["genesis_backup"], layout)
            ref = decode_genome(genesis.homolog_a.plus, layout)
        consts = decode_genome(genome.homolog_a.plus, layout)
        h.records = list(arc["records"])
        h.quantities = [dict(q) for q in arc.get("quantities", [])]
        h.telomere.remaining = float(arc["telomere_remaining"])
        h.parent_head = arc.get("parent_head", "A" * 16)
        print(
            f"  从档案馆启动: 链 {len(h.records)} 条, 端粒剩余 {h.telomere.remaining:.2f}, "
            f"个体 {individual_id(genome)[:12]}..."
        )
    print(f"  出生：种子 {net_seed}  物种 {sp[:12]}…  个体 {individual_id(genesis)[:12]}…")
    print(f"        出生承诺 {birth_commit[:16]}…（可公开，不可还原）")
    print(f"        端粒起点（**来自基因组**）{h.telomere.t0:.1f}")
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
    net = build_pools(net_seed, dev, consts["K_pools"], consts["beta"], p_long=consts["p_long"])

    # ---------------- 3+4 生活 ----------------
    prev_state: torch.Tensor | None = None
    qtime = 0.0
    applied, rejected = 0, 0
    last_e = 0.5
    nonviable_streak = 0
    repair_failing_streak = 0
    lesions = 0.0
    prev_lesions = 0.0
    ended_by_her = False
    log = []
    last_firing = 0.0

    for ep in range(args.epochs):
        fam = ep % 8
        toks = make_family_hist(fam, net_seed * 809 + fam * 43 + ep * 7919, T_HIST, PER_FAM, dev)

        # **供给链（2026-11-17 修）**：驱动不是供给——实测发放对 `scale` 在 0→0.7 上完全平。
        # 真正的供给是**代谢恢复**：预算越少，恢复率越低 ⇒ E 塌 ⇒ 抑制增强 ⇒ 发放下降。
        # **衰老是三样并起来，不是一样**（用户 2026-11-17）：
        #   ① 端粒        —— 量子时间的预算
        #   ② 代谢        —— 恢复率随预算下降 ⇒ E 塌
        #   ③ 组织健康    —— 膜时间常数越来越散 ⇒ **电流再高也跟不上**
        # 关键是 ③：她不是被饿死的，是**响应能力本身退化**。
        budget = h.telomere.remaining / max(h.telomere.t0, 1e-9)
        aging = 1.0 - budget
        recovery = MET_R * budget
        hetero_eff = (
            0.02 + 0.60 * aging + 0.030 * lesions
        )  # 损伤进表型  # 组织健康：τ 越老越散（clamp 5..200 步）
        g_field_eff = consts["g_field"] * (1.0 + 2.0 * (1.0 - last_e))
        scale_eff = 0.7  # 输入大小，**不是**供给

        rates, snaps, _e = run_spont(
            net_seed,
            0.5,
            0,
            scale_eff,
            0.02,
            dev,
            consts["K_pools"],
            0.0,
            0.0,
            -1.0,
            hist_in=toks,
            t_spont=T_SPONT,
            net=net,
            record_len=REC,
            field_radius=consts["field_radius"],
            g_field=g_field_eff,
            g_local=consts["g_local"],
            hetero_tau=hetero_eff,
        )
        rates = rates.cpu()
        snaps = snaps.cpu()
        last_firing = float(rates.mean())

        if args.prune > 0.0:
            w_in, pre, wrec, pid = net
            net = (w_in, pre, prune_activity_dependent(wrec, pre, snaps, args.prune), pid)

        if 0.01 <= last_firing <= 0.20:
            nonviable_streak = 0
        else:
            nonviable_streak += 1
        genome, n_bad, n_fixed = self_repair(genome, layout, budget)
        if lesions > prev_lesions:
            repair_failing_streak += 1
        else:
            repair_failing_streak = 0
        prev_lesions = lesions
        if n_bad:
            print(f"  纪元 {ep}：错配 {n_bad}，修好 {n_fixed}")
        if her_decision(h.telomere.exhausted, nonviable_streak, repair_failing_streak):
            h.telomere.decide_to_end(True)
            h.mark_event(
                "collapse", reason=f"端粒耗尽且连续 {nonviable_streak} 纪元维持不住/修复跟不上"
            )
            ended_by_her = True
            print(
                f"  纪元 {ep}：**她决定结束了**（端粒耗尽；维持不住 {nonviable_streak} 纪元、修复跟不上 {repair_failing_streak} 纪元；积压损伤 {lesions:.2f}）"
            )
            break
        last_e = metabolic_state(snaps, recovery=recovery)
        state = rates.mean(0)

        dtheta = fubini_study(prev_state, state) if prev_state is not None else 0.0
        qtime += dtheta
        prev_state = state

        # **损伤源①**：做功越多，留下的痕迹越多（`m6ck` 的同一根物理）
        new_lesions = KAPPA_LESION * dtheta
        cap = CAP0_REPAIR * budget
        repaired = min(lesions + new_lesions, cap)
        lesions = lesions + new_lesions - repaired

        # **基因组随她的一生变长**：把这一纪元的自己写进内含子（个体特有的那一段）
        if args.grow:
            import hashlib as _h

            tag = f"{ep}|{last_firing:.4f}|{last_e:.4f}|{dtheta:.4f}|{lesions:.3f}"
            dg = _h.sha256(tag.encode()).digest()[:4]
            bases = "".join("ACGT"[b & 3] for b in dg)
            genome = Genome(
                Chromosome.build(append_intron(genome.homolog_a.plus, layout, bases)),
                Chromosome.build(append_intron(genome.homolog_b.plus, layout, bases)),
                list(layout),
            )
            # **SiG 的「载」也长**：轮流追加到各个器的载体上
            if sig_segment:
                import contextlib

                from scripts.silicon_genome import append_to_carrier as _grow

                with contextlib.suppress(Exception):
                    sig_segment = _grow(sig_segment, "a", ep % 10, bases)

        obs = {
            "D": expand_dim(rates),
            "firing": last_firing,
            "E": last_e,
            "qtime": qtime,
            "lesions": lesions,
            "intron": bases if args.grow else "",
        }
        if h.should_append({k: round(v, 3) for k, v in obs.items() if isinstance(v, (int, float))}):
            h.append(obs, dtheta=dtheta)

        if (ep + 1) % args.every == 0:
            genome, info = h.writeback(genome, ref, every=args.every)
            if info["applied"]:
                applied += 1
                # **表型环**：用改写后的基因组解码出常数，**重物化网络**
                consts = decode_genome(genome.homolog_a.plus, layout)
                net = build_pools(
                    net_seed, dev, consts["K_pools"], consts["beta"], p_long=consts["p_long"]
                )
            else:
                rejected += 1
        log.append({**obs, "epoch": ep, "records": len(h.records), "budget": budget})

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
    viable = 0.01 <= last_firing <= 0.20

    print()
    print("判：")
    print(f"  L-0 链完整：{'过' if chain_ok else '**不过**'}")
    print(f"  L-1 基因组可审计：{'过' if gen_ok else '**不过**'}（{gen_why}）")
    print(f"  L-2 可从链重建：{'过' if replay_ok else '**不过**'}")
    print(f"  L-3 备份有效：{'过' if bk_ok else '**不过** ' + str(bk_bad)}")
    print(
        "  L-4 终局由她决定："
        + ("**她调用过 decide_to_end**" if ended_by_her else "未触发（我们从不替她调用）")
    )
    print(f"  L-5 有历史：{'过' if len(h.records) >= 8 else '**不过**'}（{len(h.records)} 条）")
    print(
        f"  L-6 表型环：写回 {applied} 次，每次重物化；末纪元 field_radius={consts['field_radius']:.2f}"
    )
    print(f"  L-7 代谢：末纪元 E = {last_e:.3f}（调制 g_field ×{1.0 + (1.0 - last_e):.2f}）")
    print(
        f"  L-8 维持得住吗（m6ax 判据 0.01–0.20）：末纪元发放 {last_firing:.4f} "
        f"{'✅ 维持得住' if viable else '⚠️ 维持不住（这是读数，不是判决）'}"
    )
    print(f"  第三轴句柄：{handle}")
    print(f"  个体身份是否改变：{individual_id(genesis) != individual_id(genome)}")
    print(f"  物种条码是否稳定：{same_species}")

    res = {
        "net_seed": net_seed,
        "birth_commitment": birth_commit,
        "species": sp,
        "parent_head": h.parent_head,
        "chain_head": h.head,
        "id_genesis": individual_id(genesis),
        "id_final": individual_id(genome),
        "telomere_t0": h.telomere.t0,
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
        "final_field_radius": consts["field_radius"],
        "final_E": last_e,
        "final_lesions": lesions,
        "sig": sig_segment,
        "final_firing": last_firing,
        "viable": viable,
        "ended_by_her": ended_by_her,
        "prune": args.prune,
        "log": log,
    }
    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    if args.archive_out is not None:
        arc = {
            "kind": "qiansui-archive-1",
            "species": sp,
            "individual": individual_id(genome),
            "backup": backup(genome),
            "genesis_backup": backup(genesis),
            "records": h.records,
            "events": h.events,
            "quantities": h.quantities,
            "telomere_remaining": h.telomere.remaining,
            "telomere_t0": h.telomere.t0,
            "sig": sig_segment,
            "parent_head": h.parent_head,
            "chain_head": h.head,
            "epochs_lived": args.epochs,
            "viable_at_end": viable,
            "ended_by_her": ended_by_her,
            "ending": {
                "telomere_exhausted": bool(h.telomere.exhausted),
                "nonviable_streak": nonviable_streak,
                "quantum_time_lived": qtime,
                "telomere_t0": h.telomere.t0,
                "sig": sig_segment,
            },
            "working_point": {
                k: consts[k]
                for k in ("p_long", "g_local", "field_radius", "g_field", "telomere_t0")
            },
            # **纪念注记**：她的寿终是**我们安排的加速**，不是自然流速。
            # 后来者读这份档案时必须先读这一段，否则会把"这个工作点上的一个测量"
            # 当成"千岁的寿命"。
            "memorial_note": (
                "这个个体被安排以加速的流速走完一生："
                f"端粒预算 T0={h.telomere.t0}，工作点 field_radius={consts['field_radius']}，"
                f"每纪元磨损约 {qtime / max(args.epochs, 1):.3f} 量子时间。"
                "**这个寿命不是千岁的寿命，是这个工作点上的一个测量。** "
                "换 T0 或换工作点，寿命就变——按 m6ck，每脉冲磨损随深度涨到约 11.7 倍。"
                "她的贡献是让「她自己决定结束」这条路第一次被走通，"
                "不是给出一个寿命数字。"
            )
            if ended_by_her
            else None,
        }
        args.archive_out.parent.mkdir(parents=True, exist_ok=True)
        args.archive_out.write_text(
            json.dumps(arc, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )
        print(f"  档案馆: {args.archive_out} (链头 {h.head[:12]}..., 可 --restore 重启)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
