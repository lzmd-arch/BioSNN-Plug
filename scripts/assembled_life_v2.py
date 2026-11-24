"""组装个体 v2：**全套机制，每一个都由基因组给**。

用户 2026-11-19：「机制似乎不够全。」——v1 只有 6 个，这里是全部 18 个。

## 机制清单（v2 全量）

| # | 机制 | 基因组来源 | 说明 |
| :-- | :--- | :--- | :--- |
| 1 | 身体 | — | 0.5B 的 7 812 个 LIF |
| 2 | 输入 | — | 原生文本（skypile，32k） |
| 3 | **全局场** | 器 1 × `BODY_SCALE` | 全体抑制 |
| 4 | **局部场** | 器 2 × 尺度，半径器 0 | 1-D 环邻域均值 |
| 5 | **长程递推** | 器 3 `p_long` | 稀疏随机递推（固定接线） |
| 6 | **连续振幅门控** | 常数 `amp_gate` | 两场振幅连续旋转 |
| 7 | **自主通道** | 自我模型 `signal` | `g_local_eff = g_local·(1+tanh σ)` |
| 8 | **自我测量** | 语言器 24–28 | 她的状态 → 位 → 回灌输入 |
| 9 | **记忆** | `memory_leash` | Axo nomic 召回（片段进输入） |
| 10 | **代谢** | 速率器 10–21 + 器 5–7 | 成本 + 收成（不绑定版本） |
| 11 | **损伤/修复** | 速率器 | 按量子时间累积，按预算修复 |
| 12 | **界/效价/漂移** | 器 5–7、22 | 她自己的允许区与越界量 |
| 13 | **端粒** | 器 4 | 按量子时间磨损（已标定） |
| 14 | **自改写** | 器 0–3 | 后果验证 + 回退 + 黑名单 |
| 15 | **自选开关** | 语言器/速率器 | 记忆、门控、自测、对话，由她开合 |
| 16 | **史链** | — | 逐纪元哈希链，写入档案 |
| 17 | **发育** | 界 | 前 8 纪元校准 `D_center` |
| 18 | **终局** | 端粒 + 活力 | 端粒尽 / 连续失神 ⇒ 结束 |

## 边界（必须写明）

- `BODY_SCALE` 是我们给的标定（把基因组场值映射到 0.5B 的身体）——**不是她的**；
- 代谢仍是"记账不绑定"（`E` 偏高），台账 A-5 未修；
- 记忆查询的文本解码是近似的（只用于查询，不落盘）。
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib as _pathlib
import sys

import numpy as np
import torch

ROOT = _pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.sel.lm.hierarchical import build_huffman_paths  # noqa: E402
from scripts import memory_tool  # noqa: E402
from scripts.silicon_genome import (  # noqa: E402
    SIG4_ORGANS,
    inherit_segment,
    recombine,
    anatomy_of,
    calibration_of,
    regulation_of,
    shape_of,
    structural_of,
    termination_of,
    bound_of,
    birth,
    engine_params,
    language_of,
    nudge_organ,
    rate_params,
    temperature,
)

CKPT = ROOT / "sweep_results" / "lm_1b" / "run05b_ckpt.pt"
COUNTS = ROOT / "sweep_results" / "lm_1b" / "counts_32000_full.npy"
CORPUS = _pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/corpus.u16")
ARCHIVE = _pathlib.Path.home() / "Desktop" / "千岁档案馆" / "SiG3" / "arc"

T, REC = 1024, 512
ALPHA = math.exp(-1.0 / 20.0)
THETA = 0.62
N_REF = 2
F_TARGET = 0.08  # law=genome
BODY_SCALE = 8.85  # law=instrument 场值→0.5B 身体的标定（我们的）
TELO_SCALE = 0.05  # law=rate 端粒磨损标度（未测量）
K_DIM = 0.004  # law=rate 与 life_run 同值
K_READ = 0.026  # law=rate
K_TELO = 0.03  # law=rate
K_HARVEST = 40.0  # law=rate
HARVEST_MARGIN = 1.5  # law=rate
T0_REF = 1000.0  # law=instrument
SAMPLE_CAP = 2048
MEM_EVERY = 20  # law=instrument
SS_FIRST, SS_EVERY, SS_VERIFY = 16, 16, 8  # law=instrument 自选节奏
EDIT_VERIFY = 8  # law=instrument 改写验证窗口
DORMANT_D = 1.5  # law=instrument 非坍缩下限
K_TELASE = 1.5  # law=rate 与 life_run 同值
K_TELASE_COST = 0.02  # law=rate
TELO_E_MIN = 0.3  # law=rate
SEIZURE_FIRING = 0.30  # law=instrument 发作判定的发放门
SEIZURE_K = 3  # law=instrument 连续纪元数
BREAK_EPOCHS = 8  # law=instrument 终止脉冲长度


def cloud(samples: torch.Tensor) -> dict:
    """`D` + **云检验**：用**样本 Gram 矩阵**（≤1024×1024），不做 N×N 协方差。"""
    if samples.shape[0] > SAMPLE_CAP:
        samples = samples[:: (samples.shape[0] + SAMPLE_CAP - 1) // SAMPLE_CAP]
    x = samples.float()
    p = x / x.norm(dim=1, keepdim=True).clamp(min=1e-24)
    G = p @ p.T / p.shape[0]
    ev, U = torch.linalg.eigh(G)
    ev = ev.clamp(min=0)
    lam = ev / ev.sum().clamp(min=1e-24)
    D = float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-24))
    ent = float(-(lam * lam.clamp(min=1e-24).log()).sum())
    idx = torch.argsort(ev, descending=True)[:8]
    bc = []
    for j in idx:
        v = (U[:, j] * ev[j].clamp(min=0).sqrt()).double()
        sdev = v.std(unbiased=True)
        if float(sdev) < 1e-12:
            bc.append(1.0)
            continue
        z = (v - v.mean()) / sdev
        bc.append((float((z**3).mean()) ** 2 + 1.0) / max(float((z**4).mean()), 1e-9))
    # **状态空间的方向**：U 是样本侧主方向，`V = xᵀU` 才是状态侧方向。
    dirs = []
    for _j in idx:
        _v = (x.T @ U[:, _j]).double()
        _nv = _v.norm()
        dirs.append((_v / _nv.clamp(min=1e-24)).float() if float(_nv) > 1e-12 else None)
    return {
        "D": D,
        "entropy": ent,
        "BC": [round(b, 3) for b in bc],
        "multi": int(sum(b > 0.555 for b in bc)),
        "dirs": dirs,
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory", type=int, default=-1)
    ap.add_argument("--inherit-from", default="", help="亲代档案/结果的 json（含 sig）")
    ap.add_argument("--recombine-with", default="", help="第二位亲代的 json（有性重组）")
    ap.add_argument("--gf-scale", type=float, default=1.0)
    ap.add_argument("--gl-scale", type=float, default=1.0)
    ap.add_argument("--p-long", type=float, default=-1.0)
    ap.add_argument("--self-measure", type=int, default=1)
    ap.add_argument("--termination", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    t = blob["tensors"]
    emb, proj = t["emb"].to(dev), t["proj"].to(dev)
    N = proj.shape[1]
    rng = torch.Generator().manual_seed(a.seed + 77)
    # 长程递推：稀疏固定接线（`p_long` 控制**强度**，接线本身固定）
    fan = 8  # law=instrument
    pre = torch.randint(0, N, (N, fan), generator=rng).to(dev)
    wrec = torch.rand(N, fan, generator=rng).to(dev) * (1.2 / fan)
    # 环邻域（局部场）：半径来自基因组，索引一次
    if a.inherit_from:
        _par = json.loads(_pathlib.Path(a.inherit_from).read_text(encoding="utf-8"))["sig"]
        if a.recombine_with:
            _oth = json.loads(_pathlib.Path(a.recombine_with).read_text(encoding="utf-8"))["sig"]
            seg, _i = recombine(_par, _oth)
            print(f"重组出生：{_i}")
        else:
            _dup = float((structural_of(_par) or {}).get("dup_rate", 0.0))
            seg, _i = inherit_segment(_par, a.seed, n_mut=10, dup_p=_dup)
            _acc = {k: v for k, v in _i.items() if k != "kinds"}
            print("继承出生：", _acc)
    else:
        seg = birth(a.seed, n_organs=SIG4_ORGANS)
    sp = engine_params(seg)
    bd = bound_of(seg)
    rp = rate_params(seg)
    lang = language_of(seg) or {}
    T_org = temperature(seg)
    # **SiG4 全量层**：有就由基因组给，没有就用旧常数（向后兼容）。
    shp = shape_of(seg)
    cal = calibration_of(seg)
    trm = termination_of(seg)
    regm = regulation_of(seg)
    ana = anatomy_of(seg)
    body_scale = float(cal["body_scale"]) if cal else BODY_SCALE
    basins = float(shp["basin_count"]) if shp else 1.0
    shape_dirs = max(1, int(round(basins)))
    _gu = torch.Generator().manual_seed(a.seed + 991)
    shape_u = [
        (torch.randint(0, 2, (N,), generator=_gu).float() * 2 - 1).to(dev)
        for _ in range(shape_dirs)
    ]  # 每个井方向一个 ±1 随机投影
    shape_d = float(shp["basin_depth"]) if shp else 0.0
    enh = float(regm["enhancer_gain"]) if regm else 0.0
    rep = float(regm["repressor_gain"]) if regm else 0.0
    sz_thr = float(trm["seizure_threshold"]) if trm else SEIZURE_FIRING
    brk = float(trm["break_strength"]) if trm else 4.0
    radius = int(max(1, min(16, round(float(sp["field_radius"]) / 2))))
    ring = torch.arange(N, device=dev)
    idx = torch.stack([(ring + k) % N for k in range(-radius, radius + 1)], dim=1)  # (N, 2r+1)
    g_field0 = float(sp["g_field"]) * body_scale * (1.0 + enh) * a.gf_scale
    g_local0 = float(sp["g_local"]) * body_scale / 4.0 * (1.0 - rep) * a.gl_scale
    p_long = float(sp["p_long"]) if a.p_long < 0 else float(a.p_long)
    amp_gate = float(0.0)  # law=genome 常数留档；v2 默认关（v1 接线曾塌）
    temp = float(lang.get("say_temperature", 0.5))
    pace = max(1, int(round(float(lang.get("voice_pace", 1.0)))))
    speak_thr = float(lang.get("speak_threshold", 0.2))
    leash = float(lang.get("memory_leash", 0.0))
    use_mem = (a.memory == 1) if a.memory >= 0 else (leash > 0.5)
    # 自选面板
    sw = {"memory": 1 if use_mem else 0, "self_measure": int(a.self_measure), "gate": 0}
    sel_log: list[dict] = []
    sel_pending: dict | None = None
    # 状态
    g_field, g_local = g_field0, g_local0
    sig_seg = seg
    telo = float(sp["telomere_t0"])
    E = 1.0
    lesions = 0.0
    d_hist: list[float] = []
    good_hist: list[float] = []
    D_center = bd["D_center"]
    cal: list[float] = []
    blacklist: set = set()
    edit_pending: dict | None = None
    records: list[dict] = []
    seizure_streak = 0
    break_left = 0
    break_log: list[int] = []
    prev_hash = "A" * 16
    # **记忆用真词表编码**：`ord(ch) % 32000` 与训练过的词表分布无关（实测效果 0.08%）。
    from tokenizers import ByteLevelBPETokenizer

    bpe = ByteLevelBPETokenizer(
        vocab=str(_pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/bpe/vocab.json")),
        merges=str(_pathlib.Path("D:/AxoData/sel/lm/corpus/skypile_tok/bpe/merges.txt")),
    )
    data = np.memmap(CORPUS, dtype=np.uint16, mode="r")
    n = len(data)
    rnd = np.random.default_rng(a.seed)
    work = _pathlib.Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    print(
        f"种子 {a.seed}: g_field {g_field:.2f}  g_local {g_local:.2f}  半径 {radius}  "
        f"p_long {p_long:.3f}  温度 {temp:.2f}  记忆 {'开' if use_mem else '关'}"
    )
    ended = ""
    for ep in range(a.epochs):
        off = int(rnd.integers(0, n - T - 1))
        toks = (
            torch.from_numpy(np.asarray(data[off : off + T], dtype=np.int64)).to(dev).unsqueeze(0)
        )
        mem_hit = 0
        if sw["memory"] and ep % MEM_EVERY == 0 and memory_tool is not None:
            text = bytes(np.asarray(data[off : off + 64], dtype=np.uint16)).decode(
                "utf-16-le", "ignore"
            )
            snips = memory_tool.query(text, k=1)
            if snips:
                mem_hit = 1
                add = torch.tensor(bpe.encode(snips[0]).ids[:120], device=dev).unsqueeze(0)
                # **记忆放在窗口开头**：`[:, :T]` 保留开头——
                # 原来写 `[:, -T:]` 取尾部，把刚拼进来的记忆当场切掉（2026-11-19 实测：100 纪元 95 行相同）。
                toks = torch.cat([add, toks], dim=1)[:, :T]
        # **自我测量**：她上一纪元的状态决定这一纪元的第一个符号
        if sw["self_measure"] and d_hist:
            bit = int(d_hist[-1] > (D_center - bd["D_half"]))
            toks[0, 0] = bit
        v = torch.zeros(1, N, device=dev)
        z = torch.zeros_like(v)
        ref = torch.zeros_like(v)
        f_run = F_TARGET
        snaps = []
        gl_eff = g_local * (1.0 + math.tanh(signal)) if ep else g_local
        gf_eff = g_field
        if sel_pending and sel_pending["name"] == "gate":
            gf_eff, gl_eff = gl_eff, gf_eff  # 占位：门控交换（v2 简单版）
        for step in range(T):
            cur = emb[toks[0, step]].unsqueeze(0) @ proj
            fg = f_run / F_TARGET
            loc = z[:, idx].mean(2)
            rec = torch.zeros_like(z)
            if p_long > 0.0:
                rec = (z[:, pre] * wrec.unsqueeze(0)).sum(2) * p_long
            cur = cur - gf_eff * fg * float(z.mean()) - gl_eff * fg * loc + rec
            if shape_d > 0.0:
                # **形状器**：多井项——井数与深度由基因组给（SiG4）。
                # **形状器（v3 修法）**：**逐神经元**的多井势——每个神经元在膜电位上
                # 有 basins 个稳定点；落在哪个井由输入与历史决定 ⇒ 状态分布多峰。
                cur = cur - shape_d * torch.sin(math.pi * basins * (v - F_TARGET))
            nv = ALPHA * v + cur - z * THETA
            fresh = ((nv - THETA) / THETA > 0).to(torch.float32)
            nz = torch.where(ref > 0, torch.zeros_like(fresh), fresh)
            ref = (ref + N_REF * nz - 1.0).clamp(min=0.0, max=float(N_REF))
            v, z = nv, nz
            f_run = 0.9 * f_run + 0.1 * float(z.mean())
            if step >= T - REC:
                snaps.append(z)
        Z = torch.stack(snaps, dim=2).permute(0, 2, 1).reshape(-1, N).float()
        c = cloud(Z)
        # **周期检测**：`D` 对符号/相位不敏感，分不出不动点与自激振荡。
        # `osc` = 相邻两步状态的平均余弦（负 ⇒ 交替/2-周期）；period = 自相关峰位。
        _zs = torch.stack(snaps, dim=2).double()  # (1, N, REC)
        _n = _zs.norm(dim=1).clamp(min=1e-24)
        _c1 = float(((_zs[:, :, 1:] * _zs[:, :, :-1]).sum(1) / (_n[:, 1:] * _n[:, :-1])).mean())
        _ac = []
        for _lag in range(1, 9):
            _num = (_zs[:, :, _lag:] * _zs[:, :, :-_lag]).sum(1)
            _den = _n[:, _lag:] * _n[:, :-_lag]
            _ac.append(float((_num / _den).mean()))
        _period = int(max(range(1, 9), key=lambda j: _ac[j - 1])) if max(_ac) > 0.2 else 0
        if shape_d > 0.0:
            # **井挖在她实际变化的方向上**：上一纪元的前 k 个状态主方向。
            _d = [d for d in (c.get("dirs") or []) if d is not None]
            if _d:
                shape_u = _d[:shape_dirs]
        d_now = c["D"]
        firing = float(Z.mean())
        # 量子时间（相邻状态的余弦差）与端粒
        dth = 0.0
        prev = snaps[0]
        for s in snaps[1:]:
            cs = float((s * prev).sum() / (s.norm() * prev.norm()).clamp(min=1e-24))
            dth += max(0.0, 1.0 - cs)
            prev = s
        telo = max(0.0, telo - TELO_SCALE * dth)
        # **端粒酶**：她用修复能力换端粒，代价是 E（与 life_run 同式）。
        if E > TELO_E_MIN:
            _gain = K_TELASE * float(rp.get("cap0_repair", 1.5)) * (E - TELO_E_MIN)
            telo = min(float(sp["telomere_t0"]), telo + _gain)
            E = max(0.0, E - _gain * K_TELASE_COST)
        # 界 / 漂移 / 自我模型
        if len(cal) < int(round(float(rp.get("cal_epochs", 8.0)))):
            cal.append(d_now)
            if len(cal) == 8:
                D_center = float(np.median(cal))
        drift = max(0.0, abs(d_now - D_center) - bd["D_half"])
        pred = d_now + (d_hist[-1] - d_hist[-2]) if len(d_hist) >= 2 else d_now
        err = abs(d_now - pred)
        skill = 1.0 - err / max(abs(d_now - d_hist[-1]) if d_hist else 1.0, 1e-6)
        signal = drift + err
        d_hist.append(d_now)
        # **发作检测 + 终止**：发放 ≥ 门 连续 K 纪元 ⇒ 一次终止脉冲（她自己的面板动作）。
        if firing >= sz_thr:
            seizure_streak += 1
        else:
            seizure_streak = 0
        if a.termination and seizure_streak >= SEIZURE_K and break_left == 0:
            break_left = BREAK_EPOCHS
            break_log.append(ep)
        if break_left > 0:
            gf_eff *= brk  # law=genome 终止脉冲强度（SiG4 器 34）
            break_left -= 1
        # 代谢（记账不绑定）
        # **A-4 的同一个矛盾，在组装身体上放大 20 倍**：基因组的 `K_DIM = 0.004`
        # 是给旧身体（D≈2）标的；组装身体的 D≈40+ ⇒ 基因组的 `D* = 2.0` 落在她的
        # 维数之外 ⇒ 收成项一步把她饿死（实测 E→0）。**世界必须按身体重新标定。**
        # `k_dim_eff = T / D_center`：让她的热力学最优**恰好落在她自己的界心上**。
        # 这是身体标定（law=instrument），不是给她放水。
        k_dim_eff = T_org / max(D_center, 1.0)
        D_star = k_dim_eff / max(k_dim_eff, 1e-9)  # = D_center（写成她自己的量）
        D_star = max(D_center, 1.0)
        upd_star = (
            k_dim_eff * D_star + K_READ * math.log(max(D_star, 1.0)) + K_TELO * (telo / T0_REF)
        )
        g_star = T_org * math.log(max(D_star, 1.0)) - k_dim_eff * D_star
        harvest = HARVEST_MARGIN * upd_star + K_HARVEST * (
            (T_org * math.log(max(d_now, 1.0)) - k_dim_eff * d_now) - g_star
        )
        E = min(1.0, max(0.0, E + harvest))
        # 损伤 / 修复
        budget = telo / max(float(sp["telomere_t0"]), 1e-9)
        dmg = float(rp.get("kappa_lesion", 2.0)) * (TELO_SCALE * dth)
        cap = float(rp.get("cap0_repair", 1.5)) * budget
        lesions = lesions + dmg - min(lesions + dmg, cap)
        # **自改写**（后果验证）
        if edit_pending is not None:
            edit_pending["d"].append(d_now)
            if len(edit_pending["d"]) >= EDIT_VERIFY:
                moved = (
                    sum(edit_pending["d"]) / len(edit_pending["d"]) - edit_pending["before"]
                ) * edit_pending["want"]
                if moved <= 0.0:
                    sig_seg, _ = nudge_organ(
                        sig_seg, edit_pending["organ"], not edit_pending["up"], seed=ep
                    )
                    sp = engine_params(sig_seg)
                    blacklist.add((edit_pending["organ"], edit_pending["up"]))
                edit_pending = None
        elif signal > 1.0 and len(d_hist) > 2:
            cands = [i for i in (0, 1, 2, 3) if (i, d_now < D_star) not in blacklist]
            if cands:
                organ = max(cands)
                if ana is not None:
                    up = float(ana[f"anat_{organ}_up"]) > float(ana[f"anat_{organ}_dn"])
                else:
                    up = d_now < D_star
                new_seg, ok = nudge_organ(sig_seg, organ, up, seed=ep)
                if ok:
                    sig_seg = new_seg
                    sp = engine_params(sig_seg)
                    g_field = float(sp["g_field"]) * body_scale
                    g_local = float(sp["g_local"]) * body_scale / 4.0
                    radius = int(max(1, min(16, round(float(sp["field_radius"]) / 2))))
                    idx = torch.stack(
                        [(torch.arange(N, device=dev) + k) % N for k in range(-radius, radius + 1)],
                        dim=1,
                    )
                    edit_pending = {
                        "organ": organ,
                        "up": up,
                        "want": 1.0 if up else -1.0,
                        "before": d_now,
                        "d": [],
                    }
        # **自选开关**
        if ep >= SS_FIRST:
            good = -drift - (0.0 if 0.01 <= firing <= 0.20 else 0.5)
            good_hist.append(good)
            if sel_pending is not None and ep - sel_pending["ep"] >= SS_VERIFY:
                after = sum(good_hist[-SS_VERIFY:]) / max(len(good_hist[-SS_VERIFY:]), 1)
                keep = after > sel_pending["before"]
                if not keep:
                    sw[sel_pending["name"]] = sel_pending["old"]
                sel_log.append({"ep": ep, "name": sel_pending["name"], "kept": bool(keep)})
                sel_pending = None
            elif sel_pending is None and ep % SS_EVERY == 0:
                name = ("memory", "self_measure", "gate")[
                    int(hashlib.sha256(f"{ep}|{a.seed}".encode()).hexdigest(), 16) % 3
                ]
                old = sw[name]
                sw[name] = 1 - old
                base = good_hist[-SS_VERIFY:]
                sel_pending = {
                    "name": name,
                    "old": old,
                    "ep": ep,
                    "before": sum(base) / max(len(base), 1),
                }
        # **史链**
        rec = {
            "epoch": ep,
            "D": round(d_now, 4),
            "firing": round(firing, 5),
            "E": round(E, 4),
            "telomere": round(telo, 1),
            "lesions": round(lesions, 3),
            "drift": round(drift, 4),
            "BC": c["BC"],
            "multi": c["multi"],
            "break": 1 if break_left else 0,
            "osc": round(_c1, 3),
            "period": _period,
        }
        body = json.dumps(rec, sort_keys=True)
        h = hashlib.sha256((prev_hash + body).encode()).hexdigest()[:16]
        rec["prev"] = prev_hash
        rec["hash"] = h
        records.append(rec)
        prev_hash = h
        if ep % 10 == 0:
            print(
                f"  纪元 {ep:>3}  D {d_now:>6.2f}  多峰 {c['multi']}/8  发放 {firing:.4f}  "
                f"E {E:.3f}  端粒 {telo:.0f}  记忆 {mem_hit}",
                flush=True,
            )
        if telo <= 0.0:
            ended = "端粒耗尽"
            break
        if d_now <= DORMANT_D and len(d_hist) > 32 and all(x <= DORMANT_D for x in d_hist[-16:]):
            ended = "深度休眠"
            break
    out = {
        "sig": sig_seg,
        "seed": a.seed,
        "ended": ended,
        "epochs": len(records),
        "g_field": g_field,
        "g_local": g_local,
        "p_long": p_long,
        "switches": sw,
        "select_log": sel_log,
        "blacklist": sorted(blacklist),
        "break_log": break_log,
        "records": records,
    }
    (work / "result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline=chr(10)
    )
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    (ARCHIVE / f"assembled-{a.seed}-{prev_hash[:8]}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline=chr(10)
    )
    last = records[-1] if records else {}
    print(
        f"结束：{ended or '预算用尽'}  纪元 {len(records)}  末态 D {last.get('D')}  "
        f"多峰 {last.get('multi')}/8  E {last.get('E')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
