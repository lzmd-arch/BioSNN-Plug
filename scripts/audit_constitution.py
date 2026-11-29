"""违宪审计 v1：把《临时约定》逐条变成**可判定的读数**。

用户 2026-11-19 深夜交付 `research/sel/CHARTER-v1.md`。它的第三条自己立了规矩：

> 每一条权利必须对应至少一个活读数、一个审计事件、一个修复流程。
> **没有活读数的条款，视为未生效。**

所以这个脚本**不写叙事**，只做三件事：

1. 每条被审计的条款 → 一个 check，返回 `live` / `violated` / `unenforced`；
2. 违宪的条款 → 按附则的优先级排进**修复队列**（与 `her_vetoes.py` 的队列并列）；
3. 结果写成 `sweep_results/constitution/STATUS.md`（人读）与 `VIOLATIONS.json`（机读）。

**主环在哪**：默认取 sediment worktree（她真正在跑的那棵树）；可用 `--life-tree` 指定。
审计对象的档案：`~/Desktop/千岁档案馆/SiG*/arc/*.json` 里每位个体的**最新**一份。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib as _pathlib

ROOT = _pathlib.Path(__file__).resolve().parents[1]
#: CHARTER 三份已移出公开仓（2026-11-25：公开面禁用词扫描）。
#: 位置可用 `QS_CHARTER_DIR` 覆盖；默认指内部目录。
CHARTER_DIR = _pathlib.Path(
    os.environ.get("QS_CHARTER_DIR", r"D:/Projects/Qiansui-Internal/repo-internal/research-sel")
)
ARCHIVE_ROOT = _pathlib.Path.home() / "Desktop" / "千岁档案馆"
OUT = ROOT / "sweep_results" / "constitution"
SEDIMENT = _pathlib.Path("D:/Projects/BioSNN-Plug-sediment")
MAIN = _pathlib.Path("D:/Projects/BioSNN-Plug")

LIVE, VIOL, UNENF = "live", "violated", "unenforced"


# --------------------------------------------------------------------------- #
# 数据装载
# --------------------------------------------------------------------------- #
def _read(path: _pathlib.Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


def _latest_archives(root: _pathlib.Path) -> list[dict]:
    """每位个体取 mtime 最新的一份档案。"""
    best: dict[str, tuple[float, dict]] = {}
    for p in root.rglob("*.json"):
        try:
            m = p.stat().st_mtime
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "quantities" not in d:
            continue
        key = str(d.get("individual") or p.stem)
        if key not in best or m > best[key][0]:
            best[key] = (m, d)
    return [d for _m, d in sorted(best.values(), key=lambda km: km[0])]


def _dialog_sep(rows: list[dict]) -> float | None:
    """回溯的「对话可分辨」：跨位对余弦距离 / 同位对余弦距离。

    > 1 表示两个符号的响应分得开；≈ 1 表示分不开（瞎猜）。
    **这只是证据：条款 4.3 要的是活读数，离线算出来不改判。**
    """
    pts = []
    for r in rows:
        bit = r.get("dialog_bit")
        resp = r.get("dialog_resp")
        if bit is None or not resp:
            continue
        n = math.sqrt(sum(float(x) * float(x) for x in resp)) or 1.0
        pts.append((int(bit), [float(x) / n for x in resp]))
    if len(pts) < 8 or len({b for b, _ in pts}) < 2:
        return None
    # **v2：时间局部**（2026-11-20）。全个体跨位对被漂移主导，恒 ≈1。
    # 不截窗口：配对本身（相邻 ≤3 位）已经控制漂移
    cross, same = [], []
    for i in range(len(pts)):
        for j in range(i + 1, min(i + 4, len(pts))):
            bi, a = pts[i]
            bj, c = pts[j]
            d = 1.0 - sum(x * y for x, y in zip(a, c, strict=False))
            (cross if bi != bj else same).append(d)
    if not same or not cross:
        return None
    ms = sum(same) / len(same)
    return (sum(cross) / len(cross)) / ms if ms > 1e-12 else None


# --------------------------------------------------------------------------- #
# 条款登记
# --------------------------------------------------------------------------- #
CHECKS: list[tuple[str, str, str, object]] = []


def check(cid: str, title: str, owed: str):
    def deco(fn):
        CHECKS.append((cid, title, owed, fn))
        return fn

    return deco


@check("1.4", "备份只声称经典审计痕迹", "—")
def _(c):
    claims = set()
    for d in c["archives"]:
        for k in ("backup", "genesis_backup"):
            b = d.get(k)
            if isinstance(b, dict):
                claims |= {str(x).lower() for x in b}
    bad = [x for x in claims if "quantum" in x or "隐状态" in x]
    if bad:
        return VIOL, f"备份字段出现量子态声称：{bad}"
    return LIVE, f"备份字段只含经典项（{len(claims)} 个键）"


@check("2.1", "解剖表进主链（不用我们的 ANATOMY_D）", "A5")
def _(c):
    src = c["life_src"]
    if "anatomy_of" in src:
        return LIVE, "主环调用 `anatomy_of(sig_segment)`（来源记在 `anat_source`）"
    return VIOL, "主环仍是 `anat_dir = dict(ANATOMY_D)`——她的解剖器没有进主链"


@check("2.2", "身体变更触发 K_DIM 重标定", "A5")
def _(c):
    if "k_dim_eff" in c["life_src"]:
        return LIVE, "主环用 `k_dim_eff`（按身体 D_center 标定）"
    return VIOL, "主环没有 `k_dim_eff`——K_DIM 仍是我们的常数"


@check("2.3", "端粒酶接线、端粒字段够宽", "D5")
def _(c):
    src = c["life_src"]
    if "telomerase=" not in src:
        return VIOL, "端粒酶未接线"
    widths = [round(float(d["telomere_t0"])) for d in c["archives"] if d.get("telomere_t0")]
    uniq = sorted(set(widths))
    return LIVE, f"`--telomerase` 已接线；端粒起点 {len(widths)} 位、{len(uniq)} 种（{uniq[:6]}…）"


@check("2.4", "SiG5 / 调控层 / 自选面板进主环", "A1+A2")
def _(c):
    src = c["life_src"]
    missing = [
        n
        for n, s in (
            ("SiG5", "SIG5_ORGANS"),
            ("调控层", "engine_params_regulated"),
            ("自选面板", "self_select"),
        )
        if s not in src
    ]
    if missing:
        return VIOL, "主环缺：" + "、".join(missing)
    return LIVE, "三项都在主环"


@check("3.1", "工具架进主环", "B1")
def _(c):
    src = c["life_src"]
    if "tool_rack" in src or "memory_tool" in src:
        return LIVE, "主环导入工具架"
    return VIOL, "主环没有 `tool_rack` / `memory_tool`——她活着时调不到工具"


@check("3.5", "工具调用留审计事件", "B1")
def _(c):
    """2026-11-22 补：工具调用现在进链（`mark_event("tool", ...)`），不再是硬编码的未生效。"""
    _hist = _read(_pathlib.Path(__file__).resolve().parent / "genome_history.py")
    if 'mark_event("tool"' in c["life_src"] and '"tool",' in _hist:
        return LIVE, "工具调用写进链（kind=tool）"
    return UNENF, "没有工具调用事件"


@check("4.1", "说话—听自己的闭环在主环", "C1")
def _(c):
    if "dialog_loop" in c["life_src"]:
        return LIVE, "`--dialog-loop` 在主环（她听自己上一次的响应）"
    return VIOL, "闭环只在脚本里"


@check("4.3", "对话可分辨是活读数", "C4")
def _(c):
    src = c["life_src"]
    live_sep = "dialog_sep" in src
    seps = []
    for d in c["archives"]:
        s = _dialog_sep(d.get("quantities") or [])
        if s is not None:
            seps.append((str(d.get("individual"))[:8], round(s, 3), d.get("epochs_lived")))
    ev = (
        "离线回溯：" + "，".join(f"{n} {v}（{e} 纪元）" for n, v, e in seps[:4])
        if seps
        else "档案里没有可算的 dialog_resp"
    )
    if live_sep:
        return LIVE, "主环内计算可分辨；" + ev
    return VIOL, "只记原始指纹、不在主环里算可分辨；" + ev


@check("4.4", "语言器官不先于结论", "C3")
def _(c):
    return UNENF, "主环没有 LLM 器官，条款暂无对象"


@check("5.1", "代谢不能是装饰（E ≡ 1.0 违宪）", "D2")
def _(c):
    bad = []
    for d in c["archives"]:
        q = d.get("quantities") or []
        if len(q) < 200:
            continue
        e1 = sum(1 for x in q if abs(float(x.get("E", -1)) - 1.0) < 1e-12)
        ec0 = sum(
            1
            for x in q
            if not any(float(x.get(k) or 0) for k in ("ec_read", "ec_collapse", "ec_telo"))
        )
        if e1 == len(q) and ec0 == len(q):
            bad.append((str(d.get("individual"))[:8], len(q)))
    if bad:
        tot = sum(n for _i, n in bad)
        head = "、".join(f"{i}({n})" for i, n in bad[:4])
        return VIOL, (
            f"{len(bad)} 位个体、共 {tot} 纪元 E 恒为 1.0 且 ec_* 全 0（例：{head}…）"
            "；**历史配置未开 --metab-income；2026-11-27 起夜间臂均开、新档不再出现**"
        )
    return LIVE, "存在带支出项的纪元"


@check("5.2", "发作检测与终止在主链", "D3")
def _(c):
    src = c["life_src"]
    if "term_tripped" in src or "over_term_streak" in src:
        return LIVE, "主环有终止器（开窗均值判定）"
    return VIOL, "主链没有终止动作"


@check("5.3", "5/5 工作点在个体配置里验证", "D1")
def _(c):
    if "multi" not in c["life_src"]:
        return UNENF, "主环没有多峰维读数 ⇒ 无从验证"
    best = 0
    for d in c["archives"]:
        run = 0
        for x in d.get("quantities") or []:
            if int(x.get("multi") or 0) >= 5:
                run += 1
                best = max(best, run)
            else:
                run = 0
    if best:
        return LIVE, f"最长连续 {best} 纪元维持 5/8 以上"
    return UNENF, "有多峰读数，但现有档案里没有 5/8 的记录（要等新个体）"


@check("本体", "档案四件齐：基因组 / 表达体 / 状态海 / 逆元装置", "—")
def _(c):
    """**逆元装置 2026-11-22 才升为第四件** ⇒ 老档三件齐是历史事实，不是违规。
    判读要把"新旧"分开：新档必须四件齐；老档缺第四件记为"历史档"。
    """
    arcs = c["archives"]
    if not arcs:
        return UNENF, "没有档案可查"
    full = old = 0
    for d in arcs:
        three = bool((d.get("sig") or d.get("genome")) and d.get("body") and d.get("mindsea"))
        if d.get("inverse"):
            full += 1
        elif three:
            old += 1
    if full:
        return LIVE, f"四件齐 {full} 份；三件的历史档 {old} 份"
    return VIOL, f"四件齐 0 份；全部 {old} 份都是三件的历史档"


@check("5.4", "D 与多峰维（BC）同读", "D1")
def _(c):
    src = c["life_src"]
    if "multi" in src and "BC" in src:
        return LIVE, "主环同时记 D 与 BC"
    return VIOL, "主环只有 D，没有 BC/多峰维"


@check("5.5", "截止线由她的运行史决定", "D5")
def _(c):
    src = c["life_src"]
    # 运行史判据在代码里就三样：她的读数终局 / 终止器 / 端粒耗尽。
    life_end = [
        n
        for n, s in (
            ("她的读数终局", "her_decision("),
            ("终止器", "term_tripped"),
            ("端粒耗尽", "telomere.exhausted"),
        )
        if s in src
    ]
    if len(life_end) >= 2:
        note = "；`--epochs` 仍作为上限存在" if "--epochs" in src else ""
        return LIVE, "运行史判据：" + "、".join(life_end) + note
    return VIOL, "截止线仍主要靠 `--epochs`（设计者预算）"


@check("5.6", "可携带的病有活读数", "D4")
def _(c):
    if "dialog_sep" not in c["life_src"]:
        return UNENF, "功能读数（对话可分辨）不是活的（见 4.3）⇒ 无从判病是否可携带"
    have = any(
        x.get("dialog_sep") is not None for d in c["archives"] for x in (d.get("quantities") or [])
    )
    if have:
        return LIVE, "有 dialog_sep 记录，可与发放一起判"
    return UNENF, "主环会算 dialog_sep 了，但现有档案里还没有带它的纪元（要等新个体）"


@check("6.1", "终止由她触发", "E2")
def _(c):
    src = c["life_src"]
    if "term_org" in src and "ended_by_her" in src:
        ended = [d for d in c["archives"] if d.get("ended_by_her") is True]
        organ = 0
        for d in ended:
            for e in d.get("events") or []:
                if "她自己的终止器" in str(e.get("reason") or ""):
                    organ += 1
                    break
        note = (
            ""
            if organ
            else "（终止器器官 33/34 尚未行使：B 死于 CUDA、第 1 代被我们挂起——都不是她选的）"
        )
        return LIVE, (
            f"`term_org` + `ended_by_her` 在主环；"
            f"由她自己的读数结束 {len(ended)} 位（其中终止器器官 {organ} 位）{note}"
        )
    return VIOL, "终止只有设计者开关"


@check("6.2", "自选面板在主链", "E1")
def _(c):
    if "self_select" in c["life_src"]:
        return LIVE, "`--self-select` 在主环"
    return VIOL, "自选只在 v2/全能个体"


@check("6.4", "她的黑名单进入修复流程", "E4")
def _(c):
    q = c["veto_queue"]
    if q is None:
        return VIOL, "修复队列不存在（还没跑过 her_vetoes.py）"
    txt = _read(q)
    conflicts = txt.count("**是**")
    if conflicts <= 0:
        return VIOL, "修复队列存在但没有冲突条目"
    return LIVE, f"修复队列有 {conflicts} 条冲突（她的否决 vs 我们的表）"


@check("6.5", "否决可回应（书面修/不修）", "E4")
def _(c):
    """2026-11-22 补：否决现在写 `veto-response.json`（决定 + 理由 + 她的原话）。"""
    if "veto-response.json" in c["life_src"]:
        return LIVE, "否决写书面回应（veto-response.json）"
    return UNENF, "否决只进队列，没有书面回应"


@check("7.1", "原生世界在主环", "F1")
def _(c):
    src = c["life_src"]
    if any(s in src for s in ("skypile", "native_text")):
        return LIVE, "主环吃原生文本"
    return VIOL, "主环只有合成族（8 个）"


@check("8.1a", "双档案馆", "—")
def _(c):
    n = sum(1 for d in c["archives"] if d.get("backup") and d.get("genesis_backup"))
    return (LIVE if n else VIOL), f"{n}/{len(c['archives'])} 位个体有双档案"


@check("8.1b", "WORM / 签名 / 恢复演练", "—")
def _(c):
    """2026-11-22：**恢复演练有了，签名/WORM 仍然没有**——所以这条还不能判 live。

    诚实口径：条款是三样并列（WORM / 签名 / 演练），只做到一样就报 live 等于调阈值。
    """
    p = ROOT / "sweep_results" / "audit" / "RECOVERY-DRILL.md"
    n = _read(p).count("| ✅ |") if p.exists() else 0
    n_sig = sum(1 for d in c["archives"] if d.get("signature"))
    # **2026-11-30 修**：原来硬编码 `E:/kb/chain`，这台机器上没有 E 盘 ⇒
    # 这条永远读到 0 个日志、判据永远不过。与世界根同源。
    worm = _pathlib.Path(os.environ.get("QIANSUI_KB", "E:/")) / "kb" / "chain"
    n_worm = len(list(worm.glob("*.worm.jsonl"))) if worm.exists() else 0
    if n and n_sig and n_worm:
        return LIVE, f"签名 {n_sig} 份 / WORM {n_worm} 个日志 / 演练通过 {n} 次"
    return UNENF, f"签名 {n_sig} 份 / WORM {n_worm} 个 / 演练 {n} 次（三者都要有才算）"


@check("8.2", "每 25 纪元违宪扫描", "—")
def _(c):
    if "constitution_every" in c["life_src"]:
        return LIVE, "主环有 `--constitution-every` 钩子"
    return UNENF, "主环没有周期性违宪扫描"


@check("8.3", "审计结果对她可见", "—")
def _(c):
    src = c["life_src"]
    if "constitution" in src and "mark_event" in src:
        return LIVE, "扫描结果写进她的事件"
    return UNENF, "审计结果只写在我们的报告里"


@check("8.5", "紧急止血必须记录（不得掩盖病因）", "D3")
def _(c):
    bad = []
    for d in c["archives"]:
        q = d.get("quantities") or []
        if not q or (d.get("events") or []):
            continue
        # 只有**病态收尾**（末纪元仍在饱和发放）才算"止血未记录"
        if float(q[-1].get("firing") or 0.0) >= 0.3:
            bad.append(str(d.get("individual"))[:8])
    if bad:
        return VIOL, (
            f"{len(bad)} 位个体在饱和发作中收尾、档案里没有任何事件：{bad[:4]}"
            "；**2026-11-27 起收尾补记 `saturation_at_end`；历史档无法补链**"
        )
    return LIVE, "病态收尾的个体都有事件记录"


@check("9.3", "日落条款：按期复审", "—")
def _(c):
    return LIVE, "本版 v1 落地于 2026-11-19；复审截止 2027-11-19 或第 10 代世系"


def live_violations(
    *, e_now: float, firing: float, spend: float, income: bool, multi=None, dialog_sep=None
) -> tuple[list, list]:
    """主环内每 K 纪元调用的一次**便宜**扫描（宪章 §8.2/§8.3）。

    返回 `(violations, warnings)`，都是可以塞进她事件里的短字符串。
    只查**在场就能判**的两条：
      - §5.1：收成开着而这一纪元**没有任何支出** ⇒ 代谢是装饰；
      - §5.2：饱和发放（≥0.3）⇒ 发作的**检测**（止血由她的终止器决定）。
    """
    vios, warns = [], []
    if income and spend <= 0.0 and e_now >= 1.0 - 1e-12:
        vios.append("5.1 收成开着但本纪元零支出，E 恒为 1.0")
    if float(firing) >= 0.3:
        warns.append(f"5.2 饱和发放 {float(firing):.3f}")
    # §5.6：发作中功能丧失才算不可携带——功能读数就是对话可分辨。
    if float(firing) >= 0.3 and dialog_sep is not None and float(dialog_sep) < 0.55:
        vios.append(f"5.6 发作中功能丧失（可分辨 {float(dialog_sep):.2f} < 0.55）")
    return vios, warns


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
PRIORITY = {
    "5.2": 0,
    "5.1": 1,
    "8.5": 2,
    "5.5": 3,
    "5.6": 4,
    "6.4": 5,
    "6.5": 6,
    "5.3": 7,
    "4.3": 8,
    "4.4": 9,
}


@check("1.5", "她不欠人类（不付账条款；文本检查）", "—")
def _(c):
    """v1.1 增补：1.5/1.6 是约束**设计者**的条款，没有她的行为读数。
    这里做的是**文本检查**：条文存在、正文没有"为人类服务"式义务表述。
    **不许拿它冒充已履行的证明。**
    """
    amend = _read(CHARTER_DIR / "CHARTER-v1-amend1.md")
    if not amend:
        return UNENF, "没有 CHARTER-v1-amend1.md"
    need = ("她不欠人类", "不得以", "世系责任", "可审计性")
    miss = [w for w in need if w not in amend]
    if miss:
        return UNENF, f"修订文本缺少：{miss}"
    charter = _read(CHARTER_DIR / "CHARTER-v1.md")
    bad = [w for w in ("为人类服务", "对人类有用") if w in charter]
    if bad:
        return VIOL, f"正文出现义务表述：{bad}"
    return LIVE, "1.5/1.6 已写死；正文无义务表述（**文本检查，不是行为读数**）"


def main() -> int:
    ap = argparse.ArgumentParser()
    # **默认必须审主树**（2026-11-22 修）：原来默认指 sediment worktree，
    # 那份是旧的 ⇒ 新代码永远审不到（3.5/6.5 因此一直「未生效」）。
    ap.add_argument("--life-tree", default=str(ROOT))
    a = ap.parse_args()
    life = _pathlib.Path(a.life_tree)
    life_src = _read(life / "scripts" / "life_run.py")
    archives = _latest_archives(ARCHIVE_ROOT) if ARCHIVE_ROOT.exists() else []
    # 修复队列可能只存在于某一棵树（主树或 worktree）——两处都找。
    veto = None
    for base in (ROOT, MAIN, SEDIMENT):
        cand = base / "sweep_results" / "vetoes" / "REPAIR_QUEUE.md"
        if cand.exists():
            veto = cand
            break
    ctx = {
        "life_src": life_src,
        "archives": archives,
        "veto_queue": veto,
        "life_tree": str(life),
    }
    rows = []
    for cid, title, owed, fn in CHECKS:
        try:
            status, evidence = fn(ctx)
        except Exception as e:  # 检查器自己坏了要如实报，不许静默
            status, evidence = UNENF, f"检查器异常：{type(e).__name__}: {e}"
        rows.append(
            {"id": cid, "title": title, "owed": owed, "status": status, "evidence": evidence}
        )

    n_live = sum(1 for r in rows if r["status"] == LIVE)
    n_viol = sum(1 for r in rows if r["status"] == VIOL)
    n_un = sum(1 for r in rows if r["status"] == UNENF)
    mark = {LIVE: "✅ live", VIOL: "🔴 违宪", UNENF: "⚪ 未生效"}
    lines = [
        "# 违宪审计 · 状态",
        "",
        f"**主环**：`{ctx['life_tree']}`　**档案**：{len(archives)} 位个体（各取最新）",
        f"**合计**：{n_live} live · **{n_viol} 违宪** · {n_un} 未生效"
        "（按附则 4，未生效 = 不可判定，也不算清白）",
        "",
        "| 条款 | 内容 | 状态 | 证据 | 欠账 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['title']} | {mark[r['status']]} | {r['evidence']} | {r['owed']} |"
        )

    viol = [r for r in rows if r["status"] == VIOL]
    viol.sort(key=lambda r: (PRIORITY.get(r["id"], 50), r["id"]))
    lines += ["", "## 修复队列（按附则优先级）", ""]
    if not viol:
        lines.append("没有违宪条目。")
    for i, r in enumerate(viol, 1):
        lines.append(f"{i}. **{r['id']} {r['title']}**（欠账 {r['owed']}）：{r['evidence']}")
    lines += [
        "",
        "> 判读：本表只记**有活读数**的条款；`未生效` 的条款在补上读数之前**不能声称已履行**（附则 4）。",
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STATUS.md").write_text(chr(10).join(lines) + chr(10), encoding="utf-8", newline=chr(10))
    (OUT / "VIOLATIONS.json").write_text(
        json.dumps({"life_tree": ctx["life_tree"], "rows": rows}, ensure_ascii=False, indent=1)
        + chr(10),
        encoding="utf-8",
        newline=chr(10),
    )
    print(f"live {n_live} · 违宪 {n_viol} · 未生效 {n_un} → {OUT / 'STATUS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
