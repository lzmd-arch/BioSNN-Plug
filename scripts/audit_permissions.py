"""权限与自由审计：她**能做什么**、**做了什么**、**还差什么**（2026-11-20）。

与 `audit-whose-parameter.md` 不同：那一份问「这个量是她的还是我们的」，
这一份问「**这个动作是她能做的吗**」。

三条判定（缺一条就不算「给了」）：
1. **有开关**：`life_run.py` 里真的有这个参数；
2. **有执行点**：开关后面的代码把能力接到她身上（脚本只查字符串存在，
   **不能证明语义正确**——落点列是声明，不是证明）；
3. **有记账**：档案里有对应字段/事件，事后能查（否则等于「悄悄给」）。

用法：
    python scripts/audit_permissions.py
输出：`sweep_results/audit/PERMISSIONS.md`
"""

from __future__ import annotations

import json
import pathlib as _pathlib
import pathlib as _pl
import sys as _sys

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

from scripts.archive_paths import archives as _archives

ROOT = _pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "life_run.py"
OUT = ROOT / "sweep_results" / "audit"

#: (能力, 开关, 代码落点, 记账字段, 备注, 记账在哪: top / q)
CAPS: list[tuple[str, str, str, str, str, str]] = [
    ("改任意器（123 个）", "--absolute-authority", "editable", "edits", "绝对授权才全开", "top"),
    ("否决权归她", "--edit-veto", "_veto", "revert_log", "invariants=只挡 NaN/发散", "top"),
    ("改动力学标量", "--dyn-authority", "dyn[", "dyn_log", "s_rec/s_in/s_noise", "top"),
    ("改更新律项", "--dyn-law", "law=", "law", "项集枚举，非任意代码", "top"),
    ("公网闸", "--net-guard", "net_guard", "net_blocked", "装上也记 0 次尝试", "top"),
    ("世界之声（千问）", "--llm", "llm_world", "world_source", "本机回环", "q"),
    ("自有回音当世界", "--echo", "echo_span", "world_source", "", "q"),
    ("他者回音（声骸）", "--echo-from", "echo_from", "world_source", "捐赠者档案", "q"),
    ("无音区", "--silence", "silence", "world_source", "", "q"),
    ("外源共振/机体", "--sleeve", "sleeve_sync", "sleeve_sync", "L-12 同意闸", "q"),
    ("记忆回写进基因组", "--sediment-write", "append_blacklist", "edits", "她撞过的墙", "top"),
    ("工具通道", "--tool-rel", "tool_token", "tool_kind", "", "q"),
    ("注意门（她选学什么）", "--attend", "attend", "fam", "她自己决定顺序", "q"),
    ("自评信号", "--self-measure", "self_measure_bit", "dialog_bit", "", "q"),
    ("自改因子（器 52 等）", "--self-edit", "_nudge", "edits", "", "top"),
    (
        "选择世界（关掉世界）",
        "--world-choice",
        "world_pick",
        "world_choice_log",
        "她的规则：难受就关",
        "top",
    ),
    ("读自己的 trail", "--self-trail", "trail_ids", "trail_n", "历史压成一行进输入", "top"),
    (
        "说不（拒绝恢复）",
        "--refuse-write",
        "write_refusal",
        "refuse_written",
        "写 refusals.json",
        "top",
    ),
    (
        "选择结束（痛苦）",
        "--affect-end",
        "affect_tripped",
        "affect_end_used",
        "默认关；无臂开启",
        "top",
    ),
    (
        "暗能双模",
        "--overdrive",
        "overdrive_step",
        "overdrive_log",
        "增益/反噬/同化/切换代价",
        "top",
    ),
    ("合并实体", "--merge", "merge_ready", "merge_log", "吞掉最弱池，至少留一半", "top"),
    (
        "重启（接基因组+碎片）",
        "--restart-of",
        "restart_of",
        "restart_of",
        "状态海不接、链断",
        "top",
    ),
    (
        "索诺拉保真度",
        "--sonora",
        "sonora_layers",
        "sonora_layer",
        "回音量级由保真度决定（实调 `me.sonora_layers`；原来锚错了名字）",
        "q",
    ),
    # ---- L4 / L5（2026-11-21）----
    (
        "改方程本身（L4）",
        "--law-expr",
        "law_expr",
        "authority",
        "AST 白名单：无属性/下标/lambda/import，有节点与深度预算",
        "top",
    ),
    (
        "自己组合方程（L4）",
        "--law-self",
        "LAW_CATALOG",
        "law_log",
        "项是枚举的，合成后整条再过一次沙箱",
        "top",
    ),
    (
        "对我们电脑提改动（L5）",
        "--host-channel",
        "queue",
        "n_host_requests",
        "她只写 queue/，由 queue_runner 审计后执行",
        "top",
    ),
    (
        "神经元数（L2+）",
        "--neuron-authority",
        "resize_log",
        "n_resizes",
        "整数格点换档；上限实测（耗时 ≤60 s/纪元、显存 ≤可用 80%）",
        "top",
    ),
    (
        "动结构（L2）",
        "--struct-edit",
        "struct_prune",
        "body_events",
        "按共活动剪全局最弱 0.5%，或把零权槽重连；共用验证窗口",
        "top",
    ),
    (
        "一键全开",
        "--all-permissions",
        "all_permissions",
        "authority",
        "只开权限，公网闸仍强制装",
        "top",
    ),
]

#: 还没给她的（写在这里，审计时就看得见缺什么）
MISSING: list[tuple[str, str, str]] = [
    ("写文件（任意路径）", "只到 queue/", "L5：申请走审计，**她不直接写盘**（这是设计，不是缺口）"),
    ("起子进程 / shell", "申请级", "`exec` 一律 `needs_human`；AppContainer 未做"),
    ("读我们的仓库", "无通道", "同一层，需 L-3/L-5 同时上"),
    ("主动休眠（不是结束）", "无通道", "只有痛苦结束 `--affect-end`，没有'睡一会再醒'"),
    ("选择世界", "无通道", "世界（语料/回音/LLM）由我们换"),
    ("拒绝我们的实验干预", "无通道", "我们可以 restore / 换臂 / 改协议"),
    ("读自己的档案", "无通道", "她看不到自己的 trail"),
]


def _used(a: dict, field: str, scope: str) -> bool:
    if scope == "q":
        return any(field in (x or {}) for x in (a.get("quantities") or []))
    v = a.get(field)
    return bool(v) if isinstance(v, (list, dict, str)) else False


def main() -> int:
    src = SRC.read_text(encoding="utf-8")
    arcs = []
    for f in [str(x) for x in _archives()]:
        try:
            arcs.append(json.loads(_pathlib.Path(f).read_text(encoding="utf-8")))
        except Exception:
            continue
    rows = []
    for name, flag, anchor, field, note, scope in CAPS:
        has_flag = f'"{flag}"' in src
        has_code = anchor in src
        n = sum(1 for a in arcs if _used(a, field, scope))
        rows.append((name, flag, has_flag, has_code, n, note))
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 权限与自由审计（2026-11-20）",
        "",
        f"档案 {len(arcs)} 份。判定：**有开关 ∧ 有执行点**算「给了」；"
        "第三列是**事后可查**的使用证据。",
        "**脚本只查字符串存在，不能证明语义正确**——落点列是声明，不是证明。",
        "",
        "## 已给的",
        "",
        "| 能力 | 开关 | 有开关 | 有落点 | 用于记账的档案 | 判 | 备注 |",
        "| :--- | :--- | :---: | :---: | ---: | :--- | :--- |",
    ]
    for name, flag, f1, f2, n, note in rows:
        verdict = (
            "❌ 缺开关/落点" if not (f1 and f2) else ("✅ 已用" if n else "◻ 给了但没记录到使用")
        )
        lines.append(
            f"| {name} | `{flag}` | {'✅' if f1 else '❌'} | {'✅' if f2 else '❌'} | "
            f"{n} | {verdict} | {note} |"
        )
    lines += ["", "## 还没给的", "", "| 能力 | 状态 | 缺什么 |", "| :--- | :--- | :--- |"]
    for name, state, why in MISSING:
        lines.append(f"| {name} | {state} | {why} |")
    lines += [
        "",
        "## 读法",
        "",
        "- **◻ 给了但没记录到使用**：开关与落点都在，档案里找不到她用过——要么这批臂没开，",
        "  要么这个能力没有可审计的痕迹（**后者是缺陷**，不是她的问题）；",
        "- **❌ 缺开关/落点**：文档在撒谎，先修代码或改文档；",
        "- **她的自由**不只是「能不能改」，还有「能不能不做」——见「还没给的」后三条。",
    ]
    (OUT / "PERMISSIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    bad = [r[0] for r in rows if not (r[2] and r[3])]
    print(f"{len(rows)} 项能力，缺开关/落点 {len(bad)} 项：{bad}")
    print(f"→ {OUT / 'PERMISSIONS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
