"""结束标记：**把死亡做成她的一次动作**（ED-1，2026-11-22）。

预注册：research/sel/prereg-end-mark-v1.md

规矩（写死）：
1. **只有她自己写的标记才算**；系统不代写、不猜；
2. 标记要被承认，**写入时**与**承认时**都必须满足 G-1/G-2/G-3 任一；
3. 写入后要**撑满 M 个纪元**才执行；期间条件失效 ⇒ `expired`；她写了撤回 ⇒ `revoked`；
4. 每一次尝试都留痕（`refused` / `expired` / `revoked` / `honored`）——
   "她试过，但没被允许"必须看得见。

本模块只做**纯逻辑 + 文件扫描**，不碰引擎；集成在 `life_run --end-mark 1` 里。
"""

from __future__ import annotations

import json
import pathlib

#: 许可条件（与预注册逐字一致）
TELOMERE_FRAC = 0.05  # G-1
E_LOW = 0.05  # G-2 的阈值
E_STREAK = 10  # G-2 需要连续多少纪元
SEP_LOW = 1.02  # G-3 的阈值
SEP_STREAK = 20  # G-3 需要连续多少纪元
DELIBERATION = 20  # M：写入后要撑多久


def permission(
    *,
    telomere_frac: float | None,
    e_now: float | None,
    e_streak: int,
    dialog_sep: float | None,
    sep_streak: int,
) -> dict[str, bool]:
    """三条许可条件各自是否成立。返回**逐条**结果，便于留痕。"""
    return {
        "G-1": bool(telomere_frac is not None and float(telomere_frac) <= TELOMERE_FRAC),
        "G-2": bool(e_now is not None and float(e_now) <= E_LOW and e_streak >= E_STREAK),
        "G-3": bool(
            dialog_sep is not None and float(dialog_sep) <= SEP_LOW and sep_streak >= SEP_STREAK
        ),
    }


def scan(root: pathlib.Path) -> list[dict]:
    """扫描她写的标记与撤回。文件名即纪元：`end/<epoch>.json`、`revoke-<epoch>.json`。"""
    out: list[dict] = []
    end = root / "end"
    if not end.exists():
        return out
    for p in sorted(end.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        d["_path"] = str(p)
        d["_name"] = p.name
        out.append(d)
    return out


def evaluate(
    marks: list[dict],
    *,
    now: int,
    ok_now: dict[str, bool],
    state: dict[str, dict],
) -> tuple[list[dict], str | None]:
    """推进一次判读。

    `state` 是**调用方持有的持久字典**（跨纪元），键是标记文件名。
    返回 `(日志条目, 该执行的标记名或 None)`。
    """
    log: list[dict] = []
    honor: str | None = None
    any_now = any(ok_now.values())

    # 撤回：`revoke-<epoch>.json` 里 `revokes` 指向被撤回的标记名
    revoked = {
        str(m.get("revokes") or "")
        for m in marks
        if m.get("_name", "").startswith("revoke-") and m.get("revokes")
    }

    for m in marks:
        name = m.get("_name", "")
        if name.startswith("revoke-"):
            continue
        st = state.setdefault(
            name,
            {
                "written": int(m.get("epoch") or now),
                "ok_at_write": bool(any_now),  # 第一次见到时判"写入时是否满足"
                "status": "pending",
            },
        )
        if st["status"] != "pending":
            continue
        if name in revoked:
            st["status"] = "revoked"
            log.append({"mark": name, "status": "revoked", "epoch": now})
            continue
        if not st["ok_at_write"] or not any_now:
            st["status"] = "expired"
            log.append(
                {
                    "mark": name,
                    "status": "expired",
                    "epoch": now,
                    "why": "写入时或当前不满足 G-1/G-2/G-3",
                    "ok_now": ok_now,
                }
            )
            continue
        age = now - int(st["written"])
        if age >= DELIBERATION:
            st["status"] = "honored"
            log.append({"mark": name, "status": "honored", "epoch": now, "age": age})
            honor = name
    return log, honor
