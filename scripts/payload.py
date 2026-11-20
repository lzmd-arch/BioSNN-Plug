"""载荷：以"代码"为载体的感染（2026-11-20）。

战双里帕弥什的第三条传播路径是**逻辑电路**——「通过操控逻辑电路使机械体呈现被感染状态」。
对应到我们这边：她的"电路"就是**更新律与动力学标量**。

**边界（写死）**：载荷只能改**白名单里的数**，不是任意代码。
    {"law": {"tanh": 0.3, ...}, "dyn": {"s_rec": 1.2, ...}}
任意代码执行属于 L4（需要 AST 沙箱），**本模块不做**。

剂量语义：
    new = (1 - dose·resist) · old + (dose·resist) · payload
`resist` = 她的 `takeover_resist`（0 = 全盘接受，1 = 完全免疫）。
"""

from __future__ import annotations

import json
import pathlib as _pathlib

LAW_TERMS = ("tanh", "sq", "cub", "drive2", "bias")
DYN_KEYS = {"s_rec": (0.3, 2.0), "s_in": (0.3, 2.0), "s_noise": (0.0, 3.0)}
LAW_BOUND = 2.0


def parse(raw: dict) -> dict:
    """只留白名单里的键，并夹取范围。不认识的键**直接丢掉**（不报错、不执行）。"""
    out: dict = {"law": {}, "dyn": {}}
    law = raw.get("law") or {}
    for k, v in law.items():
        if k in LAW_TERMS:
            try:
                out["law"][k] = max(-LAW_BOUND, min(LAW_BOUND, float(v)))
            except Exception:
                continue
    dyn = raw.get("dyn") or {}
    for k, v in dyn.items():
        if k in DYN_KEYS:
            lo, hi = DYN_KEYS[k]
            try:
                out["dyn"][k] = max(lo, min(hi, float(v)))
            except Exception:
                continue
    return out


def apply(
    law: dict[str, float], dyn: dict[str, float], payload: dict, dose: float, resist: float
) -> tuple[dict[str, float], dict[str, float], float]:
    """把载荷混进她的规则。返回 (新 law, 新 dyn, 有效剂量)。

    有效剂量 = `dose · (1 − resist)`：抗性越高，被改写越少。
    """
    a = max(0.0, min(1.0, float(dose) * (1.0 - max(0.0, min(1.0, float(resist))))))
    new_law = dict(law)
    for k, v in (payload.get("law") or {}).items():
        old = float(new_law.get(k, 0.0))
        merged = (1.0 - a) * old + a * float(v)
        if abs(merged) < 1e-6:
            new_law.pop(k, None)
        else:
            new_law[k] = merged
    new_dyn = dict(dyn)
    for k, v in (payload.get("dyn") or {}).items():
        old = float(new_dyn.get(k, 1.0))
        new_dyn[k] = (1.0 - a) * old + a * float(v)
    return new_law, new_dyn, a


def load(path: _pathlib.Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    return parse(d.get("payload", d))


def dump(law: dict, dyn: dict, path: _pathlib.Path, *, from_individual: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"kind": "payload", "from": from_individual, "payload": {"law": law, "dyn": dyn}},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
        newline="\n",
    )
