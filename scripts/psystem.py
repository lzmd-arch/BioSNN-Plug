"""膜计算（P 系统）：用**规则**而不是数值混合来转运（2026-11-21）。

**为什么**：`--colony` 的池间转运是"按秩混合"——一个剂量参数。
P 系统给的是**离散规则 + 多重集**：`(a, in)` / `(a, out)` / `a -> b`，
每一步都枚举得到、可审计、可重放。这正是"感染是规则而不是剂量"的形态。

本模块是最小演化-通信 P 系统：

    Membrane(name, content={"a": 2}, rules=[("a", "in"), ("b", "out"), ("a->b", None)])

**不接进生命环**：先作为离线对照（数值混合 vs 规则转运），判过再谈接线。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Membrane:
    name: str
    content: dict[str, int] = field(default_factory=dict)
    parent: Membrane | None = None
    children: list[Membrane] = field(default_factory=list)

    def add(self, sym: str, n: int = 1) -> None:
        self.content[sym] = self.content.get(sym, 0) + n

    def take(self, sym: str, n: int = 1) -> bool:
        if self.content.get(sym, 0) >= n:
            self.content[sym] -= n
            if self.content[sym] == 0:
                del self.content[sym]
            return True
        return False


def symport_in(m: Membrane, sym: str, n: int = 1) -> bool:
    """从父膜吸收 `n` 个 `sym`。"""
    if m.parent is None or not m.parent.take(sym, n):
        return False
    m.add(sym, n)
    return True


def symport_out(m: Membrane, sym: str, n: int = 1) -> bool:
    """向父膜排出 `n` 个 `sym`。"""
    if m.parent is None or not m.take(sym, n):
        return False
    m.parent.add(sym, n)
    return True


def evolve(m: Membrane, src: str, dst: str, n: int = 1) -> bool:
    """膜内重写 `src -> dst`。"""
    if not m.take(src, n):
        return False
    m.add(dst, n)
    return True


def step(membrane: Membrane, rules: list[tuple]) -> list[str]:
    """执行一遍规则；返回实际触发的事件（可审计）。"""
    fired = []
    for kind, sym, n in rules:
        if kind == "in" and symport_in(membrane, sym, n):
            fired.append(f"{membrane.name}: {sym} in x{n}")
        elif kind == "out" and symport_out(membrane, sym, n):
            fired.append(f"{membrane.name}: {sym} out x{n}")
        elif kind == "evolve":
            src, dst = sym
            if evolve(membrane, src, dst, n):
                fired.append(f"{membrane.name}: {src}->{dst} x{n}")
    return fired
