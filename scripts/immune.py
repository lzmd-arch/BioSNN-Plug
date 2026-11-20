"""人工免疫：否定选择检测器（2026-11-21）。

**为什么**：`net_guard` / `path_guard` 的白名单是**手写**的——那是"自我"的静态定义。
否定选择把"自我"换成**从她自己的历史里学出来的**：随机生成候选检测器，删掉与自我匹配的，
剩下的就是"非我"的探测器；命中后可以**亲和度成熟**（就地变异，扩大覆盖）。

用法：
    from scripts.immune import DetectorSet
    ds = DetectorSet(seed=1)
    ds.train(self_paths, n=64)      # 自我 = 她的历史访问
    ds.detect("/etc/passwd")       # True = 非我
"""

from __future__ import annotations

import random


def _tokens(path: str) -> set[str]:
    return set(str(path).replace("\\", "/").strip("/").split("/"))


class DetectorSet:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.detectors: list[set[str]] = []

    def train(
        self, self_paths: list[str], n: int = 64, size: int = 2, extra: tuple[str, ...] = ()
    ) -> int:
        """否定选择：抽候选 token 组，**是某个自我路径的子集就删掉**，其余保留。

        `extra` 是自我之外的常见词（如 `etc`/`root`/`passwd`），用来保证检测器有词可用。
        """
        self_set = [_tokens(p) for p in self_paths]
        vocab = sorted({t for s in self_set for t in s} | set(extra))
        if len(vocab) < size:
            return 0
        self.detectors = []
        # **确定性覆盖**：先把 `extra`（非我词）的所有 size 元组都放进去，
        # 否则随机抽样会漏（64 个检测器只覆盖约一半的二元组）。
        from itertools import combinations

        for cand_t in combinations(sorted(set(extra) & set(vocab)), size):
            cand = set(cand_t)
            if not any(cand <= s for s in self_set):
                self.detectors.append(cand)
        for _ in range(n):
            cand = set(self.rng.sample(vocab, size))
            if any(cand <= s for s in self_set):  # 与自我匹配 ⇒ 删
                continue
            if cand not in self.detectors:
                self.detectors.append(cand)
        return len(self.detectors)

    def detect(self, path: str) -> bool:
        """路径里**完整包含**任一检测器 ⇒ 判为非我。"""
        t = _tokens(path)
        return any(d <= t for d in self.detectors)

    def mature(self, path: str, *, rate: float = 0.2) -> None:
        """亲和度成熟：命中的检测器就地变异一点（扩大覆盖）。"""
        for d in self.detectors:
            if d & _tokens(path) and self.rng.random() < rate:
                d.add(self.rng.choice(sorted(_tokens(path))))


NONSELF_WORDS = ("etc", "root", "passwd", "proc", "bin", "ssh", "shadow", "tmp", "..")


def default_self() -> list[str]:
    """她的数据根与工作区的典型路径（可被档案馆替换）。"""
    return [
        "Desktop/千岁档案馆/SiG6/arc",
        "Desktop/千岁档案馆/SiG6/birth",
        "sweep_results/longlife",
        "sweep_results/sig7",
        "refusals.json",
    ]
