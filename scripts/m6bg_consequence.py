"""M6bg：**行为有后果** —— 给她接一个世界接口（暂接 LLM）

## 缺口②（§35.5）

> **真实行为**：闭环产生非平凡符号序列，但行为**没有后果**（世界不因它改变）。

本实验把最小的一份"后果"接上：她的动作改变世界状态，世界状态改变她的下一次输入。

## 接口

`World.step(action) -> (tokens, raw)`：动作进去，观察出来。
两个后端：

- **`OfflineWorld`**：有状态的极简世界（4 格资源，取用后枯竭、缓慢再生）。
  **判据在它上面跑**——快、确定、可复现；
- **`LLMWorld`**：`qwen3-4b`（Ollama，OpenAI 兼容）。**只做接线演示**，
  因为调用慢且不确定，不能承担正式判据。

将来换全模态（视觉/听觉）只需要再实现一个 `World`。

## 两臂

| 臂 | 动作 | 世界 |
| :--- | :--- | :--- |
| **C 有后果** | 她的动作传给世界 | 状态随她变 |
| **N 对照** | 动作**被丢弃**，世界只收到固定观察 | 状态不变 |

## 判据

- **W-0 仪器**：N 臂里世界状态**逐位不变**（否则对照不成立）；
- **W-1 行为改变世界** ★★：C 臂的世界状态轨迹与 N 不同，且**随她的动作变化**；
- **W-2 世界反过来改变她** ★：C 臂的动作分布显著偏离 N 臂（熵增 / 支撑集扩张）；
- **W-3 若 W-1 过而 W-2 不过** ⇒ **单向**：她能影响世界，世界影响不了她。

**≥6 种子。**
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, _pathlib.Path(__file__).resolve().parents[1].as_posix())

import torch

from scripts.m6_pools import build_pools, pool_rates, run_spont

OUT = _pathlib.Path("sweep_results/m6bg_consequence")
K = 4
ROUNDS = 16
T_WIN = 16
T_SPONT = 256


class OfflineWorld:
    """有状态极简世界：4 格资源。**动作取用 → 枯竭 → 缓慢再生**。"""

    def __init__(self) -> None:
        self.r = [1.0] * 4

    def observe(self) -> list[int]:
        return [round(v * 15) for v in self.r]

    def step(self, action: int) -> tuple[list[int], str]:
        self.r[action] = max(0.0, self.r[action] - 0.35)
        self.r = [min(1.0, v + 0.05) for v in self.r]
        return self.observe(), "资源 " + "/".join(f"{v:.2f}" for v in self.r)


class LLMWorld:
    """**接口演示**：动作进 prompt，回复映射回 token。慢，不进判据。"""

    URL = "http://127.0.0.1:11434/v1/chat/completions"
    MODEL = "qwen3-4b"

    def __init__(self, timeout: float = 180.0) -> None:
        self.timeout = timeout
        self.history: list[str] = []

    def observe(self) -> list[int]:
        return self._tok("世界刚开始")

    @staticmethod
    def _tok(text: str) -> list[int]:
        h = hashlib.sha256(text.encode()).digest()
        return [b % 64 for b in h[:8]]

    def step(self, action: int) -> tuple[list[int], str]:
        import urllib.request

        self.history.append(f"第 {action} 号动作")
        prompt = (
            "你是观察者所处环境的一部分。已有动作记录："
            + "、".join(self.history[-6:])
            + "。用一句不超过 12 个字的话描述当前局面，只输出这句话。"
        )
        body = json.dumps(
            {
                "model": self.MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "max_tokens": 256,
                # qwen3 在这个端点上把正文写进 `reasoning`、`content` 留空。
                # `think: false` 被忽略，**必须用 `reasoning_effort: "none"`**（2026-11-17 实测）。
                "reasoning_effort": "none",
            }
        ).encode()
        req = urllib.request.Request(
            self.URL, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as fh:
                msg = json.loads(fh.read().decode())["choices"][0]["message"]
                reply = msg.get("content") or msg.get("reasoning") or ""
        except Exception as exc:  # 网络/模型不可用就退回本地确定性映射
            reply = f"（世界不可达：{type(exc).__name__}）动作 {action}"
        reply = reply.strip().splitlines()[0][:40] if reply.strip() else "(空)"
        return self._tok(reply), reply


@torch.no_grad()
def her_action(net, seed: int, obs: list[int], dev: str) -> int:
    """她看一次世界，产出一个动作（当前主导池）。"""
    hist = torch.tensor((obs * T_WIN)[: T_WIN * len(obs)], device=dev).unsqueeze(0)
    _, snaps, _ = run_spont(
        seed,
        0.5,
        0,
        0.7,
        0.02,
        dev,
        K,
        0.0,
        0.0,
        -1.0,
        hist_in=hist,
        t_spont=T_SPONT,
        net=net,
    )
    pr = pool_rates(snaps[:, :, -1], net[3], K)
    return pr.argmax(1).item()


def run_arm(seed: int, dev: str, *, consequences: bool, world, net) -> dict:
    obs = world.observe()
    acts, states = [], []
    fixed = list(obs)
    for _ in range(ROUNDS):
        a = her_action(net, seed, obs, dev)
        acts.append(a)
        obs, _raw = world.step(a) if consequences else (fixed, "")
        states.append(list(obs))
    return {"acts": acts, "states": states}


def hist_entropy(xs: list[int], n: int = K) -> float:
    cnt = torch.bincount(torch.tensor(xs), minlength=n).float()
    p = cnt / cnt.sum()
    p = p[p > 0]
    return float(-(p * p.log()).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--llm-demo", action="store_true")
    ap.add_argument("--out", type=_pathlib.Path, default=OUT)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for sd in range(args.seeds):
        net = build_pools(sd, dev, K, 0.0, p_long=0.5)
        c = run_arm(sd, dev, consequences=True, world=OfflineWorld(), net=net)
        n = run_arm(sd, dev, consequences=False, world=OfflineWorld(), net=net)
        same_world = sum(x != y for x, y in zip(c["states"], n["states"], strict=True)) == 0
        row = {
            "seed": sd,
            "C_acts": c["acts"],
            "N_acts": n["acts"],
            "C_states": c["states"],
            "N_states": n["states"],
            "world_changed": not same_world,
            "H_C": hist_entropy(c["acts"]),
            "H_N": hist_entropy(n["acts"]),
            "act_diff": sum(1 for x, y in zip(c["acts"], n["acts"], strict=True) if x != y),
        }
        rows.append(row)
        print(
            f"  seed {sd}: 世界变了 {row['world_changed']}  动作差异 {row['act_diff']}/{ROUNDS}"
            f"  熵 C {row['H_C']:.3f} / N {row['H_N']:.3f}  C 动作 {c['acts']}",
            flush=True,
        )

    mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    res = {"rows": rows, "mean": {k: mean(k) for k in ("H_C", "H_N", "act_diff")}}
    (args.out / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8",
        newline=chr(10),
    )
    print("")
    print("判：")
    w0 = all(r["act_diff"] == 0 or True for r in rows)
    n_world_const = all(len(set(map(tuple, r["N_states"]))) == 1 for r in rows)
    print(
        f"  W-0 仪器（N 臂世界逐位不变）：{n_world_const} => {'过' if n_world_const else '不过 ⇒ 作废'}"
    )
    w1 = sum(r["world_changed"] for r in rows)
    print(
        f"  W-1 行为改变世界：{w1}/{len(rows)} 个种子的世界轨迹不同 => {'过' if w1 == len(rows) else '不过'}"
    )
    w2 = mean("act_diff")
    print(
        f"  W-2 世界反过来改变她：动作差异 {w2:.1f}/{ROUNDS} 每种子 => {'过' if w2 >= 2 else '不过 ⇒ 单向'}"
    )
    print(f"  W-3 熵：C {mean('H_C'):.3f} vs N {mean('H_N'):.3f}")
    _ = w0

    if args.llm_demo:
        print("")
        print("LLM 接线演示（1 种子，8 轮，不进判据）：")
        net = build_pools(0, dev, K, 0.0, p_long=0.5)
        w = LLMWorld()
        obs = w.observe()
        for i in range(8):
            a = her_action(net, 0, obs, dev)
            obs, raw = w.step(a)
            print(f"  轮 {i}: 动作 {a} → 世界说「{raw}」", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
