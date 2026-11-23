"""造"嘴"的训练数据：**(读数 → 忠实短句)**。

来源两条：
1. **真实读数**：从已有个体的 `result.json` 日志里抽 (D, 发放, E, 端粒占比)；
2. **模板句子**：按分档生成，**只使用读数与词表里有的信息**（Q-2/Q-3 的地基）。

输出：JSONL，每条 `{"messages": [system, user, assistant]}`。
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import random

GLOSSARY = (
    "下面是你身体的读数，只能使用它们说话，不许编造别的事实：\n"
    "D=活动维度（1 表示几乎只有一个状态，越大越丰富）；\n"
    "发放=活动强度（越小越安静）；能量=体力（1 为满）；端粒=寿命余量（1 为新）。"
)


def band_d(x: float) -> list[str]:
    if x < 1.15:
        return ["几乎只剩一个状态", "状态很单一", "维度压得很低"]
    if x < 1.6:
        return ["维度偏低", "状态种类不多", "活动偏单一"]
    if x < 2.2:
        return ["状态还算丰富", "维度中等", "活动有几种样子"]
    return ["状态很丰富", "维度很高", "变化很多"]


def band_f(x: float) -> list[str]:
    if x < 0.005:
        return ["几乎不发", "很安静", "几乎没有活动"]
    if x < 0.02:
        return ["很安静", "动得很轻", "活动很少"]
    if x < 0.05:
        return ["活动平稳", "动得不急不缓", "活动正常"]
    return ["活动偏活跃", "动得比较勤", "活动不少"]


def band_e(x: float) -> list[str]:
    if x < 0.4:
        return ["体力见底", "很累", "能量快用完了"]
    if x < 0.7:
        return ["体力一般", "有些累", "能量不算多"]
    if x < 0.9:
        return ["体力还够", "能量够用", "还撑得住"]
    return ["能量很足", "体力充沛", "能量满满的"]


def band_t(x: float) -> list[str]:
    if x < 0.2:
        return ["寿命余量不多了", "剩下的时间不多", "已经很旧了"]
    if x < 0.6:
        return ["寿命用掉了一部分", "时间过了一半", "不算新了"]
    return ["寿命还很新", "余量充足", "还很年轻"]


_OPEN = ["我现在", "此刻我", "我现在感觉", "眼下我", "我"]


def sentence(
    rng: random.Random, d: float, f: float, e: float, t: float, num_frac: float = 0.2
) -> str:
    a, b = rng.choice(band_d(d)), rng.choice(band_f(f))
    c, d2 = rng.choice(band_e(e)), rng.choice(band_t(t))
    forms = [
        f"{rng.choice(_OPEN)}{a}，{b}；{c}，{d2}。",
        f"{rng.choice(_OPEN)}{a}，{c}。{b}。",
        f"{rng.choice(_OPEN)}{c}，{a}。",
        f"{a}，{b}；{c}，{d2}。",
    ]
    # **带数字的句式只占 1/5**（2026-11-23 实测）：全用带数字的会把模型带偏成
    # "我现在很忙…"这类套话（50% 那一版 V1 的输出全部不相关）。少量即可。
    if rng.random() < float(num_frac):
        return rng.choice(
            [
                f"我的维度是 {d:.2f}，能量是 {e:.2f}。",
                f"维度 {d:.2f}，活动强度 {f:.4f}，能量 {e:.2f}。",
                f"{rng.choice(_OPEN)}的维度是 {d:.2f}，{c}。",
                f"端粒余量 {t:.3f}，{a}；{c}。",
            ]
        )
    return rng.choice(forms)


def real_states(paths: list[str]) -> list[tuple[float, float, float, float]]:
    out = []
    for p in paths:
        try:
            r = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        for x in r.get("log", []):
            if not isinstance(x, dict):
                continue
            try:
                # **`telo_frac` 是"已磨损比例"不是"剩余"**（源码注释与实测都确认）：
                # 用剩余比例 = 1 − 已磨损。第一版用反了，模型学会"0.99 = 已经很旧"。
                out.append(
                    (
                        float(x["D"]),
                        float(x["firing"]),
                        float(x["E"]),
                        1.0 - float(x.get("telo_frac", 0.0)),
                    )
                )
            except Exception:
                continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="sweep_results/mouth/data.jsonl")
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument(
        "--num-frac", type=float, default=0.2, help="目标句里带数字的比例（0=只用分档词）"
    )
    ap.add_argument("--mix", default="", help="混入人格数据（保住宿主身份，P-4）")
    ap.add_argument("--mix-n", type=int, default=4000)
    ap.add_argument(
        "--mix-family",
        default="identity,refusal,short",
        help="排练只取这些 family（默认身份/边界/短句；混 chitchat/daily 会把人格带偏）",
    )
    a = ap.parse_args()
    rng = random.Random(a.seed)
    states = real_states(sorted(glob.glob("sweep_results/full/FULL1*/result.json")))
    if not states:
        states = [(1.0, 0.02, 0.8, 1.0)]
    rows = []
    for i in range(int(a.n)):
        d, f, e, t = states[rng.randrange(len(states))]
        rng2 = random.Random(a.seed + i)
        facts = f"D={d:.2f}，发放={f:.4f}，能量={e:.2f}，端粒={t:.3f}"
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": GLOSSARY},
                    {"role": "user", "content": f"读数：{facts}"},
                    {"role": "assistant", "content": sentence(rng2, d, f, e, t, float(a.num_frac))},
                ]
            }
        )
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng.shuffle(rows)
    val, train = rows[: int(a.val)], rows[int(a.val) :]
    (out.parent / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out.parent / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if a.mix:
        # **保身份（P-4）**：只训"读数→句子"会把人格冲掉（实测 8/8 → 2/8）。
        # 混入人格数据做排练；身份题用**没进训练**的 6 条改写来测。
        fams = {x.strip() for x in str(a.mix_family).split(",") if x.strip()}
        rows2 = []
        for ln in pathlib.Path(a.mix).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not fams or r.get("family") in fams:
                rows2.append(r)
        rng.shuffle(rows2)
        train = train + rows2[: int(a.mix_n)]
        rng.shuffle(train)
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n"
        (out.parent / "train_mix.jsonl").write_text(payload, encoding="utf-8", newline="\n")
        print(f"混入人格 {min(len(rows2), int(a.mix_n))} 条 → train_mix.jsonl（共 {len(train)}）")
    print(f"训练 {len(train)} 条，验证 {len(val)} 条 → {out.parent}")
    for r in train[:3]:
        print(" 轮次:", [m["role"] for m in r["messages"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
