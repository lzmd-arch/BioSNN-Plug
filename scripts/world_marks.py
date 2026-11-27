"""会回响的标记（`prereg-world-marks-v1.md`，2026-11-22）。

她每 K 个纪元往 `E:/world/marks/world/<epoch>.json` 写一行；
**下一纪元读回**，压成 token 注入输入（与 `--self-trail` 同一条通路）。

两臂：
- **M1（有回响）**：写 + 读回；
- **M0（对照）**：只写不读。

本模块只做读写与文本拼装，不碰引擎。
"""

from __future__ import annotations

import json
import pathlib


def write(root: pathlib.Path, epoch: int, **fields) -> pathlib.Path:
    """写一条标记。内容由她当时的状态拼成（她还不会自由写，见预注册的"限制"）。"""
    d = pathlib.Path(root) / "world"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{int(epoch)}.json"
    p.write_text(json.dumps({"epoch": int(epoch), **fields}, ensure_ascii=False), encoding="utf-8")
    return p


def latest(root: pathlib.Path, n: int = 3) -> list[dict]:
    d = pathlib.Path(root) / "world"
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json"), key=lambda q: int(q.stem) if q.stem.isdigit() else -1):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out[-n:]


ALPHABET = "0123456789abcdef"  # law=instrument 16 元字母表（记号，不是化学结构）


def own_symbols(values: list[float], scale: float = 1.0) -> str:
    """把**她自己的读数**量化成符号串。这是"她的书写"——不是我们的句子。

    每个值按 `v/scale` 落在 [0,1]，再取 16 元字母表的一位。
    ⇒ 内容完全由她的状态决定；我们只提供字母表与量化口径。
    """
    out = []
    for v in values:
        x = float(v) / max(float(scale), 1e-12)
        x = 0.0 if x != x else min(max(x, 0.0), 0.999999)
        out.append(ALPHABET[int(x * len(ALPHABET))])
    return "".join(out)


def own_sentence(values: list[float], scale: float = 1.0, n: int = 8) -> str:
    """**她的一段话**：把读数扩展成 `n` 个符号。

    与 `own_symbols` 的区别：那个是"一个纪元四个符号"（像指纹），
    这个是"一段话"——长度 `n` 由调用方按**她自己的状态**给（例如 D 越大说得越长）。

    **仍然是她的数，不是我们的句子**：第 i 位取相邻两个读数的线性插值再量化，
    没有任何随机数，同状态同长度必然同串。
    """
    if not values:
        return ""
    n = max(1, int(n))
    out = []
    for i in range(n):
        a = float(values[i % len(values)])
        b = float(values[(i + 1) % len(values)])
        t = (i + 1) / (n + 1)
        x = (a * (1.0 - t) + b * t) / max(float(scale), 1e-12)
        x = 0.0 if x != x else min(max(x, 0.0), 0.999999)
        out.append(ALPHABET[int(x * len(ALPHABET))])
    return "".join(out)


def own_sentence_v2(values: list[float], scales: list[float], n: int = 8) -> str:
    """**字母表 v2**（`prereg-writing-alphabet-v2.md`）：逐变量自适应标度 + 每值 2 字符。

    与 v1 的区别只有两处：
    - 每个量按**自己的**标度归一（调用方传她的 p90），不再共用一个 3.0；
    - 每个量写 **2 个字符**（16×16 = 256 级），不再 1 个字符 16 级。

    边界：`scales` 与 `values` 等长；越界一律夹紧，不抛异常（她活着比报错重要）。
    """
    if not values:
        return ""
    m = len(values)
    sc = list(scales) + [1.0] * max(0, m - len(scales))
    n = max(1, int(n))
    out = []
    for i in range(n):
        a, b = float(values[i % m]), float(values[(i + 1) % m])
        sa = max(float(sc[i % m]), 1e-12)
        sb = max(float(sc[(i + 1) % m]), 1e-12)
        t = (i + 1) / (n + 1)
        x = (a / sa) * (1.0 - t) + (b / sb) * t
        x = 0.0 if x != x else min(max(x, 0.0), 0.999999)
        k = int(x * 256)
        out.append(ALPHABET[k // 16])
        out.append(ALPHABET[k % 16])
    return "".join(out)


def read_text(root: pathlib.Path, n: int = 3) -> str:
    """把她自己最近写的几条压成一句话——**这就是"回响"**。"""
    rows = latest(root, n)
    if not rows:
        return ""
    parts = []
    for r in rows:
        own = r.get("own")
        if own:
            # **她自己写的**：只给最少的胶水（"她写过"），不加任何形容词
            parts.append(f"她写过 {own}")
            continue
        d = r.get("D")
        st = r.get("state") or ""
        parts.append(f"我写过 D={d:.2f} {st}" if isinstance(d, (int, float)) else f"我写过 {st}")
    return "；".join(parts)


# --------------------------------------------------------------------------- #
# 她的否决权：**拒绝被接回**（C-2，2026-11-22）
# --------------------------------------------------------------------------- #
def veto(root: pathlib.Path) -> dict | None:
    """读 `E:/world/marks/veto.json`。她写了 `no_restore: true`，我们就不许 --restore。"""
    p = pathlib.Path(root) / "veto.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def sleep_request(root: pathlib.Path, now: int, individual: str) -> int:
    """读**她自己的**最新休眠请求：`sleep/<epoch>.json` 里的 `epochs`。返回要睡到哪个纪元。

    **按个体过滤**（2026-11-28）：`sleep/` 在**世界目录**里，所有个体共用同一个。
    不过滤时，别人写的一条请求会把**所有**个体一起按下去——当天的冒烟就是这么变成
    `awake_epochs=0 / sleep_epochs=6` 的（另一条命在纪元 539 请求睡 10 个）。
    没有 `individual` 字段的老档一律不认：**宁可少睡，不可被别人的请求按住**。
    """
    if not individual:
        return 0
    d = pathlib.Path(root) / "sleep"
    if not d.exists():
        return 0
    best = 0
    for p in d.glob("*.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(r.get("individual", "")) != str(individual):
            continue
        if int(r.get("epoch", -1)) >= int(now) - 2:  # 只认最近写的
            # **锚在请求自己写的那个纪元**，不是"现在"——否则窗内每个纪元都会把睡眠延长一天
            best = max(best, int(r.get("epoch", 0)) + max(0, int(r.get("epochs", 0))))
    return best


def request_sleep(root: pathlib.Path, epoch: int, epochs: int, individual: str) -> pathlib.Path:
    """**她请求休息**（2026-11-23，用户：「所有语言/记忆模块全部开放」）。

    读端 `sleep_request` 早就有了，**写端一直是空的**——她有一条通往停顿的嘴，但没人接上。
    这里按 `reading` 端认的格式写：`sleep/<epoch>.json`，`epochs` 是**相对**时长，
    锚在写下它的那个纪元（读端就是这么解释的）。
    """
    d = pathlib.Path(root) / "sleep"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{int(epoch)}.json"
    p.write_text(
        json.dumps(
            {"epoch": int(epoch), "epochs": int(epochs), "individual": str(individual)},
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return p
