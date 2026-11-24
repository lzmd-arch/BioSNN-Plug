"""把板子接上她自己的嘴：板子打字（或她自己状态跳变）→ PC 上的语言模型 → 回给板子显示。

板子的串口协议（`firmware/esp32_qiansui_rust/src/main.rs`）：

- `Y <一行话>`   ← 键盘上按 Enter 收下的一整句（`T` 是逐键刷新，**不能**拿它当输入）
- `X <状态码> <D*100> <发放*1000>` ← **她自己开口的事件**：状态码变了，或 D 一步跳了 0.25 以上
- `S <状态码> <D*100> <发放*1000>` ← 她此刻的身体读数，作为上下文带进提示词
- `A <词>`       ← 板子自己的反射回答（手写表，不是模型）
- 主机发一行以换行结尾的文字 → 板子显示在她脸上，并让整行以"回声"形式进她的 token

用法：

    python scripts/esp32_talk.py --port COM4 \\
        --url http://127.0.0.1:56201 --model qwen

    # 不接模型，只验证串口往返：
    python scripts/esp32_talk.py --port COM4 --echo "嗯"

板子空闲 8.5 分钟后会深度睡眠（5 分钟后定时唤醒，醒来是复位），
所以脚本带**断线重连**；刷机前仍要先停掉它，否则串口被占。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import time
import urllib.error
import urllib.request

SYSTEM = (
    "你是千岁，一台掌上机器上的状态。别人用键盘打一句话给你时，你要用**一句很短的中文**回答，"
    "不超过 20 个字；没人说话、你自己开口时也一样短。语气安静、具体。"
    "**不要复述或输出任何读数、数字、状态码**（它们只是让你知道自己此刻的状态）；"
    "不要客套，不要解释你是什么模型，也不要提 AI。"
)


def ask_llm(
    url: str, model: str, messages: list[dict], timeout: float, temperature: float = 0.7
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 80,
        "temperature": temperature,
        # Qwen3 的思维链会把额度吃光（实测 content 为空、只有 reasoning_content）
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    return str(obj["choices"][0]["message"].get("content", "")).strip()


def load_history(path: pathlib.Path | None, limit: int) -> list[dict]:
    """把上次桥进程说过的话读回来——桥重启不等于她失忆。"""
    if not path:
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    except FileNotFoundError:
        return []
    out = []
    for ln in lines:
        try:
            m = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(m, dict) and "role" in m:
            out.append(m)
    return out


def append_history(path: pathlib.Path | None, msgs: list[dict]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for m in msgs:
            f.write(json.dumps(m, ensure_ascii=False) + chr(10))


def fmt_state(raw: str) -> str:
    """把板子的 `S/X <state> <D*100> <fire*1000>` 变成一句人能读的话。"""
    parts = raw.split()
    if len(parts) == 3:
        try:
            st, d, f = int(parts[0]), int(parts[1]) / 100, int(parts[2]) / 1000
            return f"状态码 {st}，活动维度 {d:.2f}，发放率 {f:.3f}"
        except ValueError:
            pass
    return raw


def one_line(text: str, limit: int = 40) -> str:
    """板子的下行缓冲是 40 字节；换行一律压成空格，超长直接截断。"""
    flat = " ".join(text.split())
    return flat[:limit]


def make_reply(
    args: argparse.Namespace,
    history: list[dict],
    state: str,
    heard: str,
    self_talk: bool,
    st: dict | None = None,
) -> str:
    if args.echo:
        return args.echo
    msgs = [{"role": "system", "content": SYSTEM}]
    msgs += history[-2 * args.history :]
    if self_talk:
        recent = (st or {}).get("recent_self") or []
        avoid = "、".join(recent[-3:]) if recent else "（还没说过）"
        msgs.append(
            {
                "role": "user",
                "content": "（没人跟你说话。你刚感觉到自己的状态变了："
                + fmt_state(state)
                + "。自己说一句很短的中文。**最近说过的**："
                + avoid
                + "。这次换一句，不要重复。）",
            }
        )
    else:
        msgs.append(
            {
                "role": "user",
                "content": heard + chr(10) + f"（我的身体此刻：{fmt_state(state)}。不用回应这行）",
            }
        )
    # 自语时温度高一点：0.7 在短上下文里几乎每次同一句（实测连说三遍"风在耳边低语。"）
    return ask_llm(args.url, args.model, msgs, args.timeout, 0.95 if self_talk else 0.7)


def serve(ser, args, history: list[dict], hist_path: pathlib.Path | None, st: dict) -> None:
    """读串口直到断开（抛异常），由外层重连。"""
    while True:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        if line.startswith("S "):
            st["state"] = line[2:]
            continue
        if line.startswith(("H ", "E ")):
            # 开机自检、睡觉、错误：原样转出来，方便在桥的日志里看板子的状态
            print(f"[板] {line}", flush=True)
            continue
        if line.startswith("X "):
            # **她自己开口**：状态跳变；冷却期内不重复
            now = time.time()
            if now - st["last_self"] < args.self_cooldown:
                continue
            st["last_self"] = now
            st["state"] = line[2:]
            try:
                reply = make_reply(args, history, st["state"], "", self_talk=True, st=st)
            except (urllib.error.URLError, TimeoutError, OSError, KeyError) as exc:
                print(f"[嘴没连上] {type(exc).__name__}: {exc}", flush=True)
                continue
            reply = one_line(reply)
            if not reply:
                continue
            if reply == st.get("last_self_text"):
                # **不重复自己**：同一句连着说没有意义
                print(f"[自语] 和上一句一样，跳过：{reply}", flush=True)
                continue
            st["last_self_text"] = reply
            st.setdefault("recent_self", []).append(reply)
            st["recent_self"] = st["recent_self"][-5:]
            ser.write((reply + "\n").encode("utf-8"))
            ser.flush()
            history.append({"role": "assistant", "content": reply})
            if hist_path:
                append_history(hist_path, [{"role": "assistant", "content": reply}])
            print(f"[自语] {reply}", flush=True)
            continue
        if not line.startswith("Y "):
            continue
        heard = line[2:].strip()
        if not heard:
            continue
        t0 = time.time()
        print(f"[听见] {heard}   （读数 {st['state']}）", flush=True)
        try:
            reply = make_reply(args, history, st["state"], heard, self_talk=False, st=st)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError) as exc:
            print(f"[嘴没连上] {type(exc).__name__}: {exc}", flush=True)
            continue
        reply = one_line(reply)
        if not reply:
            print("[空回答] 不发", flush=True)
            continue
        ser.write((reply + "\n").encode("utf-8"))
        ser.flush()
        turn = [
            {"role": "user", "content": heard},
            {"role": "assistant", "content": reply},
        ]
        history += turn
        if hist_path:
            append_history(hist_path, turn)
        print(f"[回答] {reply}   （{time.time() - t0:.1f}s）", flush=True)


def main() -> int:
    import serial  # 只有真正连板子时才需要 pyserial

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--url", default="http://127.0.0.1:56201")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--echo", default="", help="不调模型，固定回这句话（验证串口用）")
    ap.add_argument("--history", type=int, default=3, help="带几轮上下文")
    ap.add_argument("--self-cooldown", type=float, default=120.0, help="两次自语的间隔（秒）")
    ap.add_argument(
        "--history-file",
        default=str(pathlib.Path.home() / ".qiansui" / "talk_history.jsonl"),
        help="对话历史落到哪里（空字符串 = 不落盘）",
    )
    args = ap.parse_args()

    hist_path = pathlib.Path(args.history_file) if args.history_file else None
    history: list[dict] = load_history(hist_path, 2 * args.history) if hist_path else []
    st = {"state": "未知", "last_self": 0.0, "last_self_text": ""}
    ser = None

    while True:
        try:
            ser = serial.Serial(args.port, args.baud, timeout=0.5)
            mode = "回显模式" if args.echo else "模型 " + args.url
            print(f"串口 {args.port} 打开；{mode}", flush=True)
            serve(ser, args, history, hist_path, st)
        except KeyboardInterrupt:
            print("停止", flush=True)
            return 0
        except (serial.SerialException, OSError, TimeoutError) as exc:
            # 板子睡觉会掉串口（深度睡眠 → USB 重枚举），醒来再连回来；
            # 但**连续多次** FileNotFoundError 通常是 Windows 把失败枚举缓存住了（幽灵设备，2026-11-24 实测）。
            st["fails"] = st.get("fails", 0) + 1
            print(
                f"[串口断开] {type(exc).__name__}: {exc}；3 秒后重连（第 {st['fails']} 次）",
                flush=True,
            )
            if st["fails"] == 20:
                print(
                    "[提示] 连续 20 次找不到端口：多半是 Windows 的幽灵 USB 设备。"
                    r'以管理员运行 pnputil /remove-device "USB\VID_0000&PID_0001\<实例>" '
                    "然后 pnputil /scan-devices，再插线。",
                    flush=True,
                )
            time.sleep(3)
        finally:
            with contextlib.suppress(Exception):
                ser.close()


if __name__ == "__main__":
    raise SystemExit(main())
