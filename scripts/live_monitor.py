"""她的**实时监测前端**：一个本机看板（只读、只连 127.0.0.1）。

数据来源两种，按可用性自动选：

1. **实时快照**（首选）：`life_run.py --live-json PATH` 每纪元原子写一份小 JSON；
2. **最新档案**（兜底）：`千岁档案馆/SiG*/arc/*.json` 里 mtime 最新的那份——
   粒度是检查点间隔（默认 40 纪元），页面上会标出来。

用法::

    python scripts/life_run.py ... --live-json sweep_results/live/x.json
    python scripts/live_monitor.py --json sweep_results/live/x.json --port 8787
    # 然后浏览器开 http://127.0.0.1:8787/

只用标准库；**不联网**（默认只绑 127.0.0.1）。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "scripts" / "monitor" / "index.html"

#: 事件行白名单：日志里**值得上板**的那些（其余是噪声）
EVENT_RE = re.compile(
    r"(救援|换档|抖动|休眠|终止器|生存否决|出生标定|世界之声|动力学失败|"
    r"她把|停止|崩溃|Traceback)"
)


def read_live(path: pathlib.Path | None) -> dict | None:
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def newest_archive() -> pathlib.Path | None:
    """兜底：档案馆里 mtime 最新的 `-final.json` 或检查点。"""
    best: pathlib.Path | None = None
    for p in (pathlib.Path.home() / "Desktop" / "千岁档案馆").glob("SiG*/arc/*.json"):
        if best is None or p.stat().st_mtime > best.stat().st_mtime:
            best = p
    return best


def archive_snapshot(path: pathlib.Path) -> dict | None:
    """把一份档案折成与实时快照同形的 dict（粒度粗，页面上要标出来）。"""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    q = [
        x for x in (d.get("quantities") or []) if isinstance(x, dict) and x.get("epoch") is not None
    ]
    if not q:
        return None
    last = q[-1]
    telo = last.get("telomere")
    return {
        "epoch": last.get("epoch"),
        "D": last.get("D"),
        "firing": last.get("firing"),
        "E": last.get("E"),
        "telomere": telo,
        "telomere_frac": (
            round(float(telo) / float(d.get("telomere_t0") or 20741.53), 5)
            if isinstance(telo, (int, float))
            else None
        ),
        "sleeping": bool(last.get("sleeping")),
        "state": d.get("life_state") or ("睡眠中" if last.get("sleeping") else "存活"),
        "scale": last.get("scale_eff"),
        "rate_std": last.get("rate_std"),
        "rsi_sr": d.get("awake_rsi_sr_median"),
        "rsi_gain": None,
        "awake_epochs": d.get("awake_epochs"),
        "sleep_epochs": d.get("sleep_epochs"),
        "awake_firing_median": d.get("awake_firing_median"),
        "n_edit_try": d.get("n_edit_try"),
        "n_edit_ok": d.get("n_edit_ok"),
        "n_resizes": d.get("n_resizes"),
        "n_goal_edits": d.get("n_goal_edits"),
        "n_struct_edits": d.get("n_struct_edits"),
        "n_host_requests": d.get("n_host_requests"),
        "events": [
            {"kind": e.get("kind"), "index": e.get("index")} for e in (d.get("events") or [])[-6:]
        ],
        "said": [x.get("text") for x in (d.get("say_log") or [])[-3:]],
        "engine": (d.get("resume") or {}).get("engine_impl") or d.get("engine_impl"),
        "individual": str(d.get("individual") or "")[:16],
        "tag": (pathlib.Path(d.get("ls", {}).get("archive") or path).stem),
        "ts": path.stat().st_mtime,
        "_source": "archive",
        "_epochs": len(q),
    }


class State:
    """进程内的环形历史：页面开着就有线，关着也不影响她。"""

    def __init__(self, live: pathlib.Path | None, log: pathlib.Path | None, keep: int = 600):
        self.live = live
        self.log = log
        self.hist: deque[dict] = deque(maxlen=keep)
        self.lock = threading.Lock()
        self._backfill()

    def _backfill(self) -> None:
        """**先把这位个体自己的档案历史铺进线里**（最多 keep 个点）。

        两条**必须**（都是实测踩到的）：

        1. **按 individual 过滤**：档案馆里同时有很多位，拿"最新那份"会把别人的轨迹画到她图上；
        2. **只解析最近几份**：`arc/` 下有几百个 1 MB 级的 JSON，全解析会让服务启动卡几分钟。
        """
        live = read_live(self.live)
        want = str((live or {}).get("individual") or "")[:16]
        files = sorted(
            (pathlib.Path.home() / "Desktop" / "千岁档案馆").glob("SiG*/arc/*.json"),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )[:20]
        for f in files:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if want and str(d.get("individual") or "")[:16] != want:
                continue
            q = [
                x
                for x in (d.get("quantities") or [])
                if isinstance(x, dict) and x.get("epoch") is not None
            ]
            for x in q[-self.hist.maxlen :]:
                self.hist.append(
                    {
                        "epoch": x.get("epoch"),
                        "D": x.get("D"),
                        "firing": x.get("firing"),
                        "E": x.get("E"),
                        "t": None,
                    }
                )
            return

    def current(self) -> dict:
        snap = read_live(self.live)
        source = "live"
        if snap is None:
            arc = newest_archive()
            snap = archive_snapshot(arc) if arc is not None else None
            source = "archive" if snap is not None else "none"
        if snap is None:
            return {"snapshot": None, "series": [], "events": [], "source": "none"}
        with self.lock:
            if not self.hist or self.hist[-1].get("epoch") != snap.get("epoch"):
                self.hist.append(
                    {
                        "epoch": snap.get("epoch"),
                        "D": snap.get("D"),
                        "firing": snap.get("firing"),
                        "E": snap.get("E"),
                        "t": snap.get("ts") or time.time(),
                    }
                )
            series = list(self.hist)
        events: list[str] = []
        if self.log is not None and self.log.exists():
            try:
                tail = self.log.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]
                events = [ln.strip() for ln in tail if EVENT_RE.search(ln)][-12:]
            except Exception:
                events = []
        return {"snapshot": snap, "series": series, "events": events, "source": source}


def make_handler(state: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 安静
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                body = json.dumps(state.current(), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
                return
            if self.path in ("/", "/index.html"):
                try:
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                except Exception as e:
                    self._send(500, f"页面缺失：{e}".encode(), "text/plain; charset=utf-8")
                return
            self._send(404, b"404", "text/plain")

    return H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=pathlib.Path, default=None, help="`--live-json` 写到的那份")
    ap.add_argument("--log", type=pathlib.Path, default=None, help="她的日志（事件行从这儿摘）")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1", help="默认只绑本机；别改成 0.0.0.0")
    a = ap.parse_args()
    state = State(a.json, a.log)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    print(f"她在这：http://{a.host}:{a.port}/   （Ctrl+C 停）", flush=True)
    import contextlib

    with contextlib.suppress(KeyboardInterrupt):
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
