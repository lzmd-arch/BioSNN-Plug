"""她的**实时监测 + 出生控制台**：一个本机看板（只连 127.0.0.1）。

两件事：

1. **看**：`life_run.py --live-json PATH` 每纪元原子写一份小 JSON；这里把它和日志尾折成状态。
   没有实时快照时退回"最新档案"（粒度 = 检查点间隔，页面上会标出来）。
2. **生**：`POST /api/spawn` 按**白名单 schema** 拼 `argv`（不过 shell），起一位新个体；
   `POST /api/stop` 停一位。**运行中的个体不能改参数**——`life_run` 的参数是启动时解析的，
   这个面板不假装能热改：要改就生新的。

用法::

    python scripts/life_run.py ... --live-json sweep_results/live/x.json
    python scripts/live_monitor.py --runs-dir sweep_results/live --port 8787
    # 浏览器开 http://127.0.0.1:8787/

只用标准库；**不联网**（默认只绑 127.0.0.1）。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import re
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "scripts" / "monitor" / "index.html"
LIFE = ROOT / "scripts" / "life_run.py"
ARCHIVE = pathlib.Path.home() / "Desktop" / "千岁档案馆"

#: 事件行白名单：日志里**值得上板**的那些（其余是噪声）
EVENT_RE = re.compile(
    r"(救援|换档|抖动|休眠|终止器|生存否决|出生标定|世界之声|动力学失败|"
    r"她把|停止|崩溃|Traceback)"
)
TAG_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")

# ------------------------------------------------------------------ #
# 出生表单的 **schema**（唯一可信来源：页面只提交这些键，服务端只拼这些旗标）
# ------------------------------------------------------------------ #
#: 分组 → 字段。`kind`：int / float / bool / enum / text。
sys.path.insert(0, str(ROOT))  # 直接跑脚本时 sys.path[0] 是 scripts/，不是仓库根
from scripts.monitor_schema import SCHEMA  # noqa: E402

#: 旗标 → (kind)，供 `/api/spawn` 校验。页面永远只能提交这些键。
_FIELDS = {f["key"]: f for grp in SCHEMA.values() for f in grp}


def build_argv(form: dict, runs_dir: pathlib.Path) -> list[str]:
    """把表单折成 argv。**不过 shell**；任何不在 schema 里的键一律拒。"""
    tag = str(form.get("tag", "")).strip()
    if not TAG_RE.match(tag):
        raise ValueError("tag 只能用字母数字和 _ . -（≤40 字）")
    argv = [sys.executable, "-u", str(LIFE)]
    for k, v in form.items():
        if k == "tag":
            continue
        f = _FIELDS.get(k)
        if f is None or f["flag"] is None:
            continue
        if v is None or v == "":
            continue
        kind = f["kind"]
        if kind == "bool":
            if not bool(v):
                argv += [f["flag"], "0"]
            continue
        if kind == "int":
            argv += [f["flag"], str(int(v))]
        elif kind == "float":
            argv += [f["flag"], repr(float(v))]
        elif kind == "enum":
            if str(v) not in f["choices"]:
                raise ValueError(f"{k} 只能取 {f['choices']}")
            argv += [f["flag"], str(v)]
        else:
            raise ValueError(f"{k} 不是可提交的字段")
    argv += [
        "--tag",
        tag,
        "--out",
        str(runs_dir / tag),
        "--live-json",
        str(runs_dir / f"{tag}.json"),
    ]
    return argv


class Runs:
    """出生登记 + 进程表。跑完的进程留在表里（只用来显示"已结束"）。"""

    def __init__(self, runs_dir: pathlib.Path):
        self.dir = runs_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.procs: dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()

    def spawn(self, form: dict) -> dict:
        tag = str(form.get("tag", "")).strip()
        argv = build_argv(form, self.dir)
        log = self.dir / f"{tag}.log"
        with self.lock:
            old = self.procs.get(tag)
            if old is not None and old.poll() is None:
                raise ValueError(f"{tag} 还在跑（先停它，或换个名字）")
            fh = log.open("a", encoding="utf-8")
            fh.write(f"\n=== {time.strftime('%H:%M:%S')} 出生：{' '.join(argv[2:])}\n")
            fh.flush()
            p = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
            self.procs[tag] = p
        return {"tag": tag, "pid": p.pid, "log": str(log)}

    def stop(self, tag: str) -> dict:
        with self.lock:
            p = self.procs.get(tag)
            if p is None or p.poll() is not None:
                return {"tag": tag, "stopped": False, "why": "没有在跑的进程"}
            p.terminate()
        return {"tag": tag, "stopped": True}

    def list(self) -> list[dict]:
        out: list[dict] = []
        with self.lock:
            for tag, p in self.procs.items():
                out.append({"tag": tag, "running": p.poll() is None, "pid": p.pid})
        seen = {x["tag"] for x in out}
        for f in sorted(self.dir.glob("*.json")):
            tag = f.stem
            if tag in seen:
                continue
            snap = _read_json(f)
            out.append(
                {
                    "tag": tag,
                    "running": False,
                    "pid": None,
                    "epoch": (snap or {}).get("epoch"),
                    "state": (snap or {}).get("state"),
                }
            )
        for x in out:
            snap = _read_json(self.dir / f"{x['tag']}.json")
            if snap:
                x.setdefault("epoch", snap.get("epoch"))
                x.setdefault("state", snap.get("state"))
            x.setdefault("label", x["tag"] + (" ●" if x.get("running") else ""))
        live_tags = {x["tag"] for x in out}
        for a in archive_rows():
            if a["tag"] not in live_tags:
                out.append({k: a[k] for k in ("tag", "label", "running", "pid", "epoch", "state")})
        return out  # 活的在前、档案在后（各自的顺序已经定好）


def _read_json(p: pathlib.Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


_ARC_CACHE: dict = {"t": 0.0, "rows": [], "busy": False}


def resolve_arc(spec: str) -> pathlib.Path | None:
    """`arc:SiG8/<name>.json` → 路径。"""
    if not spec.startswith("arc:"):
        return None
    rel = spec[4:].replace("\\", "/")
    p = ARCHIVE / rel
    return p if p.exists() else None


def _scan_archives(top: int = 80) -> None:
    """扫档案馆（**只在后台线程里跑**）。先按 mtime 取最近 top 份再解析：
    arc 下几百个 1 MB 的 JSON，全解析会把第一次请求拖到 30 s 以上（实测超时）。"""
    try:
        files = sorted(
            ARCHIVE.glob("SiG*/arc/*.json"), key=lambda f: f.stat().st_mtime, reverse=True
        )
        rows: list[dict] = []
        for f in files[:top]:
            try:
                st = f.stat()
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            argv = list(d.get("argv") or [])
            name = ""
            for k, a in enumerate(argv):
                if a == "--tag" and k + 1 < len(argv):
                    name = str(argv[k + 1])
            if not name:
                name = f.stem[:24]
            _st = str(d.get("life_state") or "")
            rows.append(
                {
                    # **用相对路径**（`SiG8/arc/xxx.json`）：tag 少了 `arc/` 这一层就解析不到（实测踩到）
                    "tag": f"arc:{f.relative_to(ARCHIVE).as_posix()}",
                    "label": (
                        f"[档案] {name} · {str(d.get('individual') or '')[:8]}"
                        f" · E{d.get('epochs_lived') or '?'}" + (f" · {_st}" if _st else "")
                    ),
                    "running": False,
                    "pid": None,
                    "epoch": d.get("epochs_lived"),
                    "state": d.get("life_state"),
                    "mtime": st.st_mtime,
                }
            )
        _ARC_CACHE["rows"] = rows
        _ARC_CACHE["t"] = time.time()
    finally:
        _ARC_CACHE["busy"] = False


def archive_rows(ttl: float = 60.0, top: int = 80) -> list[dict]:
    """**绝不阻塞请求**：过期就在后台刷新，先把手里有的返回。"""
    if time.time() - float(_ARC_CACHE["t"]) >= ttl and not _ARC_CACHE["busy"]:
        _ARC_CACHE["busy"] = True
        threading.Thread(target=_scan_archives, args=(top,), daemon=True).start()
    return _ARC_CACHE["rows"]


def newest_archive() -> pathlib.Path | None:
    best: pathlib.Path | None = None
    for p in ARCHIVE.glob("SiG*/arc/*.json"):
        if best is None or p.stat().st_mtime > best.stat().st_mtime:
            best = p
    return best


def archive_snapshot(path: pathlib.Path) -> dict | None:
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
        "tag": path.stem,
        "ts": path.stat().st_mtime,
        "_source": "archive",
        "_epochs": len(q),
    }


class State:
    """一位个体的视图：实时快照优先，档案兜底；环形历史给曲线。"""

    def __init__(self, runs_dir: pathlib.Path, keep: int = 600):
        self.dir = runs_dir
        self.hist: deque[dict] = deque(maxlen=keep)
        self.lock = threading.Lock()
        self.tag: str | None = None

    def _pick(self, tag: str | None) -> pathlib.Path | None:
        if tag and tag.startswith("arc:"):
            return resolve_arc(tag)
        if tag:
            # **指名道姓要这一位就不许退到别人**：她的 json 还没写出来时返回空，
            # 而不是把最新那份的读数挂在她的名字下面（2026-11-28 实测踩到）。
            p = self.dir / f"{tag}.json"
            return p if p.exists() else None
        cands = sorted(self.dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        return cands[0] if cands else None

    def current(self, tag: str | None) -> dict:
        p = self._pick(tag)
        # **档案要走折叠器**：原始 JSON 没有顶层 `epoch`（read_live 只适用于实时快照）
        is_arc = bool(tag and tag.startswith("arc:"))
        if p is not None and is_arc:
            snap = archive_snapshot(p)
        else:
            snap = _read_json(p) if p is not None else None
        source = "archive" if is_arc else "live"
        if snap is None:
            arc = newest_archive()
            snap = archive_snapshot(arc) if arc is not None else None
            source = "archive" if snap is not None else "none"
        if snap is None:
            return {"snapshot": None, "series": [], "events": [], "source": "none"}
        if self.tag != (tag or "") or (self.hist and self.hist[-1].get("_tag") != (tag or "")):
            self.hist.clear()
            self.tag = tag or ""
        with self.lock:
            if not self.hist or self.hist[-1].get("epoch") != snap.get("epoch"):
                self.hist.append(
                    {
                        "_tag": tag or "",
                        "epoch": snap.get("epoch"),
                        "D": snap.get("D"),
                        "firing": snap.get("firing"),
                        "E": snap.get("E"),
                        "t": snap.get("ts") or time.time(),
                    }
                )
            series = list(self.hist)
        events: list[str] = []
        log = (self.dir / f"{(tag or '')}.log") if tag else None
        if log is not None and log.exists():
            try:
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]
                events = [ln.strip() for ln in tail if EVENT_RE.search(ln)][-12:]
            except Exception:
                events = []
        if source == "archive" and not events:
            # 档案没有日志：把她链上的事件接上（只看类型与位置）
            events = [f"{e.get('kind')} @{e.get('index')}" for e in (snap.get("events") or [])]
        return {"snapshot": snap, "series": series, "events": events, "source": source}


def make_handler(state: State, runs: Runs):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(
                code,
                json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self):
            path, _, query = self.path.partition("?")
            tag = None
            for part in query.split("&"):
                if part.startswith("run="):
                    # **要解码**：浏览器会把 `arc:` 的冒号编成 %3A（实测踩到）
                    tag = unquote(part[4:])
            if path.startswith("/api/state"):
                self._json(200, state.current(tag))
                return
            if path.startswith("/api/schema"):
                self._json(200, {"groups": SCHEMA})
                return
            if path.startswith("/api/runs"):
                self._json(200, {"runs": runs.list()})
                return
            if path in ("/", "/index.html"):
                try:
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                except Exception as e:
                    self._send(500, f"页面缺失：{e}".encode(), "text/plain; charset=utf-8")
                return
            self._send(404, b"404", "text/plain")

        def do_POST(self):
            try:
                body = self._body()
            except Exception as e:
                self._json(400, {"ok": False, "why": f"body 不是 JSON：{e}"})
                return
            if self.path.startswith("/api/spawn"):
                try:
                    self._json(200, {"ok": True, **runs.spawn(body)})
                except Exception as e:
                    self._json(400, {"ok": False, "why": f"{type(e).__name__}: {e}"})
                return
            if self.path.startswith("/api/stop"):
                tag = str(body.get("tag") or "")
                if not TAG_RE.match(tag):
                    self._json(400, {"ok": False, "why": "tag 不合法"})
                    return
                self._json(200, {"ok": True, **runs.stop(tag)})
                return
            self._send(404, b"404", "text/plain")

    return H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=pathlib.Path, default=ROOT / "sweep_results" / "live")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1", help="默认只绑本机；别改成 0.0.0.0")
    a = ap.parse_args()
    runs = Runs(a.runs_dir)
    state = State(a.runs_dir)
    archive_rows(ttl=0.0)  # 预热档案馆索引（后台线程，不挡启动）
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state, runs))
    print(f"她在这：http://{a.host}:{a.port}/   （Ctrl+C 停）", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
