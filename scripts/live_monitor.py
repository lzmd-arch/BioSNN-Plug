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
SCHEMA: dict[str, list[dict]] = {
    "出生": [
        {
            "key": "tag",
            "flag": None,
            "kind": "text",
            "default": "NEW",
            "help": "名字（日志/档案文件名）",
        },
        {"key": "net_seed", "flag": "--net-seed", "kind": "int", "default": 613, "help": "种子"},
        {"key": "epochs", "flag": "--epochs", "kind": "int", "default": 200, "help": "预算纪元"},
        {
            "key": "device",
            "flag": "--device",
            "kind": "enum",
            "choices": ["auto", "cpu", "cuda"],
            "default": "auto",
        },
        {
            "key": "engine_impl",
            "flag": "--engine-impl",
            "kind": "enum",
            "choices": ["py", "hybrid"],
            "default": "py",
        },
        {"key": "sleep_authority", "flag": "--sleep-authority", "kind": "bool", "default": True},
    ],
    "SiG8 器（基因组；出生后由她自己改写）": [
        {
            "key": "organs",
            "flag": "--organs",
            "kind": "int",
            "default": 169,
            "help": "器数（169 = SiG8）",
        },
        {"key": "slow_frac", "flag": "--slow-frac", "kind": "float", "default": None},
        {"key": "slow_tau", "flag": "--slow-tau", "kind": "float", "default": None},
        {"key": "slow_bias", "flag": "--slow-bias", "kind": "float", "default": None},
        {"key": "hetero_tau", "flag": "--hetero-tau", "kind": "float", "default": None},
        {"key": "conv_radius", "flag": "--conv-radius", "kind": "int", "default": None},
        {"key": "conv_gain", "flag": "--conv-gain", "kind": "float", "default": None},
        {"key": "basin_depth", "flag": "--basin-depth", "kind": "float", "default": None},
        {"key": "aniso", "flag": "--aniso", "kind": "float", "default": None},
        {"key": "pool_cross", "flag": "--pool-cross", "kind": "float", "default": None},
        {"key": "pool_fat", "flag": "--pool-fat", "kind": "float", "default": None},
        {"key": "pool_own", "flag": "--pool-own", "kind": "float", "default": None},
        {"key": "pool_tau_kappa", "flag": "--pool-tau-kappa", "kind": "float", "default": None},
        {"key": "pool_tau_target", "flag": "--pool-tau-target", "kind": "float", "default": None},
        {"key": "counter_gain", "flag": "--counter-gain", "kind": "float", "default": None},
        {"key": "counter_lag", "flag": "--counter-lag", "kind": "int", "default": None},
        {"key": "phase_gain", "flag": "--phase-gain", "kind": "float", "default": None},
    ],
    "胶质（G1′）": [
        {
            "key": "glia_gain",
            "flag": "--glia-gain",
            "kind": "float",
            "default": 0.2,
            "help": "推荐从 0.2 起",
        },
        {
            "key": "glia_mode",
            "flag": "--glia-mode",
            "kind": "enum",
            "choices": ["1", "2", "3"],
            "default": "3",
        },
        {"key": "glia_target", "flag": "--glia-target", "kind": "float", "default": 0.06},
        {
            "key": "glia_pause_edits",
            "flag": "--glia-pause-edits",
            "kind": "enum",
            "choices": ["0", "1", "2"],
            "default": "0",
        },
    ],
    "三大件": [
        {
            "key": "carry_state",
            "flag": "--carry-state",
            "kind": "bool",
            "default": True,
            "help": "状态海跨纪元",
        },
        {
            "key": "archive_body",
            "flag": "--archive-body",
            "kind": "bool",
            "default": True,
            "help": "表达体存档",
        },
        {
            "key": "inverse_device",
            "flag": "--inverse-device",
            "kind": "bool",
            "default": False,
            "help": "逆元装置族",
        },
        {"key": "inverse_beta", "flag": "--inverse-beta", "kind": "float", "default": None},
        {"key": "inverse_modes", "flag": "--inverse-modes", "kind": "int", "default": None},
    ],
    "权限（全开包可覆盖）": [
        {
            "key": "full_individual",
            "flag": "--full-individual",
            "kind": "bool",
            "default": True,
            "help": "全开总开关",
        },
        {"key": "all_permissions", "flag": "--all-permissions", "kind": "bool", "default": True},
        {"key": "self_edit", "flag": "--self-edit", "kind": "bool", "default": True},
        {"key": "grow", "flag": "--grow", "kind": "bool", "default": True},
        {"key": "merge", "flag": "--merge", "kind": "bool", "default": True},
        {"key": "neuron_authority", "flag": "--neuron-authority", "kind": "bool", "default": True},
        {"key": "goal_authority", "flag": "--goal-authority", "kind": "bool", "default": True},
        {"key": "law_self", "flag": "--law-self", "kind": "bool", "default": True},
        {"key": "dyn_authority", "flag": "--dyn-authority", "kind": "bool", "default": True},
        {"key": "self_select", "flag": "--self-select", "kind": "bool", "default": True},
        {"key": "self_history", "flag": "--self-history", "kind": "bool", "default": True},
        {
            "key": "end_mark",
            "flag": "--end-mark",
            "kind": "bool",
            "default": False,
            "help": "结束标记（她能写）",
        },
    ],
    "能力与机制": [
        {"key": "tools", "flag": "--tools", "kind": "bool", "default": True},
        {"key": "tool_formulas", "flag": "--tool-formulas", "kind": "bool", "default": True},
        {"key": "world_choice", "flag": "--world-choice", "kind": "bool", "default": True},
        {"key": "world_marks", "flag": "--world-marks", "kind": "bool", "default": True},
        {"key": "self_trail", "flag": "--self-trail", "kind": "bool", "default": True},
        {"key": "self_measure", "flag": "--self-measure", "kind": "bool", "default": True},
        {"key": "selfmodel", "flag": "--selfmodel", "kind": "bool", "default": True},
        {"key": "entities", "flag": "--entities", "kind": "bool", "default": True},
        {"key": "rank_coherence", "flag": "--rank-coherence", "kind": "bool", "default": True},
        {"key": "body_params", "flag": "--body-params", "kind": "bool", "default": True},
        {"key": "sleeve", "flag": "--sleeve", "kind": "bool", "default": True},
        {"key": "overdrive", "flag": "--overdrive", "kind": "bool", "default": True},
        {"key": "sonora", "flag": "--sonora", "kind": "bool", "default": True},
        {"key": "sediment_write", "flag": "--sediment-write", "kind": "bool", "default": True},
        {"key": "sediment_read", "flag": "--sediment-read", "kind": "bool", "default": True},
        {"key": "homeostat", "flag": "--homeostat", "kind": "float", "default": 1.0},
        {"key": "metab_income", "flag": "--metab-income", "kind": "bool", "default": True},
        {"key": "noise_homeostat", "flag": "--noise-homeostat", "kind": "bool", "default": True},
        {"key": "fire_homeostat", "flag": "--fire-homeostat", "kind": "bool", "default": True},
        {"key": "rescue", "flag": "--rescue", "kind": "bool", "default": True},
        {
            "key": "survive_ceiling",
            "flag": "--survive-ceiling",
            "kind": "float",
            "default": 0.0,
            "help": "生存护栏上限（0 = 自动：她的门槛−0.05）",
        },
        {"key": "rsi_holdout", "flag": "--rsi-holdout", "kind": "float", "default": 0.2},
        {"key": "rsi_holdout_epochs", "flag": "--rsi-holdout-epochs", "kind": "int", "default": 20},
        {"key": "constitution_every", "flag": "--constitution-every", "kind": "int", "default": 10},
        {"key": "archive_every", "flag": "--archive-every", "kind": "int", "default": 40},
        {
            "key": "llm",
            "flag": "--llm",
            "kind": "enum",
            "choices": ["0", "1", "2"],
            "default": "0",
            "help": "世界之声：2 = 探到就开",
        },
    ],
}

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
        return sorted(out, key=lambda x: str(x.get("tag")))


def _read_json(p: pathlib.Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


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
        if tag:
            # **指名道姓要这一位就不许退到别人**：她的 json 还没写出来时返回空，
            # 而不是把最新那份的读数挂在她的名字下面（2026-11-28 实测踩到）。
            p = self.dir / f"{tag}.json"
            return p if p.exists() else None
        cands = sorted(self.dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        return cands[0] if cands else None

    def current(self, tag: str | None) -> dict:
        p = self._pick(tag)
        snap = _read_json(p) if p is not None else None
        source = "live"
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
                    tag = part[4:]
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
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state, runs))
    print(f"她在这：http://{a.host}:{a.port}/   （Ctrl+C 停）", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
