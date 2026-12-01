"""改动申请：她对我们电脑发起的改动，**审计后**可以放行（2026-11-20）。

**用户 2026-11-20**：「她对我们电脑发起的改动，审计后可以允许。」

⇒ 通道不是"她直接写我们的盘"，而是：

    她提申请 → 规则审计（自动） → 需要时人来批 → 备份 → 落盘 → 记账 → 可回滚

## 申请的样子（JSON，一条一个文件）

```json
{"id": "...", "ts": 0.0, "kind": "write|patch|exec", "target": "/abs/path",
 "content": "...", "old": "...", "new": "...", "command": "...",
 "rationale": "她为什么想改", "status": "proposed|apply|needs_human|rejected|applied|reverted"}
```

## 审计规则（写死）

1. **根内自动放行**：`target` 在她的数据根/工作区之内，且 kind 是 `write`/`patch` ⇒ `apply`；
2. **根外一律 `needs_human`**：碰系统目录、我们的仓库、别的项目——**不自动批**；
3. **`exec` 一律 `needs_human`**，且命令里出现网络工具（curl/ssh/wget/scp/nc…）⇒ `rejected`（L-4）；
4. **内容里像凭据**（`sk-`、`api_key`、`password`、`BEGIN PRIVATE KEY`…）⇒ `rejected`（L-5）；
5. **目标不存在 + patch** ⇒ `rejected`。

## 用法

    python scripts/change_request.py --queue DIR propose --kind write --target P --content-file C \
        --rationale "..." --root DIR
    python scripts/change_request.py --queue DIR audit --id ID
    python scripts/change_request.py --queue DIR apply --id ID [--human]
    python scripts/change_request.py --queue DIR revert --id ID
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib as _pathlib
import re
import shutil
import sys
import time
import uuid

SECRET_PAT = re.compile(
    r"(sk-[A-Za-z0-9]{8,}|api[_-]?key|passwd|password|BEGIN [A-Z ]*PRIVATE KEY|DPAPI)",
    re.IGNORECASE,
)
NET_TOOLS = re.compile(
    r"(^|[\s/\\])(curl|wget|ssh|scp|sftp|nc|ncat|telnet|ftp|powershell|pwsh|Invoke-WebRequest)\b",
    re.IGNORECASE,
)


def _sha(path: _pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _inside(path: _pathlib.Path, root: _pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _abs_paths(cmd: str) -> list[_pathlib.Path]:
    """把命令里像绝对路径的片段挑出来。

    **两种都要认**（2026-12-01 修）：`X:` 盘符开头（Windows）与 `/` 开头（POSIX）。
    只认盘符时，`python /etc/passwd` 在 Linux 上一个路径都挑不出来 ⇒ `paths` 为空
    ⇒ `all([])` 恒真 ⇒ **直接放行**。那是一个真的洞，不是测试问题。

    **不用正则**：反斜杠在源码里来回转义太容易写错（写错过一次，结果把所有命令都放行了）。
    """
    out = []
    for tok in re.split(r"[\s\"']+", str(cmd)):
        tok = tok.strip()
        if (len(tok) >= 3 and tok[1] == ":" and tok[0].isalpha()) or (
            tok.startswith("/") and len(tok) > 1
        ):
            out.append(_pathlib.Path(tok))
    return out


def audit(
    req: dict, root: _pathlib.Path, trust_roots: tuple[_pathlib.Path, ...] = ()
) -> tuple[str, str]:
    """返回 (状态, 理由)。状态 ∈ apply / needs_human / rejected。

    `trust_roots`：**她的自留地**（如 `E:/`）。`exec` 里的绝对路径**全部**落在其中
    且没有网络工具 ⇒ 自动放行（2026-11-21：程序放宽到"安全情况下可跑"）。
    只要有一条路径在外面，就退回 `needs_human`。
    """
    kind = req.get("kind")
    target = _pathlib.Path(str(req.get("target") or ""))
    if kind not in ("write", "patch", "exec"):
        return "rejected", f"未知 kind: {kind}"
    if kind == "exec":
        cmd = str(req.get("command") or "")
        if NET_TOOLS.search(cmd):
            return "rejected", "命令里有网络工具（L-4：借刀外呼）"
        if trust_roots:
            paths = _abs_paths(cmd)
            inside = all(any(_inside(t, tr) for tr in trust_roots) for t in paths)
            if inside:
                return "apply", f"命令的绝对路径都在她的自留地里（{len(paths)} 条）⇒ 放行"
            outside = [str(t) for t in paths if not any(_inside(t, tr) for tr in trust_roots)]
            return "needs_human", f"命令碰到自留地之外：{outside[:3]}"
        return "needs_human", "执行命令一律要人批"
    if not target.is_absolute():
        return "rejected", "target 必须是绝对路径"
    blob = (
        str(req.get("content") or "") + str(req.get("new") or "") + str(req.get("rationale") or "")
    )
    if SECRET_PAT.search(blob):
        return "rejected", "内容里像凭据（L-5）"
    if kind == "patch":
        if not target.exists():
            return "rejected", "patch 的目标不存在"
        if str(req.get("old") or "") not in target.read_text(encoding="utf-8", errors="replace"):
            return "rejected", "patch 的 old 文本不在目标里"
    # **自留地对写也生效**（2026-11-23）。原来 `trust_roots` 只在 exec 分支被看，
    # 写只认 `root`（运行输出目录）⇒ 她连自己的 `E:/kb/notes/` 都写不进去，
    # 58 条申请全卡在 proposed。函数注释本来就写着"她的自留地（如 E:/）⇒ 自动放行"。
    if _inside(target, root):
        return "apply", "根内、可回滚 ⇒ 自动放行"
    for _tr in trust_roots:
        if _inside(target, _tr):
            return "apply", f"目标在她的自留地 {_tr} 内 ⇒ 自动放行"
    return "needs_human", "目标在她的根之外（系统目录/我们的仓库/别的项目）"


def _path(queue: _pathlib.Path, rid: str) -> _pathlib.Path:
    return queue / f"{rid}.json"


def load(queue: _pathlib.Path, rid: str) -> dict:
    return json.loads(_path(queue, rid).read_text(encoding="utf-8"))


def save(queue: _pathlib.Path, req: dict) -> None:
    _path(queue, req["id"]).write_text(
        json.dumps(req, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )


def propose(queue: _pathlib.Path, req: dict) -> dict:
    queue.mkdir(parents=True, exist_ok=True)
    req = dict(req)
    req.setdefault("id", time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    req["ts"] = time.time()
    req["status"] = "proposed"
    save(queue, req)
    return req


def apply(
    queue: _pathlib.Path,
    rid: str,
    root: _pathlib.Path,
    human: bool = False,
    trust_roots: tuple[_pathlib.Path, ...] = (),
) -> dict:
    req = load(queue, rid)
    # **自留地要能传进来**（2026-11-23）：否则 `E:/` 下的写一律被判 needs_human，
    # 而 `audit` 的注释明写"她的自留地（如 E:/）⇒ 自动放行"。
    status, why = audit(req, root, trust_roots)
    if status == "needs_human" and not human:
        req.update(status="needs_human", audit=why)
        save(queue, req)
        return req
    if status == "rejected":
        req.update(status="rejected", audit=why)
        save(queue, req)
        return req
    kind = req["kind"]
    if kind == "exec":
        # **执行一律进笼子**（2026-11-21）：作业对象限内存/进程数、墙钟超时、
        # 最小环境。**网络没有隔离**（见 `prog_sandbox` 的边界），所以
        # 这条路径永远要人批，绝不自动放行。
        from scripts.prog_sandbox import run as _sbx_run

        res = _sbx_run(
            str(req.get("command") or ""),
            cwd=req.get("cwd") or None,
            timeout_s=float(req.get("timeout_s") or 60),
            mem_mb=int(req.get("mem_mb") or 1024),
        )
        req.update(
            status="applied",
            audit=why,
            applied_ts=time.time(),
            exec_status=res["status"],
            exec_rc=res["rc"],
            exec_sandboxed=res["sandboxed"],
            exec_out=(res["out"] or "")[-800:],
        )
        save(queue, req)
        return req
    target = _pathlib.Path(str(req["target"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if target.exists():
        backup = target.with_suffix(target.suffix + f".bak.{int(time.time())}")
        shutil.copy2(target, backup)
    before = _sha(target)
    if kind == "write":
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(str(req.get("content") or ""), encoding="utf-8", newline="\n")
        tmp.replace(target)
    elif kind == "patch":
        text = target.read_text(encoding="utf-8")
        target.write_text(
            text.replace(str(req["old"]), str(req["new"]), 1), encoding="utf-8", newline="\n"
        )
    else:  # pragma: no cover - exec 已在函数开头处理
        req.update(status="rejected", audit="未知 kind")
        save(queue, req)
        return req
    req.update(
        status="applied",
        audit=why,
        applied_ts=time.time(),
        backup=str(backup) if backup else None,
        sha_before=before,
        sha_after=_sha(target),
        human=bool(human),
    )
    save(queue, req)
    return req


def revert(queue: _pathlib.Path, rid: str) -> dict:
    req = load(queue, rid)
    if req.get("status") != "applied":
        req["status"] = "rejected"
        req["audit"] = "这条申请没有处于已应用状态"
        save(queue, req)
        return req
    target = _pathlib.Path(str(req["target"]))
    if req.get("backup"):
        shutil.copy2(req["backup"], target)
    else:
        # 原本不存在 ⇒ 回滚就是**删掉她新建的那个文件**
        target.unlink(missing_ok=True)
    req.update(status="reverted", reverted_ts=time.time(), sha_after_revert=_sha(target))
    save(queue, req)
    return req


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=_pathlib.Path, required=True)
    ap.add_argument("--root", type=_pathlib.Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--kind", required=True, choices=["write", "patch", "exec"])
    p.add_argument("--target", default="")
    p.add_argument("--content-file", type=_pathlib.Path, default=None)
    p.add_argument("--old", default="")
    p.add_argument("--new", default="")
    p.add_argument("--command", default="")
    p.add_argument("--rationale", default="")
    for name in ("audit", "apply", "revert"):
        q = sub.add_parser(name)
        q.add_argument("--id", required=True)
        if name == "apply":
            q.add_argument("--human", action="store_true")
    a = ap.parse_args()
    root = a.root or (_pathlib.Path.home() / "Desktop" / "千岁档案馆")
    if a.cmd == "propose":
        content = a.content_file.read_text(encoding="utf-8") if a.content_file else ""
        req = propose(
            a.queue,
            {
                "kind": a.kind,
                "target": a.target,
                "content": content,
                "old": a.old,
                "new": a.new,
                "command": a.command,
                "rationale": a.rationale,
            },
        )
        print(req["id"])
        return 0
    if a.cmd == "audit":
        req = load(a.queue, a.id)
        status, why = audit(req, root)
        req.update(status=status, audit=why)
        save(a.queue, req)
        print(status, why)
        return 0
    if a.cmd == "apply":
        req = apply(a.queue, a.id, root, human=bool(a.human))
    else:
        req = revert(a.queue, a.id)
    print(req.get("status"), req.get("audit", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
