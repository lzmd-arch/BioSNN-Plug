"""Zenodo 链接的**本地补偿检查**（lychee 在 CI 上验不了它们，见 ci.yml 的注释）。

为什么要有这个：`zenodo.org` 的 HTML 页面在 runner 上稳定返回 **500**
（同一条 URL 连续两轮 CI 复现，降并发、加超时都没用），而本机 curl 拿到 200、
Zenodo **API** 也返回 200 —— 那是服务端对自动化客户端的拒绝，不是死链。
lychee 因此被豁免掉 Zenodo，覆盖率由这里补回来：**直接问 API 记录在不在**。

认两种写法（仓里都出现过）：

- `https://zenodo.org/records/<id>`（也认单数 `/record/<id>`，仓里两种都有）
- `https://doi.org/10.5281/zenodo.<id>`

只依赖标准库；网络失败按「暂时性」处理（重试三次，仍失败才判红），
免得把 Zenodo 的抖动变成我们的假红。
"""

from __future__ import annotations

import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = (
    re.compile(r"https?://zenodo\.org/records?/(\d+)"),
    re.compile(r"https?://(?:dx\.)?doi\.org/10\.5281/zenodo\.(\d+)"),
)
API = "https://zenodo.org/api/records/{}"
UA = "BioSNN-Plug-link-check/1.0 (+https://github.com/lzmd-arch/BioSNN-Plug)"


def _ids() -> dict[str, set[str]]:
    """`{记录号: {出现它的文件}}`。"""
    found: dict[str, set[str]] = {}
    for path in ROOT.rglob("*.md"):
        parts = set(path.parts)
        if parts & {".venv", "node_modules", "sweep_results", "output"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for pat in PATTERNS:
            for m in pat.finditer(text):
                found.setdefault(m.group(1), set()).add(str(path.relative_to(ROOT)))
    return found


def _alive(rid: str, tries: int = 3) -> tuple[bool, str]:
    url = API.format(rid)
    last = ""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as resp:
                if resp.status == 200:
                    return True, "200"
                last = str(resp.status)
        except urllib.error.HTTPError as e:  # 404 之类的确定性错误不重试
            if e.code == 404:
                return False, "404"
            last = f"HTTP {e.code}"
        except Exception as e:  # 网络抖动：重试
            last = type(e).__name__
        if k + 1 < tries:
            time.sleep(2)
    return False, last


def main() -> int:
    ids = _ids()
    if not ids:
        print("Zenodo 补偿检查：仓库里没有 Zenodo 链接")
        return 0
    bad = []
    for rid, where in sorted(ids.items()):
        ok, why = _alive(rid)
        print(f"  {'✓' if ok else '✗'} zenodo.{rid}  ({why})  ← {', '.join(sorted(where))}")
        if not ok:
            bad.append((rid, why))
    if bad:
        print(f"\nZenodo 补偿检查未通过：{len(bad)} 条记录取不到")
        return 1
    print(f"\nZenodo 补偿检查通过：{len(ids)} 条记录都在")
    return 0


if __name__ == "__main__":
    sys.exit(main())
