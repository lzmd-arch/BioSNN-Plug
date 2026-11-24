"""Markdown → PDF（本机路线，2026-11-22）。

没有 pandoc/tectonic；用 `python-markdown` 转 HTML，再用 Chrome 无头 `--print-to-pdf`。
CSS 里固定中文字体（微软雅黑）、表格边框、代码块换行、A4 页边距。

用法：
    python scripts/md2pdf.py <a.md> [<b.md> ...]
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

import markdown

CHROME = pathlib.Path("C:/Program Files/Google/Chrome/Application/chrome.exe")

CSS = """
@page { size: A4; margin: 16mm 13mm 16mm 13mm; }
body {
  font-family: "Microsoft YaHei", "Segoe UI", "Noto Sans CJK SC", sans-serif;
  font-size: 10.2pt; line-height: 1.6; color: #1a1a1a;
}
h1 { font-size: 19pt; border-bottom: 2px solid #333; padding-bottom: 4px; margin: 0 0 10px; }
h2 { font-size: 14.5pt; margin: 20px 0 8px; border-bottom: 1px solid #bbb; padding-bottom: 3px; }
h3 { font-size: 12pt; margin: 14px 0 6px; }
img { max-width: 100%; height: auto; display: block; margin: 8px auto; }
h4 { font-size: 10.8pt; margin: 10px 0 4px; }
p, li { orphans: 3; widows: 3; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 8.8pt; }
th, td { border: 1px solid #999; padding: 3px 5px; vertical-align: top; }
th { background: #eee; font-weight: 600; }
tr { page-break-inside: avoid; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt;
       background: #f4f4f4; padding: 0 2px; border-radius: 2px; }
pre { background: #f7f7f7; border: 1px solid #ddd; padding: 6px 8px; border-radius: 3px;
      white-space: pre-wrap; word-break: break-all; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8.4pt; }
blockquote { margin: 6px 0; padding: 4px 10px; border-left: 3px solid #bbb;
             background: #fafafa; color: #333; }
hr { border: none; border-top: 1px solid #ccc; margin: 14px 0; }
"""


def convert(md_path: pathlib.Path) -> pathlib.Path:
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    base = md_path.resolve().parent.as_uri() + "/"
    html = (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<base href='{base}'>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    out = md_path.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as td:
        hp = pathlib.Path(td) / "doc.html"
        hp.write_text(html, encoding="utf-8")
        cmd = [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            # **带标签的 PDF**（2026-11-22）：不加这一项，中文能看但**复制/搜索全是乱码**
            "--export-tagged-pdf",
            f"--print-to-pdf={out}",
            f"file:///{hp.as_posix()}",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    ok = out.exists() and out.stat().st_size > 1000
    print(
        f"{'✅' if ok else '❌'} {md_path.name} → {out.name} ({out.stat().st_size / 1024:.0f} KB)"
        if ok
        else f"❌ {md_path.name}: rc={r.returncode} {r.stderr[-300:]}"
    )
    return out


def main() -> int:
    paths = [pathlib.Path(p) for p in sys.argv[1:]]
    if not paths:
        print(__doc__)
        return 2
    for p in paths:
        if not p.exists():
            print(f"❌ 不存在：{p}")
            continue
        convert(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
