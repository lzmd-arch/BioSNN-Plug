"""验签与 WORM 连续性（宪章 8.1b，2026-11-22）。

两件事：
1. **验签**：用同一把本地密钥重算 `HMAC(chain_head|epochs_lived)`，与档案里的 `signature` 比；
2. **WORM 连续性**：`<世界>/kb/chain/<个体>.worm.jsonl` 里的纪元必须单调递增，
   且档案的 `chain_head` 必须出现在其中。

退出码：0 = 全过；1 = 有问题；2 = 缺东西（不能判）。
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import pathlib
import sys

#: **2026-11-30 修**：原来硬编码 `E:/kb/chain`，这台机器上没有 E 盘。
#: 与其他工具同源，读 `QIANSUI_KB`（世界根，`kb/` 在它下面）。
WORM = pathlib.Path(os.environ.get("QIANSUI_KB", "E:/")) / "kb" / "chain"


def key() -> bytes:
    p = pathlib.Path(os.environ.get("LOCALAPPDATA", ".")) / "axo-qiansui" / "sigkey.bin"
    if not p.exists():
        raise SystemExit("没有本地密钥（这台机器上还没签过名）")
    return p.read_bytes()


def sign(text: str) -> str:
    return hmac.new(key(), text.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=pathlib.Path, required=True)
    a = ap.parse_args()
    d = json.loads(a.arc.read_text(encoding="utf-8"))

    head = str(d.get("chain_head") or "")
    ep = int(d.get("epochs_lived") or 0)
    sig = str(d.get("signature") or "")
    if not (head and sig):
        print("❌ 档案缺少 chain_head 或 signature（不能判）")
        return 2

    want = sign(f"{head}|{ep}")
    ok_sig = hmac.compare_digest(want, sig)
    print(f"{'✅' if ok_sig else '❌'} 验签：期望 {want[:16]}… 实际 {sig[:16]}…")

    ind = str(d.get("individual") or "")
    wf = WORM / f"{ind}.worm.jsonl"
    if not wf.exists():
        print(f"❌ 没有 WORM 日志（{wf}）")
        return 1
    eps, heads = [], []
    for ln in wf.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(ln)
        except Exception:
            continue
        eps.append(int(r.get("epoch", -1)))
        heads.append(str(r.get("chain_head") or ""))
    mono = all(eps[i] < eps[i + 1] for i in range(len(eps) - 1))
    has_head = head in heads
    print(f"{'✅' if mono else '❌'} WORM 纪元单调（{len(eps)} 行）")
    print(f"{'✅' if has_head else '❌'} 档案 chain_head 在 WORM 里")
    return 0 if (ok_sig and mono and has_head) else 1


if __name__ == "__main__":
    sys.exit(main())
