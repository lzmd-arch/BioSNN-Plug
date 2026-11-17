"""为某一代生成**自包含的测序仪**，写进那一代的档案馆格子。

自包含的含义：**不 import 本仓任何模块**。格子搬走、仓库改名、版本再演进，
那一代的测序仪照样能读那一代的个体。
"""

from __future__ import annotations

import argparse
import json
import pathlib

TEMPLATE = '''"""测序仪 —— {version}

**这一格专用的。** 自包含：不依赖仓库，不依赖其它代。

标准（research/sel/design-sequencer-standard.md）：
  一代一机 / 只读不写 / 必报 版式·物种·字段·校验 / 没测序仪即不可读

用法：
    python SEQUENCER.py <个体档案.json>
"""

import json
import sys

VERSION = "{version}"
CONSTANTS = {constants}
INT_CONSTANTS = {int_constants}

ALPHABET = "ACGT"
MAGIC = "ACGTACGT"
REGULATORY, CODING, CONSERVED, INTRON, FIXED = (
    "regulatory", "coding", "conserved", "intron", "fixed"
)


def _layout(seeds):
    fields = [("MAGIC", FIXED, len(MAGIC), "literal"),
              ("SPECIES", CONSERVED, 16, "int"),
              ("SENTINEL", CONSERVED, 16, "int")]
    fields += [(f"C_" + k, REGULATORY, 8, "int" if k in INT_CONSTANTS else "float")
               for k in CONSTANTS]
    fields += [(f"S_" + k, CODING, 16, "int") for k in seeds]
    fields += [("NOTES", INTRON, 24, "int"), ("TAIL", FIXED, 16, "checksum")]
    return fields


def _spans(layout, total_len):
    tail = sum(w for _n, _k, w, c in layout if c == "checksum")
    stop = total_len - tail
    out, i = {{}}, 0
    for name, kind, width, codec in layout:
        if kind == INTRON or codec == "checksum":
            continue
        out[name] = (i, i + width)
        i += width
    stop_at = stop
    for name, kind, _w, _c in layout:
        if kind == INTRON:
            out[name] = (i, stop_at)
    return out


def _dec(seq):
    n = 0
    for ch in seq:
        n = n * 4 + ALPHABET.index(ch)
    return n


def read(plus):
    layout = _layout({{"net": 0}})
    sp = _spans(layout, len(plus))
    fields = {{}}
    for name, (a, b) in sp.items():
        if name in ("MAGIC", "TAIL"):
            continue
        raw = plus[a:b]
        if name.startswith("C_") and name[2:] not in INT_CONSTANTS:
            fields[name[2:]] = _dec(raw) / 1000.0
        else:
            fields[name[2:] if name[:2] in ("C_", "S_") else name] = _dec(raw)
    import hashlib
    body = plus[:-16]
    want = int.from_bytes(hashlib.sha256(body.encode()).digest()[:4], "big")
    species = hashlib.sha256(
        "|".join(plus[slice(*sp[n])] for n, k, _w, _c in layout if k == CONSERVED).encode()
    ).hexdigest()[:16]
    return {{
        "version": VERSION,
        "species": species,
        "length": len(plus),
        "fields": fields,
        "checksum_ok": _dec(plus[-16:]) == want,
    }}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("用法: python SEQUENCER.py <个体档案.json>")
    rec = json.loads(open(sys.argv[1], encoding="utf-8").read())
    plus = rec.get("genome_plus") or rec.get("reconstruction", {{}}).get("genome_plus")
    if not plus:
        raise SystemExit("这份档案里没有基因组串")
    r = read(plus)
    print(json.dumps({{k: r[k] for k in ("version", "species", "length", "checksum_ok")}},
                     ensure_ascii=False))
    print("字段数", len(r["fields"]))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--constants-json", required=True, help="该代常数表的 json 文件")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    consts = json.loads(pathlib.Path(args.constants_json).read_text(encoding="utf-8"))
    int_c = ["N", "L", "DEG", "RAD", "V", "K_pools", "field_radius", "refractory"]
    text = TEMPLATE.format(
        version=args.version,
        constants=json.dumps(consts, ensure_ascii=False, indent=4),
        int_constants=json.dumps([c for c in int_c if c in consts]),
    )
    pathlib.Path(args.out).write_text(text, encoding="utf-8")
    print(f"写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
