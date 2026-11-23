"""从 Natural Earth（公有领域）生成 240×135 单色世界地图，供板子显示。

- 投影：等距圆柱（lon −180..180 → x 0..239，lat 90..−90 → y 0..134）；
- 输出：`world.bin`（1-bit，MSB 先行，240×135 = 4,050 字节）+ `world.json` 头；
- 另出 `world.pgm` 预览（不依赖 Pillow）。

用法：
    python scripts/make_world_map.py --geojson _scratch/ne_110m_land.geojson
"""

from __future__ import annotations

import argparse
import json
import pathlib

W, H = 240, 135


def _rings(geom: dict) -> list[list[tuple[float, float]]]:
    t, c = geom["type"], geom["coordinates"]
    polys = [c] if t == "Polygon" else c
    out = []
    for poly in polys:
        # 只取外环（第一个），小岛在 240×135 上看不出来
        out.append([(float(p[0]), float(p[1])) for p in poly[0]])
    return out


def _inside(x: float, y: float, ring: list[tuple[float, float]]) -> bool:
    c = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < xin:
                c = not c
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geojson", default="_scratch/ne_110m_land.geojson")
    ap.add_argument("--out", default="firmware/esp32_qiansui_rust/assets")
    ap.add_argument(
        "--home", default="115.86,28.68,Nanchang", help="她在地图上的家：经度,纬度,名字"
    )
    a = ap.parse_args()
    geo = json.loads(pathlib.Path(a.geojson).read_text(encoding="utf-8"))
    rings = []
    for f in geo["features"]:
        g = f.get("geometry") or {}
        if g.get("type") in ("Polygon", "MultiPolygon"):
            rings += _rings(g)
    # 每个环预先算外接框（之前只看前 8 个点是错的：会把大洲的框算小、把点误跳过）
    boxes = []
    for r in rings:
        xs = [q[0] for q in r]
        ys = [q[1] for q in r]
        boxes.append((min(xs), max(xs), min(ys), max(ys)))
    print(f"外环 {len(rings)} 个")

    buf = bytearray((W * H) // 8)
    land = 0
    for py in range(H):
        lat = 90.0 - (py + 0.5) * 180.0 / H
        for px in range(W):
            lon = -180.0 + (px + 0.5) * 360.0 / W
            hit = False
            for r, bb in zip(rings, boxes, strict=True):
                if not (bb[0] <= lon <= bb[1] and bb[2] <= lat <= bb[3]):
                    continue
                if _inside(lon, lat, r):
                    hit = True
                    break
            if hit:
                land += 1
                idx = py * W + px
                buf[idx >> 3] |= 0x80 >> (idx & 7)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.bin").write_bytes(bytes(buf))
    hlon, hlat, hname = ([*a.home.split(","), "", ""])[:3]
    home_lon, home_lat = float(hlon), float(hlat)
    hx = int((home_lon + 180.0) / 360.0 * W)
    hy = int((90.0 - home_lat) / 180.0 * H)
    hidx = hy * W + hx
    home_land = bool(buf[hidx >> 3] & (0x80 >> (hidx & 7)))
    payload = {
        "w": W,
        "h": H,
        "projection": "equirectangular",
        "lon": [-180, 180],
        "lat": [90, -90],
        "source": "Natural Earth 1:110m land (public domain)",
        "home": {
            "name": hname,
            "lon": home_lon,
            "lat": home_lat,
            "px": hx,
            "py": hy,
            "on_land": home_land,
        },
    }
    (out / "world.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + chr(10),
        encoding="utf-8",
        newline=chr(10),
    )
    # PGM 预览
    pgm = bytearray(f"P5\n{W} {H}\n255\n".encode())
    for py in range(H):
        for px in range(W):
            idx = py * W + px
            on = buf[idx >> 3] & (0x80 >> (idx & 7))
            pgm.append(230 if on else 20)
    (out / "world.pgm").write_bytes(bytes(pgm))
    print(f"陆地像素 {land}/{W * H} = {land / (W * H) * 100:.1f}% → {out / 'world.bin'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
