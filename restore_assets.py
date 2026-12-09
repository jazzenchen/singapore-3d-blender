#!/usr/bin/env python3
"""
restore_assets.py — Optional local satellite ground-map restorer for Singapore Marina Bay 3D.

Because satellite imagery tiles (Esri World Imagery) cannot be redistributed inside
the open-source .blend file, the public release ships with a 100% procedural urban
ground fallback shader.

Run this script locally with Blender to fetch the exact aligned Zoom-15 (core) and
Zoom-13 (outer) satellite tiles directly from Esri World Imagery for personal /
non-redistribution rendering, reproject and stitch them using Blender + NumPy
(zero extra pip packages required), pack them into a local copy of the .blend,
and reconnect `Mat_Singapore_Satellite_Ground`.

Usage:
  blender --background singapore_marina_bay.blend --python restore_assets.py
  blender --background singapore_marina_bay.blend --python restore_assets.py -- \
    --output singapore_marina_bay_restored.blend
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import bpy
import numpy as np

ESRI_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)

# Exact metric bounds matching the UV MapRange nodes inside `Mat_Singapore_Satellite_Ground`:
SAT_SPECS = {
    "core": {
        "image_name": "Tex_Singapore_Sat_Core",
        "node_name": "Sat_Tex_Core",
        "mix_input": "A",
        "zoom": 15,
        "size_px": 1792,
        "lon_min": 103.829747,
        "lon_max": 103.887253,
        "lat_min": 1.25486,
        "lat_max": 1.31274,
    },
    "outer": {
        "image_name": "Tex_Singapore_Sat_Outer",
        "node_name": "Sat_Tex_Outer",
        "mix_input": "B",
        "zoom": 13,
        "size_px": 1792,
        "lon_min": 103.747081,
        "lon_max": 103.969919,
        "lat_min": 1.171658,
        "lat_max": 1.395942,
    },
}


def lonlat_to_tile_f(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    n = float(1 << zoom)
    fx = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    fy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) * 0.5 * n
    return fx, fy


def _download_tile(args: tuple[int, int, int, Path]) -> tuple[int, int, Path]:
    z, tx, ty, dest = args
    url = ESRI_TILE_URL.format(z=z, y=ty, x=tx)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Singapore3D-RestoreScript)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        dest.write_bytes(resp.read())
    return tx, ty, dest


def fetch_and_reproject(spec: dict, work_dir: Path) -> bpy.types.Image:
    z = spec["zoom"]
    out_px = spec["size_px"]
    tile_px = 256

    fx_min, fy_min = lonlat_to_tile_f(spec["lon_min"], spec["lat_max"], z)
    fx_max, fy_max = lonlat_to_tile_f(spec["lon_max"], spec["lat_min"], z)
    tx0, tx1 = int(math.floor(fx_min)), int(math.floor(fx_max))
    ty0, ty1 = int(math.floor(fy_min)), int(math.floor(fy_max))
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1

    jobs = []
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            jobs.append((z, tx, ty, work_dir / f"t_{z}_{tx}_{ty}.jpg"))

    print(
        f"[restore_assets] Downloading {len(jobs)} Esri World Imagery tiles "
        f"(z={z}, tx={tx0}..{tx1}, ty={ty0}..{ty1})...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_download_tile, jobs))

    # Stitch into a top-down RGB float32 array (row 0 = North / ty0)
    raw_h, raw_w = ny * tile_px, nx * tile_px
    stitched_topdown = np.zeros((raw_h, raw_w, 4), dtype=np.float32)
    for tx, ty, fpath in results:
        dx = tx - tx0
        dy = ty - ty0
        tmp_img = bpy.data.images.load(str(fpath), check_existing=False)
        w, h = tmp_img.size
        arr = np.empty(w * h * 4, dtype=np.float32)
        tmp_img.pixels.foreach_get(arr)
        # Flip bottom-up Blender pixels to top-down Web Mercator order
        arr = arr.reshape((h, w, 4))[::-1, :, :]
        bpy.data.images.remove(tmp_img, do_unlink=True)
        stitched_topdown[dy * tile_px : (dy + 1) * tile_px, dx * tile_px : (dx + 1) * tile_px, :] = arr

    # Reproject linearly onto metric (lon, lat) grid in Blender bottom-up order (row 0 = South)
    u = np.linspace(0.0, 1.0, out_px, dtype=np.float64)
    v = np.linspace(0.0, 1.0, out_px, dtype=np.float64)
    lons = spec["lon_min"] + u * (spec["lon_max"] - spec["lon_min"])
    lats = spec["lat_min"] + v * (spec["lat_max"] - spec["lat_min"])

    n_tiles = float(1 << z)
    px_x = ((lons + 180.0) / 360.0 * n_tiles - tx0) * tile_px
    lat_r = np.radians(lats)
    px_y = ((1.0 - np.arcsinh(np.tan(lat_r)) / math.pi) * 0.5 * n_tiles - ty0) * tile_px

    px_x = np.clip(px_x, 0.0, raw_w - 1.001)
    px_y = np.clip(px_y, 0.0, raw_h - 1.001)
    x0 = np.floor(px_x).astype(np.int32)
    y0 = np.floor(px_y).astype(np.int32)
    wx = (px_x - x0).astype(np.float32)[None, :, None]
    wy = (px_y - y0).astype(np.float32)[:, None, None]

    c00 = stitched_topdown[y0[:, None], x0[None, :], :]
    c10 = stitched_topdown[y0[:, None], x0[None, :] + 1, :]
    c01 = stitched_topdown[y0[:, None] + 1, x0[None, :], :]
    c11 = stitched_topdown[y0[:, None] + 1, x0[None, :] + 1, :]
    out_canvas = (c00 * (1.0 - wx) + c10 * wx) * (1.0 - wy) + (c01 * (1.0 - wx) + c11 * wx) * wy
    out_canvas[:, :, 3] = 1.0

    img_name = spec["image_name"]
    old = bpy.data.images.get(img_name)
    if old is not None:
        bpy.data.images.remove(old, do_unlink=True)

    out_jpg = work_dir / f"{img_name}.jpg"
    img_new = bpy.data.images.new(img_name, width=out_px, height=out_px, alpha=False)
    img_new.colorspace_settings.name = "sRGB"
    img_new.pixels.foreach_set(out_canvas.ravel())
    img_new.filepath_raw = str(out_jpg)
    img_new.file_format = "JPEG"
    img_new.save()

    bpy.data.images.remove(img_new, do_unlink=True)
    packed = bpy.data.images.load(str(out_jpg), check_existing=False)
    packed.name = img_name
    packed.colorspace_settings.name = "sRGB"
    packed.pack()
    packed.filepath = f"//{img_name}.jpg"
    packed.filepath_raw = f"//{img_name}.jpg"
    return packed


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        description="Download & restore local satellite ground maps into Singapore 3D .blend"
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output .blend path (default: singapore_marina_bay_restored.blend next to input)",
    )
    p.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the currently opened .blend file in place",
    )
    return p.parse_args(argv)


def main():
    args = parse_args()
    src_blend = Path(bpy.data.filepath).resolve()
    if args.in_place:
        out_blend = src_blend
    elif args.output:
        out_blend = Path(args.output).resolve()
    else:
        out_blend = src_blend.with_name(f"{src_blend.stem}_restored.blend")

    mat = bpy.data.materials.get("Mat_Singapore_Satellite_Ground")
    if mat is None or not mat.use_nodes:
        raise RuntimeError("Material 'Mat_Singapore_Satellite_Ground' not found in .blend")

    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    mix_sat = nodes.get("Mix.001")
    if mix_sat is None:
        raise RuntimeError("Expected 'Mix.001' node not found in Mat_Singapore_Satellite_Ground")

    work_dir = Path(tempfile.mkdtemp(prefix="singapore_sat_restore_"))
    try:
        for key in ("core", "outer"):
            spec = SAT_SPECS[key]
            img = fetch_and_reproject(spec, work_dir)
            tex_node = nodes.get(spec["node_name"])
            if tex_node is None:
                raise RuntimeError(f"Expected node '{spec['node_name']}' not found")
            tex_node.image = img

            sock_name = spec["mix_input"]
            for l in list(links):
                if l.to_node == mix_sat and l.to_socket.name == sock_name:
                    links.remove(l)
            links.new(tex_node.outputs["Color"], mix_sat.inputs[sock_name])
            print(f"[restore_assets] Reconnected {tex_node.name}.Color -> Mix.001.{sock_name}", flush=True)

        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True, relative_remap=False)
        print(f"[restore_assets] Done! Saved restored scene -> {out_blend}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
