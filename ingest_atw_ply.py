"""
ingest_atw_ply.py
=================
Prepare the delivered airway PLY meshes for the console's Reconstruction tab.

WHAT THESE ARE
  Coloured Open3D triangle meshes, one per clip, carrying per-vertex RGB from the
  endoscopic frames — real mucosal colour, not a flat surface tint. They are far
  denser than anything the console previously rendered (up to 2.1M vertices /
  3.9M faces) and they replace ONLY the Reconstruction view. The CT airway tree,
  Lumen & rings and Planning tabs keep the data they already had: the CSA profile
  was computed from the earlier meshes, and silently re-basing it on different
  geometry would invalidate the numbers beside it without saying so.

FILENAME IS THE JOIN, AND IT IS CHECKED
  `2-V2_airway.ply` -> clip `2-V2`. A file whose scope is not in the cohort is
  NOT attached to the nearest-looking clip; it is recorded as unmatched and
  reported. `32-V2_airway.ply` is the live example: the cohort has 32-V1 and no
  32-V2 anywhere — not in the videos, not in the scope list — so pairing it with
  32-V1 would invent a visit. It stays unmatched until someone says which clip it
  belongs to.

DECIMATION is to a browser budget. These are streamed over localhost, but a
3.9M-face mesh still costs seconds to parse and a lot of GPU memory, and the
console holds one at a time. Quadric decimation preserves the vertex colours.

Output: static/atw/recon_ply/<scope>.json  +  index.json
Run:    python ingest_atw_ply.py
        python ingest_atw_ply.py --faces 300000
"""
import os
import re
import json
import glob
import base64
import argparse

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
PLYS = os.path.join(BASE, "Airway-Digital Twin", "PLYs", "PLYs")
ENDO = os.path.join(BASE, "mmkg_cache_endoscopy", "endoscopy_3d.json")
OUT = os.path.join(BASE, "static", "atw", "recon_ply")

TARGET_FACES = 220000


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def cohort():
    try:
        with open(ENDO, encoding="utf-8") as f:
            return {c["scope"] for c in json.load(f).get("cases", [])}
    except Exception:
        return set()


def scope_of(path):
    """'2-V2_airway.ply' -> '2-V2'. Returns None when the name carries no scope."""
    m = re.match(r"(\d+-V\d+)", os.path.basename(path))
    return m.group(1) if m else None


def build(path, scope, target):
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(path)
    raw_v, raw_f = len(m.vertices), len(m.triangles)
    if raw_f == 0:
        return None, "no faces in the file"

    if raw_f > target:
        m = m.simplify_quadric_decimation(target)
    m.remove_degenerate_triangles()
    m.remove_duplicated_vertices()
    m.remove_unreferenced_vertices()
    if not m.has_vertex_normals():
        m.compute_vertex_normals()

    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.triangles, dtype=np.uint32)
    n = np.asarray(m.vertex_normals, dtype=np.float32)
    c = (np.asarray(m.vertex_colors) if m.has_vertex_colors()
         else np.full((len(v), 3), 0.72))

    # Centre, then rotate so the airway's long axis runs vertically. These
    # reconstructions come out at an arbitrary orientation, and a long thin tube
    # lying diagonally has a bounding sphere far larger than the tube — the
    # camera fit then frames mostly empty space and the mesh reads as tiny in the
    # panel. Aligning the first principal component to +Y fixes both the framing
    # and the "which way is up" question.
    v = v - v.mean(0)
    _, _, vt = np.linalg.svd(v[:: max(1, len(v) // 60000)], full_matrices=False)
    axis = vt[0] / np.linalg.norm(vt[0])
    up = np.array([0.0, 1.0, 0.0])
    cross = np.cross(axis, up)
    sc = np.linalg.norm(cross)
    if sc > 1e-8:
        k = np.array([[0, -cross[2], cross[1]],
                      [cross[2], 0, -cross[0]],
                      [-cross[1], cross[0], 0]])
        R = np.eye(3) + k + k @ k * ((1 - float(axis @ up)) / (sc ** 2))
    else:
        R = np.eye(3)
    v = v @ R.T
    n = (n @ R.T).astype(np.float32)
    span = float(np.abs(v).max()) or 1.0
    v = (v / span).astype(np.float32)

    rec = {
        "scope": scope,
        "source_file": os.path.basename(path),
        "delivered": {"vertices": raw_v, "faces": raw_f},
        "rendered": {"vertices": int(len(v)), "faces": int(len(f))},
        "has_vertex_colour": bool(m.has_vertex_colors()),
        "up_to_scale": True,
        "mesh": {
            "verts_b64": b64(v),
            "faces_b64": b64(f),
            "normals_b64": b64(n),
            # uint8 keeps the colour buffer a third the size of float32 and the
            # client expands it; 8 bits is already the source precision
            "colors_b64": b64(np.clip(c * 255, 0, 255).astype(np.uint8)),
            "n_verts": int(len(v)), "n_faces": int(len(f)),
        },
        "note": ("Delivered airway reconstruction with per-vertex colour from the "
                 "endoscopic frames. Up to scale — no millimetre value is derivable."),
    }
    os.makedirs(OUT, exist_ok=True)
    blob = json.dumps(rec)                      # serialise fully, then write
    tmp = os.path.join(OUT, f".{scope}.json.tmp")
    with open(tmp, "w") as fh:
        fh.write(blob)
    os.replace(tmp, os.path.join(OUT, f"{scope}.json"))
    return rec, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=int, default=TARGET_FACES)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(PLYS, "*.ply")))
    known = cohort()
    print(f"{len(files)} PLY files; cohort has {len(known)} clips\n")

    index, unmatched = {}, []
    for p in files:
        scope = scope_of(p)
        name = os.path.basename(p)
        if not scope:
            unmatched.append({"file": name, "why": "filename carries no clip id"})
            print(f"  {name:28} UNMATCHED — no clip id in the filename")
            continue
        if scope not in known:
            unmatched.append({"file": name, "scope": scope,
                              "why": f"'{scope}' is not in the cohort"})
            print(f"  {name:28} UNMATCHED — '{scope}' is not a clip we have")
            continue
        if a.only and scope not in set(a.only):
            continue
        try:
            rec, err = build(p, scope, a.faces)
        except Exception as e:
            rec, err = None, f"{type(e).__name__}: {e}"
        if not rec:
            print(f"  {name:28} FAILED: {err}")
            continue
        index[scope] = {k: rec[k] for k in
                        ("scope", "source_file", "delivered", "rendered",
                         "has_vertex_colour", "up_to_scale")}
        print(f"  {name:28} -> {scope:7} "
              f"{rec['delivered']['faces']:>9,} f  ->  {rec['rendered']['faces']:>7,} f  "
              f"{'colour' if rec['has_vertex_colour'] else 'no colour'}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump({"cases": index, "unmatched": unmatched,
                   "source": "delivered PLYs (Airway-Digital Twin/PLYs)",
                   "target_faces": a.faces}, f, indent=1)
    print(f"\n{len(index)} matched, {len(unmatched)} unmatched")
    for u in unmatched:
        print(f"   UNMATCHED {u['file']} — {u['why']}")
    print(f"-> {os.path.relpath(os.path.join(OUT, 'index.json'), BASE)}")


if __name__ == "__main__":
    main()
