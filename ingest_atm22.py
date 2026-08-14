"""
ingest_atm22.py
===============
Prepare ATM'22 airway CTs for the Airway Digital Twin console: one decimated
airway-tree mesh plus three scrubbable CT slice stacks per case.

WHY THE OUTPUT IS SPLIT THE WAY IT IS
  The console is a component iframe with an opaque origin. It cannot be handed
  hundreds of MB inline, but it CAN load `<img>`/`<video>` and it CAN fetch()
  relative URLs against the parent document. So:
    · the mesh (small once decimated) goes in a per-case JSON, fetched on demand
    · the CT planes are pre-rendered PNGs, loaded one slice at a time by <img>
  Nothing is inlined into the page, and nothing leaves localhost.

  Rendering the slices server-side also settles the window/level once. A browser
  cannot window 16-bit HU from a PNG, and shipping raw int16 volumes would be
  ~350 MB per case.

WHAT THE PAIRING WITH A BRONCHOSCOPY CLIP IS, AND IS NOT
  ATM'22 is public adult thoracic CT. The 15 clips are pediatric bronchoscopy
  from CMH. They are NOT the same people, and no pairing here implies they are.
  A case is attached to a clip so the console can show a real airway tree and a
  real CT beside the endoscopic view; the console labels it as a reference
  pairing, never as this child's scan.

SELECTION ranks cases by how much airway the label actually contains — voxel
count and how many distinct z-levels it spans, so a tree that peters out below
the carina does not become the demo case.

Run:  python ingest_atm22.py --scan            # rank cases, write nothing
      python ingest_atm22.py --limit 15        # build the 15 best
      python ingest_atm22.py --only ATM_001_0000
"""
import os
import io
import json
import base64
import argparse

import numpy as np
import nibabel as nib

BASE = os.path.dirname(os.path.abspath(__file__))
ATM = os.path.join(BASE, "Airway-Digital Twin", "ATM22", "TrainBatch1", "TrainBatch1")
IMG = os.path.join(ATM, "imagesTr")
LBL = os.path.join(ATM, "labelsTr")
OUT = os.path.join(BASE, "static", "atw", "atm")
RANK = os.path.join(BASE, "mmkg_cache_airway_twin", "atm_rank.json")

N_SLICES = 40             # per plane — enough to scrub, cheap to pre-render
LONG_EDGE = 680           # rendered PNG long edge; 420 was visibly soft on a projector
MAX_FACES = 60000         # airway trees are branchy; below this they lose twigs
LUNG_WL, LUNG_WW = -600.0, 1500.0     # the window an airway is actually read in
OVERLAY = (86, 216, 255)  # matches the console's --cyan


def cases():
    """Only cases with BOTH halves — the release ships 150 labels but 146 CTs."""
    lab = {f[:-7] for f in os.listdir(LBL) if f.endswith(".nii.gz")}
    img = {f[:-7] for f in os.listdir(IMG) if f.endswith(".nii.gz")}
    missing = sorted(lab - img)
    if missing:
        print(f"note: {len(missing)} labels have no CT and are skipped: "
              f"{', '.join(missing[:6])}{' …' if len(missing) > 6 else ''}")
    return sorted(lab & img)


def scan_one(cid):
    """Cheap ranking pass — the label alone, never the 200 MB CT."""
    a = np.asanyarray(nib.load(os.path.join(LBL, cid + ".nii.gz")).dataobj)
    m = a > 0
    n = int(m.sum())
    if not n:
        return {"case": cid, "voxels": 0, "z_span": 0, "score": 0.0}
    z = np.flatnonzero(m.any(axis=(0, 1)))
    span = int(z[-1] - z[0] + 1)
    # a good demo tree is BOTH bulky and tall: a fat trachea alone scores poorly
    return {"case": cid, "voxels": n, "z_span": span,
            "score": round(float(n) ** 0.5 * span / 1000.0, 2)}


def window_to_u8(ct):
    lo, hi = LUNG_WL - LUNG_WW / 2, LUNG_WL + LUNG_WW / 2
    return np.clip((ct - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def save_png(rgb, path):
    from PIL import Image
    # compress_level 6 + no optimize: `optimize=True` re-runs the zlib search per
    # file, which on ~120 slices a case dominated the whole build for a few kB
    Image.fromarray(rgb).save(path, compress_level=6)


def plane_stack(ct, lb, axis, zooms, outdir, tag):
    """Pre-render N evenly spaced slices of one plane, airway overlaid."""
    from PIL import Image
    os.makedirs(outdir, exist_ok=True)
    n = ct.shape[axis]
    # sample across the airway's own extent, not the whole scan — half a chest CT
    # is above and below the tree and would waste most of the scrub range
    present = np.flatnonzero((lb > 0).any(axis=tuple(i for i in range(3) if i != axis)))
    lo, hi = (int(present[0]), int(present[-1])) if present.size else (0, n - 1)
    lo = max(0, lo - 12); hi = min(n - 1, hi + 12)
    idxs = np.unique(np.linspace(lo, hi, N_SLICES).astype(int))

    # In-plane pixel sizes. AFTER np.rot90 the image HEIGHT runs along keep[1] and
    # the WIDTH along keep[0] — getting these the wrong way round drew coronal and
    # sagittal at aspect 0.46 instead of 1.24, a 2.7x vertical stretch that made
    # them letterbox into their cells as narrow slivers.
    keep = [i for i in range(3) if i != axis]
    sy_mm, sx_mm = zooms[keep[1]], zooms[keep[0]]

    # Pull every slice of this plane in ONE take, then iterate the small result.
    # nibabel hands back a NON-contiguous array, and a per-slice np.take on a
    # ~400 MB non-contiguous volume costs ~2.8 s; the same 40 slices taken in a
    # single call cost ~71 ms each. This one change is 40x on the whole build.
    ct_blk = np.ascontiguousarray(np.take(ct, idxs, axis=axis))
    lb_blk = np.ascontiguousarray(np.take(lb, idxs, axis=axis))
    crop = content_box(ct_blk, lb_blk, axis)

    written = []
    for k in range(len(idxs)):
        sl = np.take(ct_blk, k, axis=axis).astype(np.float32)
        ml = np.take(lb_blk, k, axis=axis) > 0
        g = window_to_u8(sl)
        rgb = np.dstack([g, g, g])
        if ml.any():
            for c in range(3):
                rgb[..., c] = np.where(ml, OVERLAY[c], rgb[..., c])
        rgb = np.rot90(rgb)                      # radiological upright
        if crop is not None:
            r0, r1, c0, c1 = crop
            rgb = rgb[r0:r1, c0:c1]
        im = Image.fromarray(rgb)
        # resample to square millimetres
        h, w = rgb.shape[:2]
        m = min(sx_mm, sy_mm)
        im = im.resize((max(1, int(w * sx_mm / m)), max(1, int(h * sy_mm / m))),
                       Image.BILINEAR)
        im.thumbnail((LONG_EDGE, LONG_EDGE), Image.LANCZOS)
        p = os.path.join(outdir, f"{tag}_{k:03d}.png")
        im.save(p, compress_level=6)
        written.append(os.path.basename(p))
    return written, [int(x) for x in idxs]


def content_box(ct_blk, lb_blk, axis, pad=6):
    """Rows/cols worth keeping: the patient, not the air around them.

    A thoracic CT is mostly empty field of view. Cropping to where there is
    actually tissue (or airway) roughly doubles how large the anatomy renders in
    a fixed-size panel, which is the whole complaint about the CT row.

    Takes the ALREADY-EXTRACTED contiguous block. Sampling the full volume here
    re-introduced the non-contiguous np.take penalty and quadrupled the build.
    """
    n = ct_blk.shape[axis]
    body = None
    for i in range(0, n, max(1, n // 8)):
        sl = np.take(ct_blk, i, axis=axis)
        ml = np.take(lb_blk, i, axis=axis) > 0
        m = np.rot90((sl > -500) | ml)
        body = m if body is None else (body | m)
    if body is None or not body.any():
        return None
    rows = np.flatnonzero(body.any(1)); cols = np.flatnonzero(body.any(0))
    return (max(0, rows[0] - pad), min(body.shape[0], rows[-1] + pad + 1),
            max(0, cols[0] - pad), min(body.shape[1], cols[-1] + pad + 1))


def build_mesh(lb, zooms):
    """Marching cubes on the airway label, cropped to its own bounding box."""
    from skimage import measure
    idx = np.argwhere(lb > 0)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, lb.shape)
    sub = np.ascontiguousarray((lb[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] > 0)
                               ).astype(np.uint8)
    verts, faces, normals, _ = measure.marching_cubes(sub, level=0.5,
                                                      spacing=tuple(float(z) for z in zooms))
    verts = verts + (lo * np.asarray(zooms, dtype=np.float64))
    if len(faces) > MAX_FACES:
        try:
            import fast_simplification
            v, f = fast_simplification.simplify(
                verts.astype(np.float32), faces.astype(np.int32),
                target_reduction=1.0 - MAX_FACES / len(faces))
            verts, faces = v.astype(np.float64), f.astype(np.int64)
            normals = None
        except Exception:
            pass
    verts = verts - verts.mean(0)                       # centre on the origin
    verts = verts / max(np.abs(verts).max(), 1e-6)      # unit box; the client scales
    v = verts.astype(np.float32)
    f = np.asarray(faces, dtype=np.int32)
    if normals is None or len(normals) != len(v):
        normals = np.zeros_like(v)
        tri = v[f]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for c in range(3):
            np.add.at(normals[:, c], f[:, 0], fn[:, c])
            np.add.at(normals[:, c], f[:, 1], fn[:, c])
            np.add.at(normals[:, c], f[:, 2], fn[:, c])
        ln = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(ln, 1e-8)
    n = normals.astype(np.float32)
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    return {"verts_b64": b64(v), "faces_b64": b64(f), "normals_b64": b64(n),
            "n_verts": int(len(v)), "n_faces": int(len(f))}


def build_case(cid, verbose=True):
    import time
    t0 = time.time()
    tick = lambda m: (verbose and print(f"        {m:<22} {time.time() - t0:6.1f}s",
                                       flush=True))

    lbi = nib.load(os.path.join(LBL, cid + ".nii.gz"))
    lb = np.asanyarray(lbi.dataobj).astype(np.uint8)
    zooms = [float(z) for z in lbi.header.get_zooms()[:3]]
    tick("label loaded")
    # kept as int16: the float32 copy of a 512x512x679 CT is 712 MB, and every
    # slice gets windowed into 8-bit individually anyway
    ct = np.asanyarray(nib.load(os.path.join(IMG, cid + ".nii.gz")).dataobj)
    tick("CT loaded")
    if ct.shape != lb.shape:
        return None, f"shape mismatch CT {ct.shape} vs label {lb.shape}"

    cdir = os.path.join(OUT, cid)
    os.makedirs(cdir, exist_ok=True)
    mesh = build_mesh(lb, zooms)
    tick(f"mesh {mesh['n_faces']:,} faces")

    planes = {}
    for axis, tag in ((2, "axial"), (1, "coronal"), (0, "sagittal")):
        files, idxs = plane_stack(ct, lb, axis, zooms, cdir, tag)
        planes[tag] = {"files": files, "indices": idxs, "n": len(files)}
        tick(f"{tag} x{len(files)}")

    rec = {
        "case": cid,
        "shape": [int(x) for x in lb.shape],
        "spacing_mm": zooms,
        "airway_voxels": int((lb > 0).sum()),
        "airway_volume_cm3": round(float((lb > 0).sum()) * float(np.prod(zooms)) / 1000.0, 2),
        "window": {"wl": LUNG_WL, "ww": LUNG_WW},
        "planes": planes,
        "mesh": mesh,
        "source": "ATM'22 TrainBatch1 (public airway tree modeling challenge)",
    }
    with open(os.path.join(cdir, "case.json"), "w") as f:
        json.dump(rec, f)
    slim = {k: v for k, v in rec.items() if k != "mesh"}
    slim["mesh_faces"] = mesh["n_faces"]
    return slim, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(RANK), exist_ok=True)
    ranked = None
    if os.path.exists(RANK) and not a.scan:
        try:
            ranked = json.load(open(RANK, encoding="utf-8"))["ranked"]
        except Exception:
            ranked = None
    if ranked is None:
        cs = cases()
        print(f"scanning {len(cs)} labels…")
        ranked = []
        for i, cid in enumerate(cs, 1):
            ranked.append(scan_one(cid))
            if i % 25 == 0:
                print(f"  {i}/{len(cs)}", flush=True)
        ranked.sort(key=lambda r: -r["score"])
        with open(RANK, "w") as f:
            json.dump({"ranked": ranked}, f, indent=1)
        print(f"-> {os.path.relpath(RANK, BASE)}")
    print("\ntop by airway extent:")
    for r in ranked[:8]:
        print(f"   {r['case']:16} voxels {r['voxels']:>8,}  z-span {r['z_span']:>4}  "
              f"score {r['score']}")
    if a.scan:
        return

    # the ranking may predate the paired-file filter, so re-check here too
    have = set(cases())
    todo = a.only or [r["case"] for r in ranked
                      if r["voxels"] > 0 and r["case"] in have][:a.limit]
    os.makedirs(OUT, exist_ok=True)
    index = {}
    ip = os.path.join(OUT, "index.json")
    if os.path.exists(ip):
        try:
            index = json.load(open(ip, encoding="utf-8")).get("cases", {})
        except Exception:
            index = {}

    print(f"\nbuilding {len(todo)} cases -> {os.path.relpath(OUT, BASE)}")
    for i, cid in enumerate(todo, 1):
        if not a.force and os.path.exists(os.path.join(OUT, cid, "case.json")) \
                and cid in index:
            print(f"  [{i:2d}/{len(todo)}] {cid}  cached")
            continue
        try:
            rec, err = build_case(cid)
        except Exception as e:
            rec, err = None, f"{type(e).__name__}: {e}"
        if rec:
            index[cid] = rec
            print(f"  [{i:2d}/{len(todo)}] {cid}  {rec['mesh_faces']:,} faces  "
                  f"{rec['airway_volume_cm3']} cm3  "
                  f"{sum(p['n'] for p in rec['planes'].values())} slices", flush=True)
        else:
            print(f"  [{i:2d}/{len(todo)}] {cid}  FAILED: {err}", flush=True)
        with open(ip, "w") as f:
            json.dump({"cases": index, "source": "ATM'22 TrainBatch1"}, f, indent=1)
    print(f"\n{len(index)} cases ready -> {os.path.relpath(ip, BASE)}")


if __name__ == "__main__":
    main()
