"""
ingest_semir.py  (full-coverage version)
========================================
Build the SEMIR GT-vs-Prediction dataset for ALL of the coworker's cases
(281 pancreas + 131 LiTS). For every case it meshes, with identical settings:

  * the SEMIR prediction mask           -> mmkg_cache_ssl/<case>/   (pred)
  * the ground-truth mask (if missing)  -> mmkg_cache/<case>/       (GT)

GT sources (local raw data):
  * pancreas : Task07_Pancreas/labelsTr/pancreas_NNN.nii.gz  (native grid = pred grid)
  * lits     : LiTs/seg.zip  seg/segmentation-<idx>.npy, resampled (nearest) to the
               prediction's grid so GT and prediction overlay.

Dice:
  * pancreas : RECOMPUTED vs Task07 GT (his dice_scores.json is buggy)
  * lits     : from his prediction_summary.json (verified consistent)

Writes mmkg_cache/semir_index.json. Skips cases already cached (resume-safe).

Run:  python ingest_semir.py            # all 412
      python ingest_semir.py --limit 2  # smoke test (first 2 per dataset)
"""
import os, sys, json, time, base64, argparse, glob, zipfile, io
import numpy as np
import nibabel as nib

BASE = os.path.dirname(os.path.abspath(__file__))
COWORKER = os.path.join(BASE, "Coworker outputs")
PANC_ZIP = os.path.join(COWORKER, "semir_pancreas.zip")
LITS_ZIP = os.path.join(COWORKER, "semir_lits.zip")
GT_CACHE = os.path.join(BASE, "mmkg_cache")
OUT_SSL = os.path.join(BASE, "mmkg_cache_ssl")
TASK07_GT = os.path.join(BASE, "Task07_Pancreas", "labelsTr")
LITS_SEG_ZIP = os.path.join(BASE, "LiTs", "seg.zip")
TMPDIR = os.path.join(COWORKER, "_work")

LABELS = {
    "pancreas": {1: {"name": "Pancreas",        "rgb": [230, 175, 45]},
                 2: {"name": "Pancreatic Tumor", "rgb": [220, 50, 50]}},
    "lits":     {1: {"name": "Liver",       "rgb": [180, 90, 90]},
                 2: {"name": "Liver Tumor", "rgb": [240, 60, 60]}},
}


def extract_meshes(lbl, voxel, labels):
    import pyvista as pv
    out = {}
    for lid in labels:
        mask = (lbl == lid).astype(np.uint8)
        if mask.sum() < 30:
            continue
        try:
            grid = pv.ImageData(dimensions=np.array(mask.shape) + 1)
            grid.spacing = [float(v) for v in voxel]
            pad = np.zeros(np.array(mask.shape) + 1, dtype=np.uint8)
            pad[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
            grid.point_data["l"] = pad.flatten(order="F")
            surf = grid.contour([0.5], scalars="l", method="marching_cubes")
            if surf.n_points == 0:
                continue
            surf = surf.triangulate().smooth(n_iter=40).decimate(0.75)
            surf = surf.compute_normals(auto_orient_normals=True)
            verts = surf.points.astype(np.float32)
            faces = surf.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
            normals = (surf.point_normals.astype(np.float32)
                       if surf.point_normals is not None else np.zeros_like(verts))
            out[str(lid)] = {
                "verts_b64": base64.b64encode(verts.tobytes()).decode(),
                "faces_b64": base64.b64encode(faces.tobytes()).decode(),
                "normals_b64": base64.b64encode(normals.tobytes()).decode(),
                "n_verts": int(surf.n_points), "n_faces": int(surf.n_cells),
            }
        except Exception as e:
            print(f"      mesh L{lid} failed: {e}")
    return out


def compute_stats(lbl, voxel, cfg):
    vv = float(np.prod(voxel)); stats = {}
    for lid, c in cfg.items():
        mask = (lbl == lid); n = int(mask.sum())
        if n == 0:
            continue
        coords = np.argwhere(mask); phys = coords * np.array(voxel)
        extent = phys.max(0) - phys.min(0)
        stats[str(lid)] = {
            "name": c["name"], "voxels": n,
            "volume_cm3": round(n * vv / 1000.0, 2),
            "max_diameter_mm": round(float(extent.max()), 1),
            "extent_mm": [round(float(e), 1) for e in extent],
            "centroid_mm": [round(float(x), 1) for x in phys.mean(0)],
        }
    return stats


def dice(a, b, lid):
    A = (a == lid); B = (b == lid); s = A.sum() + B.sum()
    return round(float(2 * (A & B).sum() / s), 4) if s else None


def build_cache(out_root, case_id, dataset, arr, voxel, extra_meta):
    cfg = LABELS[dataset]
    present = [l for l in cfg if (arr == l).sum() > 0]
    meshes = extract_meshes(arr, voxel, present)
    stats = compute_stats(arr, voxel, cfg)
    label_cfg = {str(l): {"name": c["name"], "rgb": c["rgb"],
                          "hex": "#%02x%02x%02x" % tuple(c["rgb"])}
                 for l, c in cfg.items() if l in present}
    meta = {"case_id": case_id, "dataset": dataset,
            "shape": list(arr.shape), "voxel_sizes": [float(v) for v in voxel],
            "labels_present": present, "stats": stats, "label_config": label_cfg}
    meta.update(extra_meta)
    d = os.path.join(out_root, case_id); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "meshes.json"), "w") as f: json.dump(meshes, f)
    with open(os.path.join(d, "metadata.json"), "w") as f: json.dump(meta, f, indent=2)
    return stats


def _tmp(zf, member):
    os.makedirs(TMPDIR, exist_ok=True)
    p = os.path.join(TMPDIR, os.path.basename(member))
    with zf.open(member) as f, open(p, "wb") as o:
        o.write(f.read())
    return p


def load_lits_gt(idx, target_shape):
    """Raw LiTS seg npy (Z,Y,X), resampled (nearest) to the prediction's grid."""
    from scipy.ndimage import zoom
    with zipfile.ZipFile(LITS_SEG_ZIP) as z:
        with z.open(f"seg/segmentation-{idx}.npy") as f:
            seg = np.load(io.BytesIO(f.read())).astype(np.int16)
    if seg.shape != tuple(target_shape):
        factors = tuple(t / s for t, s in zip(target_shape, seg.shape))
        seg = zoom(seg.astype(np.float32), factors, order=0).astype(np.int16)
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT_SSL, exist_ok=True)

    # LiTS Dice from his (verified-good) prediction_summary.json
    lits_dice = {}
    with zipfile.ZipFile(LITS_ZIP) as z:
        for r in json.load(z.open("semir_lits/prediction_summary.json")):
            lits_dice[r.get("case")] = {"organ": r.get("organ_dice"), "tumor": r.get("tumor_dice")}

    # Targets = every prediction in the zips
    with zipfile.ZipFile(PANC_ZIP) as z:
        panc = sorted(os.path.basename(n).replace(".nii.gz", "")
                      for n in z.namelist() if "/predictions/" in n and n.endswith(".nii.gz"))
    with zipfile.ZipFile(LITS_ZIP) as z:
        lits = sorted((os.path.basename(n).replace(".nii.gz", "") for n in z.namelist()
                       if "/predictions/" in n and n.endswith(".nii.gz")),
                      key=lambda c: int(c.split("-")[1]))
    if args.limit:
        panc, lits = panc[:args.limit], lits[:args.limit]

    cohort, t0 = [], time.time()
    print(f"Full ingest: {len(panc)} pancreas + {len(lits)} lits  (GT + prediction each)\n")

    def emit(cid, ds, od, td, pstats):
        cohort.append({"case_id": cid, "dataset": ds, "organ_dice": od, "tumor_dice": td,
                       "pred_organ_cm3": pstats.get("1", {}).get("volume_cm3", 0),
                       "pred_tumor_cm3": pstats.get("2", {}).get("volume_cm3", 0),
                       "has_pred_tumor": "2" in pstats})

    # ---- PANCREAS ----
    with zipfile.ZipFile(PANC_ZIP) as pz:
        for i, cid in enumerate(panc, 1):
            try:
                pa = nib.load(_tmp(pz, f"semir_pancreas/predictions/{cid}.nii.gz"))
                pred = np.asanyarray(pa.dataobj).astype(np.int16)
                voxel = [float(z) for z in pa.header.get_zooms()[:3]]
                gtp = os.path.join(TASK07_GT, f"{cid}.nii.gz")
                gt = np.asanyarray(nib.load(gtp).dataobj).astype(np.int16) if os.path.exists(gtp) else None
                od = dice(gt, pred, 1) if gt is not None else None
                td = dice(gt, pred, 2) if gt is not None else None
                if not os.path.exists(os.path.join(OUT_SSL, cid, "meshes.json")):
                    ps = build_cache(OUT_SSL, cid, "pancreas", pred, voxel,
                                     {"source": "SEMIR_prediction",
                                      "dice": {"organ": od, "tumor": td, "source": "recomputed_vs_task07_gt"}})
                else:
                    ps = json.load(open(os.path.join(OUT_SSL, cid, "metadata.json"))).get("stats", {})
                if gt is not None and not os.path.exists(os.path.join(GT_CACHE, cid, "meshes.json")):
                    build_cache(GT_CACHE, cid, "pancreas", gt, voxel, {"source": "GT"})
                emit(cid, "pancreas", od, td, ps)
                print(f"[P {i}/{len(panc)}] {cid} organ={od} tumor={td} ({time.time()-t0:.0f}s)")
            except Exception as e:
                print(f"[P {i}/{len(panc)}] {cid} FAILED: {e}")

    # ---- LITS ----
    with zipfile.ZipFile(LITS_ZIP) as lz:
        for i, cid in enumerate(lits, 1):
            try:
                idx = int(cid.split("-")[1])
                pa = nib.load(_tmp(lz, f"semir_lits/predictions/{cid}.nii.gz"))
                pred = np.asanyarray(pa.dataobj).astype(np.int16)
                voxel = [float(z) for z in pa.header.get_zooms()[:3]]
                dd = lits_dice.get(cid, {})
                od, td = dd.get("organ"), dd.get("tumor")
                if not os.path.exists(os.path.join(OUT_SSL, cid, "meshes.json")):
                    ps = build_cache(OUT_SSL, cid, "lits", pred, voxel,
                                     {"source": "SEMIR_prediction",
                                      "dice": {"organ": od, "tumor": td, "source": "coworker_prediction_summary"}})
                else:
                    ps = json.load(open(os.path.join(OUT_SSL, cid, "metadata.json"))).get("stats", {})
                if not os.path.exists(os.path.join(GT_CACHE, cid, "meshes.json")):
                    gt = load_lits_gt(idx, pred.shape)
                    build_cache(GT_CACHE, cid, "lits", gt, voxel, {"source": "GT"})
                emit(cid, "lits", od, td, ps)
                print(f"[L {i}/{len(lits)}] {cid} organ={od} tumor={td} ({time.time()-t0:.0f}s)")
            except Exception as e:
                print(f"[L {i}/{len(lits)}] {cid} FAILED: {e}")

    with open(os.path.join(GT_CACHE, "semir_index.json"), "w") as f:
        json.dump({"schema_version": "1.1", "source": "SEMIR (Miller & Lee)", "cases": cohort}, f, indent=2)
    print(f"\nDone: {len(cohort)} cases in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
