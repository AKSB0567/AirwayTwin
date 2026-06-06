"""
ingest_semir.py
===============
Ingest the coworker's SEMIR prediction masks (semir_pancreas.zip / semir_lits.zip)
into mmkg_cache_ssl/<case>/ so the app can render GT vs SEMIR-prediction 3D
side-by-side.

For each target case (default: the cases that already have a GT cache, so the
side-by-side has both halves):
  * extract the predicted .nii.gz mask from the zip
  * marching-cubes meshes for labels 1 (organ) + 2 (tumor)  -> meshes.json
  * per-label volume/diameter stats                         -> metadata.json
  * Dice vs ground truth:
       - pancreas: RECOMPUTED from raw Task07 labels (his dice_scores.json is buggy)
       - lits:     taken from his prediction_summary.json (verified consistent)
  * a cohort row -> mmkg_cache/semir_index.json

Run:  python ingest_semir.py            # all GT-cached cases
      python ingest_semir.py --limit 2  # smoke test
"""
import os, sys, json, io, time, base64, argparse, glob, zipfile
import numpy as np
import nibabel as nib

BASE = os.path.dirname(os.path.abspath(__file__))
COWORKER = os.path.join(BASE, "Coworker outputs")
PANC_ZIP = os.path.join(COWORKER, "semir_pancreas.zip")
LITS_ZIP = os.path.join(COWORKER, "semir_lits.zip")
GT_CACHE = os.path.join(BASE, "mmkg_cache")
OUT_CACHE = os.path.join(BASE, "mmkg_cache_ssl")
TASK07_GT = os.path.join(BASE, "Task07_Pancreas", "labelsTr")

LABELS = {
    "pancreas": {1: {"name": "Pancreas",       "rgb": [230, 175, 45]},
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
    vv = float(np.prod(voxel))
    stats = {}
    for lid, c in cfg.items():
        mask = (lbl == lid)
        n = int(mask.sum())
        if n == 0:
            continue
        coords = np.argwhere(mask)
        phys = coords * np.array(voxel)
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
    A = (a == lid); B = (b == lid)
    s = A.sum() + B.sum()
    return round(float(2 * (A & B).sum() / s), 4) if s else None


def process(case_id, dataset, pred_arr, voxel, gt_arr, lits_dice):
    cfg = LABELS[dataset]
    present = [l for l in cfg if (pred_arr == l).sum() > 0]
    meshes = extract_meshes(pred_arr, voxel, present)
    stats = compute_stats(pred_arr, voxel, cfg)

    # Dice
    if dataset == "pancreas" and gt_arr is not None:
        organ_dice, tumor_dice = dice(gt_arr, pred_arr, 1), dice(gt_arr, pred_arr, 2)
        dice_src = "recomputed_vs_task07_gt"
    else:
        organ_dice = lits_dice.get("organ_dice") if lits_dice else None
        tumor_dice = lits_dice.get("tumor_dice") if lits_dice else None
        dice_src = "coworker_prediction_summary"

    label_cfg = {str(l): {"name": c["name"], "rgb": c["rgb"],
                          "hex": "#%02x%02x%02x" % tuple(c["rgb"])}
                 for l, c in cfg.items() if l in present}
    meta = {
        "case_id": case_id, "dataset": dataset, "source": "SEMIR_prediction",
        "shape": list(pred_arr.shape), "voxel_sizes": [float(v) for v in voxel],
        "labels_present": present, "stats": stats, "label_config": label_cfg,
        "dice": {"organ": organ_dice, "tumor": tumor_dice, "source": dice_src},
    }
    d = os.path.join(OUT_CACHE, case_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "meshes.json"), "w") as f: json.dump(meshes, f)
    with open(os.path.join(d, "metadata.json"), "w") as f: json.dump(meta, f, indent=2)

    org = stats.get("1", {}).get("volume_cm3", 0)
    tum = stats.get("2", {}).get("volume_cm3", 0)
    return {"case_id": case_id, "dataset": dataset,
            "organ_dice": organ_dice, "tumor_dice": tumor_dice,
            "pred_organ_cm3": org, "pred_tumor_cm3": tum,
            "has_pred_tumor": "2" in stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT_CACHE, exist_ok=True)

    # Targets = cases that already have a GT cache (so side-by-side has both halves)
    panc = sorted(os.path.basename(d) for d in glob.glob(os.path.join(GT_CACHE, "pancreas_*")))
    lits = sorted(os.path.basename(d) for d in glob.glob(os.path.join(GT_CACHE, "LiTs-*")))
    if args.limit:
        panc, lits = panc[:args.limit], lits[:args.limit]

    # LiTS dice from his (verified-good) prediction_summary.json
    lits_dice = {}
    with zipfile.ZipFile(LITS_ZIP) as z:
        ps = json.load(z.open("semir_lits/prediction_summary.json"))
        for r in ps:
            lits_dice[r.get("case")] = {"organ_dice": r.get("organ_dice"),
                                        "tumor_dice": r.get("tumor_dice")}

    cohort, t0 = [], time.time()
    print(f"Ingesting {len(panc)} pancreas + {len(lits)} lits SEMIR predictions\n")

    with zipfile.ZipFile(PANC_ZIP) as pz:
        for i, cid in enumerate(panc, 1):
            try:
                pa = nib.load(_tmp(pz, f"semir_pancreas/predictions/{cid}.nii.gz"))
                pred = np.asanyarray(pa.dataobj).astype(np.int16)
                voxel = [float(z) for z in pa.header.get_zooms()[:3]]
                gt_path = os.path.join(TASK07_GT, f"{cid}.nii.gz")
                gt = np.asanyarray(nib.load(gt_path).dataobj).astype(np.int16) if os.path.exists(gt_path) else None
                row = process(cid, "pancreas", pred, voxel, gt, None)
                cohort.append(row)
                print(f"[P {i}/{len(panc)}] {cid}  organ_dice={row['organ_dice']} tumor_dice={row['tumor_dice']}  ({time.time()-t0:.0f}s)")
            except Exception as e:
                print(f"[P {i}/{len(panc)}] {cid} FAILED: {e}")

    with zipfile.ZipFile(LITS_ZIP) as lz:
        for i, cid in enumerate(lits, 1):
            try:
                la = _tmp(lz, f"semir_lits/predictions/{cid}.nii.gz")
                pa = nib.load(la)
                pred = np.asanyarray(pa.dataobj).astype(np.int16)
                voxel = [float(z) for z in pa.header.get_zooms()[:3]]
                row = process(cid, "lits", pred, voxel, None, lits_dice.get(cid))
                cohort.append(row)
                print(f"[L {i}/{len(lits)}] {cid}  organ_dice={row['organ_dice']} tumor_dice={row['tumor_dice']}  ({time.time()-t0:.0f}s)")
            except Exception as e:
                print(f"[L {i}/{len(lits)}] {cid} FAILED: {e}")

    with open(os.path.join(GT_CACHE, "semir_index.json"), "w") as f:
        json.dump({"schema_version": "1.0", "source": "SEMIR (Miller & Lee)",
                   "cases": cohort}, f, indent=2)
    print(f"\nDone: {len(cohort)} cases in {time.time()-t0:.0f}s -> mmkg_cache_ssl/ + semir_index.json")


_TMPDIR = os.path.join(COWORKER, "_work")
def _tmp(zf, member):
    os.makedirs(_TMPDIR, exist_ok=True)
    p = os.path.join(_TMPDIR, os.path.basename(member))
    with zf.open(member) as f, open(p, "wb") as o:
        o.write(f.read())
    return p


if __name__ == "__main__":
    main()
