"""
ingest_ud.py
============
Ingest coworker UD's raw deliveries into the "Try 1" tab. Each delivery is a folder
under "Coworker outputs/" holding the triplet:
    ct_volume.nii.gz  +  gt_segmentation.nii.gz  +  pred_segmentation.nii.gz
Every such folder becomes one case: GT + prediction are meshed (reusing
ingest_semir's marching-cubes/stats/Dice so the existing 3D viewer renders them),
the organ (liver vs pancreas) is auto-guessed from size/laterality/elongation, and
an index is written. All of UD's LiTS + pancreas deliveries land here.

Output:
  mmkg_cache_ud/<key>/gt/    meshes.json + metadata.json
  mmkg_cache_ud/<key>/pred/  meshes.json + metadata.json
  mmkg_cache_ud/ud_index.json

Run:  python ingest_ud.py
"""
import os, json, glob
import numpy as np
import nibabel as nib

from ingest_semir import extract_meshes, compute_stats, dice   # reuse the SEMIR meshing

BASE = os.path.dirname(os.path.abspath(__file__))
UD_ROOT = os.path.join(BASE, "Coworker outputs")
OUT = os.path.join(BASE, "mmkg_cache_ud")
TRIPLET = ("ct_volume.nii.gz", "gt_segmentation.nii.gz", "pred_segmentation.nii.gz")

ORGANS = {
    "liver":     {"name": "Liver",        "rgb": [180, 90, 90]},
    "pancreas":  {"name": "Pancreas",     "rgb": [230, 175, 45]},
    "structure": {"name": "Segmentation", "rgb": [120, 170, 235]},
}


def find_cases():
    """Subfolders of 'Coworker outputs' that contain the UD 3-file triplet."""
    out = []
    for d in sorted(glob.glob(os.path.join(UD_ROOT, "*"))):
        if os.path.isdir(d) and all(os.path.exists(os.path.join(d, f)) for f in TRIPLET):
            out.append(d)
    return out


def guess_organ(mask, ct, voxel):
    """Single binary mask -> liver vs pancreas from laterality + elongation + size.
    Liver sits laterally (patient right) and is blobby; the pancreas is central and
    elongated. Returns (organ_key, geom_dict). Heuristic — surfaced in the UI so it
    can be sanity-checked, since a cropped liver and a pancreas are similar in size."""
    xs, ys, zs = np.where(mask)
    if xs.size == 0:
        return "structure", {}
    ext = [int(np.ptp(xs) + 1), int(np.ptp(ys) + 1), int(np.ptp(zs) + 1)]
    elong = round(max(ext[0], ext[1]) / max(1, min(ext[0], ext[1])), 2)
    body = np.where(ct > 0.05)[0]
    body_cx = body.mean() if body.size else ct.shape[0] / 2.0
    lateral = round(float(abs(xs.mean() - body_cx) / ct.shape[0]), 3)
    vol = round(float(mask.sum() * float(np.prod(voxel)) / 1000.0), 1)
    organ = "pancreas" if (lateral < 0.07 and elong >= 1.8) else "liver"
    return organ, {"volume_cm3": vol, "elongation": elong, "laterality": lateral, "extent_mm": ext}


def build(out_dir, arr, voxel, organ, which):
    cfg = {1: ORGANS[organ]}
    present = [1] if int((arr == 1).sum()) > 0 else []
    meshes = extract_meshes(arr, voxel, present)
    stats = compute_stats(arr, voxel, cfg)
    label_cfg = {"1": {"name": ORGANS[organ]["name"], "rgb": ORGANS[organ]["rgb"],
                       "hex": "#%02x%02x%02x" % tuple(ORGANS[organ]["rgb"])}}
    meta = {"which": which, "organ": organ, "shape": list(arr.shape),
            "voxel_sizes": [float(v) for v in voxel], "labels_present": present,
            "stats": stats, "label_config": label_cfg}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(meshes, open(os.path.join(out_dir, "meshes.json"), "w"))
    json.dump(meta, open(os.path.join(out_dir, "metadata.json"), "w"), indent=2)
    return stats


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = find_cases()
    print(f"found {len(cases)} UD case(s): {[os.path.basename(c) for c in cases]}")
    index = []
    for d in cases:
        name = os.path.basename(d)
        key = name.replace(" ", "_")
        ctimg = nib.load(os.path.join(d, "ct_volume.nii.gz"))
        ct = np.asanyarray(ctimg.dataobj).astype(np.float32)
        voxel = [float(z) for z in ctimg.header.get_zooms()[:3]]
        gt = np.asanyarray(nib.load(os.path.join(d, "gt_segmentation.nii.gz")).dataobj).astype(np.int16)
        pr = np.asanyarray(nib.load(os.path.join(d, "pred_segmentation.nii.gz")).dataobj).astype(np.int16)
        organ, geom = guess_organ(gt == 1, ct, voxel)
        gstats = build(os.path.join(OUT, key, "gt"), gt, voxel, organ, "gt")
        pstats = build(os.path.join(OUT, key, "pred"), pr, voxel, organ, "pred")
        rec = {"key": key, "name": name, "organ": organ, "organ_name": ORGANS[organ]["name"],
               "dice": dice(gt, pr, 1), "geom": geom,
               "gt_cm3": gstats.get("1", {}).get("volume_cm3", 0),
               "pred_cm3": pstats.get("1", {}).get("volume_cm3", 0),
               "shape": list(gt.shape), "voxel": voxel,
               "ct_is_hu": bool(ct.min() < -100.0)}
        index.append(rec)
        print(f"  {name}: organ={organ} dice={rec['dice']} "
              f"gt={rec['gt_cm3']}cm3 pred={rec['pred_cm3']}cm3 geom={geom}")
    json.dump({"source": "Coworker UD raw deliveries", "cases": index},
              open(os.path.join(OUT, "ud_index.json"), "w"), indent=2)
    print(f"-> wrote mmkg_cache_ud/ud_index.json ({len(index)} cases)")


if __name__ == "__main__":
    main()
