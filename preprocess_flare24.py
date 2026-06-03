"""
Pre-process FLARE24 (Task2 LaptopSeg) ground-truth-labeled cases for the
integrated PDAC platform's FLARE24 tab.

Source dataset:
  FLARE24/FLARE-Task2-LaptopSeg/
    train_gt_label/imagesTr/  (50 CT volumes)
    train_gt_label/labelsTr/  (50 GT seg, FLARE22 13-organ schema)
    validation/Validation-Public-Images/  (50 CT volumes)
    validation/Validation-Public-Labels/  (50 GT seg)

Labels (FLARE22 schema, same as integrated_app.py LABEL_CONFIG["flare"]):
  0=bg, 1=Liver, 2=R-Kidney, 3=Spleen, 4=Pancreas, 5=Aorta, 6=IVC,
  7=R-Adrenal, 8=L-Adrenal, 9=Gallbladder, 10=Esophagus, 11=Stomach,
  12=Duodenum, 13=L-Kidney
  (FLARE24 Task2 has NO tumor label — pure multi-organ.)

Outputs (per case):
  mmkg_cache/FLARE24_Tr_NNNN/{metadata.json, meshes.json, volume.json}
  mmkg_cache/FLARE24_Val_NNNN/{metadata.json, meshes.json, volume.json}
  mmkg_cache/flare24_index.json   (cohort metadata for the FLARE24 tab)

Naming convention:
  FLARE24_Tr_NNNN   = case from train_gt_label (FLARE22_Tr_NNNN source)
  FLARE24_Val_NNNN  = case from validation/Validation-Public (FLARETs_NNNN source)

CLI:
  python preprocess_flare24.py                  # all 100 cases (50 Tr + 50 Val)
  python preprocess_flare24.py --tr             # only the 50 train_gt_label cases
  python preprocess_flare24.py --val            # only the 50 validation public cases
  python preprocess_flare24.py --limit 5        # smoke test: first 5 of whatever is selected
"""
import os, sys, json, time, base64, argparse
import numpy as np
import nibabel as nib

BASE = os.path.dirname(os.path.abspath(__file__))
FLARE_ROOT = os.path.join(BASE, "FLARE24", "FLARE-Task2-LaptopSeg")
TR_IMG = os.path.join(FLARE_ROOT, "train_gt_label", "imagesTr")
TR_LBL = os.path.join(FLARE_ROOT, "train_gt_label", "labelsTr")
VAL_IMG = os.path.join(FLARE_ROOT, "validation", "Validation-Public-Images")
VAL_LBL = os.path.join(FLARE_ROOT, "validation", "Validation-Public-Labels")
OUT_CACHE = os.path.join(BASE, "mmkg_cache")

# Matches LABEL_CONFIG["flare"] in integrated_app.py:245-275 exactly
LABEL_CONFIG = {
    1:  {"name": "Liver",       "rgb": [160, 100, 50]},
    2:  {"name": "Right Kidney","rgb": [190, 110, 90]},
    3:  {"name": "Spleen",      "rgb": [140, 70, 140]},
    4:  {"name": "Pancreas",    "rgb": [230, 175, 45]},
    5:  {"name": "Aorta",       "rgb": [210, 50, 50]},
    6:  {"name": "IVC",         "rgb": [70, 70, 170]},
    7:  {"name": "R. Adrenal",  "rgb": [90, 160, 140]},
    8:  {"name": "L. Adrenal",  "rgb": [80, 150, 130]},
    9:  {"name": "Gallbladder", "rgb": [90, 170, 90]},
    10: {"name": "Esophagus",   "rgb": [220, 130, 70]},
    11: {"name": "Stomach",     "rgb": [220, 190, 70]},
    12: {"name": "Duodenum",    "rgb": [170, 90, 180]},
    13: {"name": "Left Kidney", "rgb": [170, 90, 110]},
}

# Mesh ALL 13 FLARE22 organs so every structure has a 3D surface (and thus a
# visibility + opacity control in the FLARE24 tab). Per-case mesh JSON grows to
# ~6-10 MB (vs ~1-3 MB for the 6-organ subset). Stats cover all 13 regardless.
MESH_LABELS = set(range(1, 14))  # 1..13: all FLARE22 organs


def extract_meshes(lbl_data, voxel_sizes, labels_to_mesh):
    """Marching cubes via PyVista — mirrors preprocess_flare23.extract_meshes."""
    import pyvista as pv
    meshes = {}
    for lid, cfg in LABEL_CONFIG.items():
        if lid not in labels_to_mesh:
            continue
        mask = (lbl_data == lid).astype(np.uint8)
        if mask.sum() < 50:
            continue
        try:
            grid = pv.ImageData(dimensions=np.array(mask.shape) + 1)
            grid.spacing = voxel_sizes.tolist()
            padded = np.zeros(np.array(mask.shape) + 1, dtype=np.uint8)
            padded[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
            grid.point_data["labels"] = padded.flatten(order="F")
            surf = grid.contour([0.5], scalars="labels", method="marching_cubes")
            if surf.n_points == 0:
                continue
            surf = surf.triangulate().smooth(n_iter=40).decimate(0.75)
            surf = surf.compute_normals(auto_orient_normals=True)
            verts = surf.points.astype(np.float32)
            faces = surf.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
            normals = surf.point_normals.astype(np.float32) \
                      if surf.point_normals is not None else np.zeros_like(verts)
            meshes[str(lid)] = {
                "verts_b64": base64.b64encode(verts.tobytes()).decode(),
                "faces_b64": base64.b64encode(faces.tobytes()).decode(),
                "normals_b64": base64.b64encode(normals.tobytes()).decode(),
                "n_verts": int(surf.n_points),
                "n_faces": int(surf.n_cells),
            }
        except Exception as e:
            print(f"    mesh {cfg['name']} FAILED: {e}")
    return meshes


def prepare_volume(ct_data, lbl_data, voxel_sizes):
    """Resample to roughly isotropic, cap at 256/axis, abdomen-window CT."""
    from scipy.ndimage import zoom
    vs = np.array(voxel_sizes, dtype=np.float64)
    phys = np.array(ct_data.shape) * vs
    target_res = vs.min()
    target_shape = np.round(phys / target_res).astype(int)
    target_shape = np.clip(target_shape, 1, 256)
    factors = target_shape / np.array(ct_data.shape)
    ct_r = zoom(ct_data, factors, order=1)
    lb_r = zoom(lbl_data.astype(np.float32), factors, order=0).astype(np.int16)
    shape = np.array(ct_r.shape)
    if shape.max() > 256:
        f2 = np.minimum(256.0 / shape, 1.0)
        ct_r = zoom(ct_r, f2, order=1)
        lb_r = zoom(lb_r.astype(np.float32), f2, order=0).astype(np.int16)
    # Abdomen window W=400 L=50 → maps [-150, 250] HU → [0, 255]
    ct_win = np.clip((ct_r - (-150)) / 400 * 255, 0, 255).astype(np.uint8)
    lb_uint8 = lb_r.astype(np.uint8)
    return {
        "ct_b64": base64.b64encode(ct_win.tobytes(order="C")).decode(),
        "lb_b64": base64.b64encode(lb_uint8.tobytes(order="C")).decode(),
        "sx": ct_win.shape[0], "sy": ct_win.shape[1], "sz": ct_win.shape[2],
    }


def compute_stats(lbl_data, voxel_sizes):
    stats = {}
    voxel_vol = float(np.prod(voxel_sizes))
    for lid, cfg in LABEL_CONFIG.items():
        mask = (lbl_data == lid)
        n = int(mask.sum())
        if n == 0:
            continue
        coords = np.argwhere(mask)
        physical = coords * voxel_sizes
        extent = physical.max(axis=0) - physical.min(axis=0)
        centroid = physical.mean(axis=0)
        stats[str(lid)] = {
            "name": cfg["name"],
            "voxels": n,
            "volume_cm3": round(n * voxel_vol / 1000.0, 2),
            "max_diameter_mm": round(float(extent.max()), 1),
            "extent_mm": [round(float(e), 1) for e in extent],
            "centroid_mm": [round(float(c), 1) for c in centroid],
        }
    return stats


def process_case(src_img_path, src_lbl_path, case_id, split):
    """Process one FLARE24 case → mmkg_cache/<case_id>/.  Returns cohort row dict."""
    t0 = time.time()
    ct_img = nib.load(src_img_path)
    ct_data = ct_img.get_fdata().astype(np.float32)
    lbl_img = nib.load(src_lbl_path)
    lbl_data = lbl_img.get_fdata().astype(np.int16)
    voxel_sizes = np.array(lbl_img.header.get_zooms()[:3], dtype=np.float32)

    labels_present = sorted([int(l) for l in np.unique(lbl_data) if l != 0])
    to_mesh = MESH_LABELS & set(labels_present)
    print(f"    shape={ct_data.shape}  voxel={tuple(round(z,3) for z in voxel_sizes.tolist())}  "
          f"labels_present={labels_present}  meshing={sorted(to_mesh)}")

    meshes = extract_meshes(lbl_data, voxel_sizes, to_mesh)
    stats = compute_stats(lbl_data, voxel_sizes)
    vol = prepare_volume(ct_data, lbl_data, voxel_sizes)

    label_cfg_present = {
        str(k): {"name": v["name"], "rgb": v["rgb"],
                  "hex": f"#{v['rgb'][0]:02x}{v['rgb'][1]:02x}{v['rgb'][2]:02x}"}
        for k, v in LABEL_CONFIG.items() if k in labels_present
    }

    case_dir = os.path.join(OUT_CACHE, case_id)
    os.makedirs(case_dir, exist_ok=True)
    meta = {
        "case_id": case_id,
        "source": "FLARE24",
        "split": split,
        "source_image": os.path.relpath(src_img_path, BASE),
        "source_label": os.path.relpath(src_lbl_path, BASE),
        "shape": list(ct_data.shape),
        "voxel_sizes": voxel_sizes.tolist(),
        "labels_present": labels_present,
        "stats": stats,
        "label_config": label_cfg_present,
    }
    with open(os.path.join(case_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(case_dir, "meshes.json"), "w") as f:
        json.dump(meshes, f)
    with open(os.path.join(case_dir, "volume.json"), "w") as f:
        json.dump(vol, f)

    cohort_row = {
        "case_id": case_id,
        "split": split,
        "labels_present": labels_present,
        "has_pancreas": 4 in labels_present,
        "has_liver":    1 in labels_present,
        "pancreas_cm3": stats.get("4", {}).get("volume_cm3", 0),
        "liver_cm3":    stats.get("1", {}).get("volume_cm3", 0),
        "spleen_cm3":   stats.get("3", {}).get("volume_cm3", 0),
        "shape":        list(ct_data.shape),
        "voxel_sizes":  [round(float(z), 3) for z in voxel_sizes],
        "elapsed_s":    round(time.time() - t0, 1),
    }
    return cohort_row


def list_cases(split):
    if split == "Tr":
        img_dir, lbl_dir = TR_IMG, TR_LBL
        out = []
        for f in sorted(os.listdir(img_dir)):
            if not f.endswith("_0000.nii.gz"):
                continue
            stem = f.replace("_0000.nii.gz", "")  # FLARE22_Tr_0001
            num = stem.split("_")[-1]
            lbl_path = os.path.join(lbl_dir, f"{stem}.nii.gz")
            if not os.path.exists(lbl_path):
                continue
            out.append((f"FLARE24_Tr_{num}", os.path.join(img_dir, f), lbl_path))
        return out
    elif split == "Val":
        img_dir, lbl_dir = VAL_IMG, VAL_LBL
        out = []
        for f in sorted(os.listdir(img_dir)):
            if not f.endswith("_0000.nii.gz"):
                continue
            stem = f.replace("_0000.nii.gz", "")  # FLARETs_0001
            num = stem.split("_")[-1]
            lbl_path = os.path.join(lbl_dir, f"{stem}.nii.gz")
            if not os.path.exists(lbl_path):
                continue
            out.append((f"FLARE24_Val_{num}", os.path.join(img_dir, f), lbl_path))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tr",    action="store_true", help="Only train_gt_label cases")
    ap.add_argument("--val",   action="store_true", help="Only validation public cases")
    ap.add_argument("--limit", type=int, default=None, help="Limit to first N cases (smoke test)")
    ap.add_argument("--skip-existing", action="store_true", default=True,
                    help="Skip cases that already have meshes.json (default True)")
    ap.add_argument("--force", action="store_true", default=False,
                    help="Re-process every case even if already cached (overrides --skip-existing). "
                         "Use this to re-mesh after changing MESH_LABELS.")
    args = ap.parse_args()

    if args.tr and args.val:
        targets = list_cases("Tr") + list_cases("Val")
    elif args.tr:
        targets = list_cases("Tr")
    elif args.val:
        targets = list_cases("Val")
    else:
        targets = list_cases("Tr") + list_cases("Val")

    if args.limit:
        targets = targets[: args.limit]

    print("=" * 70)
    print(f"FLARE24 preprocessor — {len(targets)} cases")
    print("=" * 70)

    os.makedirs(OUT_CACHE, exist_ok=True)
    cohort = []
    t_overall = time.time()
    for i, (case_id, img_path, lbl_path) in enumerate(targets, 1):
        split = "train_gt" if case_id.startswith("FLARE24_Tr_") else "validation_public"
        existing = os.path.join(OUT_CACHE, case_id, "meshes.json")
        if args.skip_existing and not args.force and os.path.exists(existing):
            print(f"[{i}/{len(targets)}] {case_id} — already cached, skip")
            with open(os.path.join(OUT_CACHE, case_id, "metadata.json")) as f:
                m = json.load(f)
            cohort.append({
                "case_id": case_id, "split": split,
                "labels_present": m.get("labels_present", []),
                "has_pancreas": 4 in m.get("labels_present", []),
                "has_liver":    1 in m.get("labels_present", []),
                "pancreas_cm3": m.get("stats", {}).get("4", {}).get("volume_cm3", 0),
                "liver_cm3":    m.get("stats", {}).get("1", {}).get("volume_cm3", 0),
                "spleen_cm3":   m.get("stats", {}).get("3", {}).get("volume_cm3", 0),
                "shape": m.get("shape"), "voxel_sizes": m.get("voxel_sizes"),
                "elapsed_s": None,
            })
            continue

        print(f"\n[{i}/{len(targets)}] {case_id} ({split})")
        try:
            row = process_case(img_path, lbl_path, case_id, split)
            cohort.append(row)
            elapsed = time.time() - t_overall
            eta = elapsed / i * (len(targets) - i)
            print(f"    done in {row['elapsed_s']}s   (overall {elapsed:.0f}s, ETA {eta:.0f}s)")
        except Exception as e:
            print(f"    FAILED: {e}")

    # Write cohort index
    out_index = {
        "schema_version": "1.0",
        "source": "FLARE24 / FLARE-Task2-LaptopSeg",
        "label_schema": {str(k): v["name"] for k, v in LABEL_CONFIG.items()},
        "mesh_labels": sorted(MESH_LABELS),
        "cases": cohort,
    }
    with open(os.path.join(OUT_CACHE, "flare24_index.json"), "w") as f:
        json.dump(out_index, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"FLARE24 preprocessing complete: {len(cohort)} cases in {time.time()-t_overall:.0f}s")
    print(f"Wrote flare24_index.json -> {OUT_CACHE}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
