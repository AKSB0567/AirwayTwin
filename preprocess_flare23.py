"""
Pre-process FLARE23 NIfTI cases for the MMKG tab.
Creates mmkg_cache/FLARE23_XXXX/{metadata.json, meshes.json, volume.json}
same as preprocess_all_cases.py does for Task07.

Focus on key organs relevant to PDAC queries:
  1=Liver, 2=RKidney, 3=Spleen, 4=Pancreas, 13=LKidney, 14=Tumor
plus full label set in slice viewer.
"""
import os, json, time, base64
import numpy as np
import nibabel as nib

BASE = os.path.dirname(os.path.abspath(__file__))
FLARE_DIR = os.path.join(BASE, "Flare23")
FLARE_LBL_DIR = os.path.join(FLARE_DIR, "lables")
OUT_CACHE = os.path.join(BASE, "mmkg_cache")

# FLARE23 label config (matching LABEL_CONFIG["flare"] in integrated_app.py)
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
    14: {"name": "Tumor",       "rgb": [240, 50, 50]},
}

# Only extract meshes for key organs (all labels appear in slice viewer regardless)
MESH_LABELS = {1, 2, 3, 4, 13, 14}


def extract_meshes(lbl_data, voxel_sizes, labels_to_mesh):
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
            normals = surf.point_normals.astype(np.float32) if surf.point_normals is not None else np.zeros_like(verts)
            meshes[str(lid)] = {
                "verts_b64": base64.b64encode(verts.tobytes()).decode(),
                "faces_b64": base64.b64encode(faces.tobytes()).decode(),
                "normals_b64": base64.b64encode(normals.tobytes()).decode(),
                "n_verts": int(surf.n_points),
                "n_faces": int(surf.n_cells),
            }
            print(f"    Mesh {cfg['name']}: {surf.n_points} verts")
        except Exception as e:
            print(f"    Mesh {cfg['name']} FAILED: {e}")
    return meshes


def prepare_volume(ct_data, lbl_data, voxel_sizes):
    from scipy.ndimage import zoom
    # Resample to isotropic, cap at 256 per axis
    vs = np.array(voxel_sizes, dtype=np.float64)
    phys = np.array(ct_data.shape) * vs
    target_res = vs.min()
    target_shape = np.round(phys / target_res).astype(int)
    target_shape = np.clip(target_shape, 1, 256)
    factors = target_shape / np.array(ct_data.shape)
    ct_r = zoom(ct_data, factors, order=1)
    lb_r = zoom(lbl_data.astype(np.float32), factors, order=0).astype(np.int16)
    # Cap at 256
    shape = np.array(ct_r.shape)
    if shape.max() > 256:
        f2 = np.minimum(256.0 / shape, 1.0)
        ct_r = zoom(ct_r, f2, order=1)
        lb_r = zoom(lb_r.astype(np.float32), f2, order=0).astype(np.int16)
    # Window CT to abdomen
    ct_win = np.clip((ct_r - (-150)) / 400 * 255, 0, 255).astype(np.uint8)
    lb_uint8 = lb_r.astype(np.uint8)
    return {
        "ct_b64": base64.b64encode(ct_win.tobytes(order='C')).decode(),
        "lb_b64": base64.b64encode(lb_uint8.tobytes(order='C')).decode(),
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
        stats[str(lid)] = {
            "name": cfg["name"],
            "voxels": n,
            "volume_cm3": round(n * voxel_vol / 1000.0, 2),
            "max_diameter_mm": round(float(extent.max()), 1),
            "extent_mm": [round(float(e), 1) for e in extent],
        }
    return stats


def main():
    t0 = time.time()
    print("=" * 60)
    print("FLARE23 Preprocessor for MMKG")
    print("=" * 60)

    label_files = sorted([f for f in os.listdir(FLARE_LBL_DIR) if f.endswith(".nii.gz")])
    print(f"Found {len(label_files)} label files")

    flare_index = []
    for lf in label_files:
        case_stem = lf.replace(".nii.gz", "")
        img_name = f"{case_stem}_0000.nii.gz"
        img_path = os.path.join(FLARE_DIR, img_name)
        lbl_path = os.path.join(FLARE_LBL_DIR, lf)

        if not os.path.exists(img_path):
            print(f"  SKIP {case_stem}: image {img_name} not found")
            continue

        print(f"\n--- {case_stem} ---")
        ct_img = nib.load(img_path)
        ct_data = ct_img.get_fdata().astype(np.float32)
        lbl_img = nib.load(lbl_path)
        lbl_data = lbl_img.get_fdata().astype(np.int16)
        voxel_sizes = np.array(lbl_img.header.get_zooms()[:3], dtype=np.float32)
        print(f"  Shape: {ct_data.shape}  Voxel: {voxel_sizes.tolist()} mm")

        labels_present = sorted(np.unique(lbl_data).astype(int).tolist())
        labels_present = [l for l in labels_present if l != 0]
        print(f"  Labels: {labels_present}")

        # Only mesh key organs that are actually present
        to_mesh = MESH_LABELS & set(labels_present)
        print(f"  Meshing: {sorted(to_mesh)}")

        meshes = extract_meshes(lbl_data, voxel_sizes, to_mesh)
        stats = compute_stats(lbl_data, voxel_sizes)
        vol = prepare_volume(ct_data, lbl_data, voxel_sizes)

        case_dir = os.path.join(OUT_CACHE, case_stem)
        os.makedirs(case_dir, exist_ok=True)

        label_cfg_present = {
            str(k): {"name": v["name"], "rgb": v["rgb"],
                      "hex": f"#{v['rgb'][0]:02x}{v['rgb'][1]:02x}{v['rgb'][2]:02x}"}
            for k, v in LABEL_CONFIG.items() if k in labels_present
        }

        meta = {
            "case_id": case_stem,
            "source": "FLARE23",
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

        has_pancreas = 4 in labels_present
        has_tumor = 14 in labels_present
        has_liver = 1 in labels_present
        flare_index.append({
            "case_id": case_stem,
            "labels": labels_present,
            "has_pancreas": has_pancreas,
            "has_tumor": has_tumor,
            "has_liver": has_liver,
            "pancreas_cm3": stats.get("4", {}).get("volume_cm3", 0),
            "tumor_cm3": stats.get("14", {}).get("volume_cm3", 0),
            "liver_cm3": stats.get("1", {}).get("volume_cm3", 0),
        })
        print(f"  Saved -> {case_dir}")

    # Save Flare23 index
    with open(os.path.join(OUT_CACHE, "flare23_index.json"), "w") as f:
        json.dump(flare_index, f, indent=2)
    print(f"\nSaved flare23_index.json ({len(flare_index)} cases)")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"FLARE23 preprocessing complete in {elapsed:.0f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
