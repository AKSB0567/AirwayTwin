"""
Pre-process LiTs (Liver Tumor Segmentation) cases for the integrated PDAC platform.
Mirrors the structure produced by preprocess_cases.py / preprocess_all_cases.py so that
LiTs cases can drop into VKG / TKG / MMKG alongside the Task07 pancreas cases.

Outputs:
  - mmkg_cache/LiTs-1/{metadata.json, meshes.json, volume.json}
  - mmkg_cache/LiTs-2/...
  - mmkg_cache/LiTs-3/...
  - LiTs/cases/LiTs-{1,2,3}/snap_{ax,cor,sag}.png   (preview thumbnails)
  - mmkg_cache/lits_index.json                      (cohort metadata for TKG/MMKG)
"""
import os, io, json, zipfile, base64
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
LITS_DIR = os.path.join(BASE, "LiTs")
OUT_CACHE = os.path.join(BASE, "mmkg_cache")
OUT_PREV = os.path.join(LITS_DIR, "cases")
os.makedirs(OUT_CACHE, exist_ok=True)
os.makedirs(OUT_PREV, exist_ok=True)

# 3 representative cases (high tumor burden, varying volume size)
SELECTED = {
    "LiTs-1": 129,   # largest tumor (~484k vox)
    "LiTs-2": 100,   # second largest
    "LiTs-3": 130,   # high burden, smaller volume
}

# LiTs label convention: 0=bg, 1=liver, 2=liver tumor
LABEL_CONFIG = {
    1: {"name": "Liver",       "rgb": [180, 90, 90],  "hex": "#B45A5A"},
    2: {"name": "Liver Tumor", "rgb": [240, 60, 60],  "hex": "#F03C3C"},
}

# Approx LiTs voxel spacing — npy snapshots are pre-resampled to 256x256 in plane.
# We resample to isotropic 256³ to match the VKG load_npy_volume behaviour.
VOXEL = np.array([1.0, 1.0, 1.0], dtype=np.float32)
TARGET_SHAPE = 256  # resample all axes to this for isotropic output


def load_pair(idx):
    from scipy.ndimage import zoom
    with zipfile.ZipFile(os.path.join(LITS_DIR, "ct.zip")) as z:
        with z.open(f"ct/volume-{idx}.npy") as f:
            ct = np.load(io.BytesIO(f.read())).astype(np.float32)
    with zipfile.ZipFile(os.path.join(LITS_DIR, "seg.zip")) as z:
        with z.open(f"seg/segmentation-{idx}.npy") as f:
            seg = np.load(io.BytesIO(f.read())).astype(np.int16)
    # npy shape is (Z, Y, X); reorder to (X, Y, Z) to match nibabel/Task07 convention
    ct = np.transpose(ct, (2, 1, 0))
    seg = np.transpose(seg, (2, 1, 0))
    # Resample to isotropic TARGET_SHAPE³ (matches VKG load_npy_volume)
    target = (TARGET_SHAPE, TARGET_SHAPE, TARGET_SHAPE)
    factors = tuple(t / s for t, s in zip(target, ct.shape))
    ct = zoom(ct, factors, order=1)
    seg = zoom(seg.astype(np.float32), factors, order=0).astype(np.int16)
    return ct, seg


def compute_stats(seg):
    stats = {}
    voxel_vol = float(np.prod(VOXEL))
    for lid, cfg in LABEL_CONFIG.items():
        mask = (seg == lid)
        n = int(mask.sum())
        if n == 0: continue
        coords = np.argwhere(mask)
        physical = coords * VOXEL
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


def extract_meshes(seg):
    """Marching cubes via pyvista, mirroring preprocess_all_cases.full_process_case."""
    import pyvista as pv
    out = {}
    for lid, cfg in LABEL_CONFIG.items():
        mask = (seg == lid).astype(np.uint8)
        if mask.sum() < 50:
            continue
        try:
            grid = pv.ImageData(dimensions=np.array(mask.shape) + 1)
            grid.spacing = VOXEL.tolist()
            padded = np.zeros(np.array(mask.shape) + 1, dtype=np.uint8)
            padded[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
            grid.point_data["labels"] = padded.flatten(order="F")
            surf = grid.contour([0.5], scalars="labels", method="marching_cubes")
            if surf.n_points == 0:
                continue
            surf = surf.triangulate().smooth(n_iter=40).decimate(0.7)
            surf = surf.compute_normals(auto_orient_normals=True)
            verts = surf.points.astype(np.float32)
            faces = surf.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
            normals = surf.point_normals.astype(np.float32) if surf.point_normals is not None else np.zeros_like(verts)
            out[str(lid)] = {
                "verts_b64": base64.b64encode(verts.tobytes()).decode(),
                "faces_b64": base64.b64encode(faces.tobytes()).decode(),
                "normals_b64": base64.b64encode(normals.tobytes()).decode(),
                "n_verts": int(surf.n_points),
                "n_faces": int(surf.n_cells),
            }
            print(f"    Mesh {cfg['name']}: {surf.n_points} verts")
        except Exception as e:
            print(f"    Mesh {cfg['name']} FAILED: {e}")
    return out


def prepare_volume(ct, seg):
    # Window CT to abdomen (W:400, L:50)
    ct_win = np.clip((ct - (-150)) / 400 * 255, 0, 255).astype(np.uint8)
    return {
        "ct_b64": base64.b64encode(ct_win.tobytes(order="C")).decode(),
        "lb_b64": base64.b64encode(seg.astype(np.uint8).tobytes(order="C")).decode(),
        "sx": ct_win.shape[0], "sy": ct_win.shape[1], "sz": ct_win.shape[2],
    }


def save_preview_png(ct, seg, case_dir):
    """Save axial / coronal / sagittal PNG previews for VKG thumbnails."""
    from PIL import Image
    os.makedirs(case_dir, exist_ok=True)
    ct_win = np.clip((ct - (-150)) / 400 * 255, 0, 255).astype(np.uint8)

    def colorize(slc_ct, slc_lb):
        rgb = np.stack([slc_ct, slc_ct, slc_ct], axis=-1).astype(np.float32)
        for lid, cfg in LABEL_CONFIG.items():
            m = (slc_lb == lid)
            if m.any():
                col = np.array(cfg["rgb"], dtype=np.float32)
                rgb[m] = rgb[m] * 0.45 + col * 0.55
        return np.clip(rgb, 0, 255).astype(np.uint8)

    # Pick slices passing through tumor centroid if possible, else mid
    tumor = np.argwhere(seg == 2)
    if len(tumor):
        cx, cy, cz = tumor.mean(axis=0).astype(int)
    else:
        cx, cy, cz = [s // 2 for s in seg.shape]

    # Axial: data[:,:,z] is (X,Y) → transpose for radiological display (rows=Y, cols=X)
    ax = colorize(ct_win[:, :, cz], seg[:, :, cz])
    # Coronal: data[:,y,:] is (X,Z) → transpose for display (rows=Z, cols=X)
    cor = colorize(ct_win[:, cy, :], seg[:, cy, :])
    # Sagittal: data[x,:,:] is (Y,Z) → transpose for display (rows=Z, cols=Y)
    sag = colorize(ct_win[cx, :, :], seg[cx, :, :])

    Image.fromarray(ax.transpose(1, 0, 2)[::-1]).save(os.path.join(case_dir, "snap_ax.png"))
    Image.fromarray(cor.transpose(1, 0, 2)[::-1]).save(os.path.join(case_dir, "snap_cor.png"))
    Image.fromarray(sag.transpose(1, 0, 2)[::-1]).save(os.path.join(case_dir, "snap_sag.png"))


def main():
    print("=" * 60)
    print("LiTs preprocessor for integrated PDAC platform")
    print("=" * 60)

    cohort_meta = []
    for case_id, idx in SELECTED.items():
        print(f"\n--- {case_id} (LiTs volume-{idx}) ---")
        ct, seg = load_pair(idx)
        print(f"  Shape: {ct.shape}  voxel: {VOXEL.tolist()} mm")

        stats = compute_stats(seg)
        for lid, s in stats.items():
            print(f"  {s['name']}: {s['volume_cm3']} cm3  max_d: {s['max_diameter_mm']} mm")

        meshes = extract_meshes(seg)
        vol = prepare_volume(ct, seg)

        case_dir = os.path.join(OUT_CACHE, case_id)
        os.makedirs(case_dir, exist_ok=True)
        meta = {
            "case_id": case_id,
            "source": "LiTs",
            "lits_index": idx,
            "shape": list(ct.shape),
            "voxel_sizes": VOXEL.tolist(),
            "stats": stats,
            "label_config": {str(k): {"name": v["name"], "rgb": v["rgb"], "hex": v["hex"]} for k, v in LABEL_CONFIG.items()},
        }
        with open(os.path.join(case_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        with open(os.path.join(case_dir, "meshes.json"), "w") as f:
            json.dump(meshes, f)
        with open(os.path.join(case_dir, "volume.json"), "w") as f:
            json.dump(vol, f)

        # Preview snapshots for VKG
        prev_dir = os.path.join(OUT_PREV, case_id)
        save_preview_png(ct, seg, prev_dir)
        print(f"  Saved cache + previews -> {case_dir}")

        cohort_meta.append({
            "case_id": case_id,
            "lits_index": idx,
            "shape": list(ct.shape),
            "liver_cm3": stats.get("1", {}).get("volume_cm3", 0),
            "tumor_cm3": stats.get("2", {}).get("volume_cm3", 0),
            "tumor_max_diameter_mm": stats.get("2", {}).get("max_diameter_mm", 0),
        })

    # Cohort-wide LiTs index (used by TKG/MMKG to summarize all 131 volumes)
    print("\n--- Scanning all 131 LiTs volumes for cohort metadata ---")
    cohort_full = []
    voxel_vol = float(np.prod(VOXEL))
    with zipfile.ZipFile(os.path.join(LITS_DIR, "seg.zip")) as zsg:
        for i in range(131):
            try:
                with zsg.open(f"seg/segmentation-{i}.npy") as f:
                    seg = np.load(io.BytesIO(f.read())).astype(np.int16)
                liver_v = int((seg == 1).sum())
                tumor_v = int((seg == 2).sum())
                liver_cm3 = round(liver_v * voxel_vol / 1000.0, 2)
                tumor_cm3 = round(tumor_v * voxel_vol / 1000.0, 2)
                cohort_full.append({
                    "lits_index": i,
                    "shape": list(seg.shape),
                    "liver_cm3": liver_cm3,
                    "tumor_cm3": tumor_cm3,
                    "has_tumor": tumor_v > 50,
                })
            except Exception as e:
                pass
    print(f"  Scanned {len(cohort_full)} volumes")

    with open(os.path.join(OUT_CACHE, "lits_index.json"), "w") as f:
        json.dump({"selected": cohort_meta, "all": cohort_full}, f, indent=2)
    print(f"  Saved lits_index.json ({len(cohort_full)} cases)")

    print("\n" + "=" * 60)
    print("LiTs preprocessing complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
