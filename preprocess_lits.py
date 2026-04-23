"""
Pre-process LiTs (Liver Tumor Segmentation) cases for the integrated PDAC platform.
Mirrors the structure produced by preprocess_cases.py / preprocess_all_cases.py so that
LiTs cases can drop into VKG / TKG / MMKG alongside the Task07 pancreas cases.

Outputs (one per LiTs volume, all 131):
  - mmkg_cache/LiTs-NNN/{metadata.json, meshes.json, volume.json, tumor_frames.json}
  - LiTs/cases/LiTs-NNN/snap_{ax,cor,sag}.png   (preview thumbnails)
  - mmkg_cache/lits_index.json                  (cohort metadata for TKG/MMKG)

Naming: LiTs-NNN where NNN = zero-padded lits_index (000..130).
Use CLI arg --selected or --idx N to restrict; default processes all 131.
"""
import os, io, json, sys, zipfile, base64, shutil, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
LITS_DIR = os.path.join(BASE, "LiTs")
OUT_CACHE = os.path.join(BASE, "mmkg_cache")
OUT_PREV = os.path.join(LITS_DIR, "cases")
os.makedirs(OUT_CACHE, exist_ok=True)
os.makedirs(OUT_PREV, exist_ok=True)

# Legacy 3 representative cases — retained for reference; real cases use LiTs-NNN now.
SELECTED = {
    "LiTs-1": 129,
    "LiTs-2": 100,
    "LiTs-3": 130,
}

def case_id_for(idx):
    """LiTs-000 .. LiTs-130, zero-padded so sort order matches numeric order."""
    return f"LiTs-{idx:03d}"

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


def process_case(idx):
    """Run full preprocessing for a single LiTs index. Returns (meta_dict, cohort_row)."""
    cid = case_id_for(idx)
    ct, seg = load_pair(idx)
    stats = compute_stats(seg)
    meshes = extract_meshes(seg)
    vol = prepare_volume(ct, seg)

    case_dir = os.path.join(OUT_CACHE, cid)
    os.makedirs(case_dir, exist_ok=True)
    meta = {
        "case_id": cid,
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

    # Preview thumbnails for VKG + TKG cohort panels
    save_preview_png(ct, seg, os.path.join(OUT_PREV, cid))

    cohort_row = {
        "case_id": cid,
        "lits_index": idx,
        "shape": list(ct.shape),
        "liver_cm3": stats.get("1", {}).get("volume_cm3", 0),
        "tumor_cm3": stats.get("2", {}).get("volume_cm3", 0),
        "tumor_max_diameter_mm": stats.get("2", {}).get("max_diameter_mm", 0),
        "has_tumor": stats.get("2", {}).get("voxels", 0) > 50,
    }
    return meta, cohort_row


def cleanup_legacy_names():
    """Remove old LiTs-1, LiTs-2, LiTs-3 dirs (pre-zero-padded naming)."""
    for old in ("LiTs-1", "LiTs-2", "LiTs-3"):
        for base in (OUT_CACHE, OUT_PREV):
            p = os.path.join(base, old)
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
                print(f"  removed legacy {p}")


def main():
    print("=" * 60)
    print("LiTs preprocessor — ALL 131 cases (isotropic 256^3)")
    print("=" * 60)

    # Parse CLI
    args = sys.argv[1:]
    if "--selected" in args:
        targets = sorted(set(SELECTED.values()))  # original 3 representative
    elif "--idx" in args:
        targets = [int(args[args.index("--idx") + 1])]
    elif "--range" in args:
        ri = args.index("--range")
        lo, hi = int(args[ri + 1]), int(args[ri + 2])
        targets = list(range(lo, hi))
    else:
        # Default: ALL 131 cases (0..130)
        targets = list(range(131))
    print(f"Targets: {len(targets)} cases")

    cohort_full = []
    t0 = time.time()
    for i, idx in enumerate(targets, 1):
        cid = case_id_for(idx)
        try:
            _, row = process_case(idx)
            cohort_full.append(row)
            elapsed = time.time() - t0
            eta = elapsed / i * (len(targets) - i)
            print(f"[{i}/{len(targets)}] {cid} "
                  f"liver={row['liver_cm3']} cm3 tumor={row['tumor_cm3']} cm3 "
                  f"({elapsed:.0f}s elapsed, ETA {eta:.0f}s)")
        except Exception as e:
            print(f"[{i}/{len(targets)}] {cid} FAILED: {e}")

    # Write unified cohort index. 'selected' kept for backward compat with TKG panel.
    # Pick 3 highest-tumor cases as "selected" representatives.
    with_tumor = [c for c in cohort_full if c.get("has_tumor")]
    selected_reps = sorted(with_tumor, key=lambda c: -c["tumor_cm3"])[:3]
    out_index = {
        "selected": selected_reps,
        "all": [
            {"lits_index": c["lits_index"], "shape": c["shape"],
             "liver_cm3": c["liver_cm3"], "tumor_cm3": c["tumor_cm3"],
             "has_tumor": c["has_tumor"]}
            for c in cohort_full
        ],
    }
    with open(os.path.join(OUT_CACHE, "lits_index.json"), "w") as f:
        json.dump(out_index, f, indent=2)
    print(f"\nSaved lits_index.json ({len(cohort_full)} cases, {len(selected_reps)} selected reps)")

    # Remove old LiTs-1/-2/-3 dirs now that zero-padded equivalents exist
    cleanup_legacy_names()

    print("=" * 60)
    print(f"LiTs preprocessing complete. {len(cohort_full)} cases in {time.time()-t0:.0f}s.")
    print("=" * 60)


if __name__ == "__main__":
    main()
