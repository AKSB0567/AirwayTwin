"""
Pre-process CT scan cases for MMKG Part 3.
Extracts 3D meshes, slice data, and metadata for each representative case.
Saves cached results to mmkg_cache/ directory.
"""
import os
import sys
import json
import numpy as np
import nibabel as nib
import pyvista as pv
import base64
import tempfile

# --- Configuration ---
DATASET_PATH = r"D:\PhD\MICCAI\Panceras 281\Task07_Pancreas\Task07_Pancreas"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mmkg_cache")
CASES = {
    "Case-2": "pancreas_006",   # Pancreatic Head
    "Case-5": "pancreas_035",   # Pancreatic Tail
    "Case-8": "pancreas_070",   # Pancreatic Body
}
LABEL_CONFIG = {
    0: {"name": "Background", "rgb": [0, 0, 0], "hex": "#000000", "show": False},
    1: {"name": "Pancreas", "rgb": [230, 175, 45], "hex": "#E6AF2D", "show": True},
    2: {"name": "Pancreatic Tumor", "rgb": [220, 50, 50], "hex": "#DC3232", "show": True},
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_nifti(filepath):
    """Load NIfTI file and return data + voxel sizes."""
    img = nib.load(filepath)
    data = img.get_fdata().astype(np.float32)
    voxel_sizes = np.array(img.header.get_zooms()[:3], dtype=np.float32)
    return data, voxel_sizes


def compute_label_stats(label_data, voxel_sizes):
    """Compute volume, diameter, extent for each label."""
    stats = {}
    voxel_vol = float(np.prod(voxel_sizes))
    for lid, cfg in LABEL_CONFIG.items():
        if lid == 0 or not cfg.get("show"):
            continue
        mask = (label_data == lid)
        count = int(mask.sum())
        if count == 0:
            continue
        coords = np.argwhere(mask)
        physical = coords * voxel_sizes
        mins = physical.min(axis=0)
        maxs = physical.max(axis=0)
        extent = maxs - mins
        centroid = physical.mean(axis=0)
        stats[lid] = {
            "name": cfg["name"],
            "voxels": count,
            "volume_cm3": round(count * voxel_vol / 1000.0, 2),
            "extent_mm": [round(float(e), 1) for e in extent],
            "max_diameter_mm": round(float(extent.max()), 1),
            "centroid_mm": [round(float(c), 1) for c in centroid],
        }
    return stats


def extract_meshes(label_data, voxel_sizes, smooth_iter=50, decimate_ratio=0.7):
    """Extract surface meshes for each label."""
    meshes = {}
    for lid, cfg in LABEL_CONFIG.items():
        if lid == 0 or not cfg.get("show"):
            continue
        mask = (label_data == lid).astype(np.uint8)
        if mask.sum() < 10:
            continue
        try:
            grid = pv.ImageData(dimensions=np.array(mask.shape) + 1)
            grid.spacing = voxel_sizes.tolist()
            # Use point_data instead of cell_data for contour compatibility
            padded = np.zeros(np.array(mask.shape) + 1, dtype=np.uint8)
            padded[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
            grid.point_data["labels"] = padded.flatten(order="F")
            surface = grid.contour([0.5], scalars="labels", method="marching_cubes")
            if surface.n_points == 0:
                continue
            surface = surface.triangulate()
            if smooth_iter > 0:
                surface = surface.smooth(n_iter=smooth_iter)
            if decimate_ratio < 1.0:
                target = max(100, int(surface.n_cells * (1 - decimate_ratio)))
                surface = surface.decimate(1 - decimate_ratio)
            surface = surface.compute_normals(auto_orient_normals=True)
            meshes[lid] = {
                "verts": surface.points.astype(np.float32),
                "faces": surface.faces.reshape(-1, 4)[:, 1:].astype(np.int32) if surface.faces.size > 0 else np.array([], dtype=np.int32),
                "normals": surface.point_normals.astype(np.float32) if surface.point_normals is not None else np.zeros_like(surface.points, dtype=np.float32),
                "n_verts": surface.n_points,
                "n_faces": surface.n_cells,
            }
            print(f"  Label {lid} ({cfg['name']}): {surface.n_points} verts, {surface.n_cells} faces")
        except Exception as e:
            print(f"  Label {lid} ({cfg['name']}): FAILED - {e}")
    return meshes


def prepare_volume_data(ct_data, label_data):
    """Prepare volume data for browser slice viewer."""
    from scipy.ndimage import zoom
    max_dim = 256
    shape = ct_data.shape
    factors = [min(1.0, max_dim / s) for s in shape]
    if any(f < 1.0 for f in factors):
        ct_small = zoom(ct_data, factors, order=1)
        lb_small = zoom(label_data.astype(np.float32), factors, order=0).astype(np.int16)
    else:
        ct_small = ct_data
        lb_small = label_data.astype(np.int16)
    # Abdomen CT windowing
    ct_win = np.clip((ct_small - (-150)) / 550 * 255, 0, 255).astype(np.uint8)
    lb_uint8 = lb_small.astype(np.uint8)
    return {
        "ct_b64": base64.b64encode(ct_win.tobytes()).decode(),
        "lb_b64": base64.b64encode(lb_uint8.tobytes()).decode(),
        "sx": ct_win.shape[0], "sy": ct_win.shape[1], "sz": ct_win.shape[2],
    }


def save_meshes_b64(meshes, filepath):
    """Save meshes as base64-encoded JSON for embedding in HTML."""
    mesh_data = {}
    for lid, m in meshes.items():
        mesh_data[str(lid)] = {
            "verts_b64": base64.b64encode(m["verts"].tobytes()).decode(),
            "faces_b64": base64.b64encode(m["faces"].tobytes()).decode(),
            "normals_b64": base64.b64encode(m["normals"].tobytes()).decode(),
            "n_verts": m["n_verts"],
            "n_faces": m["n_faces"],
        }
    with open(filepath, "w") as f:
        json.dump(mesh_data, f)


def main():
    print("=" * 60)
    print("MMKG Case Preprocessor")
    print("=" * 60)

    for case_id, nifti_name in CASES.items():
        print(f"\n--- Processing {case_id} ({nifti_name}) ---")

        img_path = os.path.join(DATASET_PATH, "imagesTr", f"{nifti_name}.nii.gz")
        lbl_path = os.path.join(DATASET_PATH, "labelsTr", f"{nifti_name}.nii.gz")

        if not os.path.exists(img_path) or not os.path.exists(lbl_path):
            print(f"  SKIP: Files not found")
            continue

        # Load NIfTI
        print(f"  Loading CT volume...")
        ct_data, voxel_sizes = load_nifti(img_path)
        print(f"  Loading label volume...")
        lbl_data, _ = load_nifti(lbl_path)
        lbl_data = lbl_data.astype(np.int16)
        print(f"  Shape: {ct_data.shape}, Voxel: {voxel_sizes} mm")

        # Compute stats
        print(f"  Computing measurements...")
        stats = compute_label_stats(lbl_data, voxel_sizes)
        for lid, s in stats.items():
            print(f"    {s['name']}: {s['volume_cm3']} cm3, max diameter: {s['max_diameter_mm']} mm")

        # Extract meshes
        print(f"  Extracting meshes...")
        meshes = extract_meshes(lbl_data, voxel_sizes)

        # Prepare slice data
        print(f"  Preparing slice viewer data...")
        vol_data = prepare_volume_data(ct_data, lbl_data)

        # Save everything
        case_dir = os.path.join(OUTPUT_DIR, case_id)
        os.makedirs(case_dir, exist_ok=True)

        # Save metadata
        meta = {
            "case_id": case_id,
            "nifti_name": nifti_name,
            "shape": list(ct_data.shape),
            "voxel_sizes": voxel_sizes.tolist(),
            "stats": {str(k): v for k, v in stats.items()},
            "label_config": {str(k): {"name": v["name"], "rgb": v["rgb"], "hex": v["hex"]} for k, v in LABEL_CONFIG.items() if k != 0},
        }
        with open(os.path.join(case_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  Saved metadata.json")

        # Save meshes
        save_meshes_b64(meshes, os.path.join(case_dir, "meshes.json"))
        print(f"  Saved meshes.json")

        # Save volume data
        with open(os.path.join(case_dir, "volume.json"), "w") as f:
            json.dump(vol_data, f)
        print(f"  Saved volume.json ({vol_data['sx']}x{vol_data['sy']}x{vol_data['sz']})")

        print(f"  DONE: {case_id}")

    print("\n" + "=" * 60)
    print("All cases processed. Cache saved to: " + OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
