"""
Process ALL 281 CT cases from Task07_Pancreas.
Step 1: Quick metadata scan of all labels (tumor size, volume, location)
Step 2: Match 20 CORAL patients to best CT cases by tumor characteristics
Step 3: Full processing (meshes + slices) for matched cases only
"""
import os, sys, json, re, time
import numpy as np
import nibabel as nib

DATASET_PATH = r"D:\PhD\MICCAI\Panceras 281\Task07_Pancreas\Task07_Pancreas"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mmkg_cache")
CORAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CORAL")
LABELS_DIR = os.path.join(DATASET_PATH, "labelsTr")
IMAGES_DIR = os.path.join(DATASET_PATH, "imagesTr")

os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_CONFIG = {
    1: {"name": "Pancreas", "rgb": [230, 175, 45], "hex": "#E6AF2D"},
    2: {"name": "Pancreatic Tumor", "rgb": [220, 50, 50], "hex": "#DC3232"},
}


def scan_all_labels():
    """Step 1: Quick scan of all 281 label files for metadata."""
    index_path = os.path.join(OUTPUT_DIR, "case_index.json")
    if os.path.exists(index_path):
        with open(index_path, "r") as f:
            index = json.load(f)
        print(f"Loaded existing index: {len(index)} cases")
        return index

    print("Scanning all label files for metadata...")
    label_files = sorted([f for f in os.listdir(LABELS_DIR) if f.endswith(".nii.gz") and not f.startswith(".")])
    print(f"Found {len(label_files)} label files")

    index = {}
    for i, fname in enumerate(label_files):
        case_name = fname.replace(".nii.gz", "")
        try:
            lbl = nib.load(os.path.join(LABELS_DIR, fname))
            data = lbl.get_fdata().astype(np.int16)
            voxel_sizes = np.array(lbl.header.get_zooms()[:3], dtype=np.float32)
            voxel_vol = float(np.prod(voxel_sizes))

            stats = {}
            for lid, cfg in LABEL_CONFIG.items():
                mask = (data == lid)
                count = int(mask.sum())
                if count == 0:
                    continue
                coords = np.argwhere(mask)
                physical = coords * voxel_sizes
                extent = physical.max(axis=0) - physical.min(axis=0)
                centroid = physical.mean(axis=0)
                stats[lid] = {
                    "name": cfg["name"],
                    "voxels": count,
                    "volume_cm3": round(count * voxel_vol / 1000.0, 2),
                    "max_diameter_mm": round(float(extent.max()), 1),
                    "extent_mm": [round(float(e), 1) for e in extent],
                    "centroid_mm": [round(float(c), 1) for c in centroid],
                }

            # Determine tumor location based on centroid position relative to pancreas
            # In standard DICOM LPS: Head is patient-right (higher X in most datasets)
            # Validated: clinical PDAC is ~65% Head, so Head should be majority
            location = "Unknown"
            if 1 in stats and 2 in stats:
                panc_centroid = stats[1]["centroid_mm"]
                tumor_centroid = stats[2]["centroid_mm"]
                panc_extent = stats[1]["extent_mm"]
                relative_x = (tumor_centroid[0] - panc_centroid[0]) / max(panc_extent[0], 1)
                # FLIPPED: positive X = Head (right), negative X = Tail (left)
                if relative_x > 0.15:
                    location = "PancreaticHead"
                elif relative_x < -0.15:
                    location = "PancreaticTail"
                else:
                    location = "PancreaticBody"

            has_tumor = 2 in stats and stats[2]["voxels"] > 10
            index[case_name] = {
                "shape": list(data.shape),
                "voxel_sizes": voxel_sizes.tolist(),
                "has_tumor": has_tumor,
                "tumor_volume_cm3": stats.get(2, {}).get("volume_cm3", 0),
                "tumor_diameter_mm": stats.get(2, {}).get("max_diameter_mm", 0),
                "pancreas_volume_cm3": stats.get(1, {}).get("volume_cm3", 0),
                "location": location,
                "stats": {str(k): v for k, v in stats.items()},
            }
            if (i + 1) % 20 == 0:
                print(f"  Scanned {i+1}/{len(label_files)}...")
        except Exception as e:
            print(f"  SKIP {case_name}: {e}")

    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    print(f"Saved index: {len(index)} cases")
    return index


def load_coral_patients():
    """Load CORAL patient data for matching."""
    patients = {}
    for i in range(20):
        fpath = os.path.join(CORAL_DIR, f"{i}.txt")
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        lower = text.lower()

        # Extract tumor size
        tumor_size_cm = None
        m = re.search(r'(\d+\.?\d*)\s*(?:x\s*\d+\.?\d*\s*(?:x\s*\d+\.?\d*)?)?\s*cm', text, re.I)
        if m:
            try:
                val = float(m.group(1))
                if 0.5 <= val <= 20.0:
                    tumor_size_cm = val
            except ValueError:
                pass

        # Determine location from KG (simplified)
        location = "Unknown"
        if "pancreatic head" in lower or "head of the pancreas" in lower:
            location = "PancreaticHead"
        elif "pancreatic tail" in lower or "tail of the pancreas" in lower:
            location = "PancreaticTail"
        elif "pancreatic body" in lower or "body of the pancreas" in lower:
            location = "PancreaticBody"

        # Resectability
        resectability = "Unknown"
        if re.search(r'borderline[\s-]*resectable', lower):
            resectability = "Borderline"
        elif "locally advanced" in lower:
            resectability = "LocallyAdvanced"
        elif "metastatic" in lower:
            resectability = "Metastatic"

        patients[i] = {
            "id": i,
            "tumor_size_cm": tumor_size_cm,
            "location": location,
            "resectability": resectability,
        }
    return patients


def match_patients_to_cases(coral_patients, case_index):
    """Step 2: Match each CORAL patient to best CT case."""
    # Only consider cases WITH tumors
    tumor_cases = {k: v for k, v in case_index.items() if v["has_tumor"]}
    print(f"\nCases with tumors: {len(tumor_cases)} / {len(case_index)}")

    matching = {}
    used_cases = set()

    for pid, patient in sorted(coral_patients.items()):
        best_case = None
        best_score = -1

        for case_name, case_data in tumor_cases.items():
            if case_name in used_cases:
                continue
            score = 0

            # Location match (highest priority)
            if patient["location"] != "Unknown" and case_data["location"] == patient["location"]:
                score += 50
            elif patient["location"] == "Unknown":
                score += 10  # no penalty if CORAL location unknown

            # Tumor size similarity
            if patient["tumor_size_cm"] and case_data["tumor_diameter_mm"] > 0:
                coral_mm = patient["tumor_size_cm"] * 10
                ct_mm = case_data["tumor_diameter_mm"]
                diff = abs(coral_mm - ct_mm)
                if diff < 5:
                    score += 30
                elif diff < 15:
                    score += 20
                elif diff < 30:
                    score += 10

            # Volume-based scoring
            vol = case_data["tumor_volume_cm3"]
            if vol > 1:
                score += 5  # prefer cases with visible tumors

            if score > best_score:
                best_score = score
                best_case = case_name

        if best_case:
            used_cases.add(best_case)
            matching[pid] = best_case
            print(f"  PDAC-{pid:03d} ({patient['location']}, {patient['tumor_size_cm']}cm) -> {best_case} "
                  f"(loc={tumor_cases[best_case]['location']}, diam={tumor_cases[best_case]['tumor_diameter_mm']}mm, score={best_score})")
        else:
            # Fallback: pick any unused tumor case
            remaining = [k for k in tumor_cases if k not in used_cases]
            if remaining:
                best_case = remaining[0]
                used_cases.add(best_case)
                matching[pid] = best_case
                print(f"  PDAC-{pid:03d} -> {best_case} (fallback)")

    return matching


def full_process_case(case_name, case_dir):
    """Step 3: Full processing - meshes + volume data for one case."""
    import pyvista as pv
    from scipy.ndimage import zoom

    img_path = os.path.join(IMAGES_DIR, f"{case_name}.nii.gz")
    lbl_path = os.path.join(LABELS_DIR, f"{case_name}.nii.gz")

    if not os.path.exists(img_path) or not os.path.exists(lbl_path):
        print(f"    Files missing for {case_name}")
        return False

    # Load
    ct_data = nib.load(img_path).get_fdata().astype(np.float32)
    lbl_img = nib.load(lbl_path)
    lbl_data = lbl_img.get_fdata().astype(np.int16)
    voxel_sizes = np.array(lbl_img.header.get_zooms()[:3], dtype=np.float32)

    # Extract meshes
    import base64
    meshes_data = {}
    for lid, cfg in LABEL_CONFIG.items():
        mask = (lbl_data == lid).astype(np.uint8)
        if mask.sum() < 10:
            continue
        try:
            grid = pv.ImageData(dimensions=np.array(mask.shape) + 1)
            grid.spacing = voxel_sizes.tolist()
            padded = np.zeros(np.array(mask.shape) + 1, dtype=np.uint8)
            padded[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
            grid.point_data["labels"] = padded.flatten(order="F")
            surface = grid.contour([0.5], scalars="labels", method="marching_cubes")
            if surface.n_points == 0:
                continue
            surface = surface.triangulate()
            surface = surface.smooth(n_iter=50)
            surface = surface.decimate(0.7)
            surface = surface.compute_normals(auto_orient_normals=True)

            verts = surface.points.astype(np.float32)
            faces = surface.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
            normals = surface.point_normals.astype(np.float32) if surface.point_normals is not None else np.zeros_like(verts)

            meshes_data[str(lid)] = {
                "verts_b64": base64.b64encode(verts.tobytes()).decode(),
                "faces_b64": base64.b64encode(faces.tobytes()).decode(),
                "normals_b64": base64.b64encode(normals.tobytes()).decode(),
                "n_verts": surface.n_points,
                "n_faces": surface.n_cells,
            }
            print(f"    Mesh {cfg['name']}: {surface.n_points} verts")
        except Exception as e:
            print(f"    Mesh {cfg['name']} FAILED: {e}")

    # Prepare volume data for slice viewer — match Part 1 exactly
    # Only downsample XY, keep Z slices intact
    max_xy = max(ct_data.shape[0], ct_data.shape[1])
    if max_xy > 256:
        factor = 256 / max_xy
        ct_small = zoom(ct_data, (factor, factor, 1.0), order=1)
        lb_small = zoom(lbl_data.astype(np.float32), (factor, factor, 1.0), order=0).astype(np.int16)
    else:
        ct_small = ct_data
        lb_small = lbl_data.astype(np.int16)

    # Window CT to abdomen (W:400, L:50) — same as Part 1
    ct_win = np.clip((ct_small - (-150)) / 400 * 255, 0, 255).astype(np.uint8)
    lb_uint8 = lb_small.astype(np.uint8)

    vol_data = {
        "ct_b64": base64.b64encode(ct_win.tobytes(order='C')).decode(),
        "lb_b64": base64.b64encode(lb_uint8.tobytes(order='C')).decode(),
        "sx": ct_win.shape[0], "sy": ct_win.shape[1], "sz": ct_win.shape[2],
    }

    # Compute stats
    stats = {}
    voxel_vol = float(np.prod(voxel_sizes))
    for lid, cfg in LABEL_CONFIG.items():
        mask = (lbl_data == lid)
        count = int(mask.sum())
        if count == 0:
            continue
        coords = np.argwhere(mask)
        physical = coords * voxel_sizes
        extent = physical.max(axis=0) - physical.min(axis=0)
        stats[str(lid)] = {
            "name": cfg["name"],
            "voxels": count,
            "volume_cm3": round(count * voxel_vol / 1000.0, 2),
            "max_diameter_mm": round(float(extent.max()), 1),
            "extent_mm": [round(float(e), 1) for e in extent],
        }

    # Save
    os.makedirs(case_dir, exist_ok=True)
    meta = {
        "case_name": case_name,
        "shape": list(ct_data.shape),
        "voxel_sizes": voxel_sizes.tolist(),
        "stats": stats,
        "label_config": {str(k): {"name": v["name"], "rgb": v["rgb"], "hex": v["hex"]} for k, v in LABEL_CONFIG.items()},
    }
    with open(os.path.join(case_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(case_dir, "meshes.json"), "w") as f:
        json.dump(meshes_data, f)
    with open(os.path.join(case_dir, "volume.json"), "w") as f:
        json.dump(vol_data, f)

    return True


def main():
    t0 = time.time()
    print("=" * 60)
    print("MMKG Full Pipeline: Scan All Cases -> Match -> Process")
    print("=" * 60)

    # Step 1: Scan all labels
    case_index = scan_all_labels()
    tumor_count = sum(1 for v in case_index.values() if v["has_tumor"])
    print(f"\nTotal: {len(case_index)} cases, {tumor_count} with tumors")

    # Step 2: Match CORAL patients to cases
    coral_patients = load_coral_patients()
    print(f"\nCORAL patients: {len(coral_patients)}")
    matching = match_patients_to_cases(coral_patients, case_index)

    # Save matching
    with open(os.path.join(OUTPUT_DIR, "patient_case_matching.json"), "w") as f:
        json.dump(matching, f, indent=2)
    print(f"\nSaved patient-case matching ({len(matching)} pairs)")

    # Step 3: Full processing for matched cases
    print(f"\nFull processing {len(matching)} matched cases...")
    for pid, case_name in sorted(matching.items(), key=lambda x: int(x[0])):
        case_dir = os.path.join(OUTPUT_DIR, case_name)
        if os.path.exists(os.path.join(case_dir, "meshes.json")):
            print(f"  PDAC-{int(pid):03d} -> {case_name}: already cached")
            continue
        print(f"  PDAC-{int(pid):03d} -> {case_name}: processing...")
        ok = full_process_case(case_name, case_dir)
        if ok:
            print(f"    DONE")
        else:
            print(f"    FAILED")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete in {elapsed:.0f}s")
    print(f"Cache: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
