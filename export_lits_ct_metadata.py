"""
Export complete, accurate metadata for every LiTs (Liver Tumor Segmentation)
CT scan used in the integrated platform.

Outputs lits_ct_metadata.json with:
  - dataset-level metadata (LiTs17 challenge, label config, voxel convention)
  - per-case info for all 131 volumes: .npy file paths, shape, dtype, size,
    CT intensity range, per-class label voxel counts + cm³ volumes
  - cohort summary from mmkg_cache/lits_index.json (has_tumor, liver_cm3,
    tumor_cm3 per case)
  - enriched metadata for the 3 representative cases (LiTs-1/-2/-3):
    preprocessed stats (max diameter, centroid, extent) from
    mmkg_cache/LiTs-{1,2,3}/metadata.json
"""
import os
import io
import json
import zipfile
import hashlib
import datetime
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LITS_DIR = os.path.join(BASE_DIR, "LiTs")
CT_DIR = os.path.join(LITS_DIR, "ct")
SEG_DIR = os.path.join(LITS_DIR, "seg")
CT_ZIP = os.path.join(LITS_DIR, "ct.zip")
SEG_ZIP = os.path.join(LITS_DIR, "seg.zip")

CACHE_DIR = os.path.join(BASE_DIR, "mmkg_cache")
LITS_INDEX_JSON = os.path.join(CACHE_DIR, "lits_index.json")

OUT_JSON = os.path.join(BASE_DIR, "lits_ct_metadata.json")

# LiTs label convention (see preprocess_lits.py)
LABEL_CONFIG = {
    "0": {"name": "background", "rgb": [0, 0, 0], "hex": "#000000"},
    "1": {"name": "Liver", "rgb": [180, 90, 90], "hex": "#B45A5A",
          "description": "Hepatic parenchyma (normal liver tissue)."},
    "2": {"name": "Liver Tumor", "rgb": [240, 60, 60], "hex": "#F03C3C",
          "description": "Hepatic malignancy (primary HCC or metastatic liver lesion)."},
}

# LiTs .npy snapshots preserve the original dtype; spacing is assumed
# 1.0x1.0x1.0 mm after preprocessing (see preprocess_lits.py).
RAW_VOXEL_MM = [1.0, 1.0, 1.0]


def sha1_of_file(path, limit_bytes=None):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        read = 0
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            read += len(chunk)
            if limit_bytes is not None and read >= limit_bytes:
                break
    return h.hexdigest()


def describe_npy(path):
    """Read .npy header + data stats without loading to persist memory long."""
    arr = np.load(path, mmap_mode="r")
    return arr


def extract_case(idx):
    ct_path = os.path.join(CT_DIR, f"volume-{idx}.npy")
    seg_path = os.path.join(SEG_DIR, f"segmentation-{idx}.npy")

    rec = {
        "lits_index": idx,
        "case_id": f"LiTs-{idx}",
    }
    if not os.path.exists(ct_path) or not os.path.exists(seg_path):
        rec["error"] = "missing ct or seg .npy"
        return rec

    ct_stat = os.stat(ct_path)
    seg_stat = os.stat(seg_path)

    ct = describe_npy(ct_path)
    seg = describe_npy(seg_path)

    # Convert to concrete arrays for stats (mmap avoids loading all at once)
    ct_arr = np.asarray(ct)
    seg_arr = np.asarray(seg)

    shape_zyx = [int(s) for s in ct_arr.shape]
    # Reorder to XYZ to match NIfTI convention used in Task07 metadata
    shape_xyz = [shape_zyx[2], shape_zyx[1], shape_zyx[0]]
    voxel_volume_mm3 = float(np.prod(RAW_VOXEL_MM))
    physical_extent = [shape_xyz[i] * RAW_VOXEL_MM[i] for i in range(3)]

    # Per-class voxel counts + cm³ volumes
    unique, counts = np.unique(seg_arr.astype(np.int32), return_counts=True)
    class_counts = {int(u): int(c) for u, c in zip(unique, counts)}
    class_volumes_cm3 = {
        int(u): round(int(c) * voxel_volume_mm3 / 1000.0, 4)
        for u, c in zip(unique, counts)
    }

    rec.update({
        "ct_file": os.path.basename(ct_path),
        "ct_path_absolute": os.path.abspath(ct_path),
        "ct_path_relative_to_lits": os.path.relpath(ct_path, LITS_DIR),
        "ct_size_bytes": int(ct_stat.st_size),
        "ct_mtime_iso": datetime.datetime.fromtimestamp(ct_stat.st_mtime).isoformat(),
        "ct_dtype": str(ct_arr.dtype),
        "ct_shape_zyx_native": shape_zyx,
        "shape_xyz": shape_xyz,
        "voxel_spacing_mm": RAW_VOXEL_MM,
        "voxel_volume_mm3": voxel_volume_mm3,
        "physical_extent_mm_xyz": [round(v, 4) for v in physical_extent],
        "total_voxels": int(np.prod(shape_xyz)),
        "ct_intensity_min_hu": float(ct_arr.min()),
        "ct_intensity_max_hu": float(ct_arr.max()),
        "ct_intensity_mean_hu": round(float(ct_arr.mean()), 3),
        "ct_intensity_std_hu": round(float(ct_arr.std()), 3),
        "ct_sha1_first_mb": sha1_of_file(ct_path, limit_bytes=1 << 20),

        "seg_file": os.path.basename(seg_path),
        "seg_path_absolute": os.path.abspath(seg_path),
        "seg_path_relative_to_lits": os.path.relpath(seg_path, LITS_DIR),
        "seg_size_bytes": int(seg_stat.st_size),
        "seg_dtype": str(seg_arr.dtype),
        "seg_shape_zyx_native": [int(s) for s in seg_arr.shape],
        "seg_sha1_first_mb": sha1_of_file(seg_path, limit_bytes=1 << 20),

        "label_class_voxel_counts": class_counts,
        "label_class_volume_cm3": class_volumes_cm3,
        "has_liver": class_counts.get(1, 0) > 0,
        "has_tumor": class_counts.get(2, 0) > 0,
        "liver_volume_cm3": class_volumes_cm3.get(1, 0.0),
        "tumor_volume_cm3": class_volumes_cm3.get(2, 0.0),
    })
    return rec


def main():
    # Load cohort index + representative case metadata
    cohort_index = {}
    selected_meta = {}
    if os.path.exists(LITS_INDEX_JSON):
        with open(LITS_INDEX_JSON, "r") as f:
            cohort_index = json.load(f)

    for name in ("LiTs-1", "LiTs-2", "LiTs-3"):
        mpath = os.path.join(CACHE_DIR, name, "metadata.json")
        if os.path.exists(mpath):
            with open(mpath, "r") as f:
                selected_meta[name] = json.load(f)

    # Map from lits_index (int) -> cohort summary
    cohort_by_idx = {}
    for entry in cohort_index.get("all", []):
        cohort_by_idx[entry["lits_index"]] = entry
    selected_by_idx = {e["lits_index"]: e for e in cohort_index.get("selected", [])}

    # Build file list
    ct_files = sorted(
        int(f.replace("volume-", "").replace(".npy", ""))
        for f in os.listdir(CT_DIR) if f.startswith("volume-") and f.endswith(".npy")
    )
    total = len(ct_files)
    print(f"Processing {total} LiTs cases...")

    out = {
        "schema": {
            "version": "1.0",
            "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
            "source_script": os.path.relpath(__file__, BASE_DIR),
        },
        "dataset": {
            "name": "LiTs17 (Liver Tumor Segmentation Challenge)",
            "reference": "Bilic et al., \"The Liver Tumor Segmentation Benchmark (LiTS)\", MedIA 2023",
            "challenge_url": "https://competitions.codalab.org/competitions/17094",
            "modality": {"0": "CT"},
            "labels": {"0": "background", "1": "liver", "2": "tumor"},
            "label_config": LABEL_CONFIG,
            "num_cases_available": total,
            "voxel_spacing_note": (
                "LiTs .npy snapshots used here are pre-resampled to isotropic 1x1x1 mm "
                "(the original LiTS17 NIfTI images have variable in-plane spacing 0.56-1.0 mm "
                "and slice thickness 0.45-5.0 mm). See preprocess_lits.py."
            ),
            "lits_root_absolute": os.path.abspath(LITS_DIR),
            "source_layout": {
                "ct_dir": os.path.relpath(CT_DIR, BASE_DIR),
                "seg_dir": os.path.relpath(SEG_DIR, BASE_DIR),
                "ct_archive": os.path.relpath(CT_ZIP, BASE_DIR) if os.path.exists(CT_ZIP) else None,
                "seg_archive": os.path.relpath(SEG_ZIP, BASE_DIR) if os.path.exists(SEG_ZIP) else None,
            },
            "representative_cases_used_in_mmkg": ["LiTs-1", "LiTs-2", "LiTs-3"],
        },
        "cases": {},
    }

    for i, idx in enumerate(ct_files, 1):
        try:
            rec = extract_case(idx)
        except Exception as e:
            rec = {"lits_index": idx, "case_id": f"LiTs-{idx}", "error": f"Failed to read: {e}"}

        # Merge cohort index summary (for `all` list)
        cohort_entry = cohort_by_idx.get(idx)
        if cohort_entry:
            rec["cohort_summary"] = {
                "shape": cohort_entry.get("shape"),
                "liver_cm3": cohort_entry.get("liver_cm3"),
                "tumor_cm3": cohort_entry.get("tumor_cm3"),
                "has_tumor": cohort_entry.get("has_tumor"),
            }

        # Merge rich preprocessed metadata for the 3 representative cases
        sel_entry = selected_by_idx.get(idx)
        if sel_entry:
            rep_name = sel_entry["case_id"]  # LiTs-1, -2, -3
            rep_meta = selected_meta.get(rep_name, {})
            rec["representative_case"] = {
                "display_name": rep_name,
                "preprocessed_shape": rep_meta.get("shape"),
                "preprocessed_voxel_sizes": rep_meta.get("voxel_sizes"),
                "label_stats": rep_meta.get("stats"),
                "label_config_used": rep_meta.get("label_config"),
                "resampled_isotropic_256": True,
            }

        out["cases"][f"LiTs-{idx}"] = rec

        if i % 15 == 0 or i == total:
            print(f"  [{i}/{total}] LiTs-{idx}")

    # Summary
    all_cases = list(out["cases"].values())
    out["summary"] = {
        "total_cases": len(all_cases),
        "cases_with_tumor": sum(1 for c in all_cases if c.get("has_tumor")),
        "cases_with_liver": sum(1 for c in all_cases if c.get("has_liver")),
        "representative_cases": sum(1 for c in all_cases if c.get("representative_case")),
        "total_liver_volume_cm3": round(sum(c.get("liver_volume_cm3", 0.0) for c in all_cases), 2),
        "total_tumor_volume_cm3": round(sum(c.get("tumor_volume_cm3", 0.0) for c in all_cases), 2),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2, default=str)

    print(f"\nWrote {OUT_JSON}")
    for k, v in out["summary"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
