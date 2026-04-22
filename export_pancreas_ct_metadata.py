"""
Export complete, accurate metadata for every pancreas CT scan in MSD Task07.

Outputs pancreas_ct_metadata.json with:
  - dataset-level metadata (MSD Task07 dataset.json)
  - per-case NIfTI header (shape, affine, qform/sform, pixdim, datatype,
    xyzt_units, voxel sizes, physical extent, orientation, descrip)
  - merged per-case computed stats (tumor/pancreas volumes, diameters,
    centroids, extents, label counts) from mmkg_cache/case_index.json
  - file paths (absolute + relative), split (Tr/Ts), label availability
"""
import os
import json
import datetime
import hashlib
import nibabel as nib
from nibabel.orientations import aff2axcodes
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MSD_ROOT = r"D:\PhD\MICCAI\Panceras 281\Task07_Pancreas\Task07_Pancreas"
IMAGES_TR = os.path.join(MSD_ROOT, "imagesTr")
IMAGES_TS = os.path.join(MSD_ROOT, "imagesTs")
LABELS_TR = os.path.join(MSD_ROOT, "labelsTr")
DATASET_JSON = os.path.join(MSD_ROOT, "dataset.json")

CASE_INDEX_JSON = os.path.join(BASE_DIR, "mmkg_cache", "case_index.json")
OUT_JSON = os.path.join(BASE_DIR, "pancreas_ct_metadata.json")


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


def header_to_dict(hdr):
    """Extract every useful NIfTI header field into a JSON-serializable dict."""
    xyzt = hdr.get_xyzt_units()
    dim_info = None
    try:
        dim_info = hdr.get_dim_info()
    except Exception:
        pass
    return {
        "sizeof_hdr": int(hdr["sizeof_hdr"]),
        "dim": hdr["dim"].tolist(),
        "pixdim": hdr["pixdim"].tolist(),
        "datatype_code": int(hdr["datatype"]),
        "datatype_name": str(hdr.get_data_dtype()),
        "bitpix": int(hdr["bitpix"]),
        "slice_start": int(hdr["slice_start"]),
        "slice_end": int(hdr["slice_end"]),
        "slice_duration": float(hdr["slice_duration"]),
        "slice_code": int(hdr["slice_code"]),
        "cal_max": float(hdr["cal_max"]),
        "cal_min": float(hdr["cal_min"]),
        "scl_slope": float(hdr["scl_slope"]) if hdr["scl_slope"] else 1.0,
        "scl_inter": float(hdr["scl_inter"]) if not np.isnan(hdr["scl_inter"]) else 0.0,
        "qform_code": int(hdr["qform_code"]),
        "sform_code": int(hdr["sform_code"]),
        "quatern_b": float(hdr["quatern_b"]),
        "quatern_c": float(hdr["quatern_c"]),
        "quatern_d": float(hdr["quatern_d"]),
        "qoffset_x": float(hdr["qoffset_x"]),
        "qoffset_y": float(hdr["qoffset_y"]),
        "qoffset_z": float(hdr["qoffset_z"]),
        "srow_x": hdr["srow_x"].tolist(),
        "srow_y": hdr["srow_y"].tolist(),
        "srow_z": hdr["srow_z"].tolist(),
        "xyzt_units": {"xyz": xyzt[0], "t": xyzt[1]},
        "dim_info": dim_info,
        "descrip": bytes(hdr["descrip"]).decode(errors="ignore").strip("\x00 ").strip(),
        "aux_file": bytes(hdr["aux_file"]).decode(errors="ignore").strip("\x00 ").strip(),
        "intent_name": bytes(hdr["intent_name"]).decode(errors="ignore").strip("\x00 ").strip(),
        "intent_code": int(hdr["intent_code"]),
        "intent_p1": float(hdr["intent_p1"]),
        "intent_p2": float(hdr["intent_p2"]),
        "intent_p3": float(hdr["intent_p3"]),
        "magic": bytes(hdr["magic"]).decode(errors="ignore").strip("\x00 ").strip(),
    }


def extract_case_nifti(image_path, label_path=None):
    """Load a NIfTI image (and optional label) and return complete metadata."""
    img = nib.load(image_path)
    hdr = img.header
    affine = img.affine
    zooms = hdr.get_zooms()[:3]
    shape = img.shape[:3]

    orientation_codes = aff2axcodes(affine)
    physical_extent_mm = [float(shape[i]) * float(zooms[i]) for i in range(3)]
    voxel_volume_mm3 = float(np.prod(zooms[:3]))
    total_voxels = int(np.prod(shape))

    file_stat = os.stat(image_path)
    record = {
        "image_file": os.path.basename(image_path),
        "image_path_absolute": os.path.abspath(image_path),
        "image_path_relative_to_msd": os.path.relpath(image_path, MSD_ROOT),
        "image_size_bytes": int(file_stat.st_size),
        "image_mtime_iso": datetime.datetime.fromtimestamp(file_stat.st_mtime).isoformat(),
        "shape_xyz": [int(s) for s in shape],
        "voxel_spacing_mm": [float(z) for z in zooms],
        "voxel_volume_mm3": round(voxel_volume_mm3, 8),
        "physical_extent_mm_xyz": [round(v, 4) for v in physical_extent_mm],
        "total_voxels": total_voxels,
        "orientation_axcodes": list(orientation_codes),
        "affine_matrix": affine.tolist(),
        "sform": hdr.get_sform().tolist(),
        "qform": hdr.get_qform().tolist(),
        "nifti_header": header_to_dict(hdr),
        "sha1_first_mb": sha1_of_file(image_path, limit_bytes=1 << 20),
    }

    if label_path and os.path.exists(label_path):
        label_stat = os.stat(label_path)
        lbl_img = nib.load(label_path)
        lbl_hdr = lbl_img.header
        record["label_file"] = os.path.basename(label_path)
        record["label_path_absolute"] = os.path.abspath(label_path)
        record["label_path_relative_to_msd"] = os.path.relpath(label_path, MSD_ROOT)
        record["label_size_bytes"] = int(label_stat.st_size)
        record["label_shape_xyz"] = [int(s) for s in lbl_img.shape[:3]]
        record["label_voxel_spacing_mm"] = [float(z) for z in lbl_hdr.get_zooms()[:3]]
        record["label_datatype"] = str(lbl_hdr.get_data_dtype())
        # read label data and compute voxel counts per class
        data = lbl_img.get_fdata()
        unique, counts = np.unique(data.astype(np.int32), return_counts=True)
        vv = float(np.prod(lbl_hdr.get_zooms()[:3]))
        record["label_class_voxel_counts"] = {int(u): int(c) for u, c in zip(unique, counts)}
        record["label_class_volume_cm3"] = {
            int(u): round(int(c) * vv / 1000.0, 4) for u, c in zip(unique, counts)
        }

    return record


def main():
    # Load dataset.json
    with open(DATASET_JSON, "r") as f:
        dataset_raw = json.load(f)

    # Load per-case computed stats (if available)
    case_index = {}
    if os.path.exists(CASE_INDEX_JSON):
        with open(CASE_INDEX_JSON, "r") as f:
            case_index = json.load(f)

    out = {
        "schema": {
            "version": "1.0",
            "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
            "source_script": os.path.relpath(__file__, BASE_DIR),
        },
        "dataset": {
            "name": dataset_raw.get("name"),
            "description": dataset_raw.get("description"),
            "reference": dataset_raw.get("reference"),
            "license": dataset_raw.get("licence") or dataset_raw.get("license"),
            "release": dataset_raw.get("relase") or dataset_raw.get("release"),
            "tensor_image_size": dataset_raw.get("tensorImageSize"),
            "modality": dataset_raw.get("modality"),
            "labels": dataset_raw.get("labels"),
            "num_training": dataset_raw.get("numTraining"),
            "num_test": dataset_raw.get("numTest"),
            "msd_root_absolute": os.path.abspath(MSD_ROOT),
            "source": "Medical Segmentation Decathlon Task07_Pancreas — MSK",
            "label_config": {
                "0": {"name": "background", "rgb": [0, 0, 0], "hex": "#000000"},
                "1": {"name": "pancreas", "rgb": [230, 175, 45], "hex": "#E6AF2D",
                      "description": "Pancreas parenchyma (normal tissue surrounding tumor)."},
                "2": {"name": "cancer", "rgb": [36, 140, 82], "hex": "#248C52",
                      "description": "Pancreatic adenocarcinoma (tumor)."}
            },
        },
        "cases": {},
    }

    # Training split (has labels)
    tr_files = sorted(f for f in os.listdir(IMAGES_TR) if f.endswith(".nii.gz"))
    ts_files = sorted(f for f in os.listdir(IMAGES_TS) if f.endswith(".nii.gz"))

    all_entries = (
        [("training", f) for f in tr_files]
        + [("test", f) for f in ts_files]
    )
    total = len(all_entries)
    print(f"Processing {total} cases ({len(tr_files)} training, {len(ts_files)} test)...")

    for i, (split, fname) in enumerate(all_entries, 1):
        case_id = fname.replace(".nii.gz", "")
        img_dir = IMAGES_TR if split == "training" else IMAGES_TS
        image_path = os.path.join(img_dir, fname)
        label_path = os.path.join(LABELS_TR, fname) if split == "training" else None

        try:
            rec = extract_case_nifti(image_path, label_path)
        except Exception as e:
            rec = {"error": f"Failed to read NIfTI: {e}"}

        rec["case_id"] = case_id
        rec["split"] = split
        rec["has_label"] = split == "training"

        # Merge mmkg_cache/case_index.json stats (per-label volumes, centroids, extent)
        ci = case_index.get(case_id)
        if ci:
            rec["clinical_phenotype"] = {
                "has_tumor": ci.get("has_tumor"),
                "tumor_volume_cm3": ci.get("tumor_volume_cm3"),
                "tumor_diameter_mm": ci.get("tumor_diameter_mm"),
                "pancreas_volume_cm3": ci.get("pancreas_volume_cm3"),
                "anatomic_location": ci.get("location"),
                "preprocessed_shape": ci.get("shape"),
                "preprocessed_voxel_sizes": ci.get("voxel_sizes"),
                "label_stats": ci.get("stats"),
            }
        else:
            rec["clinical_phenotype"] = None

        out["cases"][case_id] = rec

        if i % 25 == 0 or i == total:
            print(f"  [{i}/{total}] {case_id}")

    # Summary
    tr = [c for c in out["cases"].values() if c["split"] == "training"]
    ts = [c for c in out["cases"].values() if c["split"] == "test"]
    with_tumor = [c for c in tr if (c.get("clinical_phenotype") or {}).get("has_tumor")]
    out["summary"] = {
        "total_cases": len(out["cases"]),
        "training_cases": len(tr),
        "test_cases": len(ts),
        "cases_with_tumor_label": len(with_tumor),
        "cases_with_phenotype_metadata": sum(
            1 for c in out["cases"].values() if c.get("clinical_phenotype")
        ),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2, default=str)

    print(f"\nWrote {OUT_JSON}")
    print(f"  total cases: {out['summary']['total_cases']}")
    print(f"  training: {out['summary']['training_cases']}")
    print(f"  test: {out['summary']['test_cases']}")
    print(f"  with tumor: {out['summary']['cases_with_tumor_label']}")
    print(f"  with phenotype metadata: {out['summary']['cases_with_phenotype_metadata']}")


if __name__ == "__main__":
    main()
