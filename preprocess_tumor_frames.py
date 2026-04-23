"""
Extract tumor-bearing slices from all mmkg_cache cases as compact PNG frames.
Creates tumor_frames.json in each cache dir containing only the slices where
tumor label > 0, rendered as base64 PNG images with label overlay.

Result: ~200 KB - 1 MB per case instead of 40-50 MB volume.json.
"""
import os, json, base64, io
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "mmkg_cache")

# Label color configs per dataset source
LABEL_COLORS = {
    # Task07 pancreas
    "1": (230, 175, 45),   # Pancreas
    "2": (220, 50, 50),    # Pancreatic Tumor
    # LiTs
    # label 1 = Liver (180,90,90), label 2 = Liver Tumor (240,60,60) — same key "2"
    # FLARE23
    "3": (140, 70, 140),   # Spleen
    "4": (230, 175, 45),   # Pancreas
    "13": (170, 90, 110),  # Left Kidney
    "14": (240, 50, 50),   # Tumor
}

# Which labels are "tumor" per dataset prefix
TUMOR_LABELS = {
    "pancreas_": [2],
    "Case-":     [2],
    "LiTs-":     [2],
    "FLARE23_":  [14],
}

ALPHA = 0.5
TUMOR_CROP_PAD_FRAC = 0.45   # 45% padding around the tumor bbox on each side
TUMOR_CROP_MIN_PX = 48       # never crop tighter than this (keeps small tumors readable)


def get_tumor_labels(case_id):
    for prefix, labels in TUMOR_LABELS.items():
        if case_id.startswith(prefix):
            return labels
    return [2, 14]  # fallback: check both


def render_slice_png(ct_slice, lb_slice, label_config, tumor_lids, max_size=256):
    """Render a single axial slice CROPPED TIGHT around the tumor with label overlay.

    Volume axes are (X, Y, Z) from NIfTI RAS+ convention:
      X = Left-Right, Y = Anterior-Posterior, Z = Superior-Inferior
    Axial slice at z is data[:, :, z] → shape (X, Y).
    For radiological display: rows = Y (AP), cols = X (LR). So we transpose first.
    Then crop to the tumor bbox + padding so the lesion fills the panel instead
    of being a tiny dot in a 512x512 slice.
    """
    # Transpose (X, Y) -> (Y, X) for radiological axial orientation
    ct_slice = ct_slice.T
    lb_slice = lb_slice.T
    H, W = ct_slice.shape

    # Compute tumor bbox on this slice
    tumor_mask = np.zeros_like(lb_slice, dtype=bool)
    for tl in tumor_lids:
        tumor_mask |= (lb_slice == tl)
    if tumor_mask.any():
        rows = np.where(tumor_mask.any(axis=1))[0]
        cols = np.where(tumor_mask.any(axis=0))[0]
        r0, r1 = int(rows.min()), int(rows.max()) + 1
        c0, c1 = int(cols.min()), int(cols.max()) + 1
        bh, bw = r1 - r0, c1 - c0
        # pad
        pad_r = int(max(bh * TUMOR_CROP_PAD_FRAC, TUMOR_CROP_MIN_PX * 0.5))
        pad_c = int(max(bw * TUMOR_CROP_PAD_FRAC, TUMOR_CROP_MIN_PX * 0.5))
        r0 = max(0, r0 - pad_r); r1 = min(H, r1 + pad_r)
        c0 = max(0, c0 - pad_c); c1 = min(W, c1 + pad_c)
        # keep a square aspect so the viewer isn't letterboxed
        side = max(r1 - r0, c1 - c0, TUMOR_CROP_MIN_PX)
        rc = (r0 + r1) // 2; cc = (c0 + c1) // 2
        r0 = max(0, rc - side // 2); r1 = min(H, r0 + side)
        c0 = max(0, cc - side // 2); c1 = min(W, c0 + side)
        ct_slice = ct_slice[r0:r1, c0:c1]
        lb_slice = lb_slice[r0:r1, c0:c1]

    h, w = ct_slice.shape
    rgb = np.stack([ct_slice, ct_slice, ct_slice], axis=-1).astype(np.float32)

    for lid_str, cfg in label_config.items():
        lid = int(lid_str)
        mask = (lb_slice == lid)
        if not mask.any():
            continue
        r, g, b = cfg["rgb"]
        rgb[mask, 0] = rgb[mask, 0] * (1 - ALPHA) + r * ALPHA
        rgb[mask, 1] = rgb[mask, 1] * (1 - ALPHA) + g * ALPHA
        rgb[mask, 2] = rgb[mask, 2] * (1 - ALPHA) + b * ALPHA

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    # Up/down-scale to max_size (bigger than before since we're now tumor-cropped)
    if max(h, w) != max_size:
        if max(h, w) >= max_size:
            ratio = max_size / max(h, w)
            new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
            img = img.resize(new_size, Image.LANCZOS)
        else:
            # upscale small crops so the tumor is readable
            ratio = max_size / max(h, w)
            new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
            img = img.resize(new_size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def process_case(case_dir, case_id):
    vol_path = os.path.join(case_dir, "volume.json")
    meta_path = os.path.join(case_dir, "metadata.json")
    if not os.path.exists(vol_path) or not os.path.exists(meta_path):
        return None

    with open(meta_path) as f:
        meta = json.load(f)
    with open(vol_path) as f:
        vol = json.load(f)

    sx, sy, sz = vol["sx"], vol["sy"], vol["sz"]
    ct_raw = np.frombuffer(base64.b64decode(vol["ct_b64"]), dtype=np.uint8).reshape((sx, sy, sz))
    lb_raw = np.frombuffer(base64.b64decode(vol["lb_b64"]), dtype=np.uint8).reshape((sx, sy, sz))

    label_config = meta.get("label_config", {})
    tumor_lids = get_tumor_labels(case_id)

    # Find slices with tumor
    tumor_mask = np.zeros(sz, dtype=bool)
    for lid in tumor_lids:
        tumor_mask |= (lb_raw == lid).any(axis=(0, 1))

    tumor_indices = np.where(tumor_mask)[0].tolist()
    if not tumor_indices:
        return None

    frames = []
    for z in tumor_indices:
        ct_sl = ct_raw[:, :, z]
        lb_sl = lb_raw[:, :, z]
        png_b64 = render_slice_png(ct_sl, lb_sl, label_config, tumor_lids)
        frames.append({"z": z, "img": png_b64})

    return {
        "case_id": case_id,
        "tumor_labels": tumor_lids,
        "total_slices": sz,
        "tumor_slices": len(frames),
        "frames": frames,
    }


def main():
    print("=" * 60)
    print("Tumor Frame Extractor")
    print("=" * 60)

    dirs = sorted([d for d in os.listdir(CACHE) if os.path.isdir(os.path.join(CACHE, d))])
    total = 0
    for d in dirs:
        case_dir = os.path.join(CACHE, d)
        vol_path = os.path.join(case_dir, "volume.json")
        if not os.path.exists(vol_path):
            continue

        result = process_case(case_dir, d)
        if result is None:
            print(f"  {d}: no tumor slices found")
            continue

        out_path = os.path.join(case_dir, "tumor_frames.json")
        with open(out_path, "w") as f:
            json.dump(result, f)

        sz_kb = os.path.getsize(out_path) / 1024
        print(f"  {d}: {result['tumor_slices']}/{result['total_slices']} tumor slices -> {sz_kb:.0f} KB")
        total += 1

    print(f"\n{'=' * 60}")
    print(f"Done: {total} cases with tumor frames extracted")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
