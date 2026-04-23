"""Build dataset zip archives for the MMKG repo.

Outputs 4 archives under dataset_archives/:
  - mmkg_cache.zip         (~500 MB) — preprocessed per-case cache
  - mmkg_lits_data.zip     (~6 GB)   — LiTs (reuses ct.zip/seg.zip)
  - mmkg_flare_tumor.zip   (~300 MB) — only FLARE23 cases with has_tumor=True
  - mmkg_pancreas_data.zip (~22 GB)  — MSD Task07 Pancreas (imagesTr, imagesTs, labelsTr)

Uses ZIP_STORED for .nii.gz/.zip/.npy (already compressed) and ZIP_DEFLATED for JSON/PNG.
"""
import os, sys, time, json, zipfile

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "dataset_archives")
os.makedirs(OUT_DIR, exist_ok=True)

LITS_DIR = os.path.join(BASE, "LiTs")
CACHE_DIR = os.path.join(BASE, "mmkg_cache")
FLARE_DIR = os.path.join(BASE, "Flare23")
PANCREAS_ROOT = r"D:\PhD\MICCAI\Panceras 281\Task07_Pancreas\Task07_Pancreas"
FLARE_INDEX = os.path.join(CACHE_DIR, "flare23_index.json")

ALREADY_COMPRESSED = {".gz", ".zip", ".npy", ".png", ".jpg", ".jpeg", ".mp4"}

def compression_for(path):
    return zipfile.ZIP_STORED if os.path.splitext(path)[1].lower() in ALREADY_COMPRESSED else zipfile.ZIP_DEFLATED

def add_tree(zf, src_root, arc_prefix, filter_fn=None):
    count = 0
    for dirpath, _, files in os.walk(src_root):
        for name in files:
            full = os.path.join(dirpath, name)
            if filter_fn and not filter_fn(full):
                continue
            rel = os.path.relpath(full, src_root)
            arcname = os.path.join(arc_prefix, rel).replace("\\", "/")
            zf.write(full, arcname, compress_type=compression_for(full))
            count += 1
    return count

def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024: return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"

def build(archive_name, builder):
    out = os.path.join(OUT_DIR, archive_name)
    t0 = time.time()
    print(f"[{archive_name}] building...")
    with zipfile.ZipFile(out, "w", allowZip64=True) as zf:
        n = builder(zf)
    dt = time.time() - t0
    size = os.path.getsize(out)
    print(f"[{archive_name}] wrote {n} entries, {human(size)}, {dt:.1f}s -> {out}")

# ---------- 1. mmkg_cache.zip ----------
def b_cache(zf):
    return add_tree(zf, CACHE_DIR, "mmkg_cache")

# ---------- 2. mmkg_lits_data.zip ----------
def b_lits(zf):
    # Prefer the pre-existing ct.zip + seg.zip + cases/ thumbnails (leaner than re-zipping ct/ seg/ npy dirs)
    n = 0
    for item in ["ct.zip", "seg.zip"]:
        p = os.path.join(LITS_DIR, item)
        if os.path.exists(p):
            zf.write(p, f"LiTs/{item}", compress_type=zipfile.ZIP_STORED)
            n += 1
    cases = os.path.join(LITS_DIR, "cases")
    if os.path.isdir(cases):
        n += add_tree(zf, cases, "LiTs/cases")
    return n

# ---------- 3. mmkg_flare_tumor.zip ----------
def b_flare(zf):
    with open(FLARE_INDEX) as f:
        idx = json.load(f)
    tumor_ids = [c["case_id"] for c in idx if c.get("has_tumor")]
    n = 0
    # Index file itself
    zf.write(FLARE_INDEX, "mmkg_cache/flare23_index.json", compress_type=zipfile.ZIP_DEFLATED)
    n += 1
    # Manifest
    manifest = {"tumor_cases": tumor_ids, "source": "FLARE23", "selection": "has_tumor=true"}
    zf.writestr("Flare23/TUMOR_CASES.json", json.dumps(manifest, indent=2))
    n += 1
    for cid in tumor_ids:
        img = os.path.join(FLARE_DIR, f"{cid}_0000.nii.gz")
        lbl = os.path.join(FLARE_DIR, "lables", f"{cid}.nii.gz")
        if os.path.exists(img):
            zf.write(img, f"Flare23/{cid}_0000.nii.gz", compress_type=zipfile.ZIP_STORED); n += 1
        if os.path.exists(lbl):
            zf.write(lbl, f"Flare23/lables/{cid}.nii.gz", compress_type=zipfile.ZIP_STORED); n += 1
        # Include preprocessed cache for this case if present
        case_cache = os.path.join(CACHE_DIR, cid)
        if os.path.isdir(case_cache):
            n += add_tree(zf, case_cache, f"mmkg_cache/{cid}")
    return n

# ---------- 4. mmkg_pancreas_data.zip ----------
def b_pancreas(zf):
    n = 0
    # Top-level dataset.json
    ds = os.path.join(PANCREAS_ROOT, "dataset.json")
    if os.path.exists(ds):
        zf.write(ds, "Task07_Pancreas/dataset.json", compress_type=zipfile.ZIP_DEFLATED); n += 1
    for sub in ("imagesTr", "imagesTs", "labelsTr"):
        src = os.path.join(PANCREAS_ROOT, sub)
        if os.path.isdir(src):
            n += add_tree(zf, src, f"Task07_Pancreas/{sub}")
    return n

if __name__ == "__main__":
    targets = sys.argv[1:] or ["cache", "lits", "flare", "pancreas"]
    if "cache"    in targets: build("mmkg_cache.zip",         b_cache)
    if "lits"     in targets: build("mmkg_lits_data.zip",     b_lits)
    if "flare"    in targets: build("mmkg_flare_tumor.zip",   b_flare)
    if "pancreas" in targets: build("mmkg_pancreas_data.zip", b_pancreas)
    print("\nAll done.")
