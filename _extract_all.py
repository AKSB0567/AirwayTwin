"""One-shot extractor for the four data archives. Logs progress to _extract.log."""
import os, sys, time, zipfile

REPO = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(REPO, "_extract.log")

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def extract(archive, dest):
    path = os.path.join(REPO, archive)
    if not os.path.exists(path):
        log(f"SKIP {archive} (not found)")
        return
    size_gb = os.path.getsize(path) / 1e9
    log(f"START {archive} ({size_gb:.2f} GB) -> {dest}")
    t0 = time.time()
    with zipfile.ZipFile(path) as z:
        members = z.namelist()
        # Skip macOS AppleDouble junk
        members = [m for m in members if not m.startswith('__MACOSX/') and '/._' not in m and not m.endswith('.DS_Store')]
        for i, m in enumerate(members):
            z.extract(m, dest)
            if (i + 1) % 50 == 0 or (i + 1) == len(members):
                log(f"  {archive}: {i+1}/{len(members)}")
    log(f"DONE  {archive} in {time.time()-t0:.0f}s")

# Clear log
open(LOG, "w").close()

# Order: smallest first so early progress is visible
extract("mmkg_cache.zip",        REPO)
extract("mmkg_flare_tumor.zip",  REPO)
extract("mmkg_lits_data.zip",    REPO)
extract("mmkg_pancreas_data.zip", REPO)

# Extract nested LiTs/ct.zip and LiTs/seg.zip
lits_dir = os.path.join(REPO, "LiTs")
for inner in ("ct.zip", "seg.zip"):
    p = os.path.join(lits_dir, inner)
    if os.path.exists(p):
        log(f"START nested {inner}")
        t0 = time.time()
        with zipfile.ZipFile(p) as z:
            z.extractall(lits_dir)
        log(f"DONE  nested {inner} in {time.time()-t0:.0f}s")
    else:
        log(f"SKIP nested {inner} (not found)")

log("ALL EXTRACTION COMPLETE")
