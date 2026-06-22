"""
validate_airway_ts.py
=====================
Validate TotalSegmentator airway segmentation on one 4D-Lung phase, save MIP
projections to eyeball whether we get a clean tree at this (3 mm) resolution.

MUST be run as a file (not heredoc/stdin): nnU-Net uses Windows multiprocessing
'spawn', which re-imports __main__ by path — stdin has no path, so workers die.
The `if __name__ == "__main__"` guard stops the spawned workers re-running main().

Usage:
  python validate_airway_ts.py trachea   # fast: total --fast, trachea only (quick de-risk)
  python validate_airway_ts.py airway     # full: lung_vessels -> lung_trachea_bronchia tree
"""
import sys, os, time
import numpy as np
import nibabel as nib
from PIL import Image

SER = r"D:\PhD\MMKG\4DLUNG\4d_lung\100_HM10395\01035\65343"
PROBE = "analysis_out/airway_probe"


def mip(mask, prefix):
    os.makedirs(PROBE, exist_ok=True)
    for ax, nm in [(0, "x"), (1, "y"), (2, "z")]:
        p = (mask.max(axis=ax).astype(np.uint8) * 255)
        sc = max(1, 360 // max(p.shape))
        Image.fromarray(p).resize((p.shape[1] * sc, p.shape[0] * sc), Image.NEAREST).save(
            f"{PROBE}/{prefix}_{nm}.png")


def main():
    from totalsegmentator.python_api import totalsegmentator
    try:
        import torch
        dev = "gpu" if torch.cuda.is_available() else "cpu"
    except Exception:
        dev = "cpu"
    print(f"[TotalSegmentator device={dev}]")
    mode = sys.argv[1] if len(sys.argv) > 1 else "trachea"
    t = time.time()
    if mode == "trachea":
        out = "analysis_out/ts_trachea"
        totalsegmentator(SER, out, task="total", fast=True, roi_subset=["trachea"], device=dev)
        f = os.path.join(out, "trachea.nii.gz")
    else:
        out = "analysis_out/ts_airway"
        totalsegmentator(SER, out, task="lung_vessels", device=dev)
        f = os.path.join(out, "lung_trachea_bronchia.nii.gz")
    dt = time.time() - t
    img = nib.load(f)
    m = img.get_fdata() > 0.5
    print(f"\n=== {mode}: done in {dt:.0f}s ===")
    print(f"voxels={int(m.sum())}  shape={m.shape}  spacing={[round(z,2) for z in img.header.get_zooms()[:3]]}")
    mip(m, f"ts_{mode}")
    print(f"saved MIPs -> {PROBE}/ts_{mode}_[x|y|z].png")


if __name__ == "__main__":
    main()
