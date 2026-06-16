"""
make_sample_4d.py
=================
Generate a DEMO 4D series (per-timepoint CT + seg NIfTIs) from one Task07
pancreas ground-truth case, by growing the tumor over T frames. This is only to
exercise ingest_4d.py + the 4D slice view end-to-end until real 4D data exists.

Writes:  sample_4d_input/seg/seg_t000.nii.gz ...   (pancreas=1, tumor=2 grown)
         sample_4d_input/ct/ct_t000.nii.gz  ...    (CT, same each frame)

Then run:
  python ingest_4d.py --seg sample_4d_input/seg --ct sample_4d_input/ct \
      --name sample_pancreas_growth --dataset pancreas --cap 112
"""
import os
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure

BASE = os.path.dirname(os.path.abspath(__file__))
CASE = "pancreas_010"          # decent-sized tumor
T = 6
CT_PATH = os.path.join(BASE, "Task07_Pancreas", "imagesTr", f"{CASE}.nii.gz")
LB_PATH = os.path.join(BASE, "Task07_Pancreas", "labelsTr", f"{CASE}.nii.gz")
OUT_SEG = os.path.join(BASE, "sample_4d_input", "seg")
OUT_CT = os.path.join(BASE, "sample_4d_input", "ct")


def main():
    os.makedirs(OUT_SEG, exist_ok=True)
    os.makedirs(OUT_CT, exist_ok=True)
    ct_img = nib.load(CT_PATH)
    lb_img = nib.load(LB_PATH)
    ct = np.asanyarray(ct_img.dataobj).astype(np.float32)
    lb = np.asanyarray(lb_img.dataobj).astype(np.uint8)
    pancreas = (lb == 1)
    tumor0 = (lb == 2)
    struct = generate_binary_structure(3, 1)

    # frame 0 = eroded tumor, growing to dilated by the last frame (grow over time)
    for t in range(T):
        it = t - 1   # -1 (eroded) .. T-2 (dilated)
        if it < 0:
            tum = binary_erosion(tumor0, struct, iterations=1)
        elif it == 0:
            tum = tumor0.copy()
        else:
            tum = binary_dilation(tumor0, struct, iterations=it)
        seg = np.zeros_like(lb)
        seg[pancreas] = 1
        seg[tum] = 2                    # tumor overwrites pancreas where overlapping
        nib.save(nib.Nifti1Image(seg, lb_img.affine, lb_img.header),
                 os.path.join(OUT_SEG, f"seg_t{t:03d}.nii.gz"))
        nib.save(nib.Nifti1Image(ct, ct_img.affine, ct_img.header),
                 os.path.join(OUT_CT, f"ct_t{t:03d}.nii.gz"))
        print(f"  t{t}: tumor voxels {int(tum.sum())}")
    print(f"Wrote {T} frames -> sample_4d_input/")


if __name__ == "__main__":
    main()
