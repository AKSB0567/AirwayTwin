"""
ingest_4d.py
============
Turn a folder of per-timepoint segmentation NIfTIs into a 4D series the app's
"4D: Temporal 3D" tab can play: a stack of 3D mesh frames (+ per-frame volume
for the 4D slice view).

Input convention
----------------
  --seg  DIR   one .nii.gz per timepoint, sorted filename = temporal order
               (e.g. seg_t000.nii.gz, seg_t001.nii.gz, ...)
  --ct   DIR   OPTIONAL matching CT per timepoint (same count, same sort order);
               needed for the 4D slice background. Omit -> labels-on-black.
  --name NAME  series id (folder under mmkg_cache_4d/)
  --dataset {pancreas,lits,flare24}  picks label names/colors (default pancreas)
  --cap  N     downsample volumes to <= N voxels/axis for the slice view (default 128)

Output
------
  mmkg_cache_4d/<name>/series.json   {name, dataset, n_frames, label_config,
                                      frames:[{t, labels, meshes, volume}]}
  mmkg_cache_4d/index.json           registry of available series

Run:  python ingest_4d.py --seg path/to/segs --ct path/to/cts --name heart_cine --dataset pancreas
"""
import os, sys, json, base64, argparse, glob
import numpy as np
import nibabel as nib

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "mmkg_cache_4d")

LABEL_CONFIGS = {
    "pancreas": {1: {"name": "Pancreas", "rgb": [230, 175, 45]}, 2: {"name": "Pancreatic Tumor", "rgb": [220, 50, 50]}},
    "lits": {1: {"name": "Liver", "rgb": [180, 90, 90]}, 2: {"name": "Liver Tumor", "rgb": [240, 60, 60]}},
    "lung": {1: {"name": "Right Lung", "rgb": [90, 150, 220]}, 2: {"name": "Left Lung", "rgb": [110, 200, 160]}},
    "flare24": {1: {"name": "Liver", "rgb": [160, 100, 50]}, 2: {"name": "Right Kidney", "rgb": [190, 110, 90]},
                3: {"name": "Spleen", "rgb": [140, 70, 140]}, 4: {"name": "Pancreas", "rgb": [230, 175, 45]},
                5: {"name": "Aorta", "rgb": [210, 50, 50]}, 6: {"name": "IVC", "rgb": [70, 70, 170]},
                7: {"name": "R. Adrenal", "rgb": [90, 160, 140]}, 8: {"name": "L. Adrenal", "rgb": [80, 150, 130]},
                9: {"name": "Gallbladder", "rgb": [90, 170, 90]}, 10: {"name": "Esophagus", "rgb": [220, 130, 70]},
                11: {"name": "Stomach", "rgb": [220, 190, 70]}, 12: {"name": "Duodenum", "rgb": [170, 90, 180]},
                13: {"name": "Left Kidney", "rgb": [170, 90, 110]}},
}


def extract_meshes(lbl, voxel, labels):
    import pyvista as pv
    out = {}
    for lid in labels:
        mask = (lbl == lid).astype(np.uint8)
        if mask.sum() < 20:
            continue
        try:
            grid = pv.ImageData(dimensions=np.array(mask.shape) + 1)
            grid.spacing = [float(v) for v in voxel]
            pad = np.zeros(np.array(mask.shape) + 1, dtype=np.uint8)
            pad[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
            grid.point_data["l"] = pad.flatten(order="F")
            surf = grid.contour([0.5], scalars="l", method="marching_cubes")
            if surf.n_points == 0:
                continue
            surf = surf.triangulate().smooth(n_iter=30).decimate(0.7)
            surf = surf.compute_normals(auto_orient_normals=True)
            verts = surf.points.astype(np.float32)
            faces = surf.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
            normals = (surf.point_normals.astype(np.float32)
                       if surf.point_normals is not None else np.zeros_like(verts))
            out[str(lid)] = {
                "verts_b64": base64.b64encode(verts.tobytes()).decode(),
                "faces_b64": base64.b64encode(faces.tobytes()).decode(),
                "normals_b64": base64.b64encode(normals.tobytes()).decode(),
                "n_verts": int(surf.n_points), "n_faces": int(surf.n_cells),
            }
        except Exception as e:
            print(f"      mesh L{lid} failed: {e}")
    return out


def prepare_volume(ct, lbl, voxel, cap=128):
    from scipy.ndimage import zoom
    vs = np.array(voxel, dtype=np.float64)
    phys = np.array(ct.shape) * vs
    target = np.clip(np.round(phys / vs.min()).astype(int), 1, cap)
    f = target / np.array(ct.shape)
    ctr = zoom(ct, f, order=1)
    lbr = zoom(lbl.astype(np.float32), f, order=0).astype(np.int16)
    s = np.array(ctr.shape)
    if s.max() > cap:
        f2 = np.minimum(cap / s, 1.0)
        ctr = zoom(ctr, f2, order=1); lbr = zoom(lbr.astype(np.float32), f2, order=0).astype(np.int16)
    ct_win = np.clip((ctr - (-150)) / 400 * 255, 0, 255).astype(np.uint8)
    return {"ct_b64": base64.b64encode(np.ascontiguousarray(ct_win).tobytes(order="C")).decode(),
            "lb_b64": base64.b64encode(np.ascontiguousarray(lbr.astype(np.uint8)).tobytes(order="C")).decode(),
            "sx": int(ct_win.shape[0]), "sy": int(ct_win.shape[1]), "sz": int(ct_win.shape[2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="folder of per-timepoint segmentation .nii.gz")
    ap.add_argument("--ct", default=None, help="optional folder of matching CT .nii.gz")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", default="pancreas", choices=list(LABEL_CONFIGS))
    ap.add_argument("--cap", type=int, default=128)
    a = ap.parse_args()

    segs = sorted(glob.glob(os.path.join(a.seg, "*.nii.gz")) + glob.glob(os.path.join(a.seg, "*.nii")))
    cts = sorted(glob.glob(os.path.join(a.ct, "*.nii.gz")) + glob.glob(os.path.join(a.ct, "*.nii"))) if a.ct else []
    if not segs:
        print(f"No segmentation files in {a.seg}"); sys.exit(1)
    if cts and len(cts) != len(segs):
        print(f"CT count ({len(cts)}) != seg count ({len(segs)}) — CTs must match 1:1 by sort order"); sys.exit(1)

    cfg = LABEL_CONFIGS[a.dataset]
    frames = []
    print(f"Building 4D series '{a.name}' from {len(segs)} timepoints (dataset={a.dataset})")
    for t, sp in enumerate(segs):
        seg = np.asanyarray(nib.load(sp).dataobj).astype(np.int16)
        hdr = nib.load(sp).header
        voxel = [float(z) for z in hdr.get_zooms()[:3]]
        ct = np.asanyarray(nib.load(cts[t]).dataobj).astype(np.float32) if cts else np.zeros(seg.shape, np.float32)
        present = [l for l in cfg if (seg == l).sum() > 0]
        meshes = extract_meshes(seg, voxel, present)
        vol = prepare_volume(ct, seg, voxel, a.cap)
        frames.append({"t": t, "label": os.path.basename(sp).replace(".nii.gz", "").replace(".nii", ""),
                       "labels_present": present, "meshes": meshes, "volume": vol})
        print(f"  [{t+1}/{len(segs)}] {os.path.basename(sp)}  labels={present}  vol={vol['sx']}x{vol['sy']}x{vol['sz']}")

    label_config = {str(l): {"name": c["name"], "rgb": c["rgb"], "hex": "#%02x%02x%02x" % tuple(c["rgb"]), "show": True}
                    for l, c in cfg.items()}
    os.makedirs(os.path.join(OUT, a.name), exist_ok=True)
    series = {"name": a.name, "dataset": a.dataset, "n_frames": len(frames),
              "has_ct": bool(cts), "label_config": label_config, "frames": frames}
    with open(os.path.join(OUT, a.name, "series.json"), "w") as f:
        json.dump(series, f)

    # registry
    idx_path = os.path.join(OUT, "index.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {"series": []}
    idx["series"] = [s for s in idx["series"] if s.get("name") != a.name]
    idx["series"].append({"name": a.name, "dataset": a.dataset, "n_frames": len(frames), "has_ct": bool(cts)})
    with open(idx_path, "w") as f:
        json.dump(idx, f, indent=2)
    print(f"\nWrote mmkg_cache_4d/{a.name}/series.json ({len(frames)} frames) + updated index.json")


if __name__ == "__main__":
    main()
