"""
airway3d.build
==============
Orchestrator: compile a source into the canonical series.json the 4D viewer plays.

cmh3d: reconstruct a 3D airway mesh from each PEEP's de-identified axial cine
(PEEP 5/7/8) -> a 3-frame series whose dynamic axis is APPLIED PRESSURE. Real 3D
meshes (not VR-render scrubs), same schema/viewer as the segmented 4D-Lung airway.

Run:  python -m airway3d.build cmh3d
"""
import os, json
import numpy as np
from scipy import ndimage as ndi

from ingest_4d import extract_meshes, OUT
from .loaders import load_axial_cine
from .pipeline import segment_airway_video, lumen_wall_masks

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMH_RAW = os.path.join(BASE, "HCM data", "16-V1 4D-CT Chest", "16-V1 4D-CT Chest")
PEEPS = [5, 7, 8]

# Airway object = lumen (the air passage) + a thin dilated wall, like ingest_4d_airway.
AIRWAY_CFG = {1: {"name": "Airway lumen", "rgb": [80, 170, 235]},
              2: {"name": "Airway wall",  "rgb": [205, 175, 135]}}
# Approximate spacing in ARRAY-AXIS order (z=sweep, y, x). Video has no DICOM geometry,
# so this only fixes the aspect ratio (z coarser than in-plane); absolute scale unknown.
VOXEL = (1.0, 0.5, 0.5)


def mesh_airway_from_mask(airway, voxel=VOXEL):
    """lumen+wall masks -> crop to bbox -> meshes (byte-compatible with the 4D viewer)."""
    seg = lumen_wall_masks(airway)
    nz = np.where(seg > 0)
    if nz[0].size == 0:
        return {}, []
    sl = tuple(slice(max(0, nz[d].min() - 3), nz[d].max() + 4) for d in range(3))
    segc = seg[sl]
    present = [l for l in AIRWAY_CFG if int((segc == l).sum()) > 0]
    return extract_meshes(segc, voxel, present), present


def build_cmh3d():
    name = "cmh3d_airway"
    cdir = os.path.join(OUT, name); os.makedirs(cdir, exist_ok=True)
    frames = []
    for t, peep in enumerate(PEEPS):
        avi = os.path.join(CMH_RAW, f"PEEP {peep}", "Axial.avi")
        if not os.path.exists(avi):
            print(f"! PEEP {peep}: no Axial.avi at {avi}"); continue
        vol, _sp = load_axial_cine(avi)
        aw = segment_airway_video(vol)
        meshes, present = mesh_airway_from_mask(aw)
        frames.append({"t": t, "label": f"PEEP {peep}", "labels_present": present, "meshes": meshes})
        nv = {k: v.get("n_verts") for k, v in meshes.items()}
        print(f"  [{t+1}/{len(PEEPS)}] PEEP {peep}: airway_vox={int(aw.sum())} "
              f"vol={vol.shape} meshes={nv}", flush=True)

    if not frames:
        print("! no frames built"); return
    label_config = {str(l): {"name": c["name"], "rgb": c["rgb"],
                             "hex": "#%02x%02x%02x" % tuple(c["rgb"]), "show": True}
                    for l, c in AIRWAY_CFG.items()}
    series = {"name": name, "dataset": "cmh3d", "n_frames": len(frames), "has_ct": False,
              "patient": "CMH (de-identified)", "study": "dynamic 4D-CT, graded PEEP",
              "axis": "applied airway pressure (PEEP)",
              "modality": "4D-CT (graded PEEP) — airway reconstructed from de-identified axial cine",
              "label_config": label_config, "frames": frames}
    json.dump(series, open(os.path.join(cdir, "series.json"), "w"))

    idx_path = os.path.join(OUT, "index.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {"series": []}
    idx["series"] = [s for s in idx["series"] if s.get("name") != name] + \
                    [{"name": name, "dataset": "cmh3d", "n_frames": len(frames),
                      "has_ct": False, "patient": "CMH (de-identified)"}]
    json.dump(idx, open(idx_path, "w"), indent=2)
    print(f"-> wrote mmkg_cache_4d/{name}/series.json ({len(frames)} PEEP frames)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["cmh3d"], default="cmh3d", nargs="?")
    a = ap.parse_args()
    if a.source == "cmh3d":
        build_cmh3d()
