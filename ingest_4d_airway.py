"""
ingest_4d_airway.py
===================
Build a true 4D AIRWAY OBJECT from 4D-Lung respiratory CT.

For each breathing phase: segment the airway **lumen** + **wall** with
TotalSegmentator (lung_vessels task — a DL model; clean, leak-free, unlike HU
region-grow which leaks into parenchyma at 3 mm), mesh both, and assemble a
series.json the existing 4D viewer plays — lumen solid + wall translucent,
scrubbed across the breathing cycle. Reuses ingest_4d.extract_meshes so the
output is byte-compatible with build_4d_viewer_html.

MUST run as a file (nnU-Net uses Windows multiprocessing 'spawn', which needs an
importable __main__ — a heredoc/stdin has no path and the workers die).

Run:  python ingest_4d_airway.py --patient 100
"""
import os, json, argparse, time, shutil
import numpy as np
import nibabel as nib

from ingest_4d import extract_meshes, OUT
from ingest_4d_lung import find_phase_study, LUNG_ROOT


def _seg_device():
    """TotalSegmentator device: 'gpu' when a CUDA-enabled torch sees the card, else 'cpu'.
    (nnU-Net on the GPU is ~10-50x faster than CPU; the CPU build was only because the
    venv had a CPU-only torch.)"""
    try:
        import torch
        if torch.cuda.is_available():
            return "gpu"
    except Exception:
        pass
    return "cpu"


SEG_DEVICE = _seg_device()

# Airway object = two surfaces: lumen (the air passage) + wall (around it).
AIRWAY_CFG = {1: {"name": "Airway lumen", "rgb": [80, 170, 235]},
              2: {"name": "Airway wall",  "rgb": [205, 175, 135]}}


def seg_phase(series_dir, workdir):
    """Run TotalSegmentator lung_vessels on one phase -> (lumen, wall, voxel[mm]).
    Output reoriented to canonical RAS so every phase shares one frame."""
    from totalsegmentator.python_api import totalsegmentator
    totalsegmentator(series_dir, workdir, task="lung_vessels", device=SEG_DEVICE, quiet=True)
    L = nib.as_closest_canonical(nib.load(os.path.join(workdir, "lung_airways.nii.gz")))
    W = nib.as_closest_canonical(nib.load(os.path.join(workdir, "lung_airways_wall.nii.gz")))
    lumen = np.asarray(L.dataobj) > 0.5
    wall = np.asarray(W.dataobj) > 0.5
    vox = [float(z) for z in L.header.get_zooms()[:3]]
    return lumen, wall, vox


def mesh_airway(lumen, wall, vox):
    """Combine into a label vol (1=lumen, 2=wall-only), crop to bbox for speed, mesh."""
    seg = np.zeros(lumen.shape, np.uint8)
    seg[wall & ~lumen] = 2
    seg[lumen] = 1
    nz = np.where(seg > 0)
    if nz[0].size == 0:
        return {}, []
    sl = tuple(slice(max(0, nz[d].min() - 3), nz[d].max() + 4) for d in range(3))
    segc = seg[sl]
    present = [l for l in AIRWAY_CFG if int((segc == l).sum()) > 0]
    return extract_meshes(segc, vox, present), present


def build(pid):
    found = find_phase_study(os.path.join(LUNG_ROOT, f"{pid}_HM10395"))
    if not found:
        print(f"! patient {pid}: no clean 4D phase study"); return
    study, phases = found
    name = f"airway_{pid}"
    cdir = os.path.join(OUT, name); os.makedirs(cdir, exist_ok=True)
    print(f"airway 4D: patient {pid}, {len(phases)} phases ({phases[0][0]:.0f}%..{phases[-1][0]:.0f}%) "
          f"[TotalSegmentator device={SEG_DEVICE}]")
    frames = []
    for t, (ph, ser) in enumerate(phases):
        t0 = time.time()
        work = os.path.join(cdir, f"_ts_t{t}")
        lumen, wall, vox = seg_phase(ser, work)
        meshes, present = mesh_airway(lumen, wall, vox)
        frames.append({"t": t, "label": f"{ph:.0f}%", "labels_present": present, "meshes": meshes})
        shutil.rmtree(work, ignore_errors=True)
        print(f"  [{t+1}/{len(phases)}] phase {ph:>4.0f}%  lumen={int(lumen.sum())} wall={int(wall.sum())} "
              f"meshes={list(meshes)}  {time.time()-t0:.0f}s", flush=True)

    label_config = {str(l): {"name": c["name"], "rgb": c["rgb"],
                             "hex": "#%02x%02x%02x" % tuple(c["rgb"]), "show": True}
                    for l, c in AIRWAY_CFG.items()}
    series = {"name": name, "dataset": "airway", "n_frames": len(frames), "has_ct": False,
              "patient": f"{pid}_HM10395", "study": os.path.basename(study),
              "modality": "4D-CT (respiratory gated)", "label_config": label_config, "frames": frames}
    json.dump(series, open(os.path.join(cdir, "series.json"), "w"))

    idx_path = os.path.join(OUT, "index.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {"series": []}
    idx["series"] = [s for s in idx["series"] if s.get("name") != name] + \
                    [{"name": name, "dataset": "airway", "n_frames": len(frames),
                      "has_ct": False, "patient": f"{pid}_HM10395"}]
    json.dump(idx, open(idx_path, "w"), indent=2)
    print(f"-> wrote mmkg_cache_4d/{name}/series.json ({len(frames)} frames)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="100")
    build(ap.parse_args().patient)
