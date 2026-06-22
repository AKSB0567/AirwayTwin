"""
ingest_4d_lung.py
=================
Ingest TCIA **4D-Lung** respiratory-gated 4D-CT into the app's "4D: Temporal 3D"
tab. Each *study* in 4DLUNG/4d_lung/<patient>/<study>/ is one 4D acquisition: a
set of CT series, one per breathing phase (0.0% .. 90.0%, parsed from the
SeriesDescription "..., Gated, X.0%"). We treat the breathing phase as the time
axis -> the lungs visibly inflate/deflate across frames.

The dataset ships **no segmentation masks**, so we segment the lungs per phase by
HU thresholding (air inside the body) + connected components, then split into
right/left lung by the x-midline. We reuse ingest_4d's mesh/volume encoders so
the output series.json is byte-compatible with the 4D viewer.

Output (identical schema to ingest_4d.py):
  mmkg_cache_4d/<name>/series.json   {name, dataset:"lung", n_frames, has_ct,
                                      label_config, frames:[{t,label,labels_present,meshes,volume}]}
  mmkg_cache_4d/index.json           registry (entries tagged dataset:"lung")

Run:
  python ingest_4d_lung.py --patients 5            # first 5 patients, one study each
  python ingest_4d_lung.py --patients 100 101 102  # explicit patient ids
"""
import os, sys, re, json, glob, argparse
import numpy as np
import nibabel as nib  # noqa: F401  (kept for parity / env check)
from scipy import ndimage as ndi

from ingest_4d import extract_meshes, prepare_volume, LABEL_CONFIGS, OUT

BASE = os.path.dirname(os.path.abspath(__file__))
LUNG_ROOT = os.path.join(BASE, "4DLUNG", "4d_lung")
PHASE_RE = re.compile(r"Gated,\s*([0-9]+(?:\.[0-9]+)?)\s*%")


# --------------------------------------------------------------------------- #
# DICOM loading
# --------------------------------------------------------------------------- #
def _phase_of(series_dir):
    """Parse the respiratory phase (%) from any slice's SeriesDescription."""
    import pydicom
    f = glob.glob(os.path.join(series_dir, "*.dcm"))
    if not f:
        return None
    d = pydicom.dcmread(f[0], stop_before_pixels=True)
    m = PHASE_RE.search(getattr(d, "SeriesDescription", "") or "")
    return float(m.group(1)) if m else None


def _load_series(series_dir):
    """Load one CT series dir -> (hu volume [z,y,x], voxel spacing [sz,sy,sx])."""
    import pydicom
    files = glob.glob(os.path.join(series_dir, "*.dcm"))
    slices = [pydicom.dcmread(f) for f in files]
    # sort by through-plane position (ImagePositionPatient z), fall back to InstanceNumber
    def _z(s):
        ipp = getattr(s, "ImagePositionPatient", None)
        return float(ipp[2]) if ipp else float(getattr(s, "InstanceNumber", 0))
    slices.sort(key=_z)
    arr = np.stack([s.pixel_array.astype(np.float32) for s in slices], axis=0)  # [z,y,x]
    s0 = slices[0]
    slope = float(getattr(s0, "RescaleSlope", 1.0))
    inter = float(getattr(s0, "RescaleIntercept", 0.0))
    hu = arr * slope + inter
    px = [float(v) for v in getattr(s0, "PixelSpacing", [1.0, 1.0])]  # [row(y), col(x)]
    zs = sorted(_z(s) for s in slices)
    dz = float(np.median(np.diff(zs))) if len(zs) > 1 else float(getattr(s0, "SliceThickness", 1.0))
    voxel = [abs(dz) or 1.0, px[0], px[1]]  # [z, y, x]
    return hu, voxel


# --------------------------------------------------------------------------- #
# Lung segmentation (HU threshold + connected components, no masks shipped)
# --------------------------------------------------------------------------- #
def _keep_largest(mask):
    lbl, n = ndi.label(mask)
    if n == 0:
        return mask
    sz = np.array([(lbl == i).sum() for i in range(1, n + 1)])
    return lbl == (sz.argmax() + 1)


def segment_lungs(hu, air_thresh=-320.0):
    """Return uint8 label vol: 1 = right lung, 2 = left lung.

    Standard HU lung recipe (the dataset ships no masks): build a body mask, fill
    its silhouette slice-by-slice so the lungs (holes in the body cross-section)
    become solid, then recover the internal air as everything filled-but-not-tissue.
    Border-air removal alone fails here because the lungs connect to outside air
    through the open trachea at the cranial slice.

    L/R is assigned from the two lung components' centroids along the column axis.
    Valid for the dataset's HFS standard-axial geometry (IOP=[1,0,0,0,1,0]): higher
    column index = patient-left, so the smaller-x component is the right lung.
    """
    tissue = hu > air_thresh
    # Solid body silhouette, per axial slice: CLOSE the body wall first (low-dose 4D-CT
    # is noisy, so the chest wall has sub-threshold pinholes that otherwise let the lung
    # air leak out to the exterior and get cleared — this caused whole bands of slices to
    # drop out, i.e. horizontal gaps across the rendered lungs). Then take the largest
    # 2D component and fill it. Lungs = air trapped inside that silhouette. Per-slice (not
    # 3D) because the lung only connects to outside air through the open trachea in 3D.
    body_filled = np.zeros(hu.shape, bool)
    for z in range(hu.shape[0]):
        t = ndi.binary_closing(tissue[z], structure=np.ones((3, 3)), iterations=3)
        body_filled[z] = ndi.binary_fill_holes(_keep_largest(t))
    internal_air = body_filled & (hu < air_thresh)
    internal_air = ndi.binary_opening(internal_air, iterations=1)  # drop wall-closing speckle

    # Keep ALL components that are a meaningful fraction of the biggest (the two lungs are
    # often joined via the trachea into one component; keeping by size, not "top-2",
    # captures the whole lung field even when vessels split it).
    lbl, n = ndi.label(internal_air)
    if n == 0:
        return np.zeros(hu.shape, np.uint8)
    sizes = np.array([(lbl == i).sum() for i in range(1, n + 1)])
    keep = [i + 1 for i in range(n) if sizes[i] >= 0.05 * sizes.max()]
    lungs = np.isin(lbl, keep)
    lungs = ndi.binary_closing(lungs, iterations=1)
    lungs = ndi.binary_fill_holes(lungs)

    # Split L/R at the BODY's column-centroid (the mediastinum) — a geometric,
    # frame-stable midline, so the two labels never swap sides between phases.
    bx = np.where(body_filled)[2]
    mid = int(round(bx.mean())) if bx.size else hu.shape[2] // 2
    xidx = np.arange(hu.shape[2])[None, None, :]
    seg = np.zeros(hu.shape, np.uint8)
    seg[lungs & (xidx < mid)] = 1   # lower column index = patient right (HFS axial)
    seg[lungs & (xidx >= mid)] = 2  # higher column index = patient left
    return seg


# --------------------------------------------------------------------------- #
# Study selection
# --------------------------------------------------------------------------- #
def find_phase_study(patient_dir):
    """Pick the first study under a patient that is a clean 4D phase set.

    Returns (study_dir, [(phase%, series_dir), ...] sorted by phase) or None.
    A clean set = >=6 phase-tagged series whose slice counts agree.
    """
    for study in sorted(glob.glob(os.path.join(patient_dir, "*"))):
        if not os.path.isdir(study):
            continue
        phased = []
        for ser in sorted(glob.glob(os.path.join(study, "*"))):
            if not os.path.isdir(ser):
                continue
            ph = _phase_of(ser)
            if ph is None:
                continue
            nsl = len(glob.glob(os.path.join(ser, "*.dcm")))
            phased.append((ph, ser, nsl))
        if len(phased) < 6:
            continue
        # majority slice count -> drop oddball series (avg/MIP differ)
        counts = [p[2] for p in phased]
        mode = max(set(counts), key=counts.count)
        clean = [(ph, ser) for (ph, ser, nsl) in phased if nsl == mode]
        clean.sort(key=lambda x: x[0])
        if len(clean) >= 6:
            return study, clean
    return None


# --------------------------------------------------------------------------- #
def build_case(patient_id, cap=128, seg_cap=160):
    patient_dir = os.path.join(LUNG_ROOT, f"{patient_id}_HM10395")
    if not os.path.isdir(patient_dir):
        print(f"  ! {patient_id}: no folder {patient_dir}")
        return None
    found = find_phase_study(patient_dir)
    if not found:
        print(f"  ! {patient_id}: no clean 4D phase study found")
        return None
    study, phases = found
    cfg = LABEL_CONFIGS["lung"]
    name = f"lung_{patient_id}"
    print(f"  {patient_id}: study {os.path.basename(study)} -> {len(phases)} phases "
          f"({phases[0][0]:.0f}%..{phases[-1][0]:.0f}%)")

    frames = []
    for t, (ph, ser) in enumerate(phases):
        hu, voxel = _load_series(ser)
        # downsample for segmentation/meshing speed (lungs are large -> robust at low res)
        s = np.array(hu.shape)
        f = np.minimum(seg_cap / s, 1.0)
        if (f < 1.0).any():
            hu_s = ndi.zoom(hu, f, order=1)
            voxel_s = [voxel[i] / f[i] for i in range(3)]
        else:
            hu_s, voxel_s = hu, voxel
        seg = segment_lungs(hu_s)
        present = [l for l in cfg if int((seg == l).sum()) > 0]
        meshes = extract_meshes(seg, voxel_s, present)
        vol = prepare_volume(hu_s, seg, voxel_s, cap)
        frames.append({"t": t, "label": f"{ph:.0f}%", "labels_present": present,
                       "meshes": meshes, "volume": vol})
        print(f"    [{t+1}/{len(phases)}] phase {ph:>4.0f}%  labels={present}  "
              f"vol={vol['sx']}x{vol['sy']}x{vol['sz']}")

    label_config = {str(l): {"name": c["name"], "rgb": c["rgb"],
                             "hex": "#%02x%02x%02x" % tuple(c["rgb"]), "show": True}
                    for l, c in cfg.items()}
    series = {"name": name, "dataset": "lung", "n_frames": len(frames),
              "has_ct": True, "patient": f"{patient_id}_HM10395",
              "study": os.path.basename(study), "modality": "4D-CT (respiratory gated)",
              "label_config": label_config, "frames": frames}
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    with open(os.path.join(OUT, name, "series.json"), "w") as fp:
        json.dump(series, fp)
    print(f"    -> wrote mmkg_cache_4d/{name}/series.json ({len(frames)} frames)")
    return {"name": name, "dataset": "lung", "n_frames": len(frames), "has_ct": True,
            "patient": f"{patient_id}_HM10395"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="+", default=["5"],
                    help="count (e.g. 5 = first 5 patients) or explicit ids (100 101 ...)")
    ap.add_argument("--cap", type=int, default=128)
    a = ap.parse_args()

    all_pat = sorted(int(os.path.basename(d).split("_")[0])
                     for d in glob.glob(os.path.join(LUNG_ROOT, "*_HM10395"))
                     if os.path.isdir(d))
    if len(a.patients) == 1 and a.patients[0].isdigit() and int(a.patients[0]) <= 50:
        targets = all_pat[:int(a.patients[0])]
    else:
        targets = [int(p) for p in a.patients]
    print(f"4D-Lung ingest -> patients {targets}")

    entries = []
    for pid in targets:
        e = build_case(pid, cap=a.cap)
        if e:
            entries.append(e)

    # merge into registry, replacing same-named lung entries
    idx_path = os.path.join(OUT, "index.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {"series": []}
    names = {e["name"] for e in entries}
    idx["series"] = [s for s in idx["series"] if s.get("name") not in names] + entries
    with open(idx_path, "w") as fp:
        json.dump(idx, fp, indent=2)
    print(f"\nDone: {len(entries)} lung series in mmkg_cache_4d/ (index.json updated)")


if __name__ == "__main__":
    main()
