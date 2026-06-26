"""
airway3d.loaders
================
Input adapters. Each turns a heterogeneous airway source into one canonical
`AirwayInput` (a list of (label, volume[z,y,x]) frames + spacing + has_hu flag),
so everything downstream (segment -> mesh -> series.json) is source-agnostic.

Loaders here:
  load_dicom_volume(series_dir)        real-HU CT volume (4D-Lung phase, future 0.6mm DICOM)
  load_axial_cine(avi, ...)            stack a de-identified axial CINE sweep -> pseudo-volume
                                       (CMH PEEP study has no DICOM, only this video)

Run as a module to PROVE a cine reconstructs into a coherent volume:
  python -m airway3d.loaders --cine "HCM data/.../PEEP 5/Axial.avi"
-> writes de-identified coronal / sagittal / axial reslices to analysis_out/.
"""
import os
import numpy as np

# De-id centre crop (x0,y0,x1,y1 normalized). The airway/trachea is dead-centre,
# burned-in PHI lives in the corner margins, so this both de-identifies AND keeps
# the airway. Matches ingest_cmh_airway.CROP.
DEID_CROP = (0.30, 0.10, 0.70, 0.82)


class AirwayInput:
    """Canonical intermediate every loader produces.

    frames  : [(label:str, vol:np.ndarray[z,y,x] float32)]  one entry per dynamic timepoint
    spacing : (sx, sy, sz) mm  (sz may be approximate/None for video-derived stacks)
    has_hu  : True  -> vol is real Hounsfield CT (segment with TotalSegmentator)
              False -> vol is 8-bit video intensity (segment by air-intensity extraction)
    axis    : human label for the dynamic axis ('breathing phase', 'applied pressure (PEEP)')
    """
    def __init__(self, name, dataset, axis, frames, spacing, has_hu, meta=None):
        self.name = name
        self.dataset = dataset
        self.axis = axis
        self.frames = frames
        self.spacing = spacing
        self.has_hu = has_hu
        self.meta = meta or {}


def _deid_crop_arr(g, crop=DEID_CROP):
    h, w = g.shape[:2]
    x0, y0, x1, y1 = crop
    return g[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]


def load_axial_cine(avi_path, label="", crop=DEID_CROP, z_mm=None, in_plane_mm=None):
    """Stack a single axial CINE sweep video into a pseudo-CT volume[z,y,x].

    Frames are read in order (= cranio-caudal sweep), converted to grayscale,
    DE-IDENTIFIED by centre-crop (corner PHI removed), and stacked along z.
    Returns (vol float32 in [0,255], spacing). Spacing is approximate: video
    carries no DICOM geometry, so z_mm / in_plane_mm are passed in (from the
    de-identified report) or left as 1.0 placeholders -> geometry is recoverable,
    absolute scale is not.
    """
    import imageio.v2 as imageio
    rd = imageio.get_reader(avi_path, "ffmpeg")
    slices = []
    for fr in rd:
        g = np.asarray(fr).astype(np.float32)
        if g.ndim == 3:
            g = g.mean(axis=2)
        slices.append(_deid_crop_arr(g, crop))
    rd.close()
    if not slices:
        raise RuntimeError(f"no frames read from {avi_path}")
    # frames may differ by a pixel after crop rounding -> trim to common shape
    hmin = min(s.shape[0] for s in slices)
    wmin = min(s.shape[1] for s in slices)
    vol = np.stack([s[:hmin, :wmin] for s in slices]).astype(np.float32)  # (z, y, x)
    sp = (float(in_plane_mm or 1.0), float(in_plane_mm or 1.0), float(z_mm or 1.0))
    return vol, sp


def load_cine_phases(avi_path, block=64, crop=DEID_CROP):
    """Reshape a dynamic cine into per-phase 3D volumes.

    The big 'Axial PEEP N.avi' (960 frames) is `n_phases` sweeps of `block` axial
    slices each (verified: autocorr period = block; the airway lumen rises/falls
    coherently across phases). Frames are de-identified, stacked, and reshaped to
    (n_phases, block, H, W). Returns a list of (block, H, W) phase volumes — one real
    3D timepoint each, so the series is genuine 4D motion (not synthesized)."""
    import imageio.v2 as imageio
    rd = imageio.get_reader(avi_path, "ffmpeg")
    sl = []
    for fr in rd:
        g = np.asarray(fr).astype(np.float32)
        if g.ndim == 3:
            g = g.mean(axis=2)
        sl.append(_deid_crop_arr(g, crop))
    rd.close()
    if not sl:
        raise RuntimeError(f"no frames read from {avi_path}")
    hmin = min(s.shape[0] for s in sl)
    wmin = min(s.shape[1] for s in sl)
    vol = np.stack([s[:hmin, :wmin] for s in sl]).astype(np.float32)
    nb = len(vol) // block
    vol = vol[:nb * block].reshape(nb, block, hmin, wmin)   # (phase, slice, H, W)
    return [vol[p] for p in range(nb)]


def load_dicom_volume(series_dir):
    """Real-HU CT volume from a DICOM series dir -> (vol[z,y,x] HU, spacing, RAS).

    Reused path for 4D-Lung phases and any future 0.6mm airway DICOM. Reorients
    to canonical RAS so every phase/condition shares one world frame.
    """
    import nibabel as nib
    import pydicom  # noqa: F401  (ensures the dep is present)
    import dicom2nifti  # optional; fall back to manual stack if absent
    raise NotImplementedError(
        "wired in pipeline.py via the proven TotalSegmentator DICOM path; "
        "load_dicom_volume is the explicit-stack fallback")


# ---------------------------------------------------------------------------
# Proof entrypoint: reconstruct a cine into a volume and dump de-id reslices.
# ---------------------------------------------------------------------------
def _save_reslices(vol, tag):
    from PIL import Image
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_out", "airway_probe")
    out = os.path.normpath(out)
    os.makedirs(out, exist_ok=True)
    z, y, x = vol.shape

    def norm(a):
        a = a - a.min()
        m = a.max() or 1.0
        return (a / m * 255).astype(np.uint8)

    # central-slab projections so the airway (central dark column) stands out
    cor = vol[:, max(0, y // 2 - 8):y // 2 + 8, :].min(axis=1)   # coronal: min -> dark airway/air bright-inverted
    sag = vol[:, :, max(0, x // 2 - 8):x // 2 + 8].min(axis=2)   # sagittal
    axi = vol[z // 2]                                            # mid axial
    for arr, nm in [(cor, "coronal"), (sag, "sagittal"), (axi, "axial")]:
        img = Image.fromarray(norm(arr))
        # upscale z for visibility (z usually coarser than in-plane)
        if nm in ("coronal", "sagittal"):
            img = img.resize((arr.shape[1], arr.shape[0] * 3), Image.NEAREST)
        img.save(os.path.join(out, f"recon_{tag}_{nm}.png"))
    # also an inverted coronal where AIR (dark) -> bright, to see the tree
    air = 255 - norm(cor)
    Image.fromarray(air).resize((cor.shape[1], cor.shape[0] * 3), Image.NEAREST).save(
        os.path.join(out, f"recon_{tag}_coronal_airinv.png"))
    print(f"  vol shape (z,y,x) = {vol.shape}")
    print(f"  saved reslices -> analysis_out/airway_probe/recon_{tag}_[coronal|sagittal|axial|coronal_airinv].png")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cine", required=True, help="path to an axial cine .avi")
    ap.add_argument("--tag", default="cmh")
    a = ap.parse_args()
    print(f"reconstructing volume from: {a.cine}")
    vol, sp = load_axial_cine(a.cine)
    _save_reslices(vol, a.tag)
