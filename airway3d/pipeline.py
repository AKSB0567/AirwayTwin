"""
airway3d.pipeline
=================
Segment + mesh the canonical volume, source-agnostic. Backend is chosen from
the input:
  has_hu=True  (DICOM CT)   -> TotalSegmentator lung_vessels (clean DL tree)
  has_hu=False (8-bit video) -> central-airway extraction by air-intensity
                                region-grow (trachea + mainstem bronchi — the
                                clinically measured segments; no HU, so geometry
                                is recoverable but absolute caliber is not).

Both paths yield {1: lumen, 2: wall} masks -> extract_meshes -> the same
series.json schema as ingest_4d_airway (one viewer plays every source).

Debug: python -m airway3d.pipeline --cine "<...>/PEEP 5/Axial.avi" --tag peep5
-> saves an airway-mask MIP overlay so the segmentation can be eyeballed before meshing.
"""
import os
import numpy as np
from scipy import ndimage as ndi

from .loaders import load_axial_cine


def _prep(vol):
    """de-flicker (equalize per-slice mean) + smooth + solid body mask."""
    v = vol.astype(np.float32)
    v = v - v.mean(axis=(1, 2), keepdims=True) + v.mean()
    v = ndi.gaussian_filter(v, sigma=(0.6, 0.8, 0.8))
    body = ndi.binary_fill_holes(v > np.percentile(v, 35))
    lab, n = ndi.label(body)
    if n > 1:
        body = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    return v, body


def segment_airway_video(vol, air_pct=6.0, area_cap=0.030, jump=0.16, gap=7,
                         seed_band=(0.03, 0.55), max_comps=2):
    """Central airway (trachea + main bronchi) by PER-SLICE TRACKING with gap-coasting.

    A global region-grow leaks (lung parenchyma == airway lumen darkness, and the
    two are connected), so instead we track the small central air blob down through
    axial slices, area-capped so it can't balloon into a lung. Because this is a
    MALACIA patient the lumen can collapse to ~0 at some levels, so the track
    COASTS across up to `gap` empty slices (keeps the last centroid, lays no voxels)
    and resumes when the lumen reopens — otherwise the trachea is lost at the first
    collapsed level.

      - threshold the darkest `air_pct`% inside the body = air
      - seed: scan the cranial `seed_band` for the most central small (<cap) air blob
      - descend: keep the <=`max_comps` components within a `jump` radius and < cap
        (>=2 lets the carina split into L/R mainstem); coast across <= `gap` misses
    Returns bool lumen mask. No HU + 8-bit video => geometry only, not true caliber.
    """
    v, body = _prep(vol)
    thr = np.percentile(v[body], air_pct)
    air = (v < thr) & body
    Z, Y, X = vol.shape
    cap = area_cap * Y * X
    jr2 = (jump * X) ** 2
    cy, cx = 0.45 * Y, 0.50 * X
    out = np.zeros(vol.shape, bool)

    def comps(z):
        lab, n = ndi.label(air[z])
        res = []
        for i in range(1, n + 1):
            ys, xs = np.where(lab == i)
            res.append((len(xs), ys.mean(), xs.mean(), lab == i))
        return [c for c in res if c[0] < cap]   # drop lung-sized blobs

    # 1) seed: most central small air blob in the cranial band
    z0, tracks = None, []
    for z in range(int(seed_band[0] * Z), int(seed_band[1] * Z)):
        cand = [c for c in comps(z) if (c[1] - cy) ** 2 + (c[2] - cx) ** 2 < (0.28 * X) ** 2]
        if cand:
            area, yy, xx, m = min(cand, key=lambda c: (c[1] - cy) ** 2 + (c[2] - cx) ** 2)
            out[z] |= m; tracks = [(yy, xx)]; z0 = z; break
    if z0 is None:
        return out

    # 2) descend with gap-coasting
    misses = 0
    for z in range(z0 + 1, Z):
        cs = comps(z)
        new, used, hit = [], set(), False
        for (ty, tx) in tracks:
            best = None
            for j, (area, yy, xx, m) in enumerate(cs):
                if j in used:
                    continue
                d2 = (yy - ty) ** 2 + (xx - tx) ** 2
                if d2 < jr2 and (best is None or d2 < best[0]):
                    best = (d2, j, yy, xx, m)
            if best is not None:
                _, j, yy, xx, m = best; used.add(j)
                out[z] |= m; new.append((yy, xx)); hit = True
            else:
                new.append((ty, tx))            # coast: keep centroid, lay no voxels
        # one-time carina split: a single track may adopt a 2nd nearby component
        if len([t for t in tracks]) == 1 and max_comps > 1:
            ty, tx = new[0]
            for j, (area, yy, xx, m) in enumerate(cs):
                if j in used:
                    continue
                if (yy - ty) ** 2 + (xx - tx) ** 2 < jr2:
                    out[z] |= m; new.append((yy, xx)); break
        tracks = new
        misses = 0 if hit else misses + 1
        if misses > gap:
            break
    out = ndi.binary_closing(out, iterations=1)
    return out


def lumen_wall_masks(airway):
    """lumen (1) + a thin surrounding wall (2) by dilation, for the two-surface viewer."""
    wall = ndi.binary_dilation(airway, iterations=2) & ~airway
    seg = np.zeros(airway.shape, np.uint8)
    seg[wall] = 2
    seg[airway] = 1
    return seg


# ---- debug: dump an airway-mask MIP overlay -------------------------------
def _save_mask_mip(vol, airway, tag):
    from PIL import Image
    out = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "analysis_out", "airway_probe"))
    os.makedirs(out, exist_ok=True)

    def norm(a):
        a = a - a.min(); return (a / (a.max() or 1) * 255).astype(np.uint8)

    for axis, nm in [(1, "coronal"), (2, "sagittal")]:
        bg = norm(vol.min(axis=axis))                 # min-intensity backdrop
        mk = (airway.max(axis=axis) * 255).astype(np.uint8)
        rgb = np.stack([np.maximum(bg, mk), bg, bg], axis=-1)   # airway -> red
        img = Image.fromarray(rgb)
        if nm in ("coronal", "sagittal"):
            img = img.resize((rgb.shape[1], rgb.shape[0] * 3), Image.NEAREST)
        img.save(os.path.join(out, f"airwaymask_{tag}_{nm}.png"))
    print(f"  airway voxels = {int(airway.sum())}  ({airway.sum()/airway.size*100:.2f}% of volume)")
    print(f"  saved mask MIP -> analysis_out/airway_probe/airwaymask_{tag}_[coronal|sagittal].png")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cine", required=True)
    ap.add_argument("--tag", default="cmh")
    ap.add_argument("--air-pct", type=float, default=5.0)
    ap.add_argument("--area-cap", type=float, default=0.030)
    a = ap.parse_args()
    print(f"segmenting airway from: {a.cine}")
    vol, sp = load_axial_cine(a.cine)
    aw = segment_airway_video(vol, air_pct=a.air_pct, area_cap=a.area_cap)
    _save_mask_mip(vol, aw, a.tag)
