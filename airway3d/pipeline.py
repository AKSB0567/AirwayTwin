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


def _slice_components(sl_air, cap):
    """air components in one axial slice, dropping lung-sized blobs (>= cap)."""
    lab, n = ndi.label(sl_air)
    res = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        a = len(xs)
        if a < cap:
            res.append((a, ys.mean(), xs.mean()))
    return res


def _track_centerlines(air, cap, jr2, cy, cx, seed_band, gap, max_tracks=2):
    """Track the central airway down the slices as a set of CENTERLINES.

    Each track accumulates (z, y, x, r) points (r = equivalent radius sqrt(area/pi)).
    Coasting: a track survives up to `gap` missing slices (collapsed lumen) without
    dying, so the centerline bridges the gap by interpolation later. One carina split
    spawns a 2nd track (L/R mainstem). Returns [polyline, ...]; polyline=[(z,y,x,r)]."""
    Z = air.shape[0]
    tracks = []
    z0 = None
    for z in range(int(seed_band[0] * Z), int(seed_band[1] * Z)):
        cand = [c for c in _slice_components(air[z], cap)
                if (c[1] - cy) ** 2 + (c[2] - cx) ** 2 < (0.28 * air.shape[2]) ** 2]
        if cand:
            a, yy, xx = min(cand, key=lambda c: (c[1] - cy) ** 2 + (c[2] - cx) ** 2)
            tracks = [{"pts": [(z, yy, xx, np.sqrt(a / np.pi))], "last": (yy, xx), "miss": 0, "alive": True}]
            z0 = z
            break
    if z0 is None:
        return []

    for z in range(z0 + 1, Z):
        cs = _slice_components(air[z], cap)
        used = set()
        for tr in tracks:
            if not tr["alive"]:
                continue
            ty, tx = tr["last"]
            best = None
            for j, (a, yy, xx) in enumerate(cs):
                if j in used:
                    continue
                d2 = (yy - ty) ** 2 + (xx - tx) ** 2
                if d2 < jr2 and (best is None or d2 < best[0]):
                    best = (d2, j, a, yy, xx)
            if best is not None:
                _, j, a, yy, xx = best
                used.add(j)
                tr["pts"].append((z, yy, xx, np.sqrt(a / np.pi)))
                tr["last"] = (yy, xx)
                tr["miss"] = 0
            else:
                tr["miss"] += 1
                if tr["miss"] > gap:
                    tr["alive"] = False
        # carina split: ONLY in the lower-trachea carina zone, only once (single track),
        # when the trachea has genuinely divided -> a 2nd component appears near the track.
        # Gating by z avoids spuriously splitting onto the oesophagus near the apex.
        # Disabled by default (max_tracks=1): the mainstem bronchi are not resolved in this
        # 8-bit lung-windowed video, so the split only adds thin/blobby stubs — a clean
        # trachea cast is the honest best from this source.
        if (len(tracks) < max_tracks and len(tracks) == 1 and tracks[0]["alive"]
                and int(0.50 * Z) < z < int(0.90 * Z)):
            ty, tx = tracks[0]["last"]
            for j, (a, yy, xx) in enumerate(cs):
                if j in used:
                    continue
                if (yy - ty) ** 2 + (xx - tx) ** 2 < jr2:
                    tracks.append({"pts": [(z, yy, xx, np.sqrt(a / np.pi))],
                                   "last": (yy, xx), "miss": 0, "alive": True})
                    used.add(j)
                    break
        if not any(t["alive"] for t in tracks):
            break
    return [t["pts"] for t in tracks if len(t["pts"]) >= 3]


def _draw_tube(shape, polylines, rscale=1.0, rmin=1.6, smooth_sigma=1.7):
    """Rasterize each centerline as a smooth swept tube and union them.

    The centroid + radius are interpolated to every integer z (bridging collapsed-
    lumen gaps), then HEAVILY smoothed along z — the raw track wobbles side-to-side
    and the radius jitters per slice, which renders as a lumpy worm; strong centerline
    smoothing gives a straight trachea and strong radius smoothing keeps the real
    caliber TREND (the collapse) without the noise. Discs are then 3-D Gaussian-fused
    into one continuous rounded tube. `rmin` keeps collapsed segments thin, not absent."""
    Z, Y, X = shape
    yy, xx = np.mgrid[0:Y, 0:X]
    acc = np.zeros(shape, np.float32)
    for pl in polylines:
        pl = sorted(pl)
        if len(pl) < 3:
            continue
        zs = np.array([p[0] for p in pl], float)
        ys = np.array([p[1] for p in pl], float)
        xt = np.array([p[2] for p in pl], float)
        rs = np.array([p[3] for p in pl], float)
        zr = np.arange(int(zs.min()), int(zs.max()) + 1)
        # straight trachea: strong centerline smoothing; smooth caliber but keep the trend
        cyz = ndi.gaussian_filter1d(np.interp(zr, zs, ys), 3.5, mode="nearest")
        cxz = ndi.gaussian_filter1d(np.interp(zr, zs, xt), 3.5, mode="nearest")
        rz = ndi.gaussian_filter1d(np.interp(zr, zs, rs), 3.0, mode="nearest")
        for k, z in enumerate(zr):
            r = max(rmin, rz[k] * rscale)
            acc[z][(yy - cyz[k]) ** 2 + (xx - cxz[k]) ** 2 <= r * r] = 1.0
    acc = ndi.gaussian_filter(acc, smooth_sigma)
    mask = acc > 0.42
    lab, n = ndi.label(mask)
    if n > 1:
        mask = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    return mask


def segment_airway_video(vol, air_pct=6.0, area_cap=0.030, jump=0.16, gap=8,
                         seed_band=(0.03, 0.60), rscale=1.0, rmin=1.6, smooth_sigma=1.7,
                         max_tracks=1):
    """Central airway (trachea + main bronchi) as a CLEAN, CONNECTED, SMOOTH tube.

    A global region-grow leaks (lung parenchyma == airway lumen darkness, connected),
    and the raw per-slice masks fragment (this is a MALACIA case — the lumen collapses
    to ~0 at some levels). So we instead (1) TRACK the airway centerline + radius down
    the slices, coasting across collapsed gaps, then (2) reconstruct a single smooth
    swept TUBE from the centerline (gaps interpolated). The result is one continuous
    airway, not disconnected blobs. No HU + 8-bit video => geometry only, not caliber.
    """
    v, body = _prep(vol)
    thr = np.percentile(v[body], air_pct)
    air = (v < thr) & body
    Z, Y, X = vol.shape
    cap = area_cap * Y * X
    jr2 = (jump * X) ** 2
    cy, cx = 0.45 * Y, 0.50 * X
    polylines = _track_centerlines(air, cap, jr2, cy, cx, seed_band, gap, max_tracks=max_tracks)
    if not polylines:
        return np.zeros(vol.shape, bool)
    return _draw_tube(vol.shape, polylines, rscale=rscale, rmin=rmin, smooth_sigma=smooth_sigma)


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
