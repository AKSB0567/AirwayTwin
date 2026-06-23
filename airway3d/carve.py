"""
airway3d.carve
==============
Reconstruct the 3D airway TREE by SHAPE-FROM-SILHOUETTE (space carving) of the
workstation's VR-render rotation frames. Those frames already show the real
segmented tree (trachea + carina + mainstems + lobar branches) rotating about a
vertical axis; each frame is a silhouette at a known angle. Back-project every
silhouette into a voxel grid and intersect -> the visual hull = a 3D object that
matches the video, branches and all. Far better than segmenting the 8-bit axial
cine (which only ever yielded a trachea cast).

The de-identified tan-on-black frames live in mmkg_cache_4d/cmh_airway/peep<N>/rot_*.jpg.

Debug: python -m airway3d.carve 5
"""
import os, glob
import numpy as np
from scipy import ndimage as ndi
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BASE, "mmkg_cache_4d", "cmh_airway")


def load_silhouettes(peep, scale=0.5, thr=42):
    """rot_*.jpg -> list of bool silhouettes (airway tan-on-black, markers removed)."""
    fs = sorted(glob.glob(os.path.join(CACHE, f"peep{peep}", "rot_*.jpg")),
                key=lambda p: int("".join(c for c in os.path.basename(p) if c.isdigit())))
    masks = []
    for f in fs:
        im = Image.open(f).convert("RGB")
        if scale != 1.0:
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
        a = np.asarray(im).astype(np.float32)
        m = a.max(axis=2) > thr                       # non-black = airway (+ R/L markers)
        lab, n = ndi.label(m)
        if n == 0:
            masks.append(m); continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        m = lab == int(np.argmax(sizes))              # keep largest component = the tree
        m = ndi.binary_fill_holes(m)
        masks.append(m)
    return masks


def _rotation_axis_x(masks):
    """The turntable axis = x of the trachea trunk (top of the tree), which barely
    moves as the tree spins. Median of each frame's top-region centroid x."""
    cxs = []
    for m in masks:
        ys, xs = np.where(m)
        ytop = ys.min() + 0.25 * (ys.max() - ys.min())
        sel = ys <= ytop
        if sel.any():
            cxs.append(xs[sel].mean())
    return float(np.median(cxs))


def space_carve(masks, grid_cap=190, ang_start=0.0, ang_span=2 * np.pi, flip=False, max_miss=2):
    """Back-project silhouettes -> occupancy occ[ix, iy, iz] by majority vote.

    Rotation is about the vertical (image-y) axis at the trachea trunk; ix = image-x
    at angle 0, iz = depth, iy = image-y (down). A voxel is kept if it lands inside
    the silhouette in >= N-`max_miss` frames (tolerant intersection — a strict AND
    collapses thin branches when a few frame angles are slightly off)."""
    N = len(masks)
    H, W = masks[0].shape
    union = np.zeros((H, W), bool)
    for m in masks:
        union |= m
    ys, xs = np.where(union)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    axis_x = _rotation_axis_x(masks)
    Rmax = max(axis_x - x0, x1 - axis_x) + 3
    G = min(grid_cap, int(2 * Rmax) + 1)
    GY = y1 - y0 + 1
    cv = (np.arange(G) - (G - 1) / 2.0) * (2 * Rmax / (G - 1))     # physical x/z offsets (px)
    XX, ZZ = np.meshgrid(cv, cv, indexing="ij")                   # (G,G) for (ix, iz)
    count = np.zeros((G, GY, G), np.int16)                        # votes per voxel
    for k, m in enumerate(masks):
        th = ang_start + (ang_span * k / N) * (-1 if flip else 1)
        u = np.round(axis_x + XX * np.cos(th) + ZZ * np.sin(th)).astype(int)   # (G,G)
        ok = (u >= 0) & (u < W)
        uu = np.clip(u, 0, W - 1)
        for iy in range(GY):
            count[:, iy, :] += (m[y0 + iy][uu] & ok)
    occ = count >= (N - max_miss)
    return occ, {"axis_x": round(axis_x, 1), "y0": y0, "G": G, "GY": GY, "Rmax": round(Rmax, 1)}


def reproject(occ, meta, masks, ang_start, ang_span, flip):
    """Re-project the hull to each frame; return mean IoU vs the silhouettes."""
    G, GY, _ = occ.shape
    axis_x, y0, Rmax = meta["axis_x"], meta["y0"], meta["Rmax"]
    H, W = masks[0].shape
    cv = (np.arange(G) - (G - 1) / 2.0) * (2 * Rmax / (G - 1))
    XX, ZZ = np.meshgrid(cv, cv, indexing="ij")
    N = len(masks)
    ious = []
    for k, m in enumerate(masks):
        th = ang_start + (ang_span * k / N) * (-1 if flip else 1)
        u = np.clip(np.round(axis_x + XX * np.cos(th) + ZZ * np.sin(th)).astype(int), 0, W - 1)
        pred = np.zeros((H, W), bool)
        for iy in range(GY):
            layer = occ[:, iy, :]
            if layer.any():
                pred[y0 + iy, u[layer]] = True
        inter = (pred & m).sum()
        uni = (pred | m).sum()
        ious.append(inter / uni if uni else 0.0)
    return float(np.mean(ious))


def best_rotation(masks, spans=None, grid_cap=90, max_miss=2):
    """Search angular sweep (and direction) for the carve that re-projects best."""
    if spans is None:
        spans = np.linspace(0.6, 4.0, 18) * np.pi
    best = None
    for flip in (False, True):
        for span in spans:
            occ, meta = space_carve(masks, grid_cap=grid_cap, ang_span=span, flip=flip, max_miss=max_miss)
            if occ.sum() < 30:
                continue
            iou = reproject(occ, meta, masks, 0.0, span, flip)
            if best is None or iou > best[0]:
                best = (iou, span, flip)
    return best   # (iou, ang_span, flip)


def carve_peep(peep, **kw):
    masks = load_silhouettes(peep)
    return space_carve(masks, **kw)


# ---- debug: carve + marching cubes + multi-view preview --------------------
if __name__ == "__main__":
    import sys
    import pyvista as pv
    pv.OFF_SCREEN = True
    peep = sys.argv[1] if len(sys.argv) > 1 else "5"
    masks = load_silhouettes(peep)
    print(f"PEEP {peep}: {len(masks)} silhouettes, size {masks[0].shape}, "
          f"fill {[int(m.sum()) for m in masks][:4]}...")
    occ, meta = space_carve(masks)
    print(f"occ {occ.shape}  voxels={int(occ.sum())} ({occ.mean()*100:.1f}%)  meta={meta}")
    grid2 = pv.ImageData(dimensions=np.array(occ.shape) + 1)
    grid2.point_data["l"] = np.pad(occ.astype(np.float32), ((0, 1),) * 3).flatten(order="F")
    surf = grid2.contour([0.5], scalars="l").triangulate().smooth(n_iter=40).decimate(0.6)
    out = os.path.join(BASE, "analysis_out", "airway_probe")
    os.makedirs(out, exist_ok=True)
    pl = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(1200, 460), border=False)
    for i, (vec, up, name) in enumerate([([0, -1, 0.15], [0, 0, -1], "front"),
                                          ([1, -0.2, 0.2], [0, 0, -1], "oblique"),
                                          ([0, -0.2, 1], [0, 0, -1], "side")]):
        pl.subplot(0, i)
        pl.add_mesh(surf, color="#cdaf87", smooth_shading=True)
        pl.add_text(name, position="upper_edge", font_size=12, color="white")
        pl.set_background("#0a0e1a")
        pl.camera_position = [(vec[0]*500, vec[1]*500, vec[2]*500), (0, 0, 0), up]
        pl.reset_camera()
    pl.screenshot(os.path.join(out, f"carve_peep{peep}.png"))
    print(f"-> analysis_out/airway_probe/carve_peep{peep}.png")
