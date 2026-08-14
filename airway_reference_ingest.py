"""
airway_reference_ingest.py
==========================
Build the INTERACTIVE reference bronchial-tree mesh for the "Whole Airway (CT)" tab,
section 2. Segments the airway tree from a PUBLIC chest CT with TotalSegmentator's
`lung_vessels` task (this version writes `lung_airways.nii.gz`), meshes it, and writes
mmkg_cache_airway/reference_tree.json for the app.

FIXES (2026-07-09):
  * filename: TS `lung_vessels` outputs `lung_airways.nii.gz`, NOT `lung_trachea_bronchia`.
  * meshing is now Open3D-FREE (scipy.ndimage largest-component on the VOLUME, skimage
    marching_cubes, sparse-Laplacian smooth, numpy vertex normals) — the earlier Open3D
    cluster/smooth path segfaulted (exit 139) on Windows.
  * --reuse skips segmentation and meshes the mask already on disk.

HONEST: PUBLIC chest CT, DIFFERENT subject from the patient VR above and from the
endoscopy cohort — anatomical reference only. Metric (mm), real CT segmentation, no
generative infill.

Run (mesh the mask already segmented):  python airway_reference_ingest.py --reuse
Run (segment from scratch, GPU):        python airway_reference_ingest.py --series "<dicom_dir>"
"""
import os, json, base64, argparse
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
TS_OUT = os.path.join(BASE, "analysis_out", "airway_ref", "ts")
AW_NAME = "lung_airways.nii.gz"                          # <-- this TS version's airway output


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def segment(series, ts_out):
    from totalsegmentator.python_api import totalsegmentator
    os.makedirs(ts_out, exist_ok=True)
    print("  TotalSegmentator lung_vessels (GPU) ...", flush=True)
    totalsegmentator(input=series, output=ts_out, task="lung_vessels", quiet=False)
    aw = os.path.join(ts_out, AW_NAME)
    if not os.path.exists(aw):
        raise RuntimeError("airway mask not produced: " + aw)
    return aw


def _largest_components(mask, keep_frac=0.03):
    """Keep the trachea+bronchi tree (largest volume component) + any sizeable branch, drop
    stray vessel-leak specks — done on the VOLUME (stable) not the mesh (Open3D segfault)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(np.ones_like(lab, np.uint8), lab, index=range(1, n + 1))
    big = sizes.max()
    keep = [i + 1 for i, s in enumerate(sizes) if s >= max(50, keep_frac * big)]
    return np.isin(lab, keep)


def _laplacian_smooth(V, F, iters=12, lam=0.5):
    """Row-normalized neighbour averaging (Open3D-free Taubin-lite). Rounds off the
    marching-cubes voxel staircase without collapsing thin branches."""
    from scipy import sparse
    nV = len(V)
    r = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    c = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    A = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(nV, nV)).tocsr()
    A = A + A.T
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1.0
    L = sparse.diags(1.0 / deg) @ A
    for _ in range(iters):
        V = V + lam * (L @ V - V)
    return V


def _vertex_normals(V, F):
    n = np.zeros_like(V)
    t = V[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True); ln[ln == 0] = 1.0
    return (n / ln).astype(np.float32)


def _mip_preview(mask, sp, out_png):
    """3 orthographic max-intensity projections — quick 'is this a real airway tree?' check."""
    import cv2
    views = []
    for ax in (0, 1, 2):
        m = mask.max(axis=ax).astype(np.uint8) * 255
        m = np.rot90(m)
        h = 300; m = cv2.resize(m, (max(1, int(m.shape[1] * h / m.shape[0])), h), interpolation=cv2.INTER_NEAREST)
        views.append(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
    w = sum(v.shape[1] for v in views) + 20
    strip = np.full((300, w, 3), 20, np.uint8); x = 0
    for v in views:
        strip[:, x:x + v.shape[1]] = v; x += v.shape[1] + 10
    cv2.imwrite(out_png, strip)
    print(f"  MIP preview -> {os.path.relpath(out_png, BASE)}", flush=True)


def mesh_airway(aw_nii, preview=True):
    import nibabel as nib
    from skimage import measure
    img = nib.load(aw_nii)
    vol = np.asarray(img.dataobj)
    mask = vol > 0
    sp = np.abs(np.diag(img.affine))[:3]
    print(f"  airway mask: shape {mask.shape}  spacing(mm) {np.round(sp, 2)}  voxels {int(mask.sum())}", flush=True)
    mask = _largest_components(mask)
    print(f"  after largest-component keep: voxels {int(mask.sum())}", flush=True)
    if preview:
        _mip_preview(mask, sp, os.path.join(BASE, "analysis_out", "airway_ref", "airway_mip.png"))
    V, F, _, _ = measure.marching_cubes(mask.astype(np.float32), level=0.5, spacing=tuple(sp))
    print(f"  marching_cubes: {len(V)} verts, {len(F)} faces", flush=True)
    V = _laplacian_smooth(V.astype(np.float64), F).astype(np.float32)
    Nr = _vertex_normals(V, F)
    V = (V - V.mean(0)).astype(np.float32)                # recenter for the viewer
    return V, F.astype(np.int32), Nr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", help="DICOM/NIfTI chest-CT series to segment (omit with --reuse)")
    ap.add_argument("--reuse", action="store_true", help="mesh the mask already in analysis_out/airway_ref/ts")
    ap.add_argument("--source", default="public chest CT · TotalSegmentator airway model")
    a = ap.parse_args()

    if a.reuse:
        aw = os.path.join(TS_OUT, AW_NAME)
        if not os.path.exists(aw):
            raise SystemExit("no mask to reuse: " + aw + "  (run with --series first)")
        print("  reusing existing airway mask:", os.path.relpath(aw, BASE), flush=True)
    else:
        if not a.series:
            raise SystemExit("give --series <dir> to segment, or --reuse to mesh an existing mask")
        aw = segment(a.series, TS_OUT)

    V, F, Nr = mesh_airway(aw)
    ext = [round(float(x), 1) for x in np.ptp(V, 0)]
    print(f"  final mesh: {len(V)} verts, {len(F)} faces, extent(mm) = {ext}", flush=True)

    out = os.path.join(BASE, "mmkg_cache_airway")
    os.makedirs(out, exist_ok=True)
    doc = {
        "source": a.source,
        "label_config": {"1": {"name": "airway (trachea + bronchi)", "rgb": [210, 180, 140],
                               "hex": "#d2b48c", "show": True}},
        "caption": (f"Bronchial tree segmented from a **public** chest CT ({a.source}) — trachea, carina, "
                    f"main + lobar bronchi. Metric: extent ~{ext[0]}×{ext[1]}×{ext[2]} mm. Real CT "
                    f"segmentation (no generative infill). **Different subject** from the patient VR above."),
        "mesh": {"1": {"verts_b64": _b64(V), "faces_b64": _b64(F), "normals_b64": _b64(Nr),
                       "n_verts": int(len(V)), "n_faces": int(len(F))}},
    }
    p = os.path.join(out, "reference_tree.json")
    json.dump(doc, open(p, "w"))
    print(f"-> {os.path.relpath(p, BASE)} ({os.path.getsize(p) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
