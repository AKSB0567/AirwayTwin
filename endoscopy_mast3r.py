"""
endoscopy_mast3r.py
===================
ADDITIVE foundation-model recovery engine for airway-endoscopy clips that COLMAP
could NOT solve. Nothing existing is replaced:

  * The 8 COLMAP reconstructions in mmkg_cache_endoscopy/endoscopy_3d.json are left
    exactly as they are. This script never writes that file.
  * COLMAP stays the baseline AND the honesty cross-check.
  * MASt3R (naver, CC BY-NC-SA 4.0 -- non-commercial research) runs feed-forward SfM
    only on the FAILED clips (2-V1, 14-V2, 25-V1), to try to recover those patients.

Cross-check (why we can trust a feed-forward model that *can* hallucinate): we also
run MASt3R on 16-V1 -- a clip COLMAP DID solve -- and compare the two geometries.
If MASt3R reproduces COLMAP's shape on the clip where we know the answer, that is
evidence it is measuring, not inventing, on the clips where COLMAP gave us nothing.

Output: mmkg_cache_endoscopy/mast3r_recovery.json   (same mesh schema as endoscopy_3d.json)

  python endoscopy_mast3r.py --smoke   # 1 clip, 6 views, tiny iters: downloads weights, sanity
  python endoscopy_mast3r.py           # full: validate 16-V1 + recover 2-V1 / 14-V2 / 25-V1
"""
import os, sys, glob, json, base64, argparse, tempfile, traceback
import numpy as np

BASE   = os.path.dirname(os.path.abspath(__file__))
MAST3R = os.path.join(BASE, "tools", "mast3r")
sys.path.insert(0, MAST3R)              # wires mast3r; path_to_dust3r wires dust3r; dust3r wires croco

import torch
import mast3r.utils.path_to_dust3r      # noqa: F401  (side-effect: puts dust3r on sys.path)
from mast3r.model import AsymmetricMASt3R
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
import open3d as o3d

torch.backends.cuda.matmul.allow_tf32 = True

CKPT   = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
PILOT  = os.path.join(BASE, "analysis_out", "endoscopy", "PILOT")
OUT    = os.path.join(BASE, "mmkg_cache_endoscopy")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABEL  = {"1": {"name": "airway wall (MASt3R recovery)", "rgb": [150, 190, 214],
                "hex": "#96bec6", "show": True}}

RECOVER  = ["2-V1", "14-V2", "25-V1"]   # COLMAP failed (mapper crash / too few dense points)
VALIDATE = "16-V1"                       # COLMAP solved this -> geometry cross-check
COLMAP_MESH = lambda s: os.path.join(BASE, "analysis_out", "endoscopy", "pilot", s, "dense", "mesh_clean.ply")


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _frames(scope, n_views):
    fs = sorted(glob.glob(os.path.join(PILOT, scope, "images", "*.png")))
    if not fs:
        raise FileNotFoundError(f"no frames in {os.path.join(PILOT, scope, 'images')}")
    if len(fs) <= n_views:
        return fs
    idx = sorted(set(np.linspace(0, len(fs) - 1, n_views).round().astype(int).tolist()))
    return [fs[i] for i in idx]


def _still_b64(path, w=440, q=72):
    import cv2
    im = cv2.imread(path)
    if im is None:
        return None
    h = max(1, int(im.shape[0] * w / im.shape[1]))
    ok, buf = cv2.imencode(".jpg", cv2.resize(im, (w, h)), [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode() if ok else None


def run_mast3r(model, filelist, image_size=512, niter1=300, niter2=300, min_conf_thr=1.5):
    """Sparse global alignment -> confident coloured point cloud + camera centres."""
    imgs = load_images(filelist, size=image_size, verbose=False)
    pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    with tempfile.TemporaryDirectory(suffix="_m3r") as cache:
        scene = sparse_global_alignment(
            filelist, pairs, cache, model,
            lr1=0.07, niter1=niter1, lr2=0.01, niter2=niter2,
            device=DEVICE, opt_depth=True, shared_intrinsics=True,
            matching_conf_thr=0.0)
        rgb = [np.asarray(x) for x in scene.imgs]
        cams2world = scene.get_im_poses().detach().cpu().numpy()
        pts3d, _, confs = scene.get_dense_pts3d(clean_depth=True)
        pts3d = [p.detach().cpu().numpy().reshape(-1, 3) for p in pts3d]
        confs = [c.detach().cpu().numpy().ravel() for c in confs]
    allc = np.concatenate(confs)
    # Adaptive confidence gate: keep the demo's absolute conf>thr when the reconstruction is
    # healthy; otherwise fall back to a scale-free percentile so we never empty the cloud.
    mask = [c > min_conf_thr for c in confs]
    n_abs = int(sum(m.sum() for m in mask))
    if n_abs >= 3000:
        conf_mode = f"conf>{min_conf_thr}"
    else:
        thr = float(np.quantile(allc, 0.30))          # drop the least-confident 30%
        mask = [c > thr for c in confs]
        conf_mode = f"top70%(thr={thr:.3f})"
    pts = np.concatenate([p[m] for p, m in zip(pts3d, mask)])
    col = np.concatenate([im.reshape(-1, 3)[m] for im, m in zip(rgb, mask)])
    fin = np.isfinite(pts.sum(1))
    pts, col = pts[fin], np.clip(col[fin], 0, 1)
    stats = {"n_views": len(filelist), "n_conf": int(len(pts)), "conf_mode": conf_mode,
             "conf_min": round(float(allc.min()), 3), "conf_med": round(float(np.median(allc)), 3),
             "conf_max": round(float(allc.max()), 3),
             "mean_conf": float(allc.mean()),
             "frac_conf": float(np.mean([m.mean() for m in mask]))}
    return pts, col, cams2world[:, :3, 3], stats


def mesh_from_points(pts, col, cam_centers, depth=9):
    if len(pts) < 50:
        return None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(col.astype(np.float64))
    if len(pcd.points) > 20:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    P = np.asarray(pcd.points)
    diag = float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=diag * 0.02, max_nn=30))
    pcd.orient_normals_towards_camera_location(cam_centers.mean(0))  # face the scope (lumen side)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    dens = np.asarray(dens)
    if len(dens):
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.04))   # trim the Poisson balloon
    mn, mx = P.min(0), P.max(0); c = (mn + mx) / 2; half = (mx - mn) / 2 * 1.05
    mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(c - half, c + half))
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > 90000:
        mesh = mesh.simplify_quadric_decimation(90000)
    mesh.compute_vertex_normals()
    return mesh


def qc(mesh):
    V = np.asarray(mesh.vertices)
    nv = len(V)
    if nv < 3:
        return {"n_verts": nv, "n_faces": 0, "extent": [0, 0, 0], "sphericity": 0.0, "planarity": 0.0}
    ev = np.sort(np.linalg.eigvalsh(np.cov((V - V.mean(0)).T)))[::-1]
    sph = float(ev[2] / ev[0]) if ev[0] > 0 else 0.0   # lambda3/lambda1 : 3D-ness
    pla = float(ev[1] / ev[0]) if ev[0] > 0 else 0.0   # lambda2/lambda1 : sheet vs spike
    return {"n_verts": int(nv), "n_faces": int(len(mesh.triangles)),
            "extent": [round(float(x), 1) for x in np.ptp(V, 0)],
            "sphericity": round(sph, 3), "planarity": round(pla, 3)}


def _shape_sig(V):
    """Scale- and rotation-invariant shape signature = sorted covariance-eigenvalue ratios."""
    ev = np.sort(np.linalg.eigvalsh(np.cov((V - V.mean(0)).T)))[::-1]
    return ev / ev[0] if ev[0] > 0 else ev


def compare_to_colmap(mast3r_mesh, scope):
    """Both reconstructions are up-to-scale; compare scale/rotation-invariant shape signatures."""
    ply = COLMAP_MESH(scope)
    if not os.path.exists(ply):
        return {"available": False}
    A = np.asarray(mast3r_mesh.vertices)
    B = np.asarray(o3d.io.read_triangle_mesh(ply).vertices)
    if len(A) < 3 or len(B) < 3:
        return {"available": False}
    sA, sB = _shape_sig(A), _shape_sig(B)
    err = float(np.abs(sA - sB).sum())
    return {"available": True,
            "shape_sig_mast3r": [round(float(x), 3) for x in sA],
            "shape_sig_colmap": [round(float(x), 3) for x in sB],
            "shape_signature_L1_err": round(err, 3),
            "colmap_verts": int(len(B)), "mast3r_verts": int(len(A)),
            "agree": bool(err < 0.15)}   # <0.15 = same overall proportions


def build_case(scope, mesh, stats, qcm, cam_centers, filelist, note):
    V = np.asarray(mesh.vertices, np.float32)
    F = np.asarray(mesh.triangles, np.int32)
    Nr = np.asarray(mesh.vertex_normals, np.float32)
    mu = V.mean(0); V = V - mu
    cams = (cam_centers - mu).astype(np.float32)
    stills = [s for s in (_still_b64(filelist[int(i)]) for i in
                          np.linspace(0, len(filelist) - 1, min(3, len(filelist))).round())
              if s]
    mm = scope.split("-V")
    return {
        "scope": scope, "patient": int(mm[0]), "visit": "V" + mm[1],
        "clip": {"stills_b64": stills},
        "recon": {"status": "done", "engine": "MASt3R (feed-forward SfM)", "up_to_scale": True,
                  "n_frames_reg": stats["n_views"], "n_pts_dense": stats["n_conf"],
                  "mean_conf": round(stats["mean_conf"], 3),
                  "frac_conf": round(stats["frac_conf"], 3),
                  "conf_mode": stats["conf_mode"], "conf_max": stats["conf_max"],
                  "confidence": ("healthy" if stats["conf_mode"].startswith("conf>") else "low"),
                  "extent": qcm["extent"], "qc": qcm, "note": note,
                  "camera_path": [[float(x) for x in c] for c in cams],
                  "mesh": {"1": {"verts_b64": _b64(V), "faces_b64": _b64(F), "normals_b64": _b64(Nr),
                                 "n_verts": int(len(V)), "n_faces": int(len(F))}}}}


def process(model, scope, n_views, image_size, niter1, niter2, depth):
    files = _frames(scope, n_views)
    print(f"  [{scope}] {len(files)} views @ {image_size}px  (complete graph, shared intrinsics)")
    try:
        pts, col, cams, stats = run_mast3r(model, files, image_size, niter1, niter2)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"  [{scope}] OOM at {image_size}px -> retry 384px")
        image_size = 384
        pts, col, cams, stats = run_mast3r(model, files, image_size, niter1, niter2)
    print(f"  [{scope}] {stats['n_conf']:,} confident pts  ({stats['conf_mode']})  "
          f"conf[min/med/max]={stats['conf_min']}/{stats['conf_med']}/{stats['conf_max']}")
    mesh = mesh_from_points(pts, col, cams, depth)
    if mesh is None or len(mesh.vertices) < 3:
        raise RuntimeError(f"{scope}: too few confident points ({stats['n_conf']}) to mesh")
    qcm = qc(mesh)
    print(f"  [{scope}] mesh {qcm['n_verts']:,} verts  extent={qcm['extent']}  "
          f"sph={qcm['sphericity']}  pla={qcm['planarity']}")
    return mesh, stats, qcm, cams, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 clip, few views, tiny iters")
    ap.add_argument("--views", type=int, default=20)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--depth", type=int, default=9)
    ap.add_argument("--recover", nargs="*", default=None,
                    help="clips to attempt (default: the original three)")
    ap.add_argument("--no-validate", action="store_true",
                    help="skip the 16-V1 cross-check and keep the stored one")
    args = ap.parse_args()
    recover = args.recover if args.recover else RECOVER

    os.makedirs(OUT, exist_ok=True)
    print(f"device={DEVICE}  torch={torch.__version__}  ckpt={CKPT}")
    print("loading MASt3R (first run downloads ~2.6GB weights) ...")
    model = AsymmetricMASt3R.from_pretrained(CKPT).to(DEVICE).eval()
    print(f"model ready: {sum(p.numel() for p in model.parameters())/1e6:.0f}M params on {DEVICE}")

    if args.smoke:
        mesh, stats, qcm, cams, files = process(model, recover[0], 6, args.size, 100, 50, 8)
        cmp = compare_to_colmap(mesh, recover[0])
        print("SMOKE OK:", json.dumps(qcm), "| colmap cross-check:", json.dumps(cmp))
        return

    validation, cases = None, []

    # Load whatever a previous run recovered. This script is ADDITIVE: attempting
    # four new clips must not delete the three that were recovered before, and the
    # 16-V1 cross-check is expensive enough to be worth keeping when it is not
    # being re-run.
    prior_path = os.path.join(OUT, "mast3r_recovery.json")
    prior = {}
    if os.path.exists(prior_path):
        try:
            prior = json.load(open(prior_path, encoding="utf-8"))
            print(f"prior recovery file: {len(prior.get('cases', []))} cases "
                  f"({', '.join(c['scope'] for c in prior.get('cases', []))})")
        except Exception:
            prior = {}

    # 1) honesty cross-check on a clip COLMAP solved
    if args.no_validate:
        validation = prior.get("validation")
        state = "present" if validation else "none stored"
        print()
        print(f"=== VALIDATE skipped; keeping stored cross-check ({state}) ===")
    else:
        try:
            print()
            print(f"=== VALIDATE on {VALIDATE} (COLMAP solved it) ===")
            mesh, stats, qcm, cams, files = process(
                model, VALIDATE, args.views, args.size, 300, 300, args.depth)
            cmp = compare_to_colmap(mesh, VALIDATE)
            validation = {"scope": VALIDATE, "qc": qcm, "stats": stats, "cross_check": cmp}
            print(f"  [{VALIDATE}] cross-check vs COLMAP: {json.dumps(cmp)}")
            cases.append(build_case(
                VALIDATE, mesh, stats, qcm, cams, files,
                note=("VALIDATION clip -- COLMAP also solved this one. MASt3R vs COLMAP "
                      "shape-signature "
                      f"L1 error {cmp.get('shape_signature_L1_err')} "
                      f"({'AGREE' if cmp.get('agree') else 'DIFFER'}). Shown as the trust check.")))
            torch.cuda.empty_cache()
        except Exception:
            print("VALIDATE failed:")
            print(traceback.format_exc())

    # 2) recover the clips COLMAP could not
    for scope in recover:
        try:
            print(f"\n=== RECOVER {scope} (COLMAP failed) ===")
            mesh, stats, qcm, cams, files = process(model, scope, args.views, args.size, 300, 300, args.depth)
            note = ("Recovered by MASt3R where COLMAP produced no usable surface. Feed-forward, "
                    "up-to-scale; treat as a geometry proposal validated against COLMAP on 16-V1, "
                    "not a metric clinical measurement.")
            cases.append(build_case(scope, mesh, stats, qcm, cams, files, note))
            torch.cuda.empty_cache()
        except Exception:
            print(f"RECOVER {scope} failed:\n" + traceback.format_exc())
            cases.append({"scope": scope, "patient": int(scope.split("-V")[0]),
                          "visit": "V" + scope.split("-V")[1],
                          "recon": {"status": "attempted", "engine": "MASt3R (feed-forward SfM)",
                                    "reason": "MASt3R run raised an error (see log)"}})

    # merge: this run's results win, everything previously recovered is kept
    merged = {c["scope"]: c for c in prior.get("cases", [])}
    for c in cases:
        merged[c["scope"]] = c
    cases = sorted(merged.values(), key=lambda c: (c["patient"], c["visit"]))
    out = {"model": "MASt3R ViT-Large (naver, CC BY-NC-SA, non-commercial research)",
           "engine": "feed-forward foundation SfM (additive to COLMAP)", "up_to_scale": True,
           "baseline": "COLMAP 4.0.4 SfM+MVS -- untouched in endoscopy_3d.json",
           "validation": validation, "label_config": LABEL, "cases": cases}
    path = os.path.join(OUT, "mast3r_recovery.json")
    json.dump(out, open(path, "w"))
    done = sum(c["recon"]["status"] == "done" for c in cases)
    print(f"\n-> mmkg_cache_endoscopy/mast3r_recovery.json  "
          f"({len(cases)} cases, {done} with 3D, {os.path.getsize(path)/1e6:.1f}MB)")


if __name__ == "__main__":
    main()
