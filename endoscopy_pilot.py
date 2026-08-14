"""
endoscopy_pilot.py
==================
Phase 3 pilot: faithful, UP-TO-SCALE 3D airway-lumen reconstruction from ONE
monocular endoscopy clip, following the feasibility report's PRIMARY recipe
("Barbour-style" static COLMAP SfM; endoscopy_airway_3d_feasibility.md).

Stages
  probe : scan the clip -> per-time sharpness + inter-frame motion, to pick a
          segment with a SHARP, STEADILY-ADVANCING camera (parallax for SfM,
          quasi-static tissue).
  run   : preprocess (undistort with the scope's calibration + circular-FOV mask
          + drop blurry frames) -> COLMAP SfM (poses + sparse cloud) -> stats +
          PLY/pose export.

HONEST: up-to-scale (no metric until an in-frame known dimension appears);
quasi-rigid per segment; geometry from REAL multi-view correspondences only
(no generative infill / novel-view synthesis). Research/demo, not clinical.

Uses analysis_out/endoscopy/calib/<scope>.json (from endoscopy_calib.py).
Run:
  python endoscopy_pilot.py --scope 16-V1 --probe
  python endoscopy_pilot.py --scope 16-V1 --t0 18 --t1 34 --step 5 --run
"""
import os, glob, json, argparse, shutil, subprocess
import numpy as np, cv2
import imageio.v2 as iio

BASE   = os.path.dirname(os.path.abspath(__file__))
VIDDIR = os.path.join(BASE, "HCM data", "First 15 Videos")
CALIB  = os.path.join(BASE, "analysis_out", "endoscopy", "calib")
PILOT  = os.path.join(BASE, "analysis_out", "endoscopy", "pilot")
COLMAP = os.path.join(BASE, "tools", "colmap404", "bin", "colmap.exe")  # 4.0.4 CUDA build (keeps Pascal
# sm_61 for the GTX 1080 Ti; the 4.1.0 build dropped Pascal -> "no kernel image"). GPU SIFT + dense MVS.


def clip_path(scope):
    g = glob.glob(os.path.join(VIDDIR, scope + ".MP4")) + \
        glob.glob(os.path.join(VIDDIR, scope + ".mp4")) + \
        glob.glob(os.path.join(VIDDIR, scope + " (*.MP4"))
    return g[0] if g else None


def load_calib(scope):
    d = json.load(open(os.path.join(CALIB, scope + ".json")))
    return np.array(d["K"]), np.array(d["dist"]), tuple(d["image_size"]), d


def undistort_maps(K, dist, wh):
    w, h = wh
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0, (w, h))
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (w, h), cv2.CV_16SC2)
    return newK, m1, m2


def sharp(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------------------------------- #
def probe(scope, every=2):
    path = clip_path(scope)
    rd = iio.get_reader(path, "ffmpeg"); m = rd.get_meta_data()
    fps = m["fps"]; N = int(m.get("duration", 0) * fps)
    print(f"{scope}: {N} frames @ {fps:.2f} fps  ({N/fps:.0f}s)\n  t(s)   sharp  motion")
    prev = None
    for t in range(0, int(N / fps), every):
        try:
            g = cv2.cvtColor(rd.get_data(int(t * fps)), cv2.COLOR_RGB2GRAY)
        except Exception:
            break
        mo = 0.0
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(
                cv2.resize(prev, (320, 180)), cv2.resize(g, (320, 180)),
                None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mo = float(np.linalg.norm(fl, axis=2).mean())
        prev = g
        bar = "#" * int(min(mo, 20))
        print(f"  {t:4d}  {sharp(g):7.0f}  {mo:5.2f} {bar}")
    rd.close()


# --------------------------------------------------------------------------- #
def preprocess(scope, t0, t1, step, drop_pct=35):
    path = clip_path(scope)
    K, dist, wh, _ = load_calib(scope)
    newK, m1, m2 = undistort_maps(K, dist, wh)
    out = os.path.join(PILOT, scope)
    img_dir, mask_dir = os.path.join(out, "images"), os.path.join(out, "masks")
    for d in (img_dir, mask_dir):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)

    rd = iio.get_reader(path, "ffmpeg"); fps = rd.get_meta_data()["fps"]
    f0, f1 = int(t0 * fps), int(t1 * fps)
    raw = []
    for i in range(f0, f1, step):
        try:
            raw.append((i, cv2.cvtColor(rd.get_data(i), cv2.COLOR_RGB2BGR)))
        except Exception:
            break
    rd.close()
    sv = [sharp(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for _, f in raw]
    thr = np.percentile(sv, drop_pct) if sv else 0
    kept = 0
    for (i, f), s in zip(raw, sv):
        if s < thr:
            continue
        u = cv2.remap(f, m1, m2, cv2.INTER_LINEAR)
        ug = cv2.cvtColor(u, cv2.COLOR_BGR2GRAY)
        mask = (ug > 8).astype(np.uint8) * 255
        mask = cv2.erode(mask, np.ones((11, 11), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        if n > 1:
            mask = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
        name = f"f{i:06d}.png"
        cv2.imwrite(os.path.join(img_dir, name), u)
        cv2.imwrite(os.path.join(mask_dir, name + ".png"), mask)
        kept += 1
    print(f"  preprocess: kept {kept}/{len(raw)} sharp frames (drop<{drop_pct}%ile)")
    return out, img_dir, mask_dir, newK, kept


def run_sfm(scope, t0, t1, step, fix_intrinsics=True):
    import pycolmap
    out, img_dir, mask_dir, newK, kept = preprocess(scope, t0, t1, step)
    if kept < 8:
        print("! too few frames for SfM"); return
    fx, fy, cx, cy = newK[0, 0], newK[1, 1], newK[0, 2], newK[1, 2]
    db = os.path.join(out, "database.db")
    if os.path.exists(db):
        os.remove(db)

    reader = pycolmap.ImageReaderOptions()
    reader.mask_path = mask_dir
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{fx},{fy},{cx},{cy}"
    dev = pycolmap.Device.cpu          # GPU SIFT needs a GL/display context; headless -> 0 matches
    feat = pycolmap.FeatureExtractionOptions()
    feat.sift.max_num_features = 20000
    feat.sift.peak_threshold = 0.004        # default 0.0066; lower -> more keypoints on low-texture mucosa
    feat.sift.edge_threshold = 20.0         # default 10; keep more edge-like features
    feat.sift.estimate_affine_shape = True  # robust descriptors under viewpoint/scale change
    feat.sift.domain_size_pooling = True
    print("  SfM: extracting features (masked, CPU, tuned SIFT)...", flush=True)
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=feat, device=dev)
    match = pycolmap.FeatureMatchingOptions()
    match.guided_matching = True
    match.sift.max_ratio = 0.85             # relax ratio test for low-texture mucosa
    verify = pycolmap.TwoViewGeometryOptions()
    verify.min_num_inliers = 10
    print("  SfM: exhaustive matching (CPU, guided)...", flush=True)
    pycolmap.match_exhaustive(db, matching_options=match, verification_options=verify, device=dev)
    sparse = os.path.join(out, "sparse")
    shutil.rmtree(sparse, ignore_errors=True); os.makedirs(sparse)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_num_matches = 10
    opts.min_model_size = 5
    if fix_intrinsics:
        opts.ba_refine_focal_length = False
        opts.ba_refine_principal_point = False
        opts.ba_refine_extra_params = False
    # endoscopy: gentle scope motion -> tiny triangulation angles + forward motion;
    # relax the angle / inlier / forward-motion gates that otherwise reject every init pair.
    opts.mapper.init_min_tri_angle = 2.0        # default 16 deg (way too strict here)
    opts.mapper.init_min_num_inliers = 50       # default 100
    opts.mapper.init_max_forward_motion = 1.0   # allow forward (down-the-lumen) init pairs
    opts.mapper.abs_pose_min_num_inliers = 15   # default 30
    opts.mapper.abs_pose_min_inlier_ratio = 0.10
    opts.mapper.filter_min_tri_angle = 0.5      # keep small-parallax points
    opts.triangulation.min_angle = 0.5
    print(f"  SfM: incremental mapping (init_min_tri_angle={opts.mapper.init_min_tri_angle})...", flush=True)
    maps = pycolmap.incremental_mapping(db, img_dir, sparse, options=opts)
    if not maps:
        print("! SfM registered NO model (endoscopy is hard — try another segment/step)")
        return
    rec = maps[max(maps, key=lambda k: maps[k].num_reg_images())]
    print(f"\n  === SfM result ({scope} {t0}-{t1}s step{step}) ===")
    print(f"  registered {rec.num_reg_images()}/{kept} images | "
          f"{rec.num_points3D()} 3D pts | "
          f"track len {rec.compute_mean_track_length():.1f} | "
          f"reproj {rec.compute_mean_reprojection_error():.2f}px")
    rec.export_PLY(os.path.join(out, "sparse.ply"))
    poses = {}
    for im in rec.images.values():
        hp = im.has_pose
        if not (hp() if callable(hp) else hp):
            continue
        cfw = im.cam_from_world
        cfw = cfw() if callable(cfw) else cfw
        poses[int(im.image_id)] = {"name": im.name,
                                   "cam_from_world": np.asarray(cfw.matrix()).tolist()}
    json.dump({"scope": scope, "segment": [t0, t1, step], "up_to_scale": True,
               "K_pinhole": [fx, fy, cx, cy], "poses": poses},
              open(os.path.join(out, "poses.json"), "w"), indent=1)
    print(f"  -> {os.path.relpath(out, BASE)}\\sparse.ply + poses.json")


def export_poses(rec, out, scope, seg, K_pinhole):
    """Write poses.json (registered image poses + segment) from a pycolmap Reconstruction,
    so ingest/app get the registered-frame count + scope trajectory. Same schema as run_sfm."""
    poses = {}
    for im in rec.images.values():
        hp = im.has_pose
        if not (hp() if callable(hp) else hp):
            continue
        cfw = im.cam_from_world
        cfw = cfw() if callable(cfw) else cfw
        poses[int(im.image_id)] = {"name": im.name,
                                   "cam_from_world": np.asarray(cfw.matrix()).tolist()}
    json.dump({"scope": scope, "segment": list(seg), "up_to_scale": True,
               "K_pinhole": list(K_pinhole), "poses": poses},
              open(os.path.join(out, "poses.json"), "w"), indent=1)
    return poses


def _colmap(cmd, *args):
    """Run a colmap.exe subcommand (GPU CUDA build); raise with tail on failure."""
    full = [COLMAP, cmd] + [str(a) for a in args]
    print(f"  $ colmap {cmd}", flush=True)
    r = subprocess.run(full, capture_output=True, text=True)
    if r.returncode != 0:
        print((r.stdout or "")[-1500:]); print((r.stderr or "")[-1500:])
        raise RuntimeError(f"colmap {cmd} failed (exit {r.returncode})")
    return r


def run_gpu(scope, t0, t1, step, fix_intrinsics=True, dense_max=1400):
    """Full GPU pipeline via CUDA colmap.exe: GPU SIFT -> GPU match -> endoscopy-tuned
    mapper -> CUDA dense MVS (patch_match_stereo) -> fusion -> Poisson mesh. Faithful,
    up-to-scale, dense (no learned depth)."""
    out, img_dir, mask_dir, newK, kept = preprocess(scope, t0, t1, step)
    if kept < 8:
        print("! too few frames for SfM"); return None
    return colmap_pipeline(out, img_dir, mask_dir, newK, kept, scope, [t0, t1, step],
                           fix_intrinsics=fix_intrinsics, dense_max=dense_max)


def colmap_pipeline(out, img_dir, mask_dir, newK, kept, scope, seg, fix_intrinsics=True, dense_max=1400):
    """GPU SIFT -> match -> endoscopy-tuned mapper -> CUDA dense MVS -> fusion -> Poisson on an
    ALREADY-prepared images/masks dir (+ its PINHOLE intrinsics). Shared by run_gpu and the
    diffusion-restoration A/B so the ONLY difference between arms is the input frames."""
    import pycolmap
    fx, fy, cx, cy = newK[0, 0], newK[1, 1], newK[0, 2], newK[1, 2]
    db = os.path.join(out, "database.db")
    if os.path.exists(db):
        os.remove(db)
    sparse, dense = os.path.join(out, "sparse"), os.path.join(out, "dense")
    shutil.rmtree(sparse, ignore_errors=True); shutil.rmtree(dense, ignore_errors=True)
    os.makedirs(sparse); os.makedirs(dense)
    refine = "0" if fix_intrinsics else "1"

    _colmap("feature_extractor", "--database_path", db, "--image_path", img_dir,
            "--ImageReader.mask_path", mask_dir, "--ImageReader.camera_model", "PINHOLE",
            "--ImageReader.single_camera", "1", "--ImageReader.camera_params", f"{fx},{fy},{cx},{cy}",
            "--FeatureExtraction.use_gpu", "1", "--SiftExtraction.max_num_features", "20000",
            "--SiftExtraction.peak_threshold", "0.004", "--SiftExtraction.edge_threshold", "20",
            "--SiftExtraction.estimate_affine_shape", "1", "--SiftExtraction.domain_size_pooling", "1")
    _colmap("exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", "1",
            "--FeatureMatching.guided_matching", "1", "--SiftMatching.max_ratio", "0.85",
            "--TwoViewGeometry.min_num_inliers", "10")
    _colmap("mapper", "--database_path", db, "--image_path", img_dir, "--output_path", sparse,
            "--Mapper.init_min_tri_angle", "2", "--Mapper.init_max_forward_motion", "1.0",
            "--Mapper.abs_pose_min_num_inliers", "15", "--Mapper.filter_min_tri_angle", "0.5",
            "--Mapper.tri_min_angle", "0.5", "--Mapper.min_model_size", "5", "--Mapper.min_num_matches", "10",
            "--Mapper.ba_refine_focal_length", refine, "--Mapper.ba_refine_principal_point", "0",
            "--Mapper.ba_refine_extra_params", refine)
    models = [d for d in os.listdir(sparse) if os.path.isdir(os.path.join(sparse, d))]
    if not models:
        print("! mapper produced no model"); return None
    best = max(models, key=lambda d: pycolmap.Reconstruction(os.path.join(sparse, d)).num_reg_images())
    rec = pycolmap.Reconstruction(os.path.join(sparse, best))
    _nreg, _npts, _rep = rec.num_reg_images(), rec.num_points3D(), rec.compute_mean_reprojection_error()
    print(f"  sparse: {_nreg}/{kept} imgs | {_npts} pts | reproj {_rep:.2f}px")
    model_dir = os.path.join(sparse, best)
    export_poses(rec, out, scope, seg, [fx, fy, cx, cy])

    _colmap("image_undistorter", "--image_path", img_dir, "--input_path", model_dir,
            "--output_path", dense, "--output_type", "COLMAP", "--max_image_size", dense_max)
    _colmap("patch_match_stereo", "--workspace_path", dense, "--workspace_format", "COLMAP",
            "--PatchMatchStereo.gpu_index", "0", "--PatchMatchStereo.geom_consistency", "1",
            "--PatchMatchStereo.max_image_size", dense_max)
    fused = os.path.join(dense, "fused.ply")
    _colmap("stereo_fusion", "--workspace_path", dense, "--workspace_format", "COLMAP",
            "--input_type", "geometric", "--output_path", fused)
    try:
        _colmap("poisson_mesher", "--input_path", fused, "--output_path",
                os.path.join(dense, "meshed-poisson.ply"))
    except Exception as e:
        print("  poisson_mesher skipped:", e)
    print(f"  -> {os.path.relpath(dense, BASE)}\\fused.ply (+ meshed-poisson.ply)")
    return {"n_reg": int(_nreg), "n_sparse": int(_npts), "reproj": float(_rep), "kept": int(kept)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="16-V1")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--t0", type=float, default=0)
    ap.add_argument("--t1", type=float, default=0)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--no-fix", action="store_true", help="let BA refine intrinsics")
    ap.add_argument("--gpu", action="store_true", help="full GPU pipeline via CUDA colmap.exe (+dense MVS)")
    ap.add_argument("--dense-max", type=int, default=1400, help="max image size for dense MVS")
    a = ap.parse_args()
    if a.probe:
        probe(a.scope)
    elif a.run and a.gpu:
        run_gpu(a.scope, a.t0, a.t1, a.step, fix_intrinsics=not a.no_fix, dense_max=a.dense_max)
    elif a.run:
        run_sfm(a.scope, a.t0, a.t1, a.step, fix_intrinsics=not a.no_fix)
    else:
        print("use --probe or --run [--gpu]")


if __name__ == "__main__":
    main()
