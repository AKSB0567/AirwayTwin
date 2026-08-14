"""
endoscopy_calib.py
==================
Calibrate a flexible-endoscope camera from its paired checkerboard "calibration
video" and recover intrinsics K + distortion, then undistort airway frames.

New hospital data (2026-07-06): each airway endoscopy clip in
  'HCM data/First 15 Videos/<scope>.MP4'
has a paired checkerboard clip in
  'HCM data/First 15 Calibration Videos/<scope> Calibration Video.MP4'.
Calibrating the checkerboard recovers this scope's lens distortion + intrinsics.

METRIC SCALE is NOT yet known (physical square size in mm not provided by the
hospital) -> we calibrate UP-TO-SCALE: object points use a unit square edge
(1.0 "board unit"). fx/fy (px) and the distortion coeffs are fully valid; only
absolute world distances (tvecs) are in board units and wait on the mm size.
When the size arrives, world scale = square_mm (no re-calibration needed).

Per calibration video:
  1. sample frames across the clip (approximate seeks; sharpness-ranked)
  2. AUTO-DETECT the checkerboard inner-corner grid (cols x rows): search a small
     candidate set on the sharpest frames, lock the size that detects most often
     (override with --cols/--rows once a scope's board is known)
  3. findChessboardCornersSB on sampled frames -> image points; unit object grid
  4. cv2.calibrateCamera (+ rational model for the wide-FOV endoscope) -> K, dist,
     RMS reprojection error
  5. detect the circular endoscope FOV disc (valid-pixel region every 3D method
     needs), save calib JSON, and write before/after undistortion of a real
     airway frame for visual sanity.

Run:  python endoscopy_calib.py --scope 16-V1
      python endoscopy_calib.py --scope 16-V1 --cols 9 --rows 7   # skip search
      python endoscopy_calib.py --all
"""
import os, re, json, glob, argparse
import numpy as np
import cv2
import imageio.v2 as iio

BASE = os.path.dirname(os.path.abspath(__file__))
VID_DIR   = os.path.join(BASE, "HCM data", "First 15 Videos")
CALIB_DIR = os.path.join(BASE, "HCM data", "First 15 Calibration Videos")
OUT       = os.path.join(BASE, "analysis_out", "endoscopy", "calib")

# The clinic's calibration target is a LARGE checkerboard; 16-V1 confirmed as
# 14x13 INNER corners (15x14 squares). The endoscope's barrel distortion CURVES
# the rows, which defeats the strict findChessboardCornersSB detector -> use the
# classic adaptive detector (findChessboardCorners), which tolerates the curvature.
PREFER   = (14, 13)                     # try this known board first (fast path)
CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
SUBPIX   = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def find_corners(gray, size):
    """Classic checkerboard detect (+subpixel). Returns Nx1x2 float32 or None."""
    ok, corners = cv2.findChessboardCorners(gray, size, flags=CB_FLAGS)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), SUBPIX)


# --------------------------------------------------------------------------- #
# frame sampling (imageio+ffmpeg reads these MP4s reliably; approximate seeks)
# --------------------------------------------------------------------------- #
def _n_frames(rd):
    m = rd.get_meta_data()
    if m.get("nframes") and np.isfinite(m["nframes"]):
        return int(m["nframes"])
    return int(m.get("duration", 0) * m.get("fps", 30)) or 1000


def sample_frames(path, n=48):
    """Grab ~n frames spread across the clip as BGR uint8 (approximate seeks)."""
    rd = iio.get_reader(path, "ffmpeg")
    N = _n_frames(rd)
    idxs = np.linspace(2, max(3, N - 3), n).astype(int)
    out = []
    for i in idxs:
        try:
            fr = rd.get_data(int(i))               # RGB
            out.append(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        except Exception:
            pass
    rd.close()
    return out


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------------------------------- #
# circular endoscope FOV disc (bright content on black surround)
# --------------------------------------------------------------------------- #
def fov_circle(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 12, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    (x, y), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    return [float(x), float(y), float(r)]


# --------------------------------------------------------------------------- #
# board-size auto-detection
# --------------------------------------------------------------------------- #
def detect_size(frames, need=4):
    """Auto-detect the (cols,rows) inner-corner grid with the classic detector on
    the sharpest frames: try the known board first (fast), else sweep plausible
    sizes and take the one detected most often. Returns (size|None, tally)."""
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    ranked = sorted(range(len(grays)), key=lambda i: -sharpness(grays[i]))[:8]

    def hits(size):
        return sum(find_corners(grays[i], size) is not None for i in ranked)

    h = hits(PREFER)
    if h >= need:
        return PREFER, {PREFER: h}
    tally = {}
    for c in range(8, 18):
        for r in range(6, 17):
            if c == r:
                continue
            hh = hits((c, r))
            if hh >= need:
                tally[(c, r)] = hh
    if not tally:
        return None, {}
    return max(tally, key=lambda k: (tally[k], k[0] * k[1])), tally


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def calibrate(frames, size, square=1.0):
    """Full-res SB detection on all sampled frames -> calibrateCamera (up-to-scale
    unless square is the real mm)."""
    cols, rows = size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    objpts, imgpts, used = [], [], []
    h = w = None
    for k, f in enumerate(frames):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        corners = find_corners(g, size)
        if corners is not None:
            objpts.append(objp.copy())
            imgpts.append(corners)
            used.append(k)
    if len(objpts) < 6:
        return None
    flags = cv2.CALIB_RATIONAL_MODEL          # wide-FOV endoscope -> k4,k5,k6
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpts, imgpts, (w, h), None, None, flags=flags)
    # per-view reprojection error
    errs = []
    for i in range(len(objpts)):
        proj, _ = cv2.projectPoints(objpts[i], rvecs[i], tvecs[i], K, dist)
        errs.append(float(np.linalg.norm(
            imgpts[i].reshape(-1, 2) - proj.reshape(-1, 2), axis=1).mean()))
    return {"K": K.tolist(), "dist": dist.ravel().tolist(), "image_size": [w, h],
            "board": [cols, rows], "square_units": square, "n_views": len(objpts),
            "rms_reproj_px": float(rms), "mean_view_err_px": float(np.mean(errs)),
            "used_frame_idx": used, "_imgpts0": imgpts[0], "_K": K, "_dist": dist}


# --------------------------------------------------------------------------- #
def list_scopes():
    scopes = {}
    for f in glob.glob(os.path.join(VID_DIR, "*.MP4")) + glob.glob(os.path.join(VID_DIR, "*.mp4")):
        stem = os.path.splitext(os.path.basename(f))[0]
        key = re.sub(r"\s*\(.*?\)\s*", "", stem).strip()      # drop "(video 1)" etc.
        scopes.setdefault(key, {})["video"] = f
    for f in glob.glob(os.path.join(CALIB_DIR, "*.MP4")) + glob.glob(os.path.join(CALIB_DIR, "*.mp4")):
        stem = os.path.splitext(os.path.basename(f))[0]
        key = re.sub(r"\s*Calibration Video.*$", "", stem, flags=re.I).strip()
        scopes.setdefault(key, {})["calib"] = f
    return scopes


def run_scope(key, info, cols=0, rows=0):
    if "calib" not in info:
        print(f"! {key}: no calibration video"); return None
    print(f"\n=== {key} ===\n  calib: {os.path.basename(info['calib'])}")
    frames = sample_frames(info["calib"], n=48)
    print(f"  sampled {len(frames)} calib frames")
    if cols and rows:
        size, tally = (cols, rows), {}
        print(f"  board size forced -> {size}")
    else:
        size, tally = detect_size(frames)
        print(f"  board search: {dict(sorted(tally.items(), key=lambda x:-x[1])) if tally else 'NONE'}")
        if size is None:
            print(f"! {key}: no checkerboard detected"); return None
        print(f"  locked board -> {size[0]}x{size[1]} inner corners")
    cal = calibrate(frames, size)
    if cal is None:
        print(f"! {key}: <6 usable board views"); return None
    fx, fy = cal["K"][0][0], cal["K"][1][1]
    cx, cy = cal["K"][0][2], cal["K"][1][2]
    print(f"  calibrated: {cal['n_views']} views | RMS reproj = {cal['rms_reproj_px']:.3f}px")
    print(f"    fx={fx:.1f} fy={fy:.1f}  cx={cx:.1f} cy={cy:.1f}")
    print(f"    dist(k1,k2,p1,p2,k3,k4,k5,k6)={[round(d,4) for d in cal['dist'][:8]]}")

    os.makedirs(OUT, exist_ok=True)
    # --- board-detection sanity (draw corners on the first used calib frame) ---
    bf = frames[cal["used_frame_idx"][0]].copy()
    cv2.drawChessboardCorners(bf, tuple(size), cal.pop("_imgpts0"), True)
    cv2.imwrite(os.path.join(OUT, f"{key}_board.jpg"), bf)

    # --- undistort a real airway frame (before | after) + FOV disc ---
    K, dist = cal.pop("_K"), cal.pop("_dist")
    disc = None
    if "video" in info:
        av = sample_frames(info["video"], n=9)
        if av:
            g = [cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in av]
            a = av[max(range(len(av)), key=lambda i: sharpness(g[i]))]     # sharpest airway frame
            disc = fov_circle(a)
            h, w = a.shape[:2]
            newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
            und = cv2.undistort(a, K, dist, None, newK)
            pair = np.hstack([a, und])
            cv2.putText(pair, "original", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(pair, "undistorted", (w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.imwrite(os.path.join(OUT, f"{key}_undistort.jpg"), pair)
    cal["fov_circle_xyr"] = disc
    cal["metric"] = False
    cal["note"] = ("up-to-scale (square edge = 1.0 board unit); multiply world "
                   "distances by real square_mm when hospital provides it")
    json.dump(cal, open(os.path.join(OUT, f"{key}.json"), "w"), indent=2)
    print(f"  -> {os.path.join('analysis_out','endoscopy','calib', key)}.json  (+_board/_undistort.jpg)")
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cols", type=int, default=0)
    ap.add_argument("--rows", type=int, default=0)
    args = ap.parse_args()
    scopes = list_scopes()
    if args.scope:
        todo = [args.scope]
    elif args.all:
        todo = sorted(scopes)
    else:
        print("scopes:", ", ".join(sorted(scopes))); return
    for k in todo:
        if k not in scopes:
            print(f"! unknown scope '{k}' (have: {', '.join(sorted(scopes))})"); continue
        try:
            run_scope(k, scopes[k], args.cols, args.rows)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"! {k}: {e}")


if __name__ == "__main__":
    main()
