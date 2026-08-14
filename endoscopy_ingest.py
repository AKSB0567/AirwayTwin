"""
endoscopy_ingest.py
===================
Package per-patient airway-endoscopy results (calibration + sample frames + the
faithful dense 3D reconstruction) into ONE cache the app reads:
    mmkg_cache_endoscopy/endoscopy_3d.json

The app ("Airway Endoscopy 3D" tab) only READS this cache — it never runs COLMAP.
Mirrors the diffusion_4d.json decoupling. Every calibrated scope contributes a
case (clip stills + calibration); scopes with a dense reconstruction also carry
the 3D mesh + scope trajectory. See endoscopy_app_plan.md.

HONEST: up-to-scale (no metric), faithful dense MVS (no generative infill), not
clinical, and a DIFFERENT subject from the CT airway tabs.

Run:  python endoscopy_ingest.py
"""
import os, glob, json, base64, re
import numpy as np, cv2
import imageio.v2 as iio
import open3d as o3d
from endoscopy_pilot import clip_path, undistort_maps

BASE  = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(BASE, "analysis_out", "endoscopy", "calib")
PILOT = os.path.join(BASE, "analysis_out", "endoscopy", "pilot")
OUT   = os.path.join(BASE, "mmkg_cache_endoscopy")
LABEL = {"1": {"name": "airway wall", "rgb": [214, 169, 140], "hex": "#d6a98c", "show": True}}


def _b64jpg(bgr, w=460, q=72):
    h = max(1, int(bgr.shape[0] * w / bgr.shape[1]))
    ok, buf = cv2.imencode(".jpg", cv2.resize(bgr, (w, h)), [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode()


def _b64arr(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def clip_stills(scope, K, dist, wh, n=3):
    """n undistorted endoluminal stills spread across the clip + clip metadata."""
    rd = iio.get_reader(clip_path(scope), "ffmpeg"); m = rd.get_meta_data()
    fps = m.get("fps", 30); N = int(m.get("duration", 0) * fps)
    _, m1, m2 = undistort_maps(K, dist, wh)
    out = []
    for f in np.linspace(0.18, 0.72, n):
        try:
            fr = cv2.cvtColor(rd.get_data(int(f * N)), cv2.COLOR_RGB2BGR)
        except Exception:
            continue
        out.append(_b64jpg(cv2.remap(fr, m1, m2, cv2.INTER_LINEAR)))
    rd.close()
    return out, {"duration_s": round(m.get("duration", 0), 1), "fps": round(fps, 2), "frame_wh": list(wh)}


def _quality(mesh):
    """QC gate for a cleaned MVS mesh. verts>=15000 AND sphericity(=lambda3/lambda1)>=0.12
    rejects the degenerate reconstructions the monocular airway SfM produces on low-parallax
    clips: collapsed spikes (tiny sphericity) and planar sheets Poisson invents from diffuse
    points (few verts / tiny sphericity). Derived + validated on the 2026-07-07 cohort QC
    (cohort_qc.png); separates all clear cases, 16-V1 pilot passes (89k verts, sph 0.30)."""
    V = np.asarray(mesh.vertices)
    nv = len(V)
    if nv < 3:
        return False, nv, 0.0
    ev = np.sort(np.linalg.eigvalsh(np.cov((V - V.mean(0)).T)))[::-1]
    sph = float(ev[2] / ev[0]) if ev[0] > 0 else 0.0
    return (nv >= 15000 and sph >= 0.12), nv, round(sph, 3)


def recon_case(scope, attempted):
    """Dense mesh + trajectory if reconstructed AND it passes QC; else 'attempted' (ran but
    no faithful surface) or 'pending' (never run). Never ships a degenerate/garbage mesh."""
    mp = os.path.join(PILOT, scope, "dense", "mesh_clean.ply")
    pp = os.path.join(PILOT, scope, "poses.json")
    if not (os.path.exists(mp) and os.path.exists(pp)):
        if scope in attempted:
            return {"status": "attempted", "reason": attempted[scope]}
        return {"status": "pending"}
    mesh = o3d.io.read_triangle_mesh(mp)
    _ok, _nv, _sph = _quality(mesh)
    if not _ok:
        return {"status": "attempted",
                "reason": f"dense surface failed QC ({_nv:,} verts, sphericity {_sph}) — "
                          f"degenerate (collapsed/planar), not a faithful lumen"}
    if len(mesh.triangles) > 90000:
        mesh = mesh.simplify_quadric_decimation(90000)
    mesh.compute_vertex_normals()
    V = np.asarray(mesh.vertices, np.float32)
    F = np.asarray(mesh.triangles, np.int32)
    Nr = np.asarray(mesh.vertex_normals, np.float32)
    mu = V.mean(0); V = V - mu                              # recenter for the viewer
    pj = json.load(open(pp))
    cams = np.array([(-np.array(v["cam_from_world"])[:3, :3].T @ np.array(v["cam_from_world"])[:3, 3])
                     for v in pj["poses"].values()], np.float32) - mu
    dense = os.path.join(PILOT, scope, "dense", "fused_clean.ply")
    n_dense = len(o3d.io.read_point_cloud(dense).points) if os.path.exists(dense) else 0
    return {"status": "done", "segment": pj.get("segment"), "n_frames_reg": len(pj["poses"]),
            "n_pts_dense": int(n_dense), "extent": [round(float(x), 1) for x in np.ptp(V, 0)],
            "camera_path": [[float(x) for x in c] for c in cams],
            "mesh": {"1": {"verts_b64": _b64arr(V), "faces_b64": _b64arr(F),
                           "normals_b64": _b64arr(Nr), "n_verts": int(len(V)), "n_faces": int(len(F))}}}


def main():
    os.makedirs(OUT, exist_ok=True)
    csum_path = os.path.join(BASE, "analysis_out", "endoscopy", "cohort_summary.json")
    csum = json.load(open(csum_path)) if os.path.exists(csum_path) else {}
    attempted = {s: v.get("reason", "reconstruction attempted; no usable surface")
                 for s, v in csum.items() if not v.get("ok")}   # ran but failed SfM/MVS
    cases = []
    for cj in sorted(glob.glob(os.path.join(CALIB, "*.json"))):
        scope = os.path.splitext(os.path.basename(cj))[0]
        cd = json.load(open(cj))
        K = np.array(cd["K"]); dist = np.array(cd["dist"]); wh = tuple(cd["image_size"])
        st, meta = clip_stills(scope, K, dist, wh)
        undp = os.path.join(CALIB, scope + "_undistort.jpg")
        und = _b64jpg(cv2.imread(undp), w=760) if os.path.exists(undp) else None
        mm = re.match(r"(\d+)-V(\d)", scope)
        cases.append({
            "scope": scope, "patient": int(mm.group(1)) if mm else 0, "visit": "V" + mm.group(2) if mm else "",
            "calib": {"fx": round(K[0, 0], 1), "fy": round(K[1, 1], 1), "cx": round(K[0, 2], 1),
                      "cy": round(K[1, 2], 1), "rms_px": round(cd.get("rms_reproj_px", 0), 3),
                      "board": cd.get("board"), "metric": False},
            "clip": dict(meta, stills_b64=st, undistort_b64=und),
            "recon": recon_case(scope, attempted)})
        print(f"  {scope}: recon={cases[-1]['recon']['status']}  stills={len(st)}")
    cases.sort(key=lambda c: (c["patient"], c["visit"]))
    json.dump({"model": "COLMAP 4.0.4 SfM+MVS (CUDA, GTX 1080 Ti)", "up_to_scale": True,
               "label_config": LABEL, "cases": cases},
              open(os.path.join(OUT, "endoscopy_3d.json"), "w"))
    done = sum(c["recon"]["status"] == "done" for c in cases)
    mb = os.path.getsize(os.path.join(OUT, "endoscopy_3d.json")) / 1e6
    print(f"-> mmkg_cache_endoscopy/endoscopy_3d.json  ({len(cases)} cases, {done} with 3D, {mb:.1f}MB)")


if __name__ == "__main__":
    main()
