"""
endoscopy_cohort.py
===================
Batch-reconstruct the calibrated-but-PENDING airway-endoscopy clips so they flip
from "pending" to a real up-to-scale 3D airway-lumen object in the app.

Per clip:  auto-pick a sharp, steadily-advancing segment (parallax for SfM)
        -> endoscopy_pilot.run_gpu (calibration-aware preprocess + CUDA COLMAP
           SfM + dense MVS)  ->  clean (SOR cloud + Poisson-from-clean-cloud
           + density-trim + largest-cluster), matching the 16-V1 pilot recipe.

HONEST: faithful dense MVS (no generative infill), up-to-scale, not clinical.
Not every clip will reconstruct — low-parallax / static / blurry clips fail and
are recorded as such (recorded, not faked). 16-V1 (pilot) is left untouched.

  python endoscopy_cohort.py --plan            # fast: print auto-picked segments
  python endoscopy_cohort.py --run             # long: reconstruct+clean all pending (GPU)
  python endoscopy_cohort.py --run --only 2-V1,5-V1
"""
import os, json, argparse, traceback
import numpy as np, cv2
import imageio.v2 as iio
import open3d as o3d
from endoscopy_pilot import clip_path, run_gpu, sharp, PILOT

BASE = os.path.dirname(os.path.abspath(__file__))
ALL = ["2-V1", "2-V2", "5-V1", "7-V1", "10-V2", "11-V2", "13-V2", "14-V2",
       "15-V2", "16-V1", "18-V1", "25-V1", "31-V1", "32-V1", "33-V1"]
DONE_ALREADY = {"16-V1"}                       # pilot — keep its good reconstruction as-is
SUMMARY = os.path.join(BASE, "analysis_out", "endoscopy", "cohort_summary.json")


def motion_profile(scope, every=1.0):
    """Per-time sharpness + inter-sample optical-flow motion across the whole clip."""
    rd = iio.get_reader(clip_path(scope), "ffmpeg"); m = rd.get_meta_data()
    fps = m["fps"]; dur = float(m.get("duration", 0))
    ts, mo, sh, prev, t = [], [], [], None, 0.0
    while t < dur:
        try:
            g = cv2.cvtColor(rd.get_data(int(t * fps)), cv2.COLOR_RGB2GRAY)
        except Exception:
            break
        mm = 0.0
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(cv2.resize(prev, (320, 180)),
                                              cv2.resize(g, (320, 180)),
                                              None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mm = float(np.linalg.norm(fl, axis=2).mean())
        ts.append(t); mo.append(mm); sh.append(sharp(g)); prev = g; t += every
    rd.close()
    return fps, dur, np.array(ts), np.array(mo), np.array(sh)


def auto_segment(scope):
    """Pick the ~14s window with the most sustained (but capped) parallax and
    acceptable sharpness; choose step for ~100 raw frames (~65 kept after blur-drop)."""
    fps, dur, ts, mo, sh = motion_profile(scope)
    if len(ts) < 6:
        return None
    sh_floor = np.percentile(sh, 40)
    win = 14.0 if dur >= 20 else max(8.0, dur * 0.7)
    best = None
    for s0 in ts:
        s1 = s0 + win
        if s1 > dur + 0.5:
            break
        sel = (ts >= s0) & (ts < s1)
        if sel.sum() < 5:
            continue
        wmo, wsh = mo[sel], sh[sel]
        moving = float((wmo > 0.5).mean())              # fraction with real motion
        score = float(np.clip(wmo, 0, 10).mean()) * moving
        if (wsh > sh_floor).mean() < 0.4:
            score *= 0.5                                  # penalize mostly-blurry windows
        if best is None or score > best[0]:
            best = (score, float(s0), float(s1), moving, float(np.clip(wmo, 0, 10).mean()))
    if best is None:
        return None
    score, t0, t1, moving, mmean = best
    step = int(max(3, round((t1 - t0) * fps / 100)))
    return {"t0": round(t0, 1), "t1": round(t1, 1), "step": step, "score": round(score, 2),
            "moving_frac": round(moving, 2), "motion": round(mmean, 2), "dur": round(dur, 1)}


def clean_outputs(scope):
    """fused.ply -> fused_clean.ply (SOR); + mesh_clean.ply (Poisson from clean cloud,
    density-trim, largest cluster). Mirrors the 16-V1 pilot's cleaned artifacts."""
    dd = os.path.join(PILOT, scope, "dense")
    fp = os.path.join(dd, "fused.ply")
    if not os.path.exists(fp):
        return {"ok": False, "reason": "no dense/fused.ply (SfM or MVS produced nothing)"}
    try:
        pc = o3d.io.read_point_cloud(fp)
        if len(pc.points) < 800:
            return {"ok": False, "reason": f"dense cloud too sparse ({len(pc.points)} pts)"}
        pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        o3d.io.write_point_cloud(os.path.join(dd, "fused_clean.ply"), pc)
        pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30))
        pc.orient_normals_consistent_tangent_plane(20)
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=9)
        dens = np.asarray(dens)
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.03))
        ti, nt, _ = mesh.cluster_connected_triangles()
        ti, nt = np.asarray(ti), np.asarray(nt)
        if len(nt):
            mesh.remove_triangles_by_mask(ti != int(nt.argmax()))
            mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(os.path.join(dd, "mesh_clean.ply"), mesh)
        v = np.asarray(mesh.vertices)
        if len(v) < 500:
            return {"ok": False, "reason": f"cleaned mesh too small ({len(v)} verts)"}
        return {"ok": True, "dense_pts": int(len(pc.points)), "verts": int(len(v)),
                "faces": int(len(mesh.triangles)),
                "extent": [round(float(x), 1) for x in np.ptp(v, 0)]}
    except Exception as e:
        return {"ok": False, "reason": f"clean error: {str(e)[:120]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--dense-max", type=int, default=1400)
    ap.add_argument("--force", action="store_true", help="redo even if already cleaned")
    a = ap.parse_args()
    pending = [s for s in ALL if s not in DONE_ALREADY]
    if a.only:
        keep = set(a.only.split(","))
        pending = [s for s in pending if s in keep]

    if a.plan:
        print(f"{'scope':7} {'dur':>5}  {'segment':12} {'motion':>6} {'moving':>6} {'score':>6}")
        for s in pending:
            seg = auto_segment(s)
            if seg:
                print(f"{s:7} {seg['dur']:>5}  {str(seg['t0'])+'-'+str(seg['t1'])+' st'+str(seg['step']):12} "
                      f"{seg['motion']:>6} {seg['moving_frac']:>6} {seg['score']:>6}")
            else:
                print(f"{s:7}  <no usable segment>")
        return

    if not a.run:
        print("use --plan or --run"); return

    results = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
    for s in pending:
        print(f"\n{'='*64}\n### {s}\n{'='*64}", flush=True)
        cleaned = os.path.join(PILOT, s, "dense", "fused_clean.ply")
        if os.path.exists(cleaned) and not a.force:
            r = clean_outputs(s)                # re-derive stats cheaply (rewrites clean too)
            results[s] = r; print("  already reconstructed; recorded:", r, flush=True); continue
        seg = auto_segment(s)
        if not seg:
            results[s] = {"ok": False, "reason": "no usable segment (static/blurry clip)"}
            print("  ! no usable segment", flush=True); continue
        print(f"  segment t0={seg['t0']} t1={seg['t1']} step={seg['step']} "
              f"(motion {seg['motion']}, moving_frac {seg['moving_frac']})", flush=True)
        try:
            run_gpu(s, seg["t0"], seg["t1"], seg["step"], dense_max=a.dense_max)
        except Exception as e:
            results[s] = {"ok": False, "reason": f"run_gpu error: {str(e)[:140]}", "seg": seg}
            print("  ! run_gpu failed:", str(e)[:200], flush=True); traceback.print_exc()
            json.dump(results, open(SUMMARY, "w"), indent=2); continue
        r = clean_outputs(s); r["seg"] = seg; results[s] = r
        print(f"  => {r}", flush=True)
        json.dump(results, open(SUMMARY, "w"), indent=2)     # checkpoint after each

    json.dump(results, open(SUMMARY, "w"), indent=2)
    ok = [s for s in results if results[s].get("ok")]
    print(f"\n\n{'#'*64}\nCOHORT DONE: {len(ok)}/{len(pending)} reconstructed  (+ 16-V1 pilot)")
    for s in pending:
        r = results.get(s, {})
        tag = "OK  " if r.get("ok") else "FAIL"
        detail = (f"verts={r.get('verts')} faces={r.get('faces')} pts={r.get('dense_pts')} "
                  f"ext={r.get('extent')}") if r.get("ok") else r.get("reason", "?")
        print(f"  {tag} {s:7} {detail}")


if __name__ == "__main__":
    main()
