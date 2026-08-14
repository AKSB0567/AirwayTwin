"""
endoscopy_recover.py
====================
Recovery pass for the airway-endoscopy clips that DIDN'T pass the quality gate, so we
get a faithful 3D for as many of the 15 patient videos as the footage allows.

A plain re-run reproduces the same failure (deterministic segment + params), so recovery
CHANGES the inputs that actually matter for a texture/parallax-starved clip:
  * WIDER time window   (more baseline)             t0-3 .. t1+5
  * MORE frames         (~170 raw -> more tracks)    step = win*fps/170
  * keep more frames    (drop_pct 45) + bigger dense cap
It keeps the new result ONLY if it beats what we already had — NON-DESTRUCTIVE: backs up
the existing mesh and restores it if recovery is worse or fails.

HONEST: still faithful dense MVS, up-to-scale, no generative infill. Some clips are
low-texture/blurry and will stay unrecoverable — a footage limit, recorded not faked.

  python endoscopy_recover.py                # all targets, best-recoverable first
  python endoscopy_recover.py --only 2-V1
"""
import os, json, shutil, argparse, traceback
import numpy as np
from endoscopy_pilot import preprocess, colmap_pipeline, PILOT
from endoscopy_cohort import auto_segment, clean_outputs, motion_profile, SUMMARY
from endoscopy_ingest import _quality

BASE = os.path.dirname(os.path.abspath(__file__))
# best-recoverable first: mapper-crash retry, then small-surface grows, then low-texture long shots
TARGETS = ["2-V1", "18-V1", "33-V1", "31-V1", "14-V2", "25-V1"]
REC_SUMMARY = os.path.join(BASE, "analysis_out", "endoscopy", "recovery_summary.json")


def recovery_segment(scope):
    seg = auto_segment(scope)
    if not seg:
        return None
    fps, dur, *_ = motion_profile(scope)
    t0 = max(0.0, seg["t0"] - 3.0)
    t1 = min(dur, seg["t1"] + 5.0)
    step = int(max(2, round((t1 - t0) * fps / 170)))
    return {"t0": round(t0, 1), "t1": round(t1, 1), "step": step,
            "base": [seg["t0"], seg["t1"], seg["step"]]}


def backup(scope):
    dd = os.path.join(PILOT, scope, "dense")
    if not os.path.isdir(dd):
        return None
    bk = os.path.join(PILOT, scope, "dense_backup")
    shutil.rmtree(bk, ignore_errors=True); os.makedirs(bk, exist_ok=True)
    for nm in ("fused.ply", "fused_clean.ply", "mesh_clean.ply"):
        p = os.path.join(dd, nm)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(bk, nm))
    return bk


def restore(scope, bk):
    if not bk or not os.path.isdir(bk):
        return
    dd = os.path.join(PILOT, scope, "dense"); os.makedirs(dd, exist_ok=True)
    for nm in os.listdir(bk):
        shutil.copy(os.path.join(bk, nm), os.path.join(dd, nm))


def _qc(scope):
    import open3d as o3d
    mp = os.path.join(PILOT, scope, "dense", "mesh_clean.ply")
    if not os.path.exists(mp):
        return False, 0.0
    ok, nv, sph = _quality(o3d.io.read_triangle_mesh(mp))
    return bool(ok), float(sph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--dense-max", type=int, default=1600)
    a = ap.parse_args()
    targets = TARGETS if not a.only else [s for s in TARGETS if s in set(a.only.split(","))]

    summary = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
    rec = json.load(open(REC_SUMMARY)) if os.path.exists(REC_SUMMARY) else {}

    for s in targets:
        print(f"\n{'='*64}\n### RECOVER {s}\n{'='*64}", flush=True)
        old = summary.get(s, {})
        old_verts = int(old.get("verts") or 0) if old.get("ok") else 0
        seg = recovery_segment(s)
        if not seg:
            rec[s] = {"recovered": False, "reason": "no usable segment"}
            json.dump(rec, open(REC_SUMMARY, "w"), indent=2)
            print("  no usable segment", flush=True); continue
        print(f"  recovery seg t0={seg['t0']} t1={seg['t1']} step={seg['step']} "
              f"(was {seg['base']}), old_verts={old_verts}", flush=True)
        bk = backup(s)
        try:
            out, img_dir, mask_dir, newK, kept = preprocess(s, seg["t0"], seg["t1"], seg["step"], drop_pct=45)
            print(f"  preprocess kept {kept} frames", flush=True)
            if kept < 8:
                raise RuntimeError(f"too few frames ({kept})")
            colmap_pipeline(out, img_dir, mask_dir, newK, kept, s,
                            [seg["t0"], seg["t1"], seg["step"]], dense_max=a.dense_max)
            r = clean_outputs(s)
        except Exception as e:
            r = {"ok": False, "reason": f"recover error: {str(e)[:140]}"}
            traceback.print_exc()
        new_verts = int(r.get("verts") or 0) if r.get("ok") else 0
        qc_pass, sph = (_qc(s) if r.get("ok") else (False, 0.0))
        accept = r.get("ok") and (old_verts == 0 or new_verts > old_verts)
        if accept:
            r["seg"] = {"t0": seg["t0"], "t1": seg["t1"], "step": seg["step"]}
            summary[s] = r
            rec[s] = {"recovered": True, "qc_pass": qc_pass, "sphericity": round(sph, 3),
                      "new_verts": new_verts, "old_verts": old_verts}
            print(f"  ACCEPT new={new_verts} old={old_verts} qc_pass={qc_pass} sph={sph:.3f}", flush=True)
        else:
            restore(s, bk)
            rec[s] = {"recovered": False, "new_verts": new_verts, "old_verts": old_verts,
                      "reason": r.get("reason", "not better than existing")}
            print(f"  REJECT new={new_verts} old={old_verts} -> restored backup", flush=True)
        json.dump(summary, open(SUMMARY, "w"), indent=2)
        json.dump(rec, open(REC_SUMMARY, "w"), indent=2)

    print(f"\n{'#'*64}\nRECOVERY DONE", flush=True)
    for s in targets:
        print(f"  {s:7} {rec.get(s)}", flush=True)
    print("\nNext: python endoscopy_ingest.py   (rebuild app cache), then restart Streamlit.", flush=True)


if __name__ == "__main__":
    main()
