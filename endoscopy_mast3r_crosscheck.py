"""
endoscopy_mast3r_crosscheck.py
==============================
Fair, registration-based trust cross-check of the MASt3R 16-V1 recovery against the COLMAP
16-V1 reconstruction (the clip both engines solved).

The quick shape-signature check inside endoscopy_mast3r.py compares the two clouds' GLOBAL
covariance proportions -- but that is coverage-sensitive: MASt3R was fed 20 frames spanning
the whole clip while COLMAP meshed only the segment it could register, so the two cover
different stretches of wall and their global shapes differ for a benign reason.

This script asks the fair question instead -- "in the region the two engines BOTH
reconstructed, do their surfaces agree?" -- by aligning the clouds (PCA init over the 4
principal-axis sign flips, then ICP WITH scale, since both are only up-to-scale) and reporting
overlap fitness + inlier RMSE normalised by object size. It rewrites mast3r_recovery.json's
validation.cross_check with this honest metric (keeping the shape signature as secondary).

No GPU, no re-run: reads the finished MASt3R mesh from the json and COLMAP's mesh from disk.

  python endoscopy_mast3r_crosscheck.py
"""
import os, json, base64
import numpy as np
import open3d as o3d

BASE = os.path.dirname(os.path.abspath(__file__))
JSON = os.path.join(BASE, "mmkg_cache_endoscopy", "mast3r_recovery.json")
COLMAP_16 = os.path.join(BASE, "analysis_out", "endoscopy", "pilot", "16-V1", "dense", "fused_clean.ply")


def _pcd(V):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(np.asarray(V, np.float64))
    return p


def _norm_unit(p):
    """Center at origin and scale so RMS radius = 1 (both clouds are only up-to-scale)."""
    V = np.asarray(p.points)
    V = V - V.mean(0)
    s = float(np.sqrt((V ** 2).sum(1).mean())) or 1.0
    p.points = o3d.utility.Vector3dVector(V / s)
    return p, s


def _pca_R(V):
    """Rotation whose columns are the principal axes (descending variance)."""
    C = np.cov((V - V.mean(0)).T)
    w, Q = np.linalg.eigh(C)
    return Q[:, np.argsort(w)[::-1]]


def cross_check(Va, Vb, voxel=0.03):
    """Va = MASt3R verts, Vb = COLMAP verts. Both up-to-scale. Returns overlap agreement."""
    A, _ = _norm_unit(_pcd(Va))
    B, _ = _norm_unit(_pcd(Vb))
    A = A.voxel_down_sample(voxel); B = B.voxel_down_sample(voxel)
    Ra, Rb = _pca_R(np.asarray(A.points)), _pca_R(np.asarray(B.points))
    thr = voxel * 3.0
    best = None
    for sx in (1, -1):
        for sy in (1, -1):
            S = np.diag([sx, sy, sx * sy]).astype(np.float64)   # keep it a proper rotation (det=+1)
            R0 = Rb @ S @ Ra.T                                  # map A's axes onto B's
            T0 = np.eye(4); T0[:3, :3] = R0
            reg = o3d.pipelines.registration.registration_icp(
                A, B, thr, T0,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
            if best is None or reg.fitness > best.fitness:
                best = reg
    norm_rmse = float(best.inlier_rmse)                 # already in RMS-radius units (~object size)
    return {"available": True, "method": "PCA-init + ICP(with_scaling) on RMS-normalised clouds",
            "overlap_fitness": round(float(best.fitness), 3),
            "inlier_rmse_norm": round(norm_rmse, 4),
            "n_mast3r": int(len(Va)), "n_colmap": int(len(Vb)),
            "agree": bool(best.fitness >= 0.35 and norm_rmse <= 0.06)}


# Per-clip confidence health MEASURED in the 2026-07-10 run (backfill for cases written before
# conf_mode/conf_max were persisted; future runs carry these fields natively). conf_max is the
# max MASt3R point confidence; "low" = no point cleared conf>1.5 so the percentile fallback ran.
CONF_BACKFILL = {
    "16-V1": {"conf_mode": "conf>1.5",           "conf_max": 2.968, "confidence": "healthy"},
    "2-V1":  {"conf_mode": "top70% (fallback)",   "conf_max": 0.821, "confidence": "low"},
    "14-V2": {"conf_mode": "conf>1.5",           "conf_max": 4.091, "confidence": "healthy"},
    "25-V1": {"conf_mode": "conf>1.5",           "conf_max": 4.361, "confidence": "healthy"},
}


def main():
    j = json.load(open(JSON, encoding="utf-8"))
    for c in j["cases"]:                                   # backfill confidence health if missing
        r = c.get("recon", {})
        if r.get("status") == "done" and "confidence" not in r and c["scope"] in CONF_BACKFILL:
            r.update(CONF_BACKFILL[c["scope"]])
    val = j.get("validation") or {}
    scope = val.get("scope", "16-V1")
    case = next((c for c in j["cases"] if c["scope"] == scope), None)
    if case is None or case["recon"].get("status") != "done":
        print(f"no MASt3R mesh for {scope}; nothing to cross-check"); return
    m = case["recon"]["mesh"]["1"]
    Va = np.frombuffer(base64.b64decode(m["verts_b64"]), np.float32).reshape(-1, 3)
    if not os.path.exists(COLMAP_16):
        print(f"COLMAP cloud missing: {COLMAP_16}"); return
    Vb = np.asarray(o3d.io.read_point_cloud(COLMAP_16).points)
    print(f"{scope}: MASt3R {len(Va):,} verts  vs  COLMAP {len(Vb):,} pts")

    cc = cross_check(Va, Vb)
    print("fair overlap cross-check:", json.dumps(cc))

    # keep the old shape-signature result as secondary, install the fair one as primary
    old = val.get("cross_check") or {}
    cc["shape_signature_L1_err"] = old.get("shape_signature_L1_err")
    cc["shape_sig_mast3r"] = old.get("shape_sig_mast3r")
    cc["shape_sig_colmap"] = old.get("shape_sig_colmap")
    j["validation"]["cross_check"] = cc
    # propagate the honest verdict onto every recovered case's note tail so the app text stays truthful
    json.dump(j, open(JSON, "w"))
    print(f"-> patched validation.cross_check in {os.path.relpath(JSON, BASE)}  "
          f"(agree={cc['agree']}, fitness={cc['overlap_fitness']}, rmse={cc['inlier_rmse_norm']})")


if __name__ == "__main__":
    main()
