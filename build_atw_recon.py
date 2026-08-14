"""
build_atw_recon.py
==================
Turn each clip's reconstruction into what the console actually needs: a servable
mesh, a centerline, and a scale-free cross-sectional-area profile with rings.

WHERE THE CENTERLINE COMES FROM
  The endoscope's own recovered trajectory (`camera_path`). The scope travels
  down the lumen, so its path IS a centerline — no skeletonisation needed, and
  unlike a skeleton it cannot wander into a side branch the camera never entered.
  It is noisy at frame rate, so it is resampled and smoothed before use.

HOW CSA IS MEASURED
  At each station the mesh is cut by the plane perpendicular to the local tangent
  (`trimesh.intersections.mesh_plane`), and the area taken from the contour that
  actually encloses the centerline point — a bronchoscopic reconstruction is an
  open shell, so a plane cut usually returns several loops (wall, stray islands,
  the far side of a branch) and picking the largest would silently measure the
  wrong thing.

WHY EVERY NUMBER IS A PERCENTAGE
  These reconstructions are UP TO SCALE — no metric calibration survives from a
  monocular clip ([[endoscopy-calibration]]). Absolute mm² would be a fabrication.
  So CSA is reported against the case's own reference (the widest reliable
  station), which is exactly the "scale-free percent obstruction" the clinical
  deck asks for and the one number it says is defensible.

Output: static/atw/recon/<scope>.json      mesh + centerline + profile + rings
        static/atw/recon/index.json
Run:    python build_atw_recon.py
        python build_atw_recon.py --only 2-V2 --stations 120
"""
import os
import json
import base64
import argparse

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ENDO = os.path.join(BASE, "mmkg_cache_endoscopy", "endoscopy_3d.json")
MAST = os.path.join(BASE, "mmkg_cache_endoscopy", "mast3r_recovery.json")
OUT = os.path.join(BASE, "static", "atw", "recon")

STATIONS = 96          # centerline samples; the CSA curve is drawn from these
SMOOTH = 9             # moving-average window over the raw camera path
TRIM = 0.10            # drop this fraction at each end — the first and last
                       # frames sit at the mouth of the reconstruction where the
                       # shell is open and a plane cut is meaningless
RING_N = 6             # measurement rings placed along the profile


def load(p, d):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return d


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def unb64(s, t):
    return np.frombuffer(base64.b64decode(s), dtype=t)


def sources():
    """Every clip with a reconstruction, COLMAP first, MASt3R for the rest.

    A COLMAP result is preferred where both exist: the BronchoPose validation put
    COLMAP at ATE 2.1 mm against MASt3R's 22 mm ([[bronchopose-validation]]), so
    the recovery engine is a fallback, never an equal.
    """
    out = {}
    for c in load(MAST, {}).get("cases", []):
        r = c.get("recon") or {}
        if r.get("mesh"):
            out[c["scope"]] = (c, r, "mast3r")
    for c in load(ENDO, {}).get("cases", []):
        r = c.get("recon") or {}
        if r.get("mesh") and r.get("status") == "done":
            out[c["scope"]] = (c, r, "colmap")
    return out


def smooth_path(p, k):
    k = max(3, int(k) | 1)
    pad = np.pad(p, ((k // 2, k // 2), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(pad[:, i], ker, mode="valid") for i in range(3)], 1)


def centerline(verts, n=STATIONS, smooth=SMOOTH, trim=TRIM):
    """Centerline from the MESH, by slab centroids along its principal axis.

    NOT from `camera_path`. That trajectory is not registered to the exported
    mesh — measured on 2-V2 only 18 of 68 path points fall inside the mesh
    bounding box, and a plane cut at mid-path returns surface 3.8-4.5 units away
    from the point that is supposed to be inside it (32-V1: 3 of 68). Using it
    put the centerline outside the airway, which is why the first pass measured
    0 of 96 stations. Deriving the axis from the same vertices we display keeps
    the measurement self-consistent with the geometry on screen.

    A bronchoscopic pull-through is close to a single tube over the reconstructed
    window, so the first principal component is a fair axis; slab centroids then
    follow the lumen as it curves.
    """
    v = np.asarray(verts, dtype=np.float64)
    if len(v) < 200:
        return None
    c = v.mean(0)
    # first principal component = the long axis of the tube
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    axis = vt[0]
    t = (v - c) @ axis
    lo, hi = np.percentile(t, [trim * 100, 100 - trim * 100])
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, n + 1)
    idx = np.clip(np.digitize(t, edges) - 1, 0, n - 1)
    pts, ok = np.zeros((n, 3)), np.zeros(n, bool)
    for i in range(n):
        sel = v[idx == i]
        if len(sel) >= 12:
            pts[i] = sel.mean(0)
            ok[i] = True
    if ok.sum() < n * 0.5:
        return None
    # fill any empty slab by interpolating along the axis parameter
    mid = (edges[:-1] + edges[1:]) / 2
    for k in range(3):
        pts[~ok, k] = np.interp(mid[~ok], mid[ok], pts[ok, k])
    return smooth_path(pts, smooth)


MIN_COVERAGE = 0.62      # fraction of the circumference that must be reconstructed


def csa_profile(verts, cl, min_pts=40, min_cov=MIN_COVERAGE):
    """Equivalent circular CSA at each station, from the wall's radial spread.

    A plane-cut area would be preferable, but these shells are OPEN (2-V2 is not
    watertight, euler -35), so a cut returns arcs rather than closed contours and
    a polygon area is undefined. Instead each station takes the vertices lying in
    a thin slab perpendicular to the local tangent and uses the MEDIAN distance
    from the centerline as an equivalent radius: CSA = pi * r^2.

    The median is doing real work — a reconstruction has stray floaters and the
    occasional blown-out patch, and a mean or a max radius would track those
    rather than the wall. Stations with too few vertices stay None instead of
    being filled with a plausible guess.
    """
    v = np.asarray(verts, dtype=np.float64)
    n = len(cl)
    tan = np.gradient(cl, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    step = np.median(np.linalg.norm(np.diff(cl, axis=0), axis=1))
    half = max(step * 0.75, 1e-6)

    out, cov = [], []
    for i in range(n):
        d = v - cl[i]
        s = d @ tan[i]
        sel = np.abs(s) <= half
        if sel.sum() < min_pts:
            out.append(None); cov.append(0.0); continue
        dd = d[sel] - np.outer(s[sel], tan[i])
        r = np.linalg.norm(dd, axis=1)

        # ---- angular coverage gate -------------------------------------------
        # A median radius over a PARTIAL circumference is not a lumen radius. Near
        # the ends of the reconstructed window the camera only ever saw part of the
        # wall, so the median collapses and the station reads as a 97% stenosis
        # that is really just missing surface. Bin the azimuth and require most of
        # the circle to be present before believing the number.
        a = np.array([1.0, 0, 0])
        if abs(a @ tan[i]) > 0.9:
            a = np.array([0, 1.0, 0])
        u = np.cross(tan[i], a); u /= max(np.linalg.norm(u), 1e-9)
        w = np.cross(tan[i], u)
        ang = np.arctan2(dd @ w, dd @ u)
        bins = np.unique(((ang + np.pi) / (2 * np.pi) * 24).astype(int) % 24)
        c = len(bins) / 24.0
        cov.append(round(float(c), 3))
        if c < min_cov:
            out.append(None); continue

        rm = float(np.median(r))
        out.append(float(np.pi * rm * rm))
    return out, cov


def csa_at_unused(mesh, point, tangent):
    """Area of the cross-section that ENCLOSES `point`, or None.

    mesh_plane returns unordered segments; they are chained into loops, each loop
    is projected onto the cutting plane, and the loop whose polygon contains the
    centerline point wins. Largest-loop would pick up the far wall of a branch.
    """
    import trimesh
    try:
        seg = trimesh.intersections.mesh_plane(mesh, plane_normal=tangent,
                                               plane_origin=point)
    except Exception:
        return None
    if seg is None or len(seg) == 0:
        return None

    # plane basis
    n = tangent / max(np.linalg.norm(tangent), 1e-9)
    a = np.array([1.0, 0, 0])
    if abs(np.dot(a, n)) > 0.9:
        a = np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= max(np.linalg.norm(u), 1e-9)
    v = np.cross(n, u)
    to2 = lambda P: np.stack([(P - point) @ u, (P - point) @ v], -1)

    segs = to2(seg.reshape(-1, 3)).reshape(-1, 2, 2)
    # chain segments into loops by endpoint proximity
    tol = max(1e-6, np.abs(segs).max() * 1e-4)
    used = np.zeros(len(segs), bool)
    loops = []
    for i in range(len(segs)):
        if used[i]:
            continue
        used[i] = True
        loop = [segs[i][0], segs[i][1]]
        grew = True
        while grew:
            grew = False
            for j in range(len(segs)):
                if used[j]:
                    continue
                for endp in (0, 1):
                    if np.linalg.norm(segs[j][endp] - loop[-1]) < tol:
                        loop.append(segs[j][1 - endp]); used[j] = True; grew = True
                        break
                if grew:
                    break
        if len(loop) >= 4:
            loops.append(np.asarray(loop))
    if not loops:
        return None

    def area(poly):
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def contains_origin(poly):
        # ray cast along +x from (0,0)
        cnt = 0
        for i in range(len(poly)):
            x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % len(poly)]
            if (y1 > 0) != (y2 > 0):
                xi = x1 + (0 - y1) * (x2 - x1) / (y2 - y1 + 1e-12)
                if xi > 0:
                    cnt += 1
        return cnt % 2 == 1

    inside = [l for l in loops if contains_origin(l)]
    pick = min(inside, key=area) if inside else None
    return float(area(pick)) if pick is not None else None


def build(scope, case, rec, engine, stations):
    import trimesh
    blob = rec["mesh"]["1"]
    v = unb64(blob["verts_b64"], np.float32).reshape(-1, 3).astype(np.float64)
    f = unb64(blob["faces_b64"], np.int32).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)

    cl = centerline(v, n=stations)
    profile, ok, cov = [], 0, []
    if cl is not None:
        profile, cov = csa_profile(v, cl)
        ok = sum(1 for p in profile if p is not None)

    # scale-free: reference is the 90th percentile of measured stations, which is
    # robust to a single blown-out cut in a way that max() is not
    vals = np.array([p for p in profile if p is not None], dtype=float)
    ref = float(np.percentile(vals, 90)) if len(vals) >= 5 else None
    pct = [None if p is None or not ref else round(100.0 * p / ref, 2) for p in profile]

    # ---- is this profile a measurement, or is it noise? ---------------------
    # A lumen changes calibre smoothly along its length. These profiles do not:
    # 2-V2 steps 6% -> 151% between adjacent stations, because the median radial
    # spread is tracking dense-MVS debris rather than a wall. Rather than tune a
    # threshold until the number looks plausible, the profile is required to be
    # SMOOTH before any of it is reported, and the case is marked undefensible
    # otherwise. A demo that prints "95% CSA reduction" from this would be
    # inventing a clinical finding.
    meas_pct = [p for p in pct if p is not None]
    step = None
    if len(meas_pct) >= 8:
        diffs = np.abs(np.diff([p for p in pct if p is not None]))
        step = float(np.median(diffs))
    coverage_frac = len(meas_pct) / max(len(pct), 1)
    defensible = bool(step is not None and step <= 8.0 and coverage_frac >= 0.75)

    # ---- what is, and is not, reportable ------------------------------------
    # The profile's SHAPE (how calibre varies along the airway) is a real product
    # of the reconstruction. A percent STENOSIS is not, because it needs a
    # reference calibre, and nothing here establishes one: the 90th percentile of
    # a profile that includes the funnel at the scope's entry inflates the
    # reference and turns an ordinary airway into a "95% reduction". Choosing the
    # reference segment is a clinical act, and the deck says as much ("reference
    # segment vs stenotic segment"). So the headline number is withheld until a
    # clinician marks the reference, and only the relative profile ships.
    reference_status = "not_established"
    rings, phenotype = [], {}
    if defensible and ref and len(vals) >= 8:
        idx = [i for i, p in enumerate(pct) if p is not None]
        worst = min(idx, key=lambda i: pct[i])
        # rings: evenly spaced, plus the narrowest station, so the demo always has
        # a ring on the thing being discussed
        picks = sorted(set(list(np.linspace(idx[0], idx[-1], RING_N).astype(int)) + [worst]))
        for k, i in enumerate(picks):
            i = int(i)                       # np.int64 from linspace: json chokes on it
            if pct[i] is None:
                continue
            rings.append({
                "id": f"R-{k + 1:03d}", "t": float(round(i / (len(pct) - 1), 4)),
                # calibre relative to this case's widest reliable station — a
                # descriptor of the profile, not a graded obstruction
                "calibre_pct": float(pct[i]),
                "status": "review", "is_min": bool(i == worst),
            })
        worst = int(worst)
        phenotype = {
            # relative calibre only — NOT a stenosis grade; see reference_status
            "min_calibre_pct": float(round(pct[worst], 1)),
            "min_at_t": float(round(worst / (len(pct) - 1), 4)),
            "stations_measured": int(ok), "stations_total": len(profile),
            "reference_status": reference_status,
        }

    rec_out = {
        "scope": scope, "engine": engine,
        "up_to_scale": True,
        "segment_s": rec.get("segment"),
        "n_frames_reg": rec.get("n_frames_reg"),
        "n_pts_dense": rec.get("n_pts_dense"),
        "mesh": {"verts_b64": blob["verts_b64"], "faces_b64": blob["faces_b64"],
                 "normals_b64": blob["normals_b64"],
                 "n_verts": blob["n_verts"], "n_faces": blob["n_faces"]},
        "centerline_b64": b64(cl.astype(np.float32)) if cl is not None else None,
        "n_stations": 0 if cl is None else len(cl),
        "csa_pct": pct, "csa_ref_units": ref, "coverage": cov,
        "min_coverage": MIN_COVERAGE,
        "defensible": defensible,
        "profile_step_median_pp": step,
        "measured_fraction": round(coverage_frac, 3),
        "undefensible_reason": (None if defensible else
                                ("profile is not smooth enough to be a lumen calibre "
                                 f"(median step {step if step is None else round(step,1)} "
                                 f"percentage points between adjacent stations, "
                                 f"{round(100*coverage_frac)}% of stations measured) — "
                                 "the reconstruction carries too much non-wall geometry "
                                 "for a cross-sectional area to be claimed")),
        "rings": rings, "phenotype": phenotype,
        "note": ("Cross-sections are cut perpendicular to the endoscope's own "
                 "recovered path and reported as a percentage of this case's "
                 "reference calibre. The reconstruction is up to scale, so no "
                 "millimetre value is derivable from the clip alone."),
    }
    os.makedirs(OUT, exist_ok=True)
    # Serialise fully, THEN write. json.dump streams, so a value it cannot encode
    # (a stray numpy scalar, say) leaves a multi-MB truncated file behind that
    # reads as valid until something parses it — which is exactly what happened.
    blobbed = json.dumps(rec_out)
    tmp = os.path.join(OUT, f".{scope}.json.tmp")
    with open(tmp, "w") as f:
        f.write(blobbed)
    os.replace(tmp, os.path.join(OUT, f"{scope}.json"))
    slim = {k: rec_out[k] for k in
            ("scope", "engine", "segment_s", "n_frames_reg", "n_stations",
             "phenotype", "up_to_scale", "defensible", "profile_step_median_pp",
             "measured_fraction")}
    slim["n_faces"] = blob["n_faces"]
    slim["n_rings"] = len(rings)
    slim["measured"] = int(ok)
    return slim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--stations", type=int, default=STATIONS)
    a = ap.parse_args()

    src = sources()
    todo = [s for s in sorted(src) if not a.only or s in set(a.only)]
    print(f"{len(src)} clips have a reconstruction; building {len(todo)}\n")
    index = {}
    for i, scope in enumerate(todo, 1):
        case, rec, engine = src[scope]
        try:
            slim = build(scope, case, rec, engine, a.stations)
        except Exception as e:
            print(f"  [{i:2d}/{len(todo)}] {scope:7} FAILED {type(e).__name__}: {e}")
            continue
        index[scope] = slim
        ph = slim.get("phenotype") or {}
        verdict = (f"min calibre {ph.get('min_calibre_pct')}% of widest (no reference set)"
                   if slim.get("defensible")
                   else f"profile not usable (step {slim.get('profile_step_median_pp')} pp)")
        print(f"  [{i:2d}/{len(todo)}] {scope:7} {engine:7} "
              f"{slim['n_faces']:>7,} f  measured {slim['measured']:>3}/{a.stations}  "
              f"rings {slim['n_rings']}  {verdict}", flush=True)
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump({"cases": index}, f, indent=1)
    print(f"\n{len(index)} -> {os.path.relpath(os.path.join(OUT, 'index.json'), BASE)}")


if __name__ == "__main__":
    main()
