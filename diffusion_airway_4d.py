"""
diffusion_airway_4d.py
======================
Per-PHASE 3D airway objects -> a true 4D sequence, reconstructed THROUGH the
diffusion restoration, plus an endoluminal camera path. The 4D extension of
diffusion_airway_3d.py (which made ONE 3D object per PEEP from the z-sweep).

Pipeline (per PEEP), entirely in the cine's own coordinate frame so the airway,
the translucent body shell, and the fly-through camera all align:

  1. load_cine_phases(Axial PEEP N.avi, block=64)  -> ~15 real phase volumes
  2. SD-Turbo img2img restoration of EVERY slice of EVERY phase (the diffusion
     2D->3D step; GTX 1080 Ti, fp16)
  3. fuse each restored phase with the measured phase: mix = (1-w)*raw + w*diff
     (the measured part re-anchors the air-lumen signal SD-Turbo discards, the
     diffusion part carries the restored detail -- same fusion as diffusion_airway_3d)
  4. REFERENCE = mean of the fused phases (high-SNR) -> ONE clean trachea
     centerline (camera path / tube template) + ONE body shell. Per-phase
     *independent* segmentation of the coarse 64-slice volumes jitters; measuring
     per-phase CALIBER against a stable shared centerline is the coherent fix.
  5. resample the centerline to N arc-length stations and sweep a FIXED-topology
     ring tube; per phase only the per-station RADIUS changes (measured from the
     fused phase, smoothed over time with wrap) -> every phase shares vertex order,
     so the 4D is coherent and morphable (research: template sweep + temporal smooth).
  6. body shell mesh (downsampled, translucent), centerline -> camera path,
     per-phase air-inverted MIP (the "original video" grid).

Output: mmkg_cache_diffusion/diffusion_4d.json
  { model, device, voxel, label_config, cases:[ {
      peep, n_phases, ampl, station_count, ring_count,
      body:{meshes}, frames:[ {airway:{meshes}, mip(jpg b64)} ],
      camera_path:[[x,y,z]...]  } ] }
  Airway frames share faces/topology (parametric tube) -> viewer can morph.

HONEST: 8-bit lung-windowed video, no HU. SD-Turbo invents texture (img2img) and
does not preserve the air lumen, so the lumen is re-anchored from the measured
stack; geometry is trachea-level only. Capability demo, NOT clinical.

Run:  python diffusion_airway_4d.py                      # all PEEPs (resume-safe)
      python diffusion_airway_4d.py --peep 7             # one PEEP
      python diffusion_airway_4d.py --peep 7 --phases 4 --work 384 --preview   # fast smoke + PNG
"""
import os, json, base64, io, argparse, time, warnings
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from airway3d.loaders import load_cine_phases, load_axial_cine
from airway3d.pipeline import _prep, _track_centerlines
from airway3d.build import AIRWAY_CFG, VOXEL, _caliber_signal
from ingest_4d import extract_meshes
import diffusion_airway_3d as d3       # reuse diffuse_stack / coronal_airinv / b64png

BASE = os.path.dirname(os.path.abspath(__file__))
CMH = os.path.join(BASE, "HCM data", "16-V1 4D-CT Chest", "16-V1 4D-CT Chest")
OUT = os.path.join(BASE, "mmkg_cache_diffusion")
PEEPS = (5, 7, 8)
FUSE_W = 0.3            # diffusion weight in the fusion (lumen-preserving)
AMPL = 2.6             # caliber-amplitude magnification (visibility), same as cmh4d
BODY_DS = 2            # body shell downsample factor (keeps the shell light)
N_STATIONS = 80        # centerline stations (arc-length resampled) -> tube rings
RING = 24             # points around each ring
RSCALE = 0.75          # world-radius scale on the measured (px) radius (thin, clean cast)


# --------------------------------------------------------------------------- #
# marching-cubes mesh in the FULL (uncropped) frame -> body shell (aligned)
# --------------------------------------------------------------------------- #
def mesh_full(mask, voxel=VOXEL, ds=1):
    m = mask.astype(np.uint8)
    vx = list(voxel)
    if ds > 1:
        m = (ndi.zoom(m.astype(np.float32), 1.0 / ds, order=0) > 0.5).astype(np.uint8)
        vx = [v * ds for v in voxel]
    if m.sum() < 30:
        return {}
    return extract_meshes(m, vx, [1])


# --------------------------------------------------------------------------- #
# parametric swept tube with FIXED topology across phases (shared verts order)
# --------------------------------------------------------------------------- #
def _centerline_arrays(polyline):
    pl = sorted(polyline)
    zs = np.array([p[0] for p in pl], float)
    ys = np.array([p[1] for p in pl], float)
    xt = np.array([p[2] for p in pl], float)
    rs = np.array([p[3] for p in pl], float)
    zr = np.arange(int(zs.min()), int(zs.max()) + 1)
    cyz = ndi.gaussian_filter1d(np.interp(zr, zs, ys), 3.5, mode="nearest")
    cxz = ndi.gaussian_filter1d(np.interp(zr, zs, xt), 3.5, mode="nearest")
    rz = ndi.gaussian_filter1d(np.interp(zr, zs, rs), 3.0, mode="nearest")
    return zr, cyz, cxz, rz


def _resample_stations(zr, cyz, cxz, rz, voxel, n=N_STATIONS):
    """Arc-length resample the centerline to n stations. Returns world points S(n,3),
    array-index stations (z_i, cy_i, cx_i) for radius measurement, and base radius (px)."""
    vz, vy, vx = voxel
    P = np.stack([zr * vz, cyz * vy, cxz * vx], axis=1)               # world coords
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, s[-1], n)
    S = np.stack([np.interp(u, s, P[:, d]) for d in range(3)], axis=1)
    z_i = np.interp(u, s, zr); cy_i = np.interp(u, s, cyz); cx_i = np.interp(u, s, cxz)
    r0 = np.interp(u, s, rz)
    return S, z_i, cy_i, cx_i, r0


def _parallel_frames(S):
    """Rotation-minimizing (parallel-transport) frames along S -> tangents,N,B (n,3).
    Avoids twist/flips so the tube ring topology is consistent (research Q1/Q3)."""
    n = len(S)
    T = np.gradient(S, axis=0)
    T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    N = np.zeros_like(S); B = np.zeros_like(S)
    N[0] = np.cross(a, T[0]); N[0] /= (np.linalg.norm(N[0]) + 1e-9)
    B[0] = np.cross(T[0], N[0])
    for k in range(1, n):
        v = N[k - 1] - T[k] * np.dot(N[k - 1], T[k])    # project previous normal onto new plane
        nv = np.linalg.norm(v)
        N[k] = v / nv if nv > 1e-6 else N[k - 1]
        B[k] = np.cross(T[k], N[k])
    return T, N, B


# precompute ring faces once (shared by all phases / PEEPs with same N,RING)
def _tube_faces(n_st, m):
    faces = []
    for k in range(n_st - 1):
        for j in range(m):
            a = k * m + j
            b = k * m + (j + 1) % m
            c = (k + 1) * m + (j + 1) % m
            d = (k + 1) * m + j
            faces.append((a, b, d)); faces.append((b, c, d))
    base = n_st * m
    for j in range(m):                                   # end caps (fans to centre verts)
        faces.append((base, j, (j + 1) % m))
        faces.append((base + 1, (n_st - 1) * m + (j + 1) % m, (n_st - 1) * m + j))
    return np.asarray(faces, np.int32)


def tube_mesh(S, N, B, radius, m=RING):
    """Sweep rings of radius[k] around station S[k] in frame (N,B). Returns the b64
    mesh dict (label '1'); faces identical across phases (shared topology)."""
    n_st = len(S)
    ang = np.linspace(0, 2 * np.pi, m, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    verts = np.empty((n_st * m, 3), np.float32)
    norms = np.empty((n_st * m, 3), np.float32)
    for k in range(n_st):
        off = ca[:, None] * N[k][None, :] + sa[:, None] * B[k][None, :]   # (m,3) radial dirs
        verts[k * m:(k + 1) * m] = S[k][None, :] + radius[k] * off
        norms[k * m:(k + 1) * m] = off
    verts = np.vstack([verts, S[0][None, :], S[-1][None, :]]).astype(np.float32)  # cap centres
    norms = np.vstack([norms, -np.gradient(S, axis=0)[0][None, :],
                       np.gradient(S, axis=0)[-1][None, :]]).astype(np.float32)
    faces = _tube_faces(n_st, m)
    return {"1": {
        "verts_b64": base64.b64encode(verts.tobytes()).decode(),
        "faces_b64": base64.b64encode(np.ascontiguousarray(faces).tobytes()).decode(),
        "normals_b64": base64.b64encode(norms.tobytes()).decode(),
        "n_verts": int(verts.shape[0]), "n_faces": int(faces.shape[0])}}


def _longest_run(mask):
    """Indices of the longest contiguous True run in a 1D boolean array."""
    best_s = best_e = cur_s = 0
    for i, m in enumerate(mask):
        if not m:
            cur_s = i + 1
        elif i - cur_s > best_e - best_s:
            best_s, best_e = cur_s, i
    return np.arange(best_s, best_e + 1) if mask.any() else np.arange(0)


def _radius_profile(mix, z_i, cy_i, cx_i, air_pct=5.0, win=0.16):
    """Per-station lumen radius (px) from a fused phase: nearest air component to the
    centerline station within a local window -> sqrt(area/pi)."""
    v, body = _prep(mix)
    thr = np.percentile(v[body], air_pct)
    air = (v < thr) & body
    Z, Y, X = mix.shape
    rwin = int(win * X)
    prof = np.full(len(z_i), np.nan)
    for k in range(len(z_i)):
        z = int(round(z_i[k]))
        if z < 0 or z >= Z:
            continue
        cy, cx = int(cy_i[k]), int(cx_i[k])
        y0, y1 = max(0, cy - rwin), min(Y, cy + rwin)
        x0, x1 = max(0, cx - rwin), min(X, cx + rwin)
        sub = air[z, y0:y1, x0:x1]
        if not sub.any():
            continue
        lab, nlb = ndi.label(sub)
        ly, lx = cy - y0, cx - x0
        best = None
        for i in range(1, nlb + 1):
            ys, xs = np.where(lab == i)
            d2 = (ys.mean() - ly) ** 2 + (xs.mean() - lx) ** 2
            if best is None or d2 < best[0]:
                best = (d2, len(xs))
        if best:
            prof[k] = np.sqrt(best[1] / np.pi)
    return prof


def build_peep(peep, pipe, gen, dev, max_phases=0, work=512, preview=False, diffuse_sweep=True):
    sweep = os.path.join(CMH, f"PEEP {peep}", "Axial.avi")
    cine = os.path.join(CMH, f"PEEP {peep}", f"Axial PEEP {peep}.avi")
    if not (os.path.exists(sweep) and os.path.exists(cine)):
        print(f"! PEEP {peep}: missing sweep/cine"); return None
    d3.WORK = work

    # --- GEOMETRY: clean long trachea centerline + body from the high-res z-sweep,
    #     diffusion-restored (the "diffusion 2D->3D object"). The sweep gives a far
    #     cleaner/longer cast than the coarse 64-slice cine, and a single global
    #     caliber scalar (below) needs no z-correspondence with it. ---
    print(f"PEEP {peep}: loading z-sweep {os.path.basename(sweep)} ...", flush=True)
    svol, _ = load_axial_cine(sweep)
    if diffuse_sweep:
        print(f"  diffusion-restoring sweep ({svol.shape[0]} slices) ...", flush=True)
        smix = (1.0 - FUSE_W) * svol + FUSE_W * d3.diffuse_stack(svol, pipe, gen, dev)
    else:
        smix = svol
    v, body = _prep(smix)
    air = (v < np.percentile(v[body], 5.0)) & body
    Z, Y, X = smix.shape
    polylines = _track_centerlines(air, 0.030 * Y * X, (0.16 * X) ** 2,
                                   0.45 * Y, 0.50 * X, (0.03, 0.60), 8, max_tracks=1)
    if not polylines:
        print(f"! PEEP {peep}: no centerline from sweep"); return None
    zr, cyz, cxz, rz = _centerline_arrays(polylines[0])
    S, z_i, cy_i, cx_i, r0 = _resample_stations(zr, cyz, cxz, rz, VOXEL)
    _, Nf, Bf = _parallel_frames(S)
    base_world = np.clip(r0 * VOXEL[1] * RSCALE, 0.8, None)             # world radius, taper kept
    body_mesh = mesh_full(body, ds=BODY_DS)
    print(f"  centerline {len(S)} stations; body shell verts="
          f"{sum(m.get('n_verts', 0) for m in body_mesh.values())}", flush=True)

    # --- MOTION: real per-phase caliber from the diffusion-restored cine (the 4D).
    #     _caliber_signal measures the central trachea lumen per phase (verified
    #     coherent, lag-1 autocorr ~0.8) -> one robust scale per phase. ---
    print(f"PEEP {peep}: loading cine phases; diffusing + fusing ...", flush=True)
    phases = load_cine_phases(cine)
    if max_phases:
        phases = phases[:max_phases]
    P = len(phases)
    mixes, t0 = [], time.time()
    for p, ph in enumerate(phases):
        dvol = d3.diffuse_stack(ph, pipe, gen, dev)
        mixes.append((1.0 - FUSE_W) * ph + FUSE_W * dvol)
        print(f"    phase {p + 1}/{P} fused ({time.time() - t0:.0f}s)", flush=True)
    scale_t, info = _caliber_signal(mixes, ampl=AMPL)
    scale_t = np.asarray(scale_t, float)[:P]
    print(f"  caliber {info}; per-phase scale {[round(float(x), 3) for x in scale_t]}", flush=True)

    # --- per-phase parametric tube (shared topology) + original MIP ---
    frames = []
    for p in range(P):
        frames.append({"airway": {"meshes": tube_mesh(S, Nf, Bf, base_world * float(scale_t[p]))},
                       "mip": d3.coronal_airinv(phases[p])})

    case = {"peep": peep, "n_phases": P, "ampl": AMPL, "fuse_w": FUSE_W,
            "station_count": len(S), "ring_count": RING, "caliber": info,
            "body": {"meshes": body_mesh}, "frames": frames,
            "camera_path": [[float(x) for x in pt] for pt in S], "voxel": list(VOXEL)}
    if preview:
        _preview_png(peep, S, scale_t, body)
    return case


def _preview_png(peep, S, scale_t, body):
    """Quick coronal sanity image: body silhouette + kept centerline + caliber cycle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8, 5))
    sil = body.max(axis=1).astype(float)                  # coronal silhouette (z,x)
    ax[0].imshow(sil, cmap="gray", aspect="auto"); ax[0].set_title(f"PEEP {peep} body + centerline")
    ax[0].plot(S[:, 2] / VOXEL[2], S[:, 0] / VOXEL[0], "c-", lw=2)
    ax[1].plot(range(1, len(scale_t) + 1), scale_t, "o-")
    ax[1].set_title("per-phase caliber scale (uniform)"); ax[1].set_xlabel("phase"); ax[1].set_ylabel("scale")
    ax[1].axhline(1.0, color="gray", ls=":")
    os.makedirs(os.path.join(BASE, "analysis_out", "airway_probe"), exist_ok=True)
    fp = os.path.join(BASE, "analysis_out", "airway_probe", f"diff4d_preview_peep{peep}.png")
    fig.tight_layout(); fig.savefig(fp, dpi=90); plt.close(fig)
    print(f"  preview -> {fp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peep", type=int, default=0)
    ap.add_argument("--phases", type=int, default=0)
    ap.add_argument("--work", type=int, default=512)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--no-sweep-diffuse", action="store_true", help="skip diffusing the z-sweep (faster smoke)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from diffusers import AutoPipelineForImage2Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    print(f"loading SD-Turbo on {dev} ({dt})...", flush=True)
    pipe = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=dt).to(dev)
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass
    gen = torch.Generator(device=dev).manual_seed(0)

    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "diffusion_4d.json")
    existing = {}
    if os.path.exists(out_path):           # always load so --force on one PEEP keeps the others
        try:
            existing = {c["peep"]: c for c in json.load(open(out_path)).get("cases", [])}
        except Exception:
            existing = {}

    todo = [args.peep] if args.peep else list(PEEPS)
    for peep in todo:
        if peep in existing and not args.force and not args.phases:
            print(f"PEEP {peep}: cached, skip (use --force to rebuild)"); continue
        case = build_peep(peep, pipe, gen, dev, max_phases=args.phases, work=args.work,
                          preview=args.preview, diffuse_sweep=not args.no_sweep_diffuse)
        if case is None:
            continue
        existing[peep] = case
        label_config = {str(l): {"name": c["name"], "rgb": c["rgb"],
                                 "hex": "#%02x%02x%02x" % tuple(c["rgb"]), "show": True}
                        for l, c in AIRWAY_CFG.items()}
        json.dump({"model": "stabilityai/sd-turbo", "device": dev, "voxel": list(VOXEL),
                   "label_config": label_config,
                   "cases": [existing[k] for k in sorted(existing)]},
                  open(out_path, "w"))
        print(f"-> wrote diffusion_4d.json (PEEP {peep} done; {len(existing)} case(s))\n", flush=True)


if __name__ == "__main__":
    main()
