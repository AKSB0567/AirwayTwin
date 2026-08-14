"""
endoscopy_diffusion_sfm.py
==========================
Track B of the airway digital twin: test whether a DIFFUSION image-restoration
front-end recovers endoscopy clips that raw SfM FAILS on (low texture / blur /
specular). Controlled A/B on ONE clip, identical everywhere except the frames:

  preprocess (undistort + mask + blur-drop)               [shared frames]
     |-- arm RAW  : frames as-is           --> colmap_pipeline --> clean + QC
     |-- arm DIFF : SD-Turbo img2img restore--> colmap_pipeline --> clean + QC
  compare: registered imgs, sparse pts, reproj, dense pts, mesh verts, sphericity.

HONESTY: SD-Turbo img2img is GENERATIVE — at high strength it invents mucosal
texture, so SfM would match on fabricated features. We run it at LOW strength
(deblur/enhance regime), composite ONLY inside the airway mask, and then JUDGE:
(a) a before/after frame strip (is detail recovered or invented?), (b) reproj
error must stay low (real correspondences), (c) the surface must be a plausible
lumen, not a new blob. Geometry is still 100% SfM — diffusion only conditions the
2D input. Numbers here are diagnostic, not clinical.

Run:  python endoscopy_diffusion_sfm.py --scope 25-V1 --strength 0.3
"""
import os, sys, json, shutil, argparse
import numpy as np, cv2
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
from endoscopy_pilot import preprocess, colmap_pipeline, PILOT
from endoscopy_cohort import clean_outputs
from endoscopy_ingest import _quality

PROMPT = "sharp, in-focus endoscopic photograph of airway mucosa, fine surface detail, clear, no blur"


def load_pipe():
    import torch
    from diffusers import AutoPipelineForImage2Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    pipe = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=dt).to(dev)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def copy_arm(img_dir, mask_dir, ws):
    """RAW arm: copy the shared preprocessed frames + masks into a workspace."""
    wi, wm = os.path.join(ws, "images"), os.path.join(ws, "masks")
    shutil.rmtree(ws, ignore_errors=True); os.makedirs(wi); os.makedirs(wm)
    for nm in os.listdir(img_dir):
        shutil.copy(os.path.join(img_dir, nm), os.path.join(wi, nm))
    for nm in os.listdir(mask_dir):
        shutil.copy(os.path.join(mask_dir, nm), os.path.join(wm, nm))
    return wi, wm


def restore_arm(pipe, img_dir, mask_dir, ws, strength):
    """DIFF arm: SD-Turbo img2img each frame (masked), write to a workspace."""
    import torch
    wi, wm = os.path.join(ws, "images"), os.path.join(ws, "masks")
    shutil.rmtree(ws, ignore_errors=True); os.makedirs(wi); os.makedirs(wm)
    names = sorted(n for n in os.listdir(img_dir) if n.endswith(".png"))
    for nm in names:
        bgr = cv2.imread(os.path.join(img_dir, nm)); H, W = bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((512, 512), Image.BILINEAR)
        gen = torch.Generator(device=pipe.device).manual_seed(0)
        out = pipe(prompt=PROMPT, image=pil, strength=strength, guidance_scale=0.0,
                   num_inference_steps=4, generator=gen).images[0]
        res = cv2.cvtColor(np.array(out.resize((W, H), Image.BILINEAR)), cv2.COLOR_RGB2BGR)
        mp = os.path.join(mask_dir, nm + ".png")
        if os.path.exists(mp):
            res[cv2.imread(mp, 0) == 0] = 0                     # keep surround black (match preprocess)
            shutil.copy(mp, os.path.join(wm, nm + ".png"))
        cv2.imwrite(os.path.join(wi, nm), res)
    print(f"  restored {len(names)} frames (SD-Turbo, strength {strength})", flush=True)
    return wi, wm


def qc(scope_ws):
    """clean + QC one arm; return sparse/dense/mesh stats."""
    import open3d as o3d
    r = clean_outputs(scope_ws)                                 # SOR + Poisson-from-clean + largest cluster
    if not r.get("ok"):
        return {"ok": False, "reason": r.get("reason", "?")}
    mp = os.path.join(PILOT, scope_ws, "dense", "mesh_clean.ply")
    ok, nv, sph = _quality(o3d.io.read_triangle_mesh(mp))
    r.update({"qc_pass": bool(ok), "sphericity": sph})
    return r


def strip(img_dir, diff_dir, out_png, n=3):
    names = sorted(x for x in os.listdir(img_dir) if x.endswith(".png"))
    pick = [names[int(f * (len(names) - 1))] for f in (0.2, 0.5, 0.8)][:n]
    rows = []
    for nm in pick:
        a = cv2.imread(os.path.join(img_dir, nm)); b = cv2.imread(os.path.join(diff_dir, nm))
        h = 240; a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h)); b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
        rows.append(np.hstack([a, np.full((h, 6, 3), 40, np.uint8), b]))
    w = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 10, np.uint8)]) for r in rows]
    cv2.imwrite(out_png, np.vstack([np.pad(r, ((0, 8), (0, 0), (0, 0))) for r in rows]))
    print(f"  before/after strip -> {out_png}  (left=raw, right=diffusion)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="25-V1")
    ap.add_argument("--strength", type=float, default=0.3)
    a = ap.parse_args()
    csum = json.load(open(os.path.join(BASE, "analysis_out", "endoscopy", "cohort_summary.json")))
    seg = csum.get(a.scope, {}).get("seg")
    if not seg:
        print("no segment for", a.scope); sys.exit(1)
    t0, t1, stp = seg["t0"], seg["t1"], seg["step"]
    print(f"### {a.scope}  seg=({t0},{t1},{stp})  strength={a.strength}", flush=True)

    out, img_dir, mask_dir, newK, kept = preprocess(a.scope, t0, t1, stp)
    print(f"  preprocess: {kept} frames", flush=True)

    raw_ws = os.path.join(PILOT, a.scope + "__raw")
    diff_ws = os.path.join(PILOT, a.scope + "__diff")
    wi_r, wm_r = copy_arm(img_dir, mask_dir, raw_ws)
    pipe = load_pipe()
    wi_d, wm_d = restore_arm(pipe, img_dir, mask_dir, diff_ws, a.strength)
    strip(wi_r, wi_d, os.path.join(BASE, "analysis_out", "endoscopy", f"diff_strip_{a.scope}.png"))

    print("\n-- ARM: RAW --", flush=True)
    s_raw = colmap_pipeline(raw_ws, wi_r, wm_r, newK, kept, a.scope + "__raw", [t0, t1, stp]) or {}
    q_raw = qc(a.scope + "__raw") if s_raw else {"ok": False, "reason": "no sfm model"}
    print("\n-- ARM: DIFFUSION --", flush=True)
    s_diff = colmap_pipeline(diff_ws, wi_d, wm_d, newK, kept, a.scope + "__diff", [t0, t1, stp]) or {}
    q_diff = qc(a.scope + "__diff") if s_diff else {"ok": False, "reason": "no sfm model"}

    res = {"scope": a.scope, "strength": a.strength, "seg": seg,
           "raw": {**s_raw, **q_raw}, "diffusion": {**s_diff, **q_diff}}
    json.dump(res, open(os.path.join(BASE, "analysis_out", "endoscopy", f"diff_ab_{a.scope}.json"), "w"), indent=2)
    print("\n" + "=" * 60)
    print(f"A/B  {a.scope}   (raw SfM  ->  diffusion-restored SfM)")
    for k in ("n_reg", "n_sparse", "reproj", "dense_pts", "verts", "sphericity", "qc_pass"):
        print(f"  {k:11}: {res['raw'].get(k)}   ->   {res['diffusion'].get(k)}")
    print(f"  raw reason: {res['raw'].get('reason','-')} | diff reason: {res['diffusion'].get('reason','-')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
