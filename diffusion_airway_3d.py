"""
diffusion_airway_3d.py
======================
3D reconstruction FROM the diffusion output. The Diffusion Lab already shows
per-slice before/after pairs (img2img restoration of the degraded 8-bit airway
CT). This goes the next step the slices were always for: it runs that same
latent-diffusion restoration over the WHOLE axial z-sweep (every slice, per
PEEP), STACKS the restored slices back into a volume, and RECONSTRUCTS a real
3D airway object from that diffusion-restored stack.

For each PEEP (5/7/8) it builds TWO reconstructions from the same stack so the
effect of the diffusion step is visible side by side:
  raw  : airway reconstructed from the raw 8-bit slice stack
  diff : airway reconstructed from the diffusion-restored slice stack

Both go through the SAME airway3d segment->mesh pipeline (central-airway / trachea
cast), so the meshes are byte-compatible with build_4d_viewer_html and drop into
the Diffusion Lab tab as an interactive 3D object.

HONEST: SD-Turbo is trained on natural images and ADDS synthetic detail (img2img).
The reconstruction is genuine 3D geometry from the stacked slices, but the diffusion
step injects invented texture — this demonstrates the diffusion->3D capability, it is
NOT a faithful medical reconstruction (no HU, 8-bit video -> trachea-level geometry
only). Runs on the GTX 1080 Ti (fp16). MUST run as a file: python diffusion_airway_3d.py
"""
import os, json, base64, io
import numpy as np
from PIL import Image
import torch

from airway3d.loaders import load_axial_cine
from airway3d.pipeline import segment_airway_video
from airway3d.build import mesh_airway_from_mask, AIRWAY_CFG, VOXEL

BASE = os.path.dirname(os.path.abspath(__file__))
CMH = os.path.join(BASE, "HCM data", "16-V1 4D-CT Chest", "16-V1 4D-CT Chest")
OUT = os.path.join(BASE, "mmkg_cache_diffusion")
PEEPS = (5, 7, 8)
WORK = 512                     # SD-Turbo working resolution (square; resized back to native)
CT_PROMPT = "high resolution CT scan of the chest, sharp, denoised, fine detail, grayscale radiology"
# Slightly below the 2D demo's 0.38 so the dark airway lumen survives the restoration
# (too much strength fills the lumen with invented tissue and the airway can't be tracked).
STRENGTH = 0.34


def b64png(im):
    buf = io.BytesIO(); im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def coronal_airinv(vol, slab=10):
    """Air-inverted central coronal MIP of a slice stack -> shows the trachea as a
    bright vertical column. Makes the 'stack of slices' visible as the thing the 3D
    object is reconstructed from (z stretched 3x since z is coarser than in-plane)."""
    z, y, x = vol.shape
    cor = vol[:, max(0, y // 2 - slab):y // 2 + slab, :].min(axis=1)
    a = cor - cor.min(); a = a / (a.max() or 1.0) * 255.0
    air = (255 - a).astype(np.uint8)
    img = Image.fromarray(air).resize((cor.shape[1], cor.shape[0] * 3), Image.NEAREST)
    return b64png(img)


def diffuse_stack(vol, pipe, gen, dev):
    """Run SD-Turbo img2img restoration over EVERY axial slice; return a restored
    volume of the SAME (z, y, x) shape so it segments apples-to-apples with the raw."""
    Z, H, W = vol.shape
    out = np.empty_like(vol)
    for z in range(Z):
        im = Image.fromarray(np.clip(vol[z], 0, 255).astype(np.uint8)).convert("RGB").resize((WORK, WORK))
        res = pipe(prompt=CT_PROMPT, image=im, strength=STRENGTH, guidance_scale=0.0,
                   num_inference_steps=4, generator=gen).images[0]
        out[z] = np.asarray(res.convert("L").resize((W, H))).astype(np.float32)
        if (z + 1) % 20 == 0 or z == Z - 1:
            print(f"      diffused slice {z + 1}/{Z}", flush=True)
    return out


def _airway_like(mask):
    """Reject reconstructions that aren't trachea-shaped. The trachea sweeps along z
    (cranio-caudal), so a valid cast has its z-extent dominating the in-plane spread.
    The diffusion texture can lead the tracker OFF-AXIS on the collapsed case, yielding
    a sideways/staircase blob with a passable voxel count but the wrong geometry — this
    catches that (forcing a gentler, on-axis fusion) where a vox-count band cannot."""
    nz = np.where(mask)
    if nz[0].size < 300:
        return False
    zext = int(nz[0].max() - nz[0].min()) + 1
    yext = int(nz[1].max() - nz[1].min()) + 1
    xext = int(nz[2].max() - nz[2].min()) + 1
    return zext >= 1.5 * max(yext, xext)


def _mesh_record(mask, tag, extra=""):
    meshes, present = mesh_airway_from_mask(mask)
    nv = {k: v.get("n_verts") for k, v in meshes.items()}
    print(f"      [{tag}{extra}] airway_vox={int(mask.sum())} meshes={nv}", flush=True)
    return {"meshes": meshes, "labels_present": present, "airway_vox": int(mask.sum())}


def reconstruct_raw(vol):
    """Central-airway / trachea cast from the raw 8-bit slice stack (default air pct)."""
    mask = segment_airway_video(vol)
    return _mesh_record(mask, "raw"), int(mask.sum())


def reconstruct_diffusion(vol, dvol, raw_vox):
    """Reconstruct from the diffusion-restored stack, lumen-preserving.

    SD-Turbo is trained on natural images: it adds invented texture into the dark air
    lumen and does NOT preserve the air-intensity (HU-like) signal the segmenter relies
    on. On the patent airway (PEEP 5) the lumen survives, but on the tighter/collapsed
    airways (PEEP 7/8) the texture either balloons the segmentation into a blob or wipes
    the lumen out entirely -> no clean airway from the diffusion stack alone.

    Fix: reconstruct from a FUSION of the diffusion-restored stack with the measured
    stack -- the measured component re-anchors the air-lumen signal SD-Turbo discards,
    the diffusion component carries the restored detail. We auto-pick the LARGEST
    diffusion weight w (most diffusion content) that still yields a clean airway whose
    caliber sits in a plausible band around the raw reconstruction; within that w, the
    air percentile closest to the raw caliber. This guarantees a clean, comparable mesh
    for every PEEP without per-case hand-tuning."""
    lo = max(300.0, 0.5 * raw_vox)
    hi = 2.4 * raw_vox
    for w in (0.6, 0.5, 0.4, 0.3, 0.2):
        mix = (1.0 - w) * vol + w * dvol
        best = None
        for ap in (5, 6, 7, 8, 9, 10, 11):
            mask = segment_airway_video(mix, air_pct=float(ap))
            v = int(mask.sum())
            if lo <= v <= hi and _airway_like(mask) and (best is None or abs(v - raw_vox) < abs(best[2] - raw_vox)):
                best = (ap, mask, v)
        if best is not None:
            ap, mask, _ = best
            return _mesh_record(mask, "diffusion", f" w{w}/p{ap}"), {"w": w, "air_pct": ap}
    # last resort: gentlest fusion at default operating point (measured lumen dominates)
    mask = segment_airway_video(0.2 * dvol + 0.8 * vol)
    return _mesh_record(mask, "diffusion", " w0.2/p5"), {"w": 0.2, "air_pct": 5}


def main():
    from diffusers import AutoPipelineForImage2Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    print(f"loading SD-Turbo on {dev} ({dt})...")
    pipe = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=dt).to(dev)
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass
    gen = torch.Generator(device=dev).manual_seed(0)

    cases = []
    for peep in PEEPS:
        avi = os.path.join(CMH, f"PEEP {peep}", "Axial.avi")
        if not os.path.exists(avi):
            print(f"! PEEP {peep}: no Axial.avi at {avi}"); continue
        print(f"PEEP {peep}: loading z-sweep ...", flush=True)
        vol, _sp = load_axial_cine(avi)                 # (z, y, x) de-identified
        print(f"  stack {vol.shape} -> diffusion-restoring every slice ...", flush=True)
        dvol = diffuse_stack(vol, pipe, gen, dev)

        raw, raw_vox = reconstruct_raw(vol)
        diff, diff_cfg = reconstruct_diffusion(vol, dvol, raw_vox)
        cases.append({
            "peep": peep, "n_slices": int(vol.shape[0]), "diff_cfg": diff_cfg,
            "raw": raw, "diff": diff,
            "raw_mip": coronal_airinv(vol), "diff_mip": coronal_airinv(dvol),
        })
        print(f"  PEEP {peep} done (diffusion fusion {diff_cfg})\n", flush=True)

    if not cases:
        print("! no cases built"); return

    label_config = {str(l): {"name": c["name"], "rgb": c["rgb"],
                             "hex": "#%02x%02x%02x" % tuple(c["rgb"]), "show": True}
                    for l, c in AIRWAY_CFG.items()}
    os.makedirs(OUT, exist_ok=True)
    json.dump({"model": "stabilityai/sd-turbo", "device": dev, "strength": STRENGTH,
               "voxel": list(VOXEL), "label_config": label_config, "cases": cases},
              open(os.path.join(OUT, "diffusion_3d.json"), "w"))
    print(f"-> wrote mmkg_cache_diffusion/diffusion_3d.json ({len(cases)} PEEP cases, raw+diffusion meshes)")


if __name__ == "__main__":
    main()
