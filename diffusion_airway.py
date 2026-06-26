"""
diffusion_airway.py
===================
Run a REAL latent-diffusion model (Stable Diffusion Turbo) on the CMH airway data,
as a concrete demo of the diffusion family from the research review. Two uses (the
"enhancement" role the review found feasible on our data):
  - diffusion RESTORATION of the degraded 8-bit airway CT slices,
  - diffusion ENHANCEMENT of the de-identified airway-tree VR renders.
Caches before/after pairs -> the "Diffusion Lab" tab.

HONEST: SD-Turbo is trained on natural images and ADDS synthetic detail (img2img);
this is a demo of the capability, NOT a faithful medical reconstruction. Runs on the
GTX 1080 Ti (fp16, ~3 GB). MUST run as a file.

Run: python diffusion_airway.py
"""
import os, json, base64, io, glob
import numpy as np
import imageio.v2 as imageio
from PIL import Image
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
CMH = os.path.join(BASE, "HCM data", "16-V1 4D-CT Chest", "16-V1 4D-CT Chest")
VR_CACHE = os.path.join(BASE, "mmkg_cache_4d", "cmh_airway")   # de-identified renders
OUT = os.path.join(BASE, "mmkg_cache_diffusion")
DEID = (0.30, 0.10, 0.70, 0.82)
BLOCK = 64


def deid(g):
    h, w = g.shape[:2]; x0, y0, x1, y1 = DEID
    return g[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]


def b64(im):
    buf = io.BytesIO(); im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ct_slices(peep, phases_pick=(0, 5, 10), s=32):
    """A few mid-trachea CT slices (de-identified) from the cine, across phases."""
    rd = imageio.get_reader(os.path.join(CMH, f"PEEP {peep}", f"Axial PEEP {peep}.avi"), "ffmpeg")
    fr = []
    for f in rd:
        g = np.asarray(f).astype(np.float32); g = g.mean(2) if g.ndim == 3 else g
        fr.append(deid(g))
    rd.close()
    hmin = min(x.shape[0] for x in fr); wmin = min(x.shape[1] for x in fr)
    F = np.stack([x[:hmin, :wmin] for x in fr]); nb = len(F) // BLOCK
    F = F[:nb * BLOCK].reshape(nb, BLOCK, hmin, wmin)
    out = []
    for p in phases_pick:
        if p < nb:
            out.append(Image.fromarray(np.clip(F[p, min(s, BLOCK - 1)], 0, 255).astype(np.uint8)).convert("RGB"))
    return out


def main():
    from diffusers import AutoPipelineForImage2Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    print(f"loading SD-Turbo on {dev} ({dt})...")
    pipe = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=dt)
    pipe = pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass
    g = torch.Generator(device=dev).manual_seed(0)

    items = []
    CT_PROMPT = "high resolution CT scan of the chest, sharp, denoised, fine detail, grayscale radiology"
    VR_PROMPT = "detailed 3D rendered anatomical airway tree, trachea and bronchi, smooth medical illustration"

    for peep in (5, 7, 8):
        for i, img in enumerate(ct_slices(peep)):
            before = img.resize((512, 512))
            after = pipe(prompt=CT_PROMPT, image=before, strength=0.38,
                         guidance_scale=0.0, num_inference_steps=4, generator=g).images[0]
            items.append({"kind": "CT restoration", "peep": peep, "label": f"PEEP {peep} · airway CT slice #{i + 1}",
                          "before": b64(before), "after": b64(after)})
            print(f"  CT  PEEP {peep} #{i + 1} done")
    for peep in (5, 7, 8):
        jpgs = sorted(glob.glob(os.path.join(VR_CACHE, f"peep{peep}", "rot_*.jpg")))[:: max(1, 15 // 2)][:2]
        for i, fp in enumerate(jpgs):
            before = Image.open(fp).convert("RGB").resize((512, 512))
            after = pipe(prompt=VR_PROMPT, image=before, strength=0.45,
                         guidance_scale=0.0, num_inference_steps=4, generator=g).images[0]
            items.append({"kind": "airway-tree enhance", "peep": peep, "label": f"PEEP {peep} · airway render #{i + 1}",
                          "before": b64(before), "after": b64(after)})
            print(f"  VR  PEEP {peep} #{i + 1} done")

    os.makedirs(OUT, exist_ok=True)
    json.dump({"model": "stabilityai/sd-turbo", "device": dev, "items": items},
              open(os.path.join(OUT, "diffusion_demo.json"), "w"))
    print(f"-> wrote mmkg_cache_diffusion/diffusion_demo.json ({len(items)} before/after pairs)")


if __name__ == "__main__":
    main()
