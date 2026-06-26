"""Decode a couple of before/after pairs from the diffusion cache into one montage."""
import json, base64, io
from PIL import Image, ImageDraw

d = json.load(open("mmkg_cache_diffusion/diffusion_demo.json"))
items = d["items"]
ct = next(i for i in items if i["kind"] == "CT restoration")
vr = next(i for i in items if i["kind"] == "airway-tree enhance")


def dec(uri, sz=300):
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB").resize((sz, sz))


canvas = Image.new("RGB", (620, 700), (10, 14, 26))
dr = ImageDraw.Draw(canvas)
dr.text((10, 4), f"SD-Turbo img2img  ·  model={d.get('model')}  ·  {d.get('device')}", fill=(200, 210, 230))
pairs = [("CT restoration — INPUT (8-bit)", ct["before"], "CT — DIFFUSION OUTPUT", ct["after"], 24),
         ("airway render — INPUT", vr["before"], "render — DIFFUSION OUTPUT", vr["after"], 360)]
for lt, b, rt, a, y in pairs:
    canvas.paste(dec(b), (5, y + 14)); canvas.paste(dec(a), (315, y + 14))
    dr.text((8, y), lt, fill=(150, 180, 230)); dr.text((318, y), rt, fill=(230, 170, 150))
canvas.save("analysis_out/diffusion_preview.png")
print("wrote analysis_out/diffusion_preview.png")
