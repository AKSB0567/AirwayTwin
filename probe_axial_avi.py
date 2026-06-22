"""
probe_axial_avi.py
==================
Decide whether the CMH 'Axial *.avi' cine files are a Z-SWEEP (frames march
through anatomical levels -> stackable into a 3D volume we can segment+mesh) or
a TEMPORAL cine (a few fixed levels looping over the breathing cycle -> NOT a
volume). This gates whether CMH can become a true 3D airway mesh.

Reads frames in memory only; any saved preview is centre-cropped to strip the
burned-in PHI (same crop as ingest_cmh_airway). Nothing here is committed
(*.avi and analysis_out/ are gitignored).

Run: python probe_axial_avi.py
"""
import os, glob
import numpy as np
import imageio.v2 as imageio
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "HCM data", "16-V1 4D-CT Chest", "16-V1 4D-CT Chest")
OUT = os.path.join(BASE, "analysis_out", "airway_probe")
CROP = (0.30, 0.10, 0.70, 0.82)  # de-id centre crop (x0,y0,x1,y1), matches ingest_cmh_airway


def gray_small(frame, sz=128):
    g = np.asarray(frame).astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    im = Image.fromarray(g).resize((sz, sz), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def deid_crop(frame):
    im = Image.fromarray(np.asarray(frame).astype(np.uint8))
    w, h = im.size
    x0, y0, x1, y1 = CROP
    return im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))


def probe(path):
    rd = imageio.get_reader(path, "ffmpeg")
    meta = rd.get_meta_data()
    smalls, raws = [], []
    for i, fr in enumerate(rd):
        smalls.append(gray_small(fr))
        if i in (0,):  # keep first full frame size info
            H, W = np.asarray(fr).shape[:2]
        raws.append(fr if i % max(1, 9999) == 0 else None)  # not storing all raws
    rd.close()
    n = len(smalls)
    if n == 0:
        print(f"  {os.path.basename(path)}: 0 frames"); return None
    S = np.stack(smalls)                       # (n, 128, 128)
    cons = np.array([np.abs(S[i+1]-S[i]).mean() for i in range(n-1)])    # frame-to-frame motion
    vs0 = np.array([np.abs(S[i]-S[0]).mean() for i in range(n)])         # divergence from frame 0
    mx = vs0.max() + 1e-6
    loop_ratio = vs0[-1] / mx                  # ~0 => returns to start (temporal loop); ~1 => ends far away (sweep)
    peak_at = int(np.argmax(vs0)) / max(1, n-1)
    # monotonic rise fraction of vs0 (sweep => mostly rising to the end)
    rising = float((np.diff(vs0) > 0).mean())
    verdict = ("Z-SWEEP (stackable->volume)" if (loop_ratio > 0.55 and peak_at > 0.7)
               else "TEMPORAL cine (fixed level, loops)" if loop_ratio < 0.35
               else "AMBIGUOUS")
    print(f"  {os.path.basename(path):22s} n={n:4d} fps={meta.get('fps','?'):>5} "
          f"{W}x{H}  vsLast/max={loop_ratio:.2f} peak@{peak_at:.2f} rise={rising:.2f}  -> {verdict}")
    return {"path": path, "n": n, "WH": (W, H), "loop_ratio": loop_ratio,
            "peak_at": peak_at, "rising": rising, "verdict": verdict}


def montage(path, k=6):
    rd = imageio.get_reader(path, "ffmpeg")
    frames = [fr for fr in rd]; rd.close()
    n = len(frames)
    if n == 0:
        return
    idx = [int(round(t*(n-1))) for t in np.linspace(0, 1, k)]
    tiles = [deid_crop(frames[i]) for i in idx]
    th = min(t.size[1] for t in tiles)
    tiles = [t.resize((int(t.size[0]*th/t.size[1]), th)) for t in tiles]
    W = sum(t.size[0] for t in tiles); canvas = Image.new("RGB", (W, th), (0, 0, 0))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0)); x += t.size[0]
    os.makedirs(OUT, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0].replace(" ", "_")
    canvas.save(os.path.join(OUT, f"aviprobe_{name}.png"))
    print(f"     montage -> analysis_out/airway_probe/aviprobe_{name}.png  (idx {idx})")


def main():
    pe5 = os.path.join(RAW, "PEEP 5")
    avis = sorted(glob.glob(os.path.join(pe5, "*.avi")))
    print(f"PEEP 5 AVIs ({len(avis)}):")
    for a in avis:
        r = probe(a)
        if r:
            montage(a)


if __name__ == "__main__":
    main()
