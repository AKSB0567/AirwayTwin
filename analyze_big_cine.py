"""Classify the big 960-frame 'Axial PEEP N.avi' cines: temporal (airway moving
over a cycle) vs spatial sweep. De-id center-crop; motion signature + autocorr + montage."""
import sys
import numpy as np
import imageio.v2 as imageio
from PIL import Image

CROP = (0.30, 0.10, 0.70, 0.82)


def deid(g):
    h, w = g.shape[:2]
    x0, y0, x1, y1 = CROP
    return g[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]


peep = sys.argv[1] if len(sys.argv) > 1 else "8"
path = rf"HCM data\16-V1 4D-CT Chest\16-V1 4D-CT Chest\PEEP {peep}\Axial PEEP {peep}.avi"
rd = imageio.get_reader(path, "ffmpeg")
smalls, raws = [], []
for i, fr in enumerate(rd):
    g = np.asarray(fr).astype(np.float32)
    g = g.mean(2) if g.ndim == 3 else g
    c = deid(g)
    smalls.append(np.asarray(Image.fromarray(c).resize((96, 96), Image.BILINEAR), np.float32))
    if i % 80 == 0:
        raws.append((i, Image.fromarray(c.astype(np.uint8))))
rd.close()

S = np.stack(smalls)
n = len(S)
vs0 = np.array([np.abs(S[i] - S[0]).mean() for i in range(n)])
cons = np.array([np.abs(S[i + 1] - S[i]).mean() for i in range(n - 1)])
d = vs0 - vs0.mean()
ac = np.correlate(d, d, "full")[n - 1:]
ac = ac / ac[0]
peaks = [k for k in range(3, 250) if ac[k] > ac[k - 1] and ac[k] > ac[k + 1] and ac[k] > 0.2]
cv = cons.std() / cons.mean()
verdict = "STEADY -> spatial sweep" if cv < 0.5 else "OSCILLATING -> temporal/dynamic"

print(f"PEEP {peep}: n={n} frames")
print(f"  vs0 last/max={vs0[-1] / vs0.max():.2f}  peak_at={np.argmax(vs0) / n:.2f}")
print(f"  consec-diff mean={cons.mean():.2f} cv={cv:.2f}  -> {verdict}")
print(f"  autocorr candidate periods (frames): {peaks[:8]}")

tiles = [im for _, im in raws][:12]
h = min(t.size[1] for t in tiles)
tiles = [t.resize((int(t.size[0] * h / t.size[1]), h)) for t in tiles]
W = sum(t.size[0] for t in tiles)
canvas = Image.new("RGB", (W, h), (0, 0, 0))
x = 0
for t in tiles:
    canvas.paste(t.convert("RGB"), (x, 0)); x += t.size[0]
canvas.save(f"analysis_out/airway_probe/big960_peep{peep}_montage.png")
print(f"  montage frame idx: {[i for i, _ in raws][:12]} -> analysis_out/airway_probe/big960_peep{peep}_montage.png")
