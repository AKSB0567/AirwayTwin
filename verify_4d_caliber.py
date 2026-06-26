"""Rigorously confirm real 4D motion: reshape the cine to (15 phases, 64 slices), find a
mid-trachea slice (compact central dark lumen inside the body), segment the trachea lumen
per phase, and report the 15-value caliber signal + coherence. Smooth/periodic = real
motion; flat or random = noise/repeats."""
import numpy as np
import imageio.v2 as imageio
from scipy import ndimage as ndi
from PIL import Image

CROP = (0.30, 0.10, 0.70, 0.82)
BLOCK = 64


def deid(g):
    h, w = g.shape[:2]; x0, y0, x1, y1 = CROP
    return g[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]


def load_cine(peep, sz=200):
    path = rf"HCM data\16-V1 4D-CT Chest\16-V1 4D-CT Chest\PEEP {peep}\Axial PEEP {peep}.avi"
    rd = imageio.get_reader(path, "ffmpeg"); fr = []
    for f in rd:
        g = np.asarray(f).astype(np.float32); g = g.mean(2) if g.ndim == 3 else g
        fr.append(np.asarray(Image.fromarray(deid(g)).resize((sz, sz), Image.BILINEAR), np.float32))
    rd.close()
    F = np.stack(fr); nb = len(F) // BLOCK
    return F[:nb * BLOCK].reshape(nb, BLOCK, sz, sz)


def trachea_area(img, cy, cx, rad):
    body = ndi.binary_fill_holes(img > 30)
    air = (img < 28) & body
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    central = (yy - cy) ** 2 + (xx - cx) ** 2 < rad ** 2
    a = air & central
    lab, n = ndi.label(a)
    if n == 0:
        return 0, a
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    big = lab == int(np.argmax(sizes))
    return int(big.sum()), big


for peep in (5, 7, 8):
    F = load_cine(peep); P, S, H, W = F.shape
    cy, cx, rad = int(0.42 * H), int(0.50 * W), int(0.18 * W)
    # choose trachea slice = slice (upper-mid, 6..34) with the most STABLE compact central lumen
    best = None
    for s in range(6, 34):
        areas = [trachea_area(F[p, s], cy, cx, rad)[0] for p in range(P)]
        am = np.mean(areas)
        if 25 < am < 0.6 * np.pi * rad * rad and (best is None or am > best[1]):
            best = (s, am, areas)
    if best is None:
        print(f"PEEP {peep}: no clear trachea slice found"); continue
    s, am, areas = best
    areas = np.array(areas, float)
    rng = (areas.max() - areas.min()) / (areas.max() + 1e-6) * 100
    d = areas - areas.mean()
    ac1 = float(np.corrcoef(d[:-1], d[1:])[0, 1]) if d.std() > 0 else 0.0  # lag-1 autocorr: >0 = smooth
    print(f"PEEP {peep}: trachea slice {s}/{S}  lumen px/phase = {[int(a) for a in areas]}")
    print(f"          mean={am:.0f}px range={rng:.0f}%  lag1-autocorr={ac1:+.2f}  "
          f"({'COHERENT motion' if ac1 > 0.25 and rng > 12 else 'weak/noisy'})")
    # zoomed montage of the trachea ROI across phases, lumen outlined red
    tiles = []
    for p in range(P):
        sub = F[p, s, cy - rad:cy + rad, cx - rad:cx + rad]
        g = np.clip(sub, 0, 255).astype(np.uint8); rgb = np.stack([g, g, g], -1)
        _, big = trachea_area(F[p, s], cy, cx, rad)
        bsub = big[cy - rad:cy + rad, cx - rad:cx + rad]
        edge = bsub ^ ndi.binary_erosion(bsub)
        rgb[edge] = [240, 60, 60]
        tiles.append(Image.fromarray(rgb).resize((90, 90), Image.NEAREST))
    Wm = sum(t.width for t in tiles)
    canvas = Image.new("RGB", (Wm, 90), (0, 0, 0)); x = 0
    for t in tiles:
        canvas.paste(t, (x, 0)); x += t.width
    canvas.save(f"analysis_out/airway_probe/trachea_caliber_peep{peep}.png")
print("zoomed montages -> analysis_out/airway_probe/trachea_caliber_peep[5|7|8].png")
