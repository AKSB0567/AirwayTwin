"""Is 'Axial PEEP N.avi' (960 = 15 x 64) real 4D (15 timepoints x 64-slice sweep)
or 15 identical repeats? Compare the SAME intra-sweep slice across the 15 blocks."""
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
BLOCK = 64
path = rf"HCM data\16-V1 4D-CT Chest\16-V1 4D-CT Chest\PEEP {peep}\Axial PEEP {peep}.avi"
rd = imageio.get_reader(path, "ffmpeg")
frames = []
for fr in rd:
    g = np.asarray(fr).astype(np.float32)
    g = g.mean(2) if g.ndim == 3 else g
    frames.append(np.asarray(Image.fromarray(deid(g)).resize((160, 160), Image.BILINEAR), np.float32))
rd.close()
F = np.stack(frames)
n = len(F)
nb = n // BLOCK
F = F[:nb * BLOCK].reshape(nb, BLOCK, 160, 160)   # (blocks, slice, H, W)
print(f"PEEP {peep}: {n} frames -> {nb} blocks x {BLOCK} slices")

# For several mid-chest slice positions, how much do the blocks differ (temporal signal)?
for s in (20, 32, 44):
    stack = F[:, s]                       # (nb, H, W) — same slice index across all blocks
    perslice_std = stack.std(0).mean()    # variation across blocks at this slice
    b0_vs_last = np.abs(stack[0] - stack[-1]).mean()
    # variation across blocks vs variation across z (sanity: temporal change vs anatomical change)
    print(f"  slice {s}: across-block std={perslice_std:.2f}  block0-vs-block{nb-1} meandiff={b0_vs_last:.2f}")

# montage: same slice (32) across blocks 0,3,6,9,12,14
s = 32
sel = [0, 3, 6, 9, 12, nb - 1]
tiles = [Image.fromarray(np.clip(F[b, s], 0, 255).astype(np.uint8)) for b in sel]
W = sum(t.width for t in tiles)
canvas = Image.new("RGB", (W, tiles[0].height), (0, 0, 0))
x = 0
for t in tiles:
    canvas.paste(t.convert("RGB"), (x, 0)); x += t.width
canvas.save(f"analysis_out/airway_probe/blocks_sameslice_peep{peep}.png")
print(f"  same-slice-{s} across blocks {sel} -> analysis_out/airway_probe/blocks_sameslice_peep{peep}.png")
print("  (if these 6 tiles differ -> 15 timepoints = REAL 4D; if identical -> just repeats)")
