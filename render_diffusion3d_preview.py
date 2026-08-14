"""Dev-only: offscreen-render the diffusion-3D airway reconstructions to one PNG
(no browser/Streamlit), to eyeball mesh quality — raw stack vs diffusion-restored
stack, per PEEP. Mirrors render_cmh3d_preview.py."""
import json, base64, os
import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True
d = json.load(open("mmkg_cache_diffusion/diffusion_3d.json"))
cases = sorted(d["cases"], key=lambda c: c["peep"])


def orient(a):  # matches integrated_app _orient3
    o = a.copy(); o[:, 0] = a[:, 2]; o[:, 1] = -a[:, 0]; o[:, 2] = -a[:, 1]
    return o


def poly(mm):
    v = orient(np.frombuffer(base64.b64decode(mm["verts_b64"]), np.float32).reshape(-1, 3))
    f = np.frombuffer(base64.b64decode(mm["faces_b64"]), np.int32).reshape(-1, 3)
    return pv.PolyData(v, np.hstack([np.full((len(f), 1), 3, np.int32), f]).ravel())


n = len(cases)
pl = pv.Plotter(off_screen=True, shape=(2, n), window_size=(380 * n, 760), border=False)
for col, c in enumerate(cases):
    for row, (src, color) in enumerate([("raw", "#9aa6b2"), ("diff", "#50aaeb")]):
        pl.subplot(row, col)
        mm = c[src]["meshes"].get("1")
        if mm:
            pl.add_mesh(poly(mm), color=color, smooth_shading=True)
        tag = "raw stack" if src == "raw" else "diffusion stack"
        pl.add_text(f"PEEP {c['peep']} · {tag}\n{c[src]['airway_vox']} vox",
                    position="upper_edge", font_size=11, color="white")
        pl.set_background("#0a0e1a")
        pl.view_vector([0, 0, 1], viewup=[0, 1, 0])
        pl.reset_camera()
os.makedirs("analysis_out/airway_probe", exist_ok=True)
out = "analysis_out/airway_probe/diffusion3d_airway.png"
pl.screenshot(out)
print("wrote", out)
