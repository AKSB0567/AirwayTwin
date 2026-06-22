"""Dev-only: offscreen-render the reconstructed CMH airway lumen across PEEP to a
single PNG (no browser/Streamlit), to eyeball mesh quality + the PEEP progression."""
import json, base64
import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True
s = json.load(open("mmkg_cache_4d/cmh3d_airway/series.json"))


def orient(a):  # matches integrated_app _orient_cmh3d (X=Left, Y=Superior, Z=Anterior)
    o = a.copy(); o[:, 0] = a[:, 2]; o[:, 1] = -a[:, 0]; o[:, 2] = -a[:, 1]
    return o


def poly(mm):
    v = orient(np.frombuffer(base64.b64decode(mm["verts_b64"]), np.float32).reshape(-1, 3))
    f = np.frombuffer(base64.b64decode(mm["faces_b64"]), np.int32).reshape(-1, 3)
    return pv.PolyData(v, np.hstack([np.full((len(f), 1), 3, np.int32), f]).ravel())


n = len(s["frames"])
pl = pv.Plotter(off_screen=True, shape=(1, n), window_size=(420 * n, 640), border=False)
for i, fr in enumerate(s["frames"]):
    pl.subplot(0, i)
    if "1" in fr["meshes"]:
        pl.add_mesh(poly(fr["meshes"]["1"]), color="#50aaeb", smooth_shading=True)
    if "2" in fr["meshes"]:
        pl.add_mesh(poly(fr["meshes"]["2"]), color="#cdaf87", opacity=0.18, smooth_shading=True)
    pl.add_text(fr["label"], position="upper_edge", font_size=14, color="white")
    pl.set_background("#0a0e1a")
    pl.view_vector([0, 0, 1], viewup=[0, 1, 0])   # anterior
    pl.reset_camera()
pl.screenshot("analysis_out/airway_probe/cmh3d_airway_peep.png")
print("wrote analysis_out/airway_probe/cmh3d_airway_peep.png")
