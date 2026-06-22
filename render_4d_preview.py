"""Dev-only: render the REAL build_4d_viewer_html to a standalone HTML for one
lung case, so it can be screenshotted with headless Chrome (no Streamlit needed)."""
import re, json, base64, sys
import numpy as np

# extract build_4d_viewer_html source from integrated_app.py and exec it in isolation
src = open("integrated_app.py", encoding="utf-8").read()
m = re.search(r"\ndef build_4d_viewer_html\(.*?\n(?=\ndef build_4d_slice_viewer_html\()", src, re.S)
ns = {"base64": base64, "np": np, "json": json}
exec(m.group(0), ns)
build = ns["build_4d_viewer_html"]

case = sys.argv[1] if len(sys.argv) > 1 else "lung_100"
default_view = sys.argv[2] if len(sys.argv) > 2 else "Anterior"
s = json.load(open(f"mmkg_cache_4d/{case}/series.json"))
lc = s["label_config"]
lmap = {lid: {"name": c["name"], "rgb": c["rgb"], "show": True} for lid, c in lc.items()}
opac = {lid: 1.0 for lid in lc}

# anatomical views, valid once meshes are oriented X=Left, Y=Superior(up), Z=Anterior
LUNG_VIEWS = [
    {"name": "Anterior", "dir": [0, 0, 1], "up": [0, 1, 0]},
    {"name": "Posterior", "dir": [0, 0, -1], "up": [0, 1, 0]},
    {"name": "Left", "dir": [1, 0, 0], "up": [0, 1, 0]},
    {"name": "Right", "dir": [-1, 0, 0], "up": [0, 1, 0]},
    {"name": "Superior", "dir": [0, 1, 0], "up": [0, 0, 1]},
    {"name": "Inferior", "dir": [0, -1, 0], "up": [0, 0, -1]},
]
views = sorted(LUNG_VIEWS, key=lambda v: v["name"] != default_view)  # chosen view first = default


def _upright(a):
    # mesh coords are (col0=Superior, col1=Posterior, col2=Left). Map to world
    # X=Left, Y=Superior(up), Z=Anterior(=-Posterior) for an anatomical anterior view.
    out = a.copy(); out[:, 0] = a[:, 2]; out[:, 1] = a[:, 0]; out[:, 2] = -a[:, 1]
    return out


def dec(mm):
    v = np.frombuffer(base64.b64decode(mm["verts_b64"]), np.float32).reshape(-1, 3)
    n = np.frombuffer(base64.b64decode(mm["normals_b64"]), np.float32).reshape(-1, 3)
    return {
        "verts": _upright(v),
        "faces": np.frombuffer(base64.b64decode(mm["faces_b64"]), np.int32).reshape(-1, 3),
        "normals": _upright(n),
        "n_verts": mm["n_verts"], "n_faces": mm["n_faces"],
    }


frames = [{lid: dec(mm) for lid, mm in fr["meshes"].items()} for fr in s["frames"]]
html = build({}, frames, lmap, opac, frame_labels=[fr["label"] for fr in s["frames"]],
             height=720, fps=4, views=views)
open("preview_4d.html", "w", encoding="utf-8").write(html)
print("wrote preview_4d.html for", case, "default view:", default_view, "frames:", len(frames))
