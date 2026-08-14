"""
build_airway_reference.py  —  BronchoPose "reference / ideal airway" mesher
===========================================================================
Turns the 6 BronchoPose airway segmentations (D:/PhD/MMKG/Bronco/BronchoPose/
Segmentations/*.mat) into web-ready geometry for the reference-airway viewer:

  * P18/P20/P21/P25/P30  ->  3D airway LUMEN surface (marching cubes)
  * Lens3                ->  airway CENTERLINE tree (613-node graph -> segments)

Output: mmkg_cache_airway_ref/airway_ref.json   (base64 float32/uint32 buffers)
Run:    .venv/Scripts/python.exe build_airway_reference.py
"""
import os, sys, json, base64
import numpy as np
import scipy.io
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import trimesh

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.join(BASE, "Bronco", "BronchoPose", "Segmentations")
OUT = os.path.join(BASE, "mmkg_cache_airway_ref", "airway_ref.json")
LUMEN = ["P18", "P20", "P21", "P25", "P30"]
TARGET = 90.0            # normalised size (longest bbox extent) in viewer units
MAX_FACES = 20000        # decimation ceiling per lumen mesh (web-friendly)


def b64(arr, dtype):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode()


def load_vol(pid):
    m = scipy.io.loadmat(os.path.join(SEG, pid + ".mat"))
    key = "DistalGlobalTh" if "DistalGlobalTh" in m else \
        [k for k in m if not k.startswith("__") and getattr(m[k], "ndim", 0) == 3][0]
    return (m[key] > 0)


def keep_main_components(mesh, keep_frac=0.02):
    """Drop marching-cubes speckle; keep components with >=keep_frac of total area."""
    comps = mesh.split(only_watertight=False)
    if len(comps) <= 1:
        return mesh
    areas = np.array([c.area for c in comps])
    keep = [c for c, a in zip(comps, areas) if a >= keep_frac * areas.sum()]
    return trimesh.util.concatenate(keep) if keep else mesh


def normalise(verts, center, scale):
    return (verts - center) * scale


def mesh_lumen(pid):
    vol = load_vol(pid).astype(np.float32)
    voxels = int(vol.sum())
    # mild smoothing kills the voxel staircase before iso-surfacing
    sm = gaussian_filter(vol, sigma=0.8)
    step = 1 if voxels < 180000 else 2
    verts, faces, normals, _ = marching_cubes(sm, level=0.5, step_size=step)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    mesh = keep_main_components(mesh)
    # gentle Taubin smoothing for a clinical, non-blocky lumen
    trimesh.smoothing.filter_taubin(mesh, iterations=12)
    # decimate if still heavy
    if len(mesh.faces) > MAX_FACES:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=MAX_FACES)
        except TypeError:
            # older trimesh signature took a positional face count
            mesh = mesh.simplify_quadric_decimation(MAX_FACES)
        except Exception as e:
            print(f"   [{pid}] decimation failed ({e}); keeping {len(mesh.faces)} faces")
    mesh.fix_normals()
    v = mesh.vertices.astype(np.float32)
    center = (v.min(0) + v.max(0)) / 2.0
    scale = TARGET / float((v.max(0) - v.min(0)).max())
    v = normalise(v, center, scale)
    n = mesh.vertex_normals.astype(np.float32)
    f = mesh.faces.astype(np.uint32)
    print(f"   [{pid}] lumen: {voxels:,} vox -> {len(v):,} verts / {len(f):,} faces "
          f"(step {step})")
    return {"id": pid, "kind": "lumen", "dims": list(load_vol(pid).shape),
            "voxels": voxels, "nverts": len(v), "nfaces": len(f),
            "verts": b64(v, np.float32), "norms": b64(n, np.float32),
            "idx": b64(f, np.uint32)}


def centerline_lens3():
    m = scipy.io.loadmat(os.path.join(SEG, "Lens3.mat"))
    G = m["G"][0, 0]
    V = np.asarray(G["v"], dtype=np.float64)          # (N,3) node coords
    A = np.asarray(G["e"])                             # (N,N) adjacency (weights)
    root = int(np.asarray(G["rootNode"]).ravel()[0]) - 1  # 1-based -> 0-based
    N = V.shape[0]
    # undirected edge list (upper triangle)
    ii, jj = np.where(np.triu(A, 1) > 0)
    edges = list(zip(ii.tolist(), jj.tolist()))
    # BFS depth from root for generation colouring
    import collections
    adj = collections.defaultdict(list)
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    depth = np.full(N, -1, np.int32)
    if 0 <= root < N:
        depth[root] = 0
        dq = collections.deque([root])
        while dq:
            u = dq.popleft()
            for w in adj[u]:
                if depth[w] < 0:
                    depth[w] = depth[u] + 1; dq.append(w)
    depth[depth < 0] = 0
    maxd = int(depth.max()) or 1
    # build segment endpoint arrays (2 verts per segment) + per-vertex depth
    seg_v, seg_d = [], []
    for i, j in edges:
        seg_v.append(V[i]); seg_v.append(V[j])
        seg_d.append(depth[i] / maxd); seg_d.append(depth[j] / maxd)
    seg_v = np.asarray(seg_v, np.float32)
    center = (V.min(0) + V.max(0)) / 2.0
    scale = TARGET / float((V.max(0) - V.min(0)).max())
    seg_v = (seg_v - center) * scale
    # node spheres (for branch points) — nodes with degree != 2 are junctions/tips
    deg = np.array([len(adj[k]) for k in range(N)])
    junc = np.where(deg != 2)[0]
    jn = ((V[junc] - center) * scale).astype(np.float32)
    print(f"   [Lens3] centerline: {N} nodes / {len(edges)} branches / "
          f"{len(junc)} junctions+tips / {maxd} generations")
    return {"id": "Lens3", "kind": "centerline", "dims": list(m["skelDistal"].shape)
            if "skelDistal" in m else None,
            "nodes": N, "nsegs": len(edges), "maxdepth": maxd,
            "seg_verts": b64(seg_v, np.float32),
            "seg_depth": b64(np.asarray(seg_d, np.float32), np.float32),
            "junctions": b64(jn, np.float32), "njunc": len(junc)}


def main():
    print("Meshing BronchoPose reference airways ...")
    airways = []
    for pid in LUMEN:
        airways.append(mesh_lumen(pid))
    airways.append(centerline_lens3())
    out = {"source": "BronchoPose (doi:10.34810/data2251)",
           "note": "CT-derived airway anatomies — 5 lumen surfaces + 1 centerline tree",
           "target_size": TARGET, "airways": airways}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"))
    kb = os.path.getsize(OUT) / 1024
    print(f"\nwrote {OUT}  ({kb:.0f} KB, {len(airways)} airways)")


if __name__ == "__main__":
    main()
