"""
PANCREAS PDAC - Integrated Multi-Modal Knowledge Graph Clinical Platform
=========================================================================
Module 1: VKG  (Visual Knowledge Graph)  - CT Scan 3D Visualization  [Original app.py]
Module 2: TKG  (Textual Knowledge Graph) - CORAL Clinical Notes + Knowledge Graph
Module 3: MMKG (Multi-Modal KG)          - Combined VKG + TKG Decision Support

Designed for senior oncologists | MICCAI Research Platform
"""
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import os
import re
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import nibabel as nib
import pyvista as pv
import tempfile
import base64

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="PDAC Multi-Modal Knowledge Graph Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

CORAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CORAL")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# PROFESSIONAL CSS
# ============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="st-"] { font-family: 'Inter', sans-serif; }
/* The [class*="st-"] rule above is greedy and clobbers Streamlit's Material
   Symbols icons (expander chevron, alert icons, etc) — the glyph name then
   leaks through as literal text like "arrow_downward". Restore the icon font
   on any element Streamlit tags as an icon. */
[data-testid*="Icon"], [data-testid*="stIcon"],
[data-testid="stExpanderToggleIcon"],
span.material-icons, span.material-symbols-rounded, span.material-symbols-outlined,
[class*="material-symbols"], [class*="material-icons"] {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined',
                 'Material Icons', sans-serif !important;
}
#MainMenu, footer, .stDeployButton { display: none !important; }

/* Platform header */
.platform-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #1e40af 100%);
    color: white; padding: 20px 28px; border-radius: 12px;
    margin-bottom: 18px; display: flex; align-items: center; justify-content: space-between;
    box-shadow: 0 4px 20px rgba(15,23,42,0.3);
}
.platform-header h1 { color: white !important; font-size: 1.3em; margin: 0; font-weight: 700; letter-spacing: -0.02em; }
.platform-header p { color: #93c5fd; margin: 4px 0 0 0; font-size: 0.78em; }
.platform-badge {
    background: rgba(255,255,255,0.12); color: #93c5fd; border: 1px solid rgba(147,197,253,0.3);
    padding: 5px 14px; border-radius: 20px; font-size: 0.7em; font-weight: 600;
    letter-spacing: 0.06em; text-transform: uppercase; white-space: nowrap;
}

/* Module selector cards */
.module-card {
    background: white; border: 2px solid #e2e8f0; border-radius: 12px;
    padding: 20px; text-align: center; transition: all 0.2s;
    cursor: default; min-height: 140px;
}
.module-card.active { border-color: #3b82f6; background: #eff6ff; box-shadow: 0 2px 12px rgba(59,130,246,0.15); }
.module-card h3 { margin: 0 0 6px 0; font-size: 1em; color: #1e293b; }
.module-card .tag { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 0.68em; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 8px; }
.tag-vkg { background: #dbeafe; color: #1d4ed8; }
.tag-tkg { background: #dcfce7; color: #16a34a; }
.tag-mmkg { background: #fef3c7; color: #d97706; }
.module-card p { color: #64748b; font-size: 0.78em; line-height: 1.4; margin: 0; }

/* Section headers */
.section-hdr {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 14px 20px; margin: 12px 0; display: flex; align-items: center; gap: 12px;
}
.section-hdr h3 { margin: 0; font-size: 0.95em; color: #1e293b; }
.section-hdr .sub { color: #64748b; font-size: 0.78em; }

/* Patient card */
.pt-card {
    background: white; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 16px; margin-bottom: 10px; transition: all 0.15s;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.pt-card:hover { border-color: #93c5fd; box-shadow: 0 2px 8px rgba(59,130,246,0.1); }
.pt-header { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
.pt-id { background: #1e40af; color: white; padding: 3px 10px; border-radius: 6px; font-size: 0.75em; font-weight: 700; font-family: 'SF Mono','Fira Code',monospace; }
.pt-demo { color: #475569; font-size: 0.82em; }
.pt-demo b { color: #1e293b; }
.pt-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.pt-tag { padding: 2px 8px; border-radius: 6px; font-size: 0.68em; font-weight: 600; }
.pt-tag-tx { background: #ede9fe; color: #7c3aed; }
.pt-tag-met { background: #fee2e2; color: #dc2626; }
.pt-tag-loc { background: #dbeafe; color: #1d4ed8; }
.pt-tag-stg { background: #fef3c7; color: #d97706; }
.pt-tag-ecog { background: #dcfce7; color: #16a34a; }
.pt-tag-gen { background: #fce7f3; color: #db2777; }

/* KG info panel */
.kg-panel {
    background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 10px;
    padding: 16px; margin: 10px 0;
}
.kg-panel h4 { color: #0369a1; margin: 0 0 8px 0; font-size: 0.9em; }
.kg-panel p { color: #1e293b; font-size: 0.82em; line-height: 1.5; margin: 0; }

/* Query result card */
.qr-card {
    background: white; border: 1px solid #e2e8f0; border-left: 3px solid #3b82f6;
    border-radius: 8px; padding: 14px 16px; margin-bottom: 8px;
}
.qr-card h4 { color: #1e293b; margin: 0 0 6px 0; font-size: 0.88em; }
.qr-card p { color: #475569; font-size: 0.8em; line-height: 1.5; margin: 0; }
.qr-evidence {
    background: #fffbeb; border: 1px solid #fde68a; border-radius: 6px;
    padding: 10px 12px; margin-top: 8px; font-size: 0.76em; color: #92400e; line-height: 1.5;
}
.qr-evidence b { color: #78350f; }

/* Stat cards */
.stat-row { display: flex; gap: 10px; margin: 10px 0; flex-wrap: wrap; }
.stat-card {
    background: white; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 16px; flex: 1; text-align: center; min-width: 130px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.stat-card .number { color: #1e40af; font-size: 1.7em; font-weight: 700; font-family: 'SF Mono','Fira Code',monospace; }
.stat-card .unit { color: #64748b; font-size: 0.72em; margin-top: 4px; }

/* Clinical alert */
.clinical-alert {
    background: #fef2f2; border: 1px solid #fecaca; border-left: 4px solid #dc2626;
    border-radius: 8px; padding: 16px 20px; margin: 12px 0;
}
.clinical-alert h4 { color: #dc2626 !important; margin: 0 0 8px 0; font-size: 0.9em; }
.clinical-alert p { color: #1e293b; font-size: 0.82em; line-height: 1.6; margin: 0; }

/* Info box */
.info-box {
    background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 10px;
    padding: 18px; margin: 10px 0;
}
.info-box h4 { color: #0369a1 !important; margin: 0 0 8px 0; font-size: 0.92em; }
.info-box p { color: #1e293b; font-size: 0.84em; line-height: 1.5; margin: 0; }

/* MMKG evidence fusion */
.fusion-card {
    background: linear-gradient(135deg, #eff6ff 0%, #f0fdf4 100%);
    border: 1px solid #bae6fd; border-radius: 12px; padding: 20px; margin: 10px 0;
}
.fusion-card h4 { color: #1e3a5f; margin: 0 0 10px 0; font-size: 0.95em; }
.fusion-row { display: flex; gap: 16px; margin-top: 10px; }
.fusion-col { flex: 1; background: white; border-radius: 8px; padding: 14px; border: 1px solid #e2e8f0; }
.fusion-col h5 { color: #1e40af; margin: 0 0 6px 0; font-size: 0.82em; text-transform: uppercase; letter-spacing: 0.04em; }
.fusion-col p { color: #475569; font-size: 0.78em; line-height: 1.5; margin: 0; }

/* Treatment pathway */
.tx-path {
    background: white; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 16px; margin: 8px 0;
}
.tx-step { display: flex; align-items: center; gap: 10px; padding: 6px 0; }
.tx-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
.tx-line { width: 2px; height: 20px; background: #e2e8f0; margin-left: 4px; }
.tx-label { font-size: 0.82em; color: #1e293b; }
.tx-detail { font-size: 0.72em; color: #64748b; }

/* Disclaimer */
.disclaimer {
    color: #94a3b8; font-size: 0.72em; margin-top: 14px;
    padding-top: 10px; border-top: 1px solid #e2e8f0; line-height: 1.5;
}

/* NCCN box */
.nccn-box {
    background: #fefce8; border: 1px solid #fde68a; border-left: 3px solid #eab308;
    border-radius: 8px; padding: 14px 16px; margin: 10px 0;
}
.nccn-box h4 { color: #a16207; margin: 0 0 6px 0; font-size: 0.85em; }
.nccn-box p { color: #78350f; font-size: 0.78em; line-height: 1.5; margin: 0; }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# VKG: LABEL DEFINITIONS
# ============================================================================
LABEL_CONFIG = {
    "task07": {
        0: {"name": "Background", "rgb": [0,0,0], "hex": "#000000", "show": False, "description": ""},
        1: {"name": "Pancreas", "rgb": [230, 175, 45], "hex": "#E6AF2D",
            "description": "Retroperitoneal glandular organ (12-15 cm). Produces insulin, glucagon, "
                           "and digestive enzymes. Normal parenchyma: 40-50 HU on contrast-enhanced CT. "
                           "Head within C-loop of duodenum; tail extends to splenic hilum."},
        2: {"name": "Pancreatic Tumor", "rgb": [220, 50, 50], "hex": "#DC3232",
            "description": "Pancreatic ductal adenocarcinoma (PDAC) ~85% of pancreatic neoplasms. "
                           "Hypoattenuating mass on contrast-enhanced CT. Key features: mass effect, "
                           "double-duct sign, vascular encasement (SMA, celiac axis, SMV/portal vein). "
                           "Resectability per NCCN: vascular contact &lt;180&deg; vs &ge;180&deg;."},
    },
    "lits": {
        0: {"name": "Background", "rgb": [0,0,0], "hex": "#000000", "show": False, "description": ""},
        1: {"name": "Liver", "rgb": [180, 90, 90], "hex": "#B45A5A",
            "description": "Largest solid organ (~1500 g). Couinaud segments I-VIII. "
                           "Normal parenchyma: 50-70 HU on non-contrast CT, enhances homogeneously "
                           "in portal-venous phase. Source: LiTs (Liver Tumor Segmentation Challenge)."},
        2: {"name": "Liver Tumor", "rgb": [240, 60, 60], "hex": "#F03C3C",
            "description": "Hepatic lesion (HCC, metastasis, or other). On contrast-enhanced CT: "
                           "HCC shows arterial enhancement with portal-venous washout; metastases "
                           "are typically hypoattenuating with rim enhancement. LiTs annotations "
                           "include both primary and secondary liver tumors."},
    },
    "flare23": {
        # Flare23 files are stored as per-class binary slice stacks. The label
        # value is always 1 = "this organ is present in this slice". The
        # class identity (0..14) comes from which file is loaded — we render
        # all 14 organ classes with distinct colors so multiple loaded cases
        # are visually distinguishable.
        0: {"name": "Background", "rgb": [0,0,0], "hex": "#000000", "show": False, "description": ""},
        1: {"name": "Organ", "rgb": [70, 180, 230], "hex": "#46B4E6",
            "description": "FLARE23 binary organ mask. Each class file in the "
                           "FLARE23 release is one of 14 abdominal organ classes "
                           "(liver, kidneys, spleen, pancreas, aorta, IVC, adrenals, "
                           "gallbladder, esophagus, stomach, duodenum, tumor). Slices "
                           "are aggregated across many patients per class — the 3D "
                           "rendering is a statistical aggregate of organ shape across "
                           "the training cohort, not a single patient anatomy."},
    },
    "flare": {
        0: {"name": "Background", "rgb": [0,0,0], "hex": "#000000", "show": False, "description": ""},
        1: {"name": "Liver", "rgb": [160, 100, 50], "hex": "#A06432",
            "description": "Largest solid organ. Couinaud segments I-VIII. Normal: 50-70 HU."},
        2: {"name": "Right Kidney", "rgb": [190, 110, 90], "hex": "#BE6E5A",
            "description": "Retroperitoneal. Normal 9-13 cm. Enhances in corticomedullary phase."},
        3: {"name": "Spleen", "rgb": [140, 70, 140], "hex": "#8C468C",
            "description": "Lymphoid organ, LUQ. Normal &lt;13 cm."},
        4: {"name": "Pancreas", "rgb": [230, 175, 45], "hex": "#E6AF2D",
            "description": "Retroperitoneal glandular organ."},
        5: {"name": "Aorta", "rgb": [210, 50, 50], "hex": "#D23232",
            "description": "Main arterial trunk. Normal &lt;3 cm at diaphragm."},
        6: {"name": "IVC", "rgb": [70, 70, 170], "hex": "#4646AA",
            "description": "Inferior vena cava."},
        7: {"name": "R. Adrenal", "rgb": [90, 160, 140], "hex": "#5AA08C",
            "description": "Suprarenal endocrine gland."},
        8: {"name": "L. Adrenal", "rgb": [80, 150, 130], "hex": "#509682",
            "description": "Suprarenal endocrine gland."},
        9: {"name": "Gallbladder", "rgb": [90, 170, 90], "hex": "#5AAA5A",
            "description": "Bile reservoir. Wall &lt;3 mm."},
        10: {"name": "Esophagus", "rgb": [220, 130, 70], "hex": "#DC8246",
             "description": "Muscular tube to gastric cardia."},
        11: {"name": "Stomach", "rgb": [220, 190, 70], "hex": "#DCBE46",
             "description": "Digestive organ, LUQ."},
        12: {"name": "Duodenum", "rgb": [170, 90, 180], "hex": "#AA5AB4",
             "description": "C-loop around pancreatic head."},
        13: {"name": "Left Kidney", "rgb": [170, 90, 110], "hex": "#AA5A6E",
             "description": "Retroperitoneal. Normal 9-13 cm."},
        14: {"name": "Tumor", "rgb": [240, 50, 50], "hex": "#F03232",
             "description": "Abdominal tumor (primary or metastatic). FLARE23 addition. "
                            "Heterogeneous enhancement on contrast-enhanced CT."},
    },
}


# ============================================================================
# VKG: CORE FUNCTIONS
# ============================================================================

@st.cache_data(show_spinner=False)
def load_nifti(file_bytes, filename):
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        img = nib.load(tmp_path)
        data = img.get_fdata()
        voxel_sizes = img.header.get_zooms()[:3]
        return data, voxel_sizes
    finally:
        os.unlink(tmp_path)


# Friendly names for the 15 Flare23 class files (best-effort organ guess by
# slice-count ranking; verified labels can be edited here once known).
FLARE23_CLASS_NAMES = {
    0: "Class 0 (Liver — largest)",
    1: "Class 1 (Stomach / large)",
    2: "Class 2 (Spleen)",
    3: "Class 3 (Pancreas)",
    4: "Class 4 (Right Kidney)",
    5: "Class 5 (Left Kidney)",
    6: "Class 6 (Aorta)",
    7: "Class 7 (small organ)",
    8: "Class 8 (Adrenal — smallest)",
    9: "Class 9 (Gallbladder)",
    10: "Class 10 (Esophagus)",
    11: "Class 11 (Duodenum)",
    12: "Class 12 (IVC)",
    13: "Class 13 (Stomach)",
    14: "Class 14 (Tumor)",
}


@st.cache_data(show_spinner=False)
def load_flare23_volume(file_path, is_label=False, target=256):
    """Load a Flare23 class file into a (256, 256, target) pseudo-volume.

    Flare23 npy files are *slice stacks across many patients* for one organ
    class — shape (N, 256, 256) for labels and (N, 256, 256, 3) RGB for
    images, where N can be 700-34000. We:
      1. memory-map the file (so the 6 GB images don't blow up RAM)
      2. sample `target` (default 256) evenly-spaced slices along N
      3. RGB → grayscale via channel mean (images only)
      4. transpose (N', Y, X) -> (X, Y, Z) to match the rest of the VKG pipe
      5. for images, rescale 0-255 -> ~HU range so the existing CT windowing
         (W:550 L:50) produces a usable abdomen-like contrast.

    Returns (volume, voxel_sizes). Voxel spacing is 1 mm isotropic — the
    Z axis is "slice index across patients" not real space, so absolute
    measurements are not physiologically meaningful for Flare23.
    """
    arr = np.load(file_path, mmap_mode='r')
    n = arr.shape[0]
    if n >= target:
        idx = np.linspace(0, n - 1, target).astype(np.int64)
    else:
        idx = np.arange(n)
    sampled = np.array(arr[idx])  # materialize only the needed slices

    if is_label:
        if sampled.ndim == 4:
            sampled = sampled[..., 0]
        sampled = sampled.astype(np.int16)
    else:
        # RGB -> grayscale
        if sampled.ndim == 4:
            sampled = sampled.mean(axis=-1)
        sampled = sampled.astype(np.float32)
        # Rescale 0-255 -> ~ -150..400 HU so prepare_volume_data's W:550 L:50
        # window produces a normal-looking abdomen contrast.
        sampled = sampled * 2.157 - 150.0

    # Pad Z if N < target (small classes)
    if sampled.shape[0] < target:
        pad = target - sampled.shape[0]
        pad_shape = (pad,) + sampled.shape[1:]
        sampled = np.concatenate(
            [sampled, np.zeros(pad_shape, dtype=sampled.dtype)], axis=0
        )

    # (Z', Y, X) -> (X, Y, Z')
    sampled = np.transpose(sampled, (2, 1, 0)).astype(np.float32)
    voxel_sizes = (1.0, 1.0, 1.0)
    return sampled, voxel_sizes


@st.cache_data(show_spinner=False)
def load_npy_volume(file_bytes, filename, is_label=False):
    """Load a LiTs .npy volume and resample to isotropic 256x256x256.

    LiTs npy arrays are shape (Z, Y, X) and are highly anisotropic (Z varies
    from ~28 to ~280 while X=Y=256). Without resampling, the coronal/sagittal
    slice viewers render as crushed strips, and physical volumes are wrong
    because the npy strips out the original NIfTI header.

    Strategy:
      1. Transpose (Z, Y, X) -> (X, Y, Z) so axis order matches the Task07
         NIfTI pipeline downstream.
      2. Resample to isotropic 256^3 using scipy.ndimage.zoom (nearest for
         labels, linear for CT). This makes all 3 orthogonal views render as
         256x256 squares — no more crushed coronal/sagittal.
      3. Use 1.0 mm isotropic voxel spacing. Empirically, the LiTs liver
         fraction × (256^3 voxels) × 1 mm³ lands livers in the 900-1800 cm³
         physiological range for typical adult cases.
    """
    import io as _io
    from scipy.ndimage import zoom
    arr = np.load(_io.BytesIO(file_bytes))
    arr = np.transpose(arr, (2, 1, 0))
    target = (256, 256, 256)
    factors = tuple(t / s for t, s in zip(target, arr.shape))
    if is_label:
        # Nearest-neighbour to preserve discrete label ids
        arr = zoom(arr.astype(np.int16), factors, order=0)
        arr = arr.astype(np.float32)
    else:
        arr = zoom(arr.astype(np.float32), factors, order=1)
    voxel_sizes = (1.0, 1.0, 1.0)
    return arr, voxel_sizes


def extract_meshes_vtk(label_data, voxel_sizes, label_map, selected_labels,
                       smooth_iter=50, decimate_ratio=0.7):
    grid = pv.ImageData(
        dimensions=np.array(label_data.shape) + 1,
        spacing=voxel_sizes,
    )
    grid.cell_data["labels"] = label_data.flatten(order="F")
    meshes = {}
    for lid in selected_labels:
        if lid == 0:
            continue
        cfg = label_map.get(lid)
        if cfg is None or not cfg.get("show", True):
            continue
        if int((grid.cell_data["labels"] == lid).sum()) < 10:
            continue
        try:
            mesh = grid.threshold(value=(lid, lid), scalars="labels")
            mesh = mesh.extract_surface(algorithm=None)
            mesh = mesh.triangulate()
            if smooth_iter > 0:
                mesh = mesh.smooth(n_iter=smooth_iter, relaxation_factor=0.1)
            if decimate_ratio > 0 and mesh.n_faces_strict > 500:
                mesh = mesh.decimate(decimate_ratio)
            mesh = mesh.compute_normals(auto_orient_normals=True)
            verts = np.array(mesh.points, dtype=np.float32)
            faces = mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
            normals = np.array(mesh.point_normals, dtype=np.float32) if mesh.point_normals is not None else None
            meshes[lid] = {"verts": verts, "faces": faces, "normals": normals,
                           "n_verts": len(verts), "n_faces": len(faces)}
        except Exception:
            continue
    return meshes


def compute_label_stats(label_data, voxel_sizes, label_map):
    voxel_vol_mm3 = float(np.prod(voxel_sizes))
    stats = {}
    for lid in np.unique(label_data).astype(int):
        if lid == 0:
            continue
        cfg = label_map.get(lid)
        if cfg is None:
            continue
        mask = label_data == lid
        count = int(mask.sum())
        vol_cm3 = count * voxel_vol_mm3 / 1000.0
        coords = np.argwhere(mask)
        bbox_min = coords.min(axis=0) * np.array(voxel_sizes)
        bbox_max = coords.max(axis=0) * np.array(voxel_sizes)
        extent = bbox_max - bbox_min
        centroid = coords.mean(axis=0) * np.array(voxel_sizes)
        stats[lid] = {
            "name": cfg["name"], "voxels": count,
            "volume_cm3": round(vol_cm3, 2),
            "extent_mm": [round(e, 1) for e in extent],
            "max_diameter_mm": round(float(max(extent)), 1),
            "centroid_mm": [round(c, 1) for c in centroid],
        }
    return stats


def build_threejs_viewer(meshes, label_map, opacity_map, bg_color="1a2332", height=650, views=None):
    """Three.js viewer with camera-following headlight (like 3D Slicer).
    `views` = list of (button_label, code) for the orientation bar; codes A/P/L/R/S/I pick
    six orthogonal camera angles. Default is anatomical; pass generic labels (e.g. Front/Back)
    for data with no true anatomical frame (endoscopy)."""
    mesh_data = []
    for lid, m in meshes.items():
        cfg = label_map.get(lid, {})
        rgb = cfg.get("rgb", [128, 128, 128])
        opacity = opacity_map.get(lid, 0.9)
        mesh_data.append({
            "id": int(lid), "name": cfg.get("name", f"Label {lid}"),
            "color": rgb, "opacity": float(opacity),
            "vertices": base64.b64encode(m["verts"].tobytes()).decode("ascii"),
            "faces": base64.b64encode(m["faces"].tobytes()).decode("ascii"),
            "normals": base64.b64encode(m["normals"].tobytes()).decode("ascii") if m["normals"] is not None else None,
            "n_verts": int(m["n_verts"]), "n_faces": int(m["n_faces"]),
        })
    mesh_json = json.dumps(mesh_data)

    if views is None:
        views = [("Anterior", "A"), ("Posterior", "P"), ("Left", "L"),
                 ("Right", "R"), ("Superior", "S"), ("Inferior", "I")]
    views_html = "".join(f'<button onclick="sv(\'{c}\')">{lbl}</button>' for lbl, c in views)

    html = f"""<!DOCTYPE html>
<html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#{bg_color}; overflow:hidden; font-family:Inter,sans-serif; }}
#c {{ width:100%; height:{height}px; position:relative; }}
canvas {{ display:block; border-radius:8px; }}
.tb {{ position:absolute; top:10px; left:10px; display:flex; gap:5px; z-index:10; }}
.tb button {{
    background:rgba(255,255,255,0.1); color:rgba(255,255,255,0.7);
    border:1px solid rgba(255,255,255,0.2); border-radius:5px;
    padding:5px 12px; cursor:pointer; font-size:11px; font-family:Inter,sans-serif;
    transition:all 0.15s;
}}
.tb button:hover {{ background:rgba(255,255,255,0.2); color:#fff; }}
.lg {{
    position:absolute; top:10px; right:10px; z-index:10;
    background:rgba(0,0,0,0.45); border:1px solid rgba(255,255,255,0.15);
    border-radius:8px; padding:10px 14px; backdrop-filter:blur(8px);
}}
.lg .t {{ color:rgba(255,255,255,0.5); font-size:10px; font-weight:600;
    text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px; }}
.le {{ display:flex; align-items:center; gap:7px; padding:3px 0; cursor:pointer; }}
.le .d {{ width:9px; height:9px; border-radius:2px; flex-shrink:0; }}
.le .n {{ color:rgba(255,255,255,0.8); font-size:11px; }}
.le.hid .n {{ color:rgba(255,255,255,0.3); text-decoration:line-through; }}
.le.hid .d {{ opacity:0.3; }}
#mi {{ position:absolute; bottom:8px; right:10px; color:rgba(255,255,255,0.25);
    font-size:10px; font-family:'SF Mono',monospace; z-index:10; }}
</style></head>
<body>
<div id="c">
    <div class="tb">
        <button onclick="rv()">Reset</button>
        {views_html}
    </div>
    <div class="lg" id="lg"></div>
    <div id="mi"></div>
</div>
<script type="importmap">
{{ "imports": {{ "three": "https://cdn.jsdelivr.net/npm/three@0.162.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.162.0/examples/jsm/" }} }}
</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const ct = document.getElementById('c');
const md = {mesh_json};

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x{bg_color});

const cam = new THREE.PerspectiveCamera(35, ct.clientWidth/{height}, 0.1, 50000);
const ren = new THREE.WebGLRenderer({{ antialias:true }});
ren.setSize(ct.clientWidth, {height});
ren.setPixelRatio(Math.min(window.devicePixelRatio, 2));
ren.toneMapping = THREE.ACESFilmicToneMapping;
ren.toneMappingExposure = 1.2;
ct.appendChild(ren.domElement);

// Headlight attached to camera (like 3D Slicer)
const hl = new THREE.DirectionalLight(0xffffff, 1.5);
hl.position.set(0, 0.3, 1);
cam.add(hl);
const fl = new THREE.DirectionalLight(0x8899bb, 0.4);
fl.position.set(0, -0.2, -0.8);
cam.add(fl);
const al = new THREE.AmbientLight(0xffffff, 0.5);
scene.add(al);
const hem = new THREE.HemisphereLight(0xeef4ff, 0x334455, 0.25);
scene.add(hem);
scene.add(cam);

const ctrl = new OrbitControls(cam, ren.domElement);
ctrl.enableDamping = true;
ctrl.dampingFactor = 0.08;
ctrl.rotateSpeed = 0.6;

function b2f(b) {{
    const s = atob(b), a = new ArrayBuffer(s.length), v = new Uint8Array(a);
    for(let i=0;i<s.length;i++) v[i]=s.charCodeAt(i);
    return new Float32Array(a);
}}
function b2i(b) {{
    const s = atob(b), a = new ArrayBuffer(s.length), v = new Uint8Array(a);
    for(let i=0;i<s.length;i++) v[i]=s.charCodeAt(i);
    return new Int32Array(a);
}}

const grp = new THREE.Group();
const mo = {{}};
let tv=0, tf=0;

md.forEach(m => {{
    const vt = b2f(m.vertices);
    const fc = b2i(m.faces);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(vt, 3));
    const idx = new Uint32Array(fc.length);
    for(let i=0;i<fc.length;i++) idx[i]=fc[i];
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    if(m.normals) {{
        g.setAttribute('normal', new THREE.Float32BufferAttribute(b2f(m.normals), 3));
    }} else {{
        g.computeVertexNormals();
    }}
    const c = new THREE.Color(m.color[0]/255, m.color[1]/255, m.color[2]/255);
    const mt = new THREE.MeshStandardMaterial({{
        color: c, metalness: 0.05, roughness: 0.5,
        transparent: m.opacity < 0.95, opacity: m.opacity,
        side: THREE.DoubleSide, depthWrite: m.opacity >= 0.95,
    }});
    const ms = new THREE.Mesh(g, mt);
    ms.userData = {{ id:m.id, name:m.name, vis:true }};
    grp.add(ms);
    mo[m.id] = ms;
    tv += m.n_verts; tf += m.n_faces;
}});
scene.add(grp);

const box = new THREE.Box3().setFromObject(grp);
const cen = box.getCenter(new THREE.Vector3());
const sz = box.getSize(new THREE.Vector3());
const mx = Math.max(sz.x, sz.y, sz.z);
ctrl.target.copy(cen);
const ds = mx * 2.2;
cam.position.set(cen.x+ds*0.7, cen.y-ds*0.7, cen.z+ds*0.5);
cam.near = mx*0.005; cam.far = mx*25;
cam.updateProjectionMatrix();

// Legend
let lh='<div class="t">Structures</div>';
md.forEach(m => {{
    lh += '<div class="le" data-id="'+m.id+'" onclick="window.tm('+m.id+')">'+
        '<div class="d" style="background:rgb('+m.color+')"></div>'+
        '<div class="n">'+m.name+'</div></div>';
}});
document.getElementById('lg').innerHTML = lh;
document.getElementById('mi').textContent = tv.toLocaleString()+' verts | '+tf.toLocaleString()+' faces';

window.tm = function(id) {{
    const m = mo[id]; if(!m) return;
    m.visible = !m.visible;
    document.querySelector('.le[data-id="'+id+'"]').classList.toggle('hid', !m.visible);
}};

function ac(p) {{
    const sp=cam.position.clone(), st=ctrl.target.clone();
    const ep=new THREE.Vector3(p.x,p.y,p.z);
    let t=0;
    function s() {{
        t+=0.04; if(t>1) t=1;
        const e=t*t*(3-2*t);
        cam.position.lerpVectors(sp,ep,e);
        ctrl.target.lerpVectors(st,cen,e);
        ctrl.update();
        if(t<1) requestAnimationFrame(s);
    }}
    s();
}}

window.rv = () => ac({{x:cen.x+ds*0.7, y:cen.y-ds*0.7, z:cen.z+ds*0.5}});
window.sv = function(v) {{
    const d=ds;
    const vs = {{
        A:{{x:cen.x,y:cen.y-d,z:cen.z}}, P:{{x:cen.x,y:cen.y+d,z:cen.z}},
        L:{{x:cen.x-d,y:cen.y,z:cen.z}}, R:{{x:cen.x+d,y:cen.y,z:cen.z}},
        S:{{x:cen.x,y:cen.y,z:cen.z+d}}, I:{{x:cen.x,y:cen.y,z:cen.z-d}},
    }};
    if(vs[v]) ac(vs[v]);
}};

function anim() {{ requestAnimationFrame(anim); ctrl.update(); ren.render(scene,cam); }}
anim();
window.addEventListener('resize', () => {{
    cam.aspect = ct.clientWidth/{height};
    cam.updateProjectionMatrix();
    ren.setSize(ct.clientWidth, {height});
}});
</script></body></html>"""
    return html


def build_4d_viewer_html(static_meshes, frames, label_map, opacity_map,
                         frame_labels=None, bg_color="0a0e1a", height=560, fps=4,
                         views=None):
    """4D viewer: a time-series of 3D meshes scrubbed with a slider (+ play).

    static_meshes : {label_id: mesh}  structures that DON'T change over time (always shown)
    frames        : [ {label_id: mesh}, ... ]  one entry per timepoint; only the active
                    frame's meshes are visible. mesh = {verts(Nx3 f32), faces(Mx3 i32),
                    normals, n_verts, n_faces}.
    views         : optional [{name, dir:[x,y,z], up:[x,y,z]}, ...] camera presets shown as
                    a button bar (e.g. anatomical Anterior/Posterior/Left/Right/Sup/Inf). The
                    first entry is the initial view. None -> no buttons (default oblique cam),
                    so other 4D modes are unaffected. Meshes must already be in the world
                    frame the dir/up vectors assume (caller orients them).
    This is the 3D analogue of the 2D slice slider: drag time -> swap the whole 3D frame.
    Real 4D data (CINE / longitudinal series) drops straight in as `frames`.
    """
    def to_md(meshes):
        md = []
        for lid, m in meshes.items():
            cfg = label_map.get(str(lid), label_map.get(lid, {}))
            rgb = cfg.get("rgb", [200, 120, 60]); op = opacity_map.get(str(lid), opacity_map.get(lid, 0.9))
            nrm = m.get("normals")
            md.append({
                "id": int(lid), "name": cfg.get("name", f"L{lid}"), "color": rgb, "opacity": float(op),
                "vertices": base64.b64encode(np.ascontiguousarray(m["verts"], dtype=np.float32).tobytes()).decode(),
                "faces": base64.b64encode(np.ascontiguousarray(m["faces"], dtype=np.int32).tobytes()).decode(),
                "normals": base64.b64encode(np.ascontiguousarray(nrm, dtype=np.float32).tobytes()).decode() if nrm is not None else None,
                "n_verts": int(m["n_verts"]), "n_faces": int(m["n_faces"]),
            })
        return md

    static_md = to_md(static_meshes)
    frames_md = [to_md(fr) for fr in frames]
    if frame_labels is None:
        frame_labels = [f"t{i}" for i in range(len(frames_md))]

    tokens = {
        "__BG__": bg_color, "__H__": str(height), "__FPS__": str(fps),
        "__STATIC__": json.dumps(static_md), "__FRAMES__": json.dumps(frames_md),
        "__LABELS__": json.dumps(frame_labels), "__VIEWS__": json.dumps(views or []),
    }
    html = r'''<!DOCTYPE html><html><head><style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#__BG__; overflow:hidden; font-family:Inter,sans-serif; }
#c { width:100%; height:__H__px; position:relative; }
canvas { display:block; border-radius:8px; }
.lg { position:absolute; top:10px; right:10px; z-index:10; background:rgba(0,0,0,0.45);
  border:1px solid rgba(255,255,255,0.15); border-radius:8px; padding:10px 14px; backdrop-filter:blur(8px); }
.lg .t { color:rgba(255,255,255,0.5); font-size:10px; font-weight:600; text-transform:uppercase;
  letter-spacing:0.06em; margin-bottom:6px; }
.le { display:flex; align-items:center; gap:7px; padding:3px 0; cursor:pointer; }
.le .d { width:9px; height:9px; border-radius:2px; flex-shrink:0; }
.le .n { color:rgba(255,255,255,0.8); font-size:11px; }
.le.hid .n { color:rgba(255,255,255,0.3); text-decoration:line-through; }
.bar { position:absolute; bottom:10px; left:10px; right:10px; z-index:10; display:flex; align-items:center;
  gap:12px; background:rgba(0,0,0,0.5); border:1px solid rgba(255,255,255,0.15); border-radius:8px;
  padding:8px 14px; backdrop-filter:blur(8px); }
.bar button { background:rgba(255,255,255,0.12); color:#fff; border:1px solid rgba(255,255,255,0.25);
  border-radius:5px; padding:5px 12px; cursor:pointer; font-size:12px; min-width:78px; }
.bar button:hover { background:rgba(255,255,255,0.22); }
.bar input[type=range] { flex:1; accent-color:#3b82f6; }
.bar .lab { color:#fff; font-size:12px; font-family:'SF Mono',monospace; min-width:90px; text-align:right; }
.vb { position:absolute; top:10px; left:10px; z-index:10; display:flex; flex-wrap:wrap; gap:5px;
  max-width:180px; background:rgba(0,0,0,0.45); border:1px solid rgba(255,255,255,0.15);
  border-radius:8px; padding:8px 10px; backdrop-filter:blur(8px); }
.vb .t { width:100%; color:rgba(255,255,255,0.5); font-size:10px; font-weight:600;
  text-transform:uppercase; letter-spacing:0.06em; margin-bottom:2px; }
.vb button { background:rgba(255,255,255,0.10); color:rgba(255,255,255,0.85);
  border:1px solid rgba(255,255,255,0.22); border-radius:5px; padding:4px 9px; cursor:pointer;
  font-size:11px; }
.vb button:hover { background:rgba(59,130,246,0.5); }
</style></head><body>
<div id="c">
  <div class="vb" id="vb"></div>
  <div class="lg" id="lg"></div>
  <div class="bar">
    <button id="pb" onclick="window.tp()">&#9654; Play</button>
    <input type="range" id="sl" min="0" max="0" value="0" step="1" oninput="window.sf(parseInt(this.value))">
    <div class="lab" id="tl"></div>
  </div>
</div>
<script type="importmap">
{ "imports": { "three": "https://cdn.jsdelivr.net/npm/three@0.162.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.162.0/examples/jsm/" } }
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const STATIC=__STATIC__, FRAMES=__FRAMES__, LABELS=__LABELS__, FPS=__FPS__, VIEWS=__VIEWS__;
const ct=document.getElementById('c');
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x__BG__);
const cam=new THREE.PerspectiveCamera(35, ct.clientWidth/__H__, 0.1, 50000);
const ren=new THREE.WebGLRenderer({antialias:true}); ren.setSize(ct.clientWidth,__H__);
ren.setPixelRatio(Math.min(window.devicePixelRatio,2)); ren.toneMapping=THREE.ACESFilmicToneMapping;
ren.toneMappingExposure=1.2; ct.appendChild(ren.domElement);
const hl=new THREE.DirectionalLight(0xffffff,1.5); hl.position.set(0,0.3,1); cam.add(hl);
const fl=new THREE.DirectionalLight(0x8899bb,0.4); fl.position.set(0,-0.2,-0.8); cam.add(fl);
scene.add(new THREE.AmbientLight(0xffffff,0.5));
scene.add(new THREE.HemisphereLight(0xeef4ff,0x334455,0.25)); scene.add(cam);
const ctrl=new OrbitControls(cam,ren.domElement); ctrl.enableDamping=true; ctrl.dampingFactor=0.08;
function b2f(b){const s=atob(b),a=new ArrayBuffer(s.length),v=new Uint8Array(a);for(let i=0;i<s.length;i++)v[i]=s.charCodeAt(i);return new Float32Array(a);}
function b2i(b){const s=atob(b),a=new ArrayBuffer(s.length),v=new Uint8Array(a);for(let i=0;i<s.length;i++)v[i]=s.charCodeAt(i);return new Int32Array(a);}
const byId={};
function build(md,group){
  md.forEach(m=>{
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.Float32BufferAttribute(b2f(m.vertices),3));
    const fc=b2i(m.faces); const idx=new Uint32Array(fc.length); for(let i=0;i<fc.length;i++)idx[i]=fc[i];
    g.setIndex(new THREE.BufferAttribute(idx,1));
    if(m.normals) g.setAttribute('normal',new THREE.Float32BufferAttribute(b2f(m.normals),3)); else g.computeVertexNormals();
    const c=new THREE.Color(m.color[0]/255,m.color[1]/255,m.color[2]/255);
    const mt=new THREE.MeshStandardMaterial({color:c,metalness:0.05,roughness:0.5,transparent:m.opacity<0.95,opacity:m.opacity,side:THREE.DoubleSide,depthWrite:m.opacity>=0.95});
    const ms=new THREE.Mesh(g,mt); ms.userData={id:m.id,name:m.name};
    group.add(ms); (byId[m.id]=byId[m.id]||[]).push(ms);
  });
}
const sg=new THREE.Group(); build(STATIC,sg); scene.add(sg);
const fg=FRAMES.map(md=>{const g=new THREE.Group(); build(md,g); scene.add(g); return g;});
// frame the camera over EVERYTHING (so it stays fixed as the frame changes)
fg.forEach(g=>g.visible=true);
const box=new THREE.Box3().setFromObject(scene);
const cen=box.getCenter(new THREE.Vector3()), szv=box.getSize(new THREE.Vector3());
const mx=Math.max(szv.x,szv.y,szv.z)||1; const ds=mx*2.2;
cam.near=mx*0.005; cam.far=mx*25; cam.updateProjectionMatrix();
// camera presets (anatomical views) — snap position along dir, set up vector
function setView(dir,up){
  cam.up.set(up[0],up[1],up[2]);
  cam.position.set(cen.x+dir[0]*ds, cen.y+dir[1]*ds, cen.z+dir[2]*ds);
  ctrl.target.copy(cen); cam.updateProjectionMatrix(); ctrl.update();
}
if(VIEWS.length){
  let vh='<div class="t">View</div>';
  VIEWS.forEach((v,i)=>vh+='<button onclick="window.gv('+i+')">'+v.name+'</button>');
  document.getElementById('vb').innerHTML=vh;
  window.gv=function(i){const v=VIEWS[i]; if(v) setView(v.dir,v.up);};
  setView(VIEWS[0].dir, VIEWS[0].up);                 // initial view = first preset
}else{
  ctrl.target.copy(cen); cam.position.set(cen.x+ds*0.7,cen.y-ds*0.7,cen.z+ds*0.5); ctrl.update();
}
fg.forEach((g,k)=>g.visible=(k===0));
// legend (union of structure ids)
const seen={}; let lh='<div class="t">Structures</div>';
STATIC.concat(FRAMES.length?FRAMES[0]:[]).forEach(m=>{
  if(seen[m.id])return; seen[m.id]=1;
  lh+='<div class="le" data-id="'+m.id+'" onclick="window.tm('+m.id+')"><div class="d" style="background:rgb('+m.color+')"></div><div class="n">'+m.name+'</div></div>';
});
document.getElementById('lg').innerHTML=lh;
window.tm=function(id){const arr=byId[id]||[]; if(!arr.length)return; const nv=!arr[0].visible; arr.forEach(m=>m.visible=nv); const el=document.querySelector('.le[data-id="'+id+'"]'); if(el)el.classList.toggle('hid',!nv);};
// time control
let cur=0, playing=false, timer=null;
const sl=document.getElementById('sl'), tl=document.getElementById('tl'), pb=document.getElementById('pb');
sl.max=Math.max(0,FRAMES.length-1);
window.sf=function(i){ cur=Math.max(0,Math.min(FRAMES.length-1,i)); fg.forEach((g,k)=>g.visible=(k===cur)); sl.value=cur; tl.textContent=(LABELS[cur]||('t'+cur))+'  ('+(cur+1)+'/'+FRAMES.length+')'; };
window.tp=function(){ if(playing){clearInterval(timer); playing=false; pb.innerHTML='&#9654; Play'; return;} if(FRAMES.length<2)return; playing=true; pb.innerHTML='&#10073;&#10073; Pause'; timer=setInterval(()=>{ window.sf((cur+1)%FRAMES.length); }, 1000/FPS); };
window.sf(0);
function anim(){ requestAnimationFrame(anim); ctrl.update(); ren.render(scene,cam); } anim();
window.addEventListener('resize',()=>{ cam.aspect=ct.clientWidth/__H__; cam.updateProjectionMatrix(); ren.setSize(ct.clientWidth,__H__); });
</script></body></html>'''
    for k, v in tokens.items():
        html = html.replace(k, v)
    return html


def build_airway_flythrough_html(case, label_map, height=520, fps=6):
    """Three synced panels off ONE play clock (research-backed pattern):
      1. ORIGINAL   — the per-phase air-inverted MIP from the cine (the measured data)
      2. 4D OBJECT  — the diffusion-reconstructed airway, morphing across phases, with a
                      moving marker that shows where the fly-through camera is
      3. FLY-THROUGH— endoluminal camera travelling down the centerline inside the
                      dynamic airway, with the translucent body shell around it

    All three advance on a single requestAnimationFrame loop reading THREE.Clock once
    per frame. The airway shares vertex topology across phases (parametric tube) so it
    is MORPHED (lerped) for smooth motion; the camera uses CatmullRomCurve3 +
    computeFrenetFrames for a roll-stable endoluminal path. Live opacity sliders for the
    body shell and the airway. Self-contained HTML (ships once; scrubs in-browser)."""
    aw_rgb = label_map.get("1", {}).get("rgb", [95, 180, 240])
    body_rgb = [205, 175, 155]
    frames = case["frames"]
    aw0 = frames[0]["airway"]["meshes"].get("1", {})
    body_md = []
    for lid, m in case.get("body", {}).get("meshes", {}).items():
        body_md.append({"v": m["verts_b64"], "f": m["faces_b64"],
                        "n": m.get("normals_b64")})
    tokens = {
        "__BG__": "070b14", "__H__": str(height), "__FPS__": str(fps),
        "__N__": str(len(frames)),
        "__AFACES__": json.dumps(aw0.get("faces_b64", "")),
        "__ANORM__": json.dumps(aw0.get("normals_b64", "")),
        "__AVERTS__": json.dumps([fr["airway"]["meshes"].get("1", {}).get("verts_b64", "") for fr in frames]),
        "__MIPS__": json.dumps([fr.get("mip", "") for fr in frames]),
        "__CAM__": json.dumps(case.get("camera_path", [])),
        "__BODY__": json.dumps(body_md),
        "__AWRGB__": json.dumps(aw_rgb), "__BODYRGB__": json.dumps(body_rgb),
    }
    html = r'''<!DOCTYPE html><html><head><style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#__BG__; overflow:hidden; font-family:Inter,sans-serif; color:#cbd5e1; }
.row { display:flex; width:100%; height:__H__px; gap:6px; }
.pan { flex:1; position:relative; background:#000; border:1px solid #1f2937; border-radius:8px; overflow:hidden; }
.pan .hd { position:absolute; top:0; left:0; right:0; z-index:5; padding:6px 10px;
  font-size:11px; font-weight:600; letter-spacing:.04em; color:#93c5fd;
  background:linear-gradient(#000a,transparent); text-transform:uppercase; }
.pan img { width:100%; height:100%; object-fit:contain; background:#000; }
.pan canvas { display:block; }
.cap { position:absolute; bottom:6px; left:10px; z-index:5; font-size:10px; color:#64748b; font-family:'SF Mono',monospace; }
.bar { display:flex; align-items:center; gap:14px; margin-top:8px; background:#0d1320;
  border:1px solid #1f2937; border-radius:8px; padding:8px 14px; }
.bar button { background:#1d4ed8; color:#fff; border:none; border-radius:5px; padding:6px 16px; cursor:pointer; font-size:12px; font-weight:700; min-width:84px; }
.bar button:hover { background:#2563eb; }
.bar input[type=range] { accent-color:#3b82f6; }
.bar .tl { flex:1; }
.bar .lab { font-size:12px; font-family:'SF Mono',monospace; color:#cbd5e1; min-width:96px; text-align:right; }
.ops { display:flex; align-items:center; gap:16px; margin-top:6px; font-size:11px; color:#94a3b8; flex-wrap:wrap; }
.ops label { display:flex; align-items:center; gap:6px; }
.ops input[type=range] { width:110px; accent-color:#60a5fa; }
</style></head><body>
<div class="row">
  <div class="pan"><div class="hd">1 · Original (measured cine)</div>
    <img id="mip"/><div class="cap" id="cap1"></div></div>
  <div class="pan"><div class="hd">2 · Diffusion 4D airway object</div>
    <canvas id="cv2"></canvas><div class="cap">drag to orbit · marker = camera</div></div>
  <div class="pan"><div class="hd">3 · Endoluminal fly-through</div>
    <canvas id="cv3"></canvas><div class="cap" id="cap3"></div></div>
</div>
<div class="bar">
  <button id="pb">&#10073;&#10073; Pause</button>
  <input type="range" id="sl" class="tl" min="0" max="0" value="0" step="0.01">
  <span class="lab" id="lab"></span>
</div>
<div class="ops">
  <label>Body opacity <input type="range" id="ob" min="0" max="1" step="0.02" value="0.16"></label>
  <label>Airway opacity <input type="range" id="oa" min="0.1" max="1" step="0.02" value="0.85"></label>
  <label>Fly FOV <input type="range" id="fov" min="40" max="110" step="1" value="85"></label>
  <label>Speed <input type="range" id="spd" min="1" max="15" step="1" value="__FPS__"></label>
</div>
<script type="importmap">
{ "imports": { "three": "https://cdn.jsdelivr.net/npm/three@0.162.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.162.0/examples/jsm/" } }
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const N=__N__, AFACES=__AFACES__, ANORM=__ANORM__, AVERTS=__AVERTS__, MIPS=__MIPS__,
      CAM=__CAM__, BODY=__BODY__, AWRGB=__AWRGB__, BODYRGB=__BODYRGB__;
let FPS=__FPS__;
function b2f(b){const s=atob(b),a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return new Float32Array(a.buffer);}
function b2i(b){const s=atob(b),a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return new Int32Array(a.buffer);}
const FACES=b2i(AFACES), ANORMS=b2f(ANORM), AVF=AVERTS.map(b2f);
const awCol=new THREE.Color(AWRGB[0]/255,AWRGB[1]/255,AWRGB[2]/255);
const bodyCol=new THREE.Color(BODYRGB[0]/255,BODYRGB[1]/255,BODYRGB[2]/255);

function airwayGeom(){
  const g=new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(AVF[0].slice(),3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(ANORMS.slice(),3));
  const idx=new Uint32Array(FACES.length); for(let i=0;i<FACES.length;i++) idx[i]=FACES[i];
  g.setIndex(new THREE.BufferAttribute(idx,1)); g.computeBoundingBox(); g.computeBoundingSphere();
  return g;
}
function morph(g,f){
  const i=Math.floor(f)%N, j=(i+1)%N, t=f-Math.floor(f);
  const A=AVF[i],B=AVF[j],p=g.attributes.position.array;
  for(let k=0;k<p.length;k++) p[k]=A[k]*(1-t)+B[k]*t;
  g.attributes.position.needsUpdate=true;
}
function mkRenderer(cv){ const r=new THREE.WebGLRenderer({canvas:cv,antialias:true});
  r.setPixelRatio(Math.min(window.devicePixelRatio,2)); r.toneMapping=THREE.ACESFilmicToneMapping; r.toneMappingExposure=1.15; return r; }
function lights(scene,cam){ const h=new THREE.DirectionalLight(0xffffff,1.6); h.position.set(0,0.3,1); cam.add(h);
  const f=new THREE.DirectionalLight(0x8899bb,0.5); f.position.set(0,-0.3,-0.8); cam.add(f);
  scene.add(new THREE.AmbientLight(0xffffff,0.55)); scene.add(new THREE.HemisphereLight(0xeef4ff,0x223044,0.3)); scene.add(cam); }

// ---- centerline curve (camera path) ----
const camPts=CAM.map(p=>new THREE.Vector3(p[0],p[1],p[2]));
const curve=new THREE.CatmullRomCurve3(camPts,false,'centripetal',0.5);
curve.arcLengthDivisions=1000; curve.updateArcLengths();
const SEG=600; const fframes=curve.computeFrenetFrames(SEG,false);
const cpos=new THREE.Vector3(), ctan=new THREE.Vector3(), clook=new THREE.Vector3();

// ===== Panel 2: object overview =====
const cv2=document.getElementById('cv2');
const sc2=new THREE.Scene(); sc2.background=new THREE.Color(0x__BG__);
const cam2=new THREE.PerspectiveCamera(35,1,0.05,100000); lights(sc2,cam2);
const ren2=mkRenderer(cv2);
const ctrl2=new OrbitControls(cam2,ren2.domElement); ctrl2.enableDamping=true; ctrl2.dampingFactor=0.08;
const og=airwayGeom();
const omat=new THREE.MeshStandardMaterial({color:awCol,metalness:0.1,roughness:0.45,transparent:true,opacity:0.95,side:THREE.DoubleSide});
const omesh=new THREE.Mesh(og,omat); sc2.add(omesh);
const marker=new THREE.Mesh(new THREE.SphereGeometry(1,16,16), new THREE.MeshStandardMaterial({color:0xff5577,emissive:0x661122}));
sc2.add(marker);
// frame the object
const bb=new THREE.Box3().setFromBufferAttribute(og.attributes.position);
const cen=bb.getCenter(new THREE.Vector3()), sz=bb.getSize(new THREE.Vector3());
const mx=Math.max(sz.x,sz.y,sz.z)||1; const ds=mx*2.2;
marker.scale.setScalar(mx*0.02+0.4);
ctrl2.target.copy(cen); cam2.position.set(cen.x+ds*0.6,cen.y+ds*0.2,cen.z+ds*0.7); ctrl2.update();

// ===== Panel 3: endoluminal fly-through =====
const cv3=document.getElementById('cv3');
const sc3=new THREE.Scene(); sc3.background=new THREE.Color(0x__BG__);
const cam3=new THREE.PerspectiveCamera(85,1,0.05,100000); lights(sc3,cam3);
const ren3=mkRenderer(cv3);
const fg=airwayGeom();
const fmat=new THREE.MeshStandardMaterial({color:awCol,metalness:0.05,roughness:0.6,transparent:true,opacity:0.85,side:THREE.DoubleSide,depthWrite:false});
sc3.add(new THREE.Mesh(fg,fmat));
// translucent body shell: two meshes (back then front) so it sorts cleanly from in/out
const shellMats=[];
BODY.forEach(m=>{
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.Float32BufferAttribute(b2f(m.v),3));
  if(m.n) g.setAttribute('normal',new THREE.Float32BufferAttribute(b2f(m.n),3)); else g.computeVertexNormals();
  const fc=b2i(m.f); const idx=new Uint32Array(fc.length); for(let i=0;i<fc.length;i++) idx[i]=fc[i];
  g.setIndex(new THREE.BufferAttribute(idx,1));
  [[THREE.BackSide,1],[THREE.FrontSide,2]].forEach(([sd,ro])=>{
    const mt=new THREE.MeshStandardMaterial({color:bodyCol,metalness:0.0,roughness:0.9,transparent:true,opacity:0.16,depthWrite:false,side:sd});
    const ms=new THREE.Mesh(g,mt); ms.renderOrder=ro; sc3.add(ms); shellMats.push(mt);
  });
});
function flyCam(f){
  const u=(f/N)%1.0;
  curve.getPointAt(u,cpos); curve.getTangentAt(u,ctan);
  const fi=Math.min(SEG,Math.max(0,Math.round(u*SEG)));
  cam3.up.copy(fframes.normals[fi]);
  cam3.position.copy(cpos); cam3.lookAt(clook.copy(cpos).add(ctan));
}

// ===== shared clock & controls =====
let frame=0, playing=true; const clock=new THREE.Clock();
const sl=document.getElementById('sl'), lab=document.getElementById('lab'), pb=document.getElementById('pb');
const img=document.getElementById('mip'), cap1=document.getElementById('cap1'), cap3=document.getElementById('cap3');
sl.max=(N-1).toFixed(2); let lastImg=-1;
function setLabel(){ const fi=Math.floor(frame)%N; lab.textContent='phase '+(fi+1)+' / '+N;
  cap1.textContent='phase '+(fi+1)+'/'+N+' (air-inverted MIP)';
  cap3.textContent='depth '+(((frame/N)%1)*100).toFixed(0)+'% down trachea'; }
function showImg(){ const fi=Math.floor(frame)%N; if(fi!==lastImg){ img.src=MIPS[fi]; lastImg=fi; } }
document.getElementById('pb').onclick=()=>{ playing=!playing; pb.innerHTML=playing?'&#10073;&#10073; Pause':'&#9654; Play'; };
sl.oninput=()=>{ frame=parseFloat(sl.value); playing=false; pb.innerHTML='&#9654; Play'; };
document.getElementById('ob').oninput=e=>{ const v=parseFloat(e.target.value); shellMats.forEach(m=>{m.opacity=v; m.visible=v>0.001;}); };
document.getElementById('oa').oninput=e=>{ const v=parseFloat(e.target.value); omat.opacity=v; fmat.opacity=v; fmat.depthWrite=v>0.97; };
document.getElementById('fov').oninput=e=>{ cam3.fov=parseFloat(e.target.value); cam3.updateProjectionMatrix(); };
document.getElementById('spd').oninput=e=>{ FPS=parseFloat(e.target.value); };

function resize(){ [[cv2,ren2,cam2],[cv3,ren3,cam3]].forEach(([cv,r,c])=>{
  const w=cv.parentElement.clientWidth||600, h=cv.parentElement.clientHeight||520;
  r.setSize(w,h); c.aspect=w/h; c.updateProjectionMatrix(); }); }
window.addEventListener('resize',resize); resize();
img.src=MIPS[0];

function loop(){
  requestAnimationFrame(loop);
  const dt=clock.getDelta();
  if(playing){ frame+=dt*FPS; if(frame>=N) frame-=N; sl.value=frame.toFixed(2); }
  morph(og,frame); morph(fg,frame);
  flyCam(frame); marker.position.copy(cpos);
  showImg(); setLabel();
  ctrl2.update();
  ren2.render(sc2,cam2); ren3.render(sc3,cam3);
}
setLabel(); loop();
</script></body></html>'''
    for k, v in tokens.items():
        html = html.replace(k, v)
    return html


def build_4d_slice_viewer_html(frames_vol, label_map, height=430, fps=3):
    """4D slice viewer: axial/coronal/sagittal slices + a TIME slider that swaps
    the whole volume. frames_vol = [ {ct_b64, lb_b64, sx, sy, sz}, ... ] (same
    dims across frames). The 2D analogue of the 4D mesh viewer."""
    label_colors = {}
    for lid, cfg in label_map.items():
        if str(lid) == "0" or not cfg.get("show", True):
            continue
        rgb = cfg.get("rgb", [128, 128, 128])
        label_colors[int(lid)] = {"r": rgb[0], "g": rgb[1], "b": rgb[2]}
    sx, sy, sz = frames_vol[0]["sx"], frames_vol[0]["sy"], frames_vol[0]["sz"]
    frames_js = [{"ct": f["ct_b64"], "lb": f["lb_b64"]} for f in frames_vol]
    tokens = {
        "__SX__": str(sx), "__SY__": str(sy), "__SZ__": str(sz), "__HH__": f"{height}px",
        "__FPS__": str(fps), "__LC__": json.dumps(label_colors), "__FRAMES__": json.dumps(frames_js),
    }
    html = r'''<!DOCTYPE html><html><head><style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#1a1a1a; font-family:Inter,sans-serif; overflow:hidden; }
.wrap { display:flex; width:100%; height:__HH__; gap:3px; padding:3px; }
.panel { flex:1; display:flex; flex-direction:column; background:#000; border-radius:4px; overflow:hidden; }
.panel .hdr { display:flex; justify-content:space-between; padding:4px 8px; background:#222; color:#aaa; font-size:11px; font-weight:600; }
.panel .hdr .info { color:#888; font-size:10px; font-family:'SF Mono',monospace; }
.cv-wrap { flex:1; display:flex; align-items:center; justify-content:center; overflow:hidden; background:#000; }
.cv-wrap canvas { max-width:100%; max-height:100%; object-fit:contain; image-rendering:pixelated; }
.sb { width:100%; height:20px; background:#222; display:flex; align-items:center; padding:0 6px; }
.sb input { width:100%; height:4px; -webkit-appearance:none; appearance:none; background:#444; border-radius:2px; cursor:pointer; }
.sb input::-webkit-slider-thumb { -webkit-appearance:none; width:12px; height:12px; background:#58a6ff; border-radius:50%; cursor:pointer; }
.tbar { position:fixed; bottom:0; left:0; right:0; height:34px; background:#10151f; border-top:1px solid #2a3344;
  display:flex; align-items:center; gap:12px; padding:0 14px; }
.tbar button { background:#1f6feb; color:#fff; border:none; border-radius:5px; padding:5px 12px; cursor:pointer; font-size:12px; min-width:78px; }
.tbar input { flex:1; accent-color:#1f6feb; }
.tbar .lab { color:#cbd5e1; font-size:12px; font-family:'SF Mono',monospace; min-width:120px; text-align:right; }
.tbar .ttl { color:#7d8aa0; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }
</style></head><body>
<div class="wrap" style="height:calc(__HH__ - 34px);">
  <div class="panel"><div class="hdr"><span>Axial</span><span class="info" id="i0"></span></div>
    <div class="cv-wrap"><canvas id="c0"></canvas></div><div class="sb"><input type="range" id="s0" min="0" max="0" value="0"></div></div>
  <div class="panel"><div class="hdr"><span>Coronal</span><span class="info" id="i1"></span></div>
    <div class="cv-wrap"><canvas id="c1"></canvas></div><div class="sb"><input type="range" id="s1" min="0" max="0" value="0"></div></div>
  <div class="panel"><div class="hdr"><span>Sagittal</span><span class="info" id="i2"></span></div>
    <div class="cv-wrap"><canvas id="c2"></canvas></div><div class="sb"><input type="range" id="s2" min="0" max="0" value="0"></div></div>
</div>
<div class="tbar"><span class="ttl">Time</span><button id="pb" onclick="window.tp()">&#9654; Play</button>
  <input type="range" id="ts" min="0" max="0" value="0" oninput="window.sft(parseInt(this.value))">
  <span class="lab" id="tlab"></span></div>
<script>
(function(){
const SX=__SX__,SY=__SY__,SZ=__SZ__,LC=__LC__,FPS=__FPS__,FRAMES=__FRAMES__,A=0.45;
function b64(s){const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return a;}
const FR=FRAMES.map(f=>({ct:b64(f.ct),lb:b64(f.lb)}));
let ft=0, ax=Math.floor(SZ/2), co=Math.floor(SY/2), sa=Math.floor(SX/2);
const cv=[0,1,2].map(i=>document.getElementById('c'+i));
const cx=cv.map(c=>c.getContext('2d'));
const sl=[0,1,2].map(i=>document.getElementById('s'+i));
const lb=[0,1,2].map(i=>document.getElementById('i'+i));
sl[0].max=SZ-1; sl[0].value=ax; sl[1].max=SY-1; sl[1].value=co; sl[2].max=SX-1; sl[2].value=sa;
function V(arr,x,y,z){return arr[x*SY*SZ+y*SZ+z];}
function blend(v,lid){ if(lid>0&&LC[lid]){const c=LC[lid];return [Math.round(v*(1-A)+c.r*A),Math.round(v*(1-A)+c.g*A),Math.round(v*(1-A)+c.b*A)];} return [v,v,v]; }
function rA(){const CT=FR[ft].ct,LB=FR[ft].lb;const c=cv[0];c.width=SX;c.height=SY;const img=cx[0].createImageData(SX,SY),d=img.data;
  for(let y=0;y<SY;y++)for(let x=0;x<SX;x++){const p=(y*SX+x)*4;const[r,g,b]=blend(V(CT,x,y,ax),V(LB,x,y,ax));d[p]=r;d[p+1]=g;d[p+2]=b;d[p+3]=255;}
  cx[0].putImageData(img,0,0);lb[0].textContent=ax+' / '+(SZ-1);}
function rC(){const CT=FR[ft].ct,LB=FR[ft].lb;const c=cv[1];c.width=SX;c.height=SZ;const img=cx[1].createImageData(SX,SZ),d=img.data;
  for(let row=0;row<SZ;row++){const z=SZ-1-row;for(let x=0;x<SX;x++){const p=(row*SX+x)*4;const[r,g,b]=blend(V(CT,x,co,z),V(LB,x,co,z));d[p]=r;d[p+1]=g;d[p+2]=b;d[p+3]=255;}}
  cx[1].putImageData(img,0,0);lb[1].textContent=co+' / '+(SY-1);}
function rS(){const CT=FR[ft].ct,LB=FR[ft].lb;const c=cv[2];c.width=SY;c.height=SZ;const img=cx[2].createImageData(SY,SZ),d=img.data;
  for(let row=0;row<SZ;row++){const z=SZ-1-row;for(let y=0;y<SY;y++){const p=(row*SY+y)*4;const[r,g,b]=blend(V(CT,sa,y,z),V(LB,sa,y,z));d[p]=r;d[p+1]=g;d[p+2]=b;d[p+3]=255;}}
  cx[2].putImageData(img,0,0);lb[2].textContent=sa+' / '+(SX-1);}
function all(){rA();rC();rS();}
sl[0].addEventListener('input',e=>{ax=+e.target.value;rA();});
sl[1].addEventListener('input',e=>{co=+e.target.value;rC();});
sl[2].addEventListener('input',e=>{sa=+e.target.value;rS();});
const ts=document.getElementById('ts'),tlab=document.getElementById('tlab'),pb=document.getElementById('pb');
ts.max=FR.length-1;
window.sft=function(i){ft=Math.max(0,Math.min(FR.length-1,i));ts.value=ft;tlab.textContent='t '+(ft+1)+' / '+FR.length;all();};
let playing=false,timer=null;
window.tp=function(){ if(playing){clearInterval(timer);playing=false;pb.innerHTML='&#9654; Play';return;} if(FR.length<2)return; playing=true;pb.innerHTML='&#10073;&#10073; Pause'; timer=setInterval(()=>{window.sft((ft+1)%FR.length);},1000/FPS); };
window.sft(0);
})();
</script></body></html>'''
    for k, v in tokens.items():
        html = html.replace(k, v)
    return html


def prepare_volume_data(ct_data, label_data, voxel_sizes=None):
    """Downsample and window CT + labels for client-side slice rendering.

    When voxel_sizes is provided, the volume is first resampled to isotropic
    resolution so that axial, coronal, and sagittal views all have correct
    aspect ratios (no more crushed/squished panels).
    """
    from scipy.ndimage import zoom as scipy_zoom

    ct_ds = ct_data.copy()
    lb_ds = label_data.copy()

    # Step 1: Resample to isotropic voxels using physical spacing
    if voxel_sizes is not None:
        vs = np.array(voxel_sizes[:3], dtype=np.float64)
        if vs.min() > 0 and (vs.max() / vs.min()) > 1.15:
            # Compute physical extent per axis, then resample so all voxels
            # are at the finest resolution (or cap at 256 per axis).
            phys = np.array(ct_ds.shape) * vs
            target_res = vs.min()  # finest spacing
            target_shape = np.round(phys / target_res).astype(int)
            target_shape = np.clip(target_shape, 1, 256)
            factors = target_shape / np.array(ct_ds.shape)
            ct_ds = scipy_zoom(ct_ds, factors, order=1)
            lb_ds = scipy_zoom(lb_ds.astype(np.float32), factors, order=0).astype(np.int16)

    # Step 2: Cap each dimension to 256
    shape = np.array(ct_ds.shape)
    if shape.max() > 256:
        factors = np.minimum(256.0 / shape, 1.0)
        ct_ds = scipy_zoom(ct_ds, factors, order=1)
        lb_ds = scipy_zoom(lb_ds.astype(np.float32), factors, order=0).astype(np.int16)

    # Window CT to abdomen (W:400, L:50)
    ct_win = np.clip((ct_ds - (-150)) / 400 * 255, 0, 255).astype(np.uint8)
    lb_uint8 = lb_ds.astype(np.uint8)

    ct_b64 = base64.b64encode(ct_win.tobytes(order='C')).decode('ascii')
    lb_b64 = base64.b64encode(lb_uint8.tobytes(order='C')).decode('ascii')

    return {
        "ct_b64": ct_b64, "lb_b64": lb_b64,
        "sx": ct_win.shape[0], "sy": ct_win.shape[1], "sz": ct_win.shape[2],
    }


def build_slice_viewer_html(vol_data, label_map, height=420):
    """Fully client-side slice viewer like 3D Slicer."""
    label_colors = {}
    for lid, cfg in label_map.items():
        if lid == 0 or not cfg.get("show", True):
            continue
        rgb = cfg.get("rgb", [128,128,128])
        label_colors[int(lid)] = {"r": rgb[0], "g": rgb[1], "b": rgb[2], "name": cfg.get("name","")}
    lc_json = json.dumps(label_colors)
    sx, sy, sz = vol_data['sx'], vol_data['sy'], vol_data['sz']

    html = f"""<!DOCTYPE html>
<html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#1a1a1a; font-family:Inter,sans-serif; overflow:hidden; }}
.wrap {{ display:flex; width:100%; height:{height}px; gap:3px; padding:3px; }}
.panel {{ flex:1; display:flex; flex-direction:column; background:#000; border-radius:4px; overflow:hidden; position:relative; }}
.panel .hdr {{
    display:flex; justify-content:space-between; align-items:center;
    padding:4px 8px; background:#222; color:#aaa; font-size:11px; font-weight:600;
    flex-shrink:0;
}}
.panel .hdr .info {{ color:#888; font-size:10px; font-weight:400; font-family:'SF Mono',monospace; }}
.cv-wrap {{ flex:1; display:flex; align-items:center; justify-content:center; overflow:hidden; background:#000; }}
.cv-wrap canvas {{ max-width:100%; max-height:100%; object-fit:contain; image-rendering:pixelated; }}
.slider-bar {{
    width:100%; height:20px; flex-shrink:0; background:#222;
    display:flex; align-items:center; padding:0 6px;
}}
.slider-bar input {{
    width:100%; height:4px; -webkit-appearance:none; appearance:none;
    background:#444; border-radius:2px; outline:none; cursor:pointer;
}}
.slider-bar input::-webkit-slider-thumb {{
    -webkit-appearance:none; width:12px; height:12px;
    background:#58a6ff; border-radius:50%; cursor:pointer;
}}
.slider-bar input::-moz-range-thumb {{
    width:12px; height:12px; background:#58a6ff; border-radius:50%;
    border:none; cursor:pointer;
}}
</style></head>
<body>
<div class="wrap">
    <div class="panel" id="p0">
        <div class="hdr"><span>Axial</span><span class="info" id="i0"></span></div>
        <div class="cv-wrap"><canvas id="c0"></canvas></div>
        <div class="slider-bar"><input type="range" id="s0" min="0" max="{sz-1}" value="{sz//2}"></div>
    </div>
    <div class="panel" id="p1">
        <div class="hdr"><span>Coronal</span><span class="info" id="i1"></span></div>
        <div class="cv-wrap"><canvas id="c1"></canvas></div>
        <div class="slider-bar"><input type="range" id="s1" min="0" max="{sy-1}" value="{sy//2}"></div>
    </div>
    <div class="panel" id="p2">
        <div class="hdr"><span>Sagittal</span><span class="info" id="i2"></span></div>
        <div class="cv-wrap"><canvas id="c2"></canvas></div>
        <div class="slider-bar"><input type="range" id="s2" min="0" max="{sx-1}" value="{sx//2}"></div>
    </div>
</div>
<script>
(function() {{
    const SX={sx}, SY={sy}, SZ={sz};
    const LC={lc_json};
    const A=0.45;

    function b64(s) {{
        const b=atob(s), a=new Uint8Array(b.length);
        for(let i=0;i<b.length;i++) a[i]=b.charCodeAt(i);
        return a;
    }}
    const CT=b64("{vol_data['ct_b64']}");
    const LB=b64("{vol_data['lb_b64']}");

    function V(arr, x, y, z) {{ return arr[x*SY*SZ + y*SZ + z]; }}

    const cv = [0,1,2].map(i => document.getElementById('c'+i));
    const cx = cv.map(c => c.getContext('2d'));
    const sl = [0,1,2].map(i => document.getElementById('s'+i));
    const lb = [0,1,2].map(i => document.getElementById('i'+i));

    function blend(v, lid) {{
        if(lid>0 && LC[lid]) {{
            const c=LC[lid];
            return [Math.round(v*(1-A)+c.r*A), Math.round(v*(1-A)+c.g*A), Math.round(v*(1-A)+c.b*A)];
        }}
        return [v,v,v];
    }}

    function rA(idx) {{
        idx=Math.max(0,Math.min(SZ-1,idx));
        sl[0].value=idx;
        const c=cv[0]; c.width=SX; c.height=SY;
        const img=cx[0].createImageData(SX,SY);
        const d=img.data;
        for(let y=0;y<SY;y++) for(let x=0;x<SX;x++) {{
            const p=(y*SX+x)*4;
            const [r,g,b]=blend(V(CT,x,y,idx), V(LB,x,y,idx));
            d[p]=r; d[p+1]=g; d[p+2]=b; d[p+3]=255;
        }}
        cx[0].putImageData(img,0,0);
        lb[0].textContent=idx+' / '+(SZ-1);
    }}

    function rC(idx) {{
        idx=Math.max(0,Math.min(SY-1,idx));
        sl[1].value=idx;
        const c=cv[1]; c.width=SX; c.height=SZ;
        const img=cx[1].createImageData(SX,SZ);
        const d=img.data;
        for(let row=0;row<SZ;row++) {{
            const z=SZ-1-row;
            for(let x=0;x<SX;x++) {{
                const p=(row*SX+x)*4;
                const [r,g,b]=blend(V(CT,x,idx,z), V(LB,x,idx,z));
                d[p]=r; d[p+1]=g; d[p+2]=b; d[p+3]=255;
            }}
        }}
        cx[1].putImageData(img,0,0);
        lb[1].textContent=idx+' / '+(SY-1);
    }}

    function rS(idx) {{
        idx=Math.max(0,Math.min(SX-1,idx));
        sl[2].value=idx;
        const c=cv[2]; c.width=SY; c.height=SZ;
        const img=cx[2].createImageData(SY,SZ);
        const d=img.data;
        for(let row=0;row<SZ;row++) {{
            const z=SZ-1-row;
            for(let y=0;y<SY;y++) {{
                const p=(row*SY+y)*4;
                const [r,g,b]=blend(V(CT,idx,y,z), V(LB,idx,y,z));
                d[p]=r; d[p+1]=g; d[p+2]=b; d[p+3]=255;
            }}
        }}
        cx[2].putImageData(img,0,0);
        lb[2].textContent=idx+' / '+(SX-1);
    }}

    const renders=[rA,rC,rS];

    rA(Math.floor(SZ/2));
    rC(Math.floor(SY/2));
    rS(Math.floor(SX/2));

    sl[0].addEventListener('input', e => rA(+e.target.value));
    sl[1].addEventListener('input', e => rC(+e.target.value));
    sl[2].addEventListener('input', e => rS(+e.target.value));

    for(let i=0;i<3;i++) {{
        const maxV=[SZ-1,SY-1,SX-1][i];
        document.getElementById('p'+i).addEventListener('wheel', e => {{
            e.preventDefault();
            let v=+sl[i].value + (e.deltaY>0?1:-1);
            v=Math.max(0,Math.min(maxV,v));
            renders[i](v);
        }}, {{passive:false}});
    }}
}})();
</script>
</body></html>"""
    return html


def build_plotly_3d(meshes, label_map, opacity_map):
    """Plotly Mesh3d fallback with high ambient lighting."""
    fig = go.Figure()
    for lid, m in meshes.items():
        cfg = label_map.get(lid, {})
        verts, faces = m["verts"], m["faces"]
        fig.add_trace(go.Mesh3d(
            x=verts[:,0], y=verts[:,1], z=verts[:,2],
            i=faces[:,0], j=faces[:,1], k=faces[:,2],
            color=cfg.get("hex", "#888"),
            opacity=opacity_map.get(lid, 0.8),
            name=cfg.get("name", ""), showlegend=True,
            hovertemplate=f"<b>{cfg.get('name','')}</b><br>X:%{{x:.1f}} Y:%{{y:.1f}} Z:%{{z:.1f}}<extra></extra>",
            flatshading=False,
            lighting=dict(ambient=0.85, diffuse=0.2, specular=0.05, roughness=0.85, fresnel=0.1),
            lightposition=dict(x=0, y=0, z=10000),
        ))
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="LR (mm)", backgroundcolor="#f8fafc", gridcolor="#e2e8f0", showbackground=True),
            yaxis=dict(title="AP (mm)", backgroundcolor="#f0f4f8", gridcolor="#e2e8f0", showbackground=True),
            zaxis=dict(title="SI (mm)", backgroundcolor="#f8fafc", gridcolor="#e2e8f0", showbackground=True),
            aspectmode="data",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0), up=dict(x=0,y=0,z=1)),
        ),
        legend=dict(title="<b>Structures</b>", bgcolor="rgba(255,255,255,0.95)",
                    bordercolor="#e2e8f0", borderwidth=1, font=dict(size=12)),
        margin=dict(l=0, r=0, t=30, b=0), height=600,
    )
    return fig


# ============================================================================
# DATA LOADING & NLP EXTRACTION
# ============================================================================

@st.cache_data(show_spinner=False)
def load_all_patient_notes():
    """Load and parse all 20 patient clinical note files."""
    patients = {}
    for i in range(20):
        fpath = os.path.join(CORAL_DIR, f"{i}.txt")
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            patients[i] = extract_patient_data(text, i)
    return patients


def extract_patient_data(text, patient_id):
    """Extract structured clinical entities from free-text clinical notes using NLP/regex."""
    data = {
        "id": patient_id,
        "pdac_id": f"pdac_{patient_id:03d}",
        "raw_text": text,
        "age": None, "sex": None, "ethnicity": None,
        "diagnosis": "Pancreatic Ductal Adenocarcinoma (PDAC)",
        "tumor_locations": [],
        "tumor_size": None,
        "stage": None, "t_stage": None, "n_stage": None, "m_stage": None,
        "ecog": None,
        "treatments": [],
        "ca19_9_values": [],
        "metastasis_sites": [],
        "genetic_findings": [],
        "vascular_involvement": [],
        "family_history": [],
        "comorbidities": [],
        "key_imaging_findings": "",
        "assessment_plan": "",
        "resectability": None,
    }

    lower = text.lower()

    # --- Age ---
    m = re.search(r'(\d{1,3})[\s-]*(?:year[\s-]*old|y\.?o\.?)', text, re.I)
    if m:
        data["age"] = int(m.group(1))

    # --- Sex ---
    if any(w in lower for w in ["male", "gentleman", " man ", " mr."]):
        data["sex"] = "Male"
    if any(w in lower for w in ["female", "woman", " ms.", " mrs."]):
        data["sex"] = "Female"

    # --- Ethnicity ---
    for eth in ["African-American", "African American", "Caucasian", "Hispanic", "Asian", "White"]:
        if eth.lower() in lower:
            data["ethnicity"] = eth
            break

    # --- ECOG ---
    m = re.search(r'ECOG\s*(?:PS\s*)?(\d)', text, re.I)
    if m:
        data["ecog"] = int(m.group(1))

    # --- Tumor Location ---
    loc_map = {
        "pancreatic head": "Pancreatic Head",
        "head of the pancreas": "Pancreatic Head",
        "pancreatic neck": "Pancreatic Neck",
        "neck of the pancreas": "Pancreatic Neck",
        "pancreatic body": "Pancreatic Body",
        "body of the pancreas": "Pancreatic Body",
        "pancreatic tail": "Pancreatic Tail",
        "tail of the pancreas": "Pancreatic Tail",
        "distal pancreas": "Pancreatic Tail",
    }
    for pattern, loc in loc_map.items():
        if pattern in lower and loc not in data["tumor_locations"]:
            data["tumor_locations"].append(loc)

    # --- Tumor Size ---
    size_patterns = [
        r'(?:mass|tumor|lesion)\s+(?:measuring|measures|of)\s+(?:approximately\s+)?(\d+\.?\d*)\s*(?:x|by)\s*(\d+\.?\d*)\s*(?:x\s*(\d+\.?\d*)\s*)?(?:cm|mm)',
        r'(\d+\.?\d*)\s*(?:x|by)\s*(\d+\.?\d*)\s*(?:x\s*(\d+\.?\d*)\s*)?cm\s+(?:pancrea|mass|tumor)',
        r'(\d+\.?\d*)\s*(?:cm|mm)\s+(?:pancrea|mass|tumor|lesion)',
        r'(?:pancrea\w*\s+\w+\s+)?mass\s+.*?(\d+\.?\d*)\s*(?:x\s*(\d+\.?\d*)\s*)?(?:cm|mm)',
    ]
    for pat in size_patterns:
        m = re.search(pat, text, re.I)
        if m:
            data["tumor_size"] = m.group(0).strip()[:60]
            break

    # --- Staging ---
    m = re.search(r'Stage\s+(I{1,3}V?[ABC]?|IV)', text, re.I)
    if m:
        data["stage"] = f"Stage {m.group(1).upper()}"
    m = re.search(r'[cp]?T(\d[a-c]?)\s*,?\s*[cp]?N(\d)\s*,?\s*[cp]?M(\d)', text, re.I)
    if m:
        data["t_stage"] = f"T{m.group(1)}"
        data["n_stage"] = f"N{m.group(2)}"
        data["m_stage"] = f"M{m.group(3)}"

    # --- Resectability ---
    if "borderline resectable" in lower:
        data["resectability"] = "Borderline Resectable"
    elif "locally advanced" in lower:
        data["resectability"] = "Locally Advanced (Unresectable)"
    elif "metastatic" in lower or "metastasized" in lower:
        data["resectability"] = "Metastatic"
    elif "resectable" in lower:
        data["resectability"] = "Resectable"

    # --- Treatments ---
    tx_patterns = {
        "FOLFIRINOX": r'(?:m?FOLFIRINOX|folfirinox)',
        "Gemcitabine": r'(?:gemcitabine|Gemcitabine|Gemzar)',
        "Abraxane (nab-paclitaxel)": r'(?:Abraxane|nab[\s-]?paclitaxel|nab-P)',
        "Oxaliplatin": r'(?:oxaliplatin|Oxaliplatin)',
        "5-FU/Leucovorin": r'(?:5-FU|5FU|fluorouracil|leucovorin|LV\b)',
        "Irinotecan (Onivyde)": r'(?:irinotecan|nal-IRI|Onivyde|nanoliposomal irinotecan)',
        "FOLFOX": r'(?:FOLFOX|folfox)',
        "Radiation Therapy": r'(?:radiation\s+therapy|RT\b|radiotherapy|chemoradiation)',
        "Whipple Procedure": r'(?:Whipple|pancreaticoduodenectomy|pancreatectomy)',
        "ERCP/Stent": r'(?:ERCP|stent\s+(?:was\s+)?placed|biliary\s+stent)',
    }
    for tx_name, pat in tx_patterns.items():
        if re.search(pat, text, re.I):
            data["treatments"].append(tx_name)

    # --- CA 19-9 ---
    for m in re.finditer(r'(?:CA\s*19[\s-]*9|Cancer\s+Antigen\s+19-9)\s+(?:was\s+|:\s*|=\s*|dropped\s+to\s+|further\s+dropped\s+to\s+)?(\d[\d,]*)(?:\s*\(H\))?', text, re.I):
        val = m.group(1).replace(",", "")
        try:
            data["ca19_9_values"].append(int(val))
        except ValueError:
            pass

    # --- Metastasis Sites ---
    met_map = {
        "Liver": [r'liver\s+met', r'hepatic\s+met', r'liver\s+lesion', r'metasta\w+\s+(?:to\s+)?(?:the\s+)?liver',
                  r'hepatic\s+lesion\w*\s+(?:concerning|suspicious|consistent)', r'new\s+liver'],
        "Lung": [r'lung\s+(?:met|nodule)', r'pulmonary\s+(?:met|nodule)', r'suspicious\s+for\s+metast\w+.*(?:lung|pulmonary)'],
        "Lymph Nodes": [r'lymph\s+node\s+(?:positive|involvement|met)', r'lymphadenopathy',
                        r'(?:positive|involved)\s+lymph\s+nodes?', r'\d+\s+of\s+\d+\s+lymph\s+nodes?\s+were\s+positive'],
        "Peritoneum": [r'peritoneal\s+(?:carcinomatosis|implant|met|disease)', r'omental\s+caking', r'peritoneal\s+nodul'],
        "Bone": [r'bone\s+met', r'osseous\s+met'],
        "Spleen": [r'splenic?\s+(?:met|invasion|lesion)', r'invasion\s+of\s+(?:the\s+)?spleen'],
    }
    for site, patterns in met_map.items():
        for pat in patterns:
            if re.search(pat, text, re.I):
                if site not in data["metastasis_sites"]:
                    data["metastasis_sites"].append(site)
                break

    # --- Genetic Findings ---
    gen_patterns = [
        (r'KRAS\s*\(?([^)]*?)\)?', "KRAS"),
        (r'BRCA[12]\s*(?:mutation|positive|carrier)', "BRCA"),
        (r'p53\s*(?:mutation)?', "TP53"),
        (r'SPINK1', "SPINK1"),
        (r'FANCG', "FANCG"),
        (r'NF2', "NF2"),
        (r'MMR\s+proteins?\s+all\s+intact', "MMR Intact"),
        (r'microsatellite\s+(?:stable|instab)', "MSI Status"),
    ]
    for pat, name in gen_patterns:
        m = re.search(pat, text, re.I)
        if m:
            val = m.group(0).strip()[:50]
            data["genetic_findings"].append(val)

    # --- Vascular Involvement ---
    vasc_patterns = [
        (r'(?:SMA|superior\s+mesenteric\s+artery)\s+(?:is\s+)?(?:not\s+)?(?:involved|encased|abutted)', "SMA"),
        (r'(?:celiac\s+axis|celiac\s+trunk)\s+(?:is\s+)?(?:not\s+)?(?:involved|encased)', "Celiac Axis"),
        (r'(?:portal\s+vein|MPV)\s+(?:is\s+)?(?:not\s+)?(?:involved|encased|narrowing|invaded|invasion)', "Portal Vein"),
        (r'(?:SMV|superior\s+mesenteric\s+vein)\s+(?:is\s+)?(?:not\s+)?(?:involved|encased|narrowing|compressed)', "SMV"),
        (r'(?:hepatic\s+artery|CHA)\s+(?:is\s+)?(?:not\s+)?(?:involved|encased|encasement)', "Hepatic Artery"),
        (r'splenic\s+(?:artery|vein)\s+(?:is\s+)?(?:encased|occluded|involved|invaded)', "Splenic Vessels"),
    ]
    for pat, name in vasc_patterns:
        if re.search(pat, text, re.I):
            if name not in data["vascular_involvement"]:
                data["vascular_involvement"].append(name)

    # --- Family History ---
    fh_section = ""
    m = re.search(r'(?:FAMILY\s+HISTORY|Family\s+History)(.*?)(?:SOCIAL|PERSONAL|Physical|PHYSICAL|$)', text, re.I | re.S)
    if m:
        fh_section = m.group(1)
    fh_cancers = re.findall(r'((?:Pancreatic|Breast|Prostate|Colorectal|Stomach|Ovarian|Lung|Leukemia)\s*cancer?)', fh_section, re.I)
    data["family_history"] = list(set(c.strip().title() for c in fh_cancers))

    # --- Comorbidities ---
    comor_map = {
        "Hypertension": r'hypertension',
        "Diabetes": r'diabetes|DM\b',
        "COPD": r'COPD',
        "Coronary Artery Disease": r'CAD|coronary',
        "Obesity": r'obesity|BMI\s*>\s*30',
        "Hepatitis": r'hepatitis',
        "HIV": r'HIV\s+positive',
    }
    for name, pat in comor_map.items():
        if re.search(pat, text, re.I):
            data["comorbidities"].append(name)

    # --- Key Imaging Findings ---
    m = re.search(r'(?:IMPRESSION|FINDINGS|Impression and Recommendations?)(.*?)(?:ASSESSMENT|PLAN|Assessment|Plan|END OF|$)', text, re.I | re.S)
    if m:
        findings = m.group(1).strip()
        findings = re.sub(r'\s+', ' ', findings)
        data["key_imaging_findings"] = findings[:800]

    # --- Assessment & Plan ---
    m = re.search(r'(?:ASSESSMENT\s*(?:AND|&)\s*PLAN|Assessment\s+and\s+Plan|Impression\s+and\s+Recommendations?)(.*?)(?:RETURN|I\s+spent|Time\s+spent|Medical\s+decision|$)', text, re.I | re.S)
    if m:
        ap = m.group(1).strip()
        ap = re.sub(r'\s+', ' ', ap)
        data["assessment_plan"] = ap[:1000]

    return data


@st.cache_data(show_spinner=False)
def parse_ttl_knowledge_graph():
    """Load the unified MMKG JSON (pre-built by build_unified_mmkg.py).

    The unified KG fuses CORAL PDAC + MSD Task07 Pancreas (429) + LiTS (131)
    + FLARE23 (11) + ontology terms into a single node/edge graph with
    colon-separated IDs (e.g. `patient:pdac_000`, `tumor:pdac_000`,
    `organ:PancreaticHead`, `imgcase:pancreas:pancreas_001`, `onto:radlex_tumorVolume`).

    The old CORAL/kgPdacv2.ttl Turtle loader is kept as a fallback when the
    unified JSON isn't present (legacy layout).
    """
    unified = os.path.join(BASE_DIR, "mmkg_cache", "unified_mmkg.json")
    if os.path.exists(unified):
        with open(unified, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_nodes = data.get("nodes", {})
        raw_edges = data.get("edges", [])

        # Drop FLARE23 from the unified graph — the application is scoped to
        # MSD Task07 Pancreas, LiTS, and CORAL PDAC only. FLARE23 ImagingCase
        # nodes show up as subtype="MultiOrganCT" (dataset="FLARE23").
        def _is_flare23(n):
            return n.get("dataset") == "FLARE23" or n.get("subtype") == "MultiOrganCT"
        dropped_ids = {k for k, n in raw_nodes.items() if _is_flare23(n)}
        nodes = {k: v for k, v in raw_nodes.items() if k not in dropped_ids}
        edges = [e for e in raw_edges
                 if e.get("source") not in dropped_ids and e.get("target") not in dropped_ids]

        for k, n in nodes.items():
            n.setdefault("id", k)
            n.setdefault("type", "Unknown")
        return {
            "nodes": nodes, "edges": edges,
            "indices": data.get("indices", {}),
            "ontology_alignment": data.get("ontology_alignment", {}),
            "summary": data.get("summary", {}),
        }

    # ---- Fallback: parse CORAL TTL directly (legacy) ----
    fpath = os.path.join(CORAL_DIR, "kgPdacv2.ttl")
    if not os.path.exists(fpath):
        return {"nodes": {}, "edges": [], "indices": {}, "ontology_alignment": {}, "summary": {}}

    with open(fpath, "r", encoding="utf-8") as f:
        content = f.read()
    nodes, edges = {}, []
    prefix = "http://example.org/pancreas-kg#"
    for stmt in re.split(r'\.\s*\n', content):
        stmt = stmt.strip()
        if not stmt or stmt.startswith('@prefix'):
            continue
        stmt = stmt.replace('ex:', prefix)
        subject = None
        for i, part in enumerate(stmt.split(';')):
            part = part.strip()
            if not part: continue
            tokens = part.split()
            if i == 0 and len(tokens) >= 3:
                subject = tokens[0].replace(prefix, '').strip('<>').strip()
                pred = tokens[1].replace(prefix, '').strip('<>').strip()
                obj_tokens = tokens[2:]
            elif subject and len(tokens) >= 2:
                pred = tokens[0].replace(prefix, '').strip('<>').strip()
                obj_tokens = tokens[1:]
            else:
                continue
            for obj in ' '.join(obj_tokens).split(','):
                obj_clean = obj.strip().rstrip(',').replace(prefix, '').strip('<>').strip().strip('"')
                if not obj_clean: continue
                if pred == 'a':
                    nodes.setdefault(subject, {"id": subject, "type": "Unknown"})
                    nodes[subject]["type"] = obj_clean.replace('http://www.w3.org/2002/07/owl#', 'owl:')
                elif pred in ('patientID', 'tumorSize', 'tumorVolume', 'tumorCoveragePercent',
                              'organVolume', 'datasetSource'):
                    nodes.setdefault(subject, {"id": subject, "type": "Unknown"})
                    nodes[subject][pred] = obj_clean
                else:
                    edges.append({"source": subject, "target": obj_clean, "relation": pred})
                    nodes.setdefault(obj_clean, {"id": obj_clean, "type": "Unknown"})
                    nodes.setdefault(subject, {"id": subject, "type": "Unknown"})
    return {"nodes": nodes, "edges": edges, "indices": {}, "ontology_alignment": {}, "summary": {}}


@st.cache_data(show_spinner=False)
def parse_owl_schema():
    """Parse the unified OWL schema into classes + properties + external mappings.

    Prefers the unified_schema.owl in the repo root (4k+ lines, richer
    SNOMED/RadLex/MeSH/ICD-10/NCIT/FMA/DICOM/LOINC/RxNorm crosswalks). Falls
    back to the legacy CORAL/ipkg_final_schema.owl if unified isn't present.

    Handles both schema styles:
      - unified_schema.owl: direct <owl:Class>, <owl:ObjectProperty>, <owl:DatatypeProperty> elements
      - ipkg_final_schema.owl: <rdf:Description rdf:type=".../Class"> elements
    """
    unified = os.path.join(BASE_DIR, "unified_schema.owl")
    legacy = os.path.join(CORAL_DIR, "ipkg_final_schema.owl")
    fpath = unified if os.path.exists(unified) else legacy
    if not os.path.exists(fpath):
        return {"classes": [], "object_properties": [], "data_properties": [], "mappings": {}}

    ns = {
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "owl": "http://www.w3.org/2002/07/owl#",
        "skos": "http://www.w3.org/2004/02/skos/core#",
    }
    prefix = "http://example.org/pancreas-kg#"
    rdf_about = f"{{{ns['rdf']}}}about"
    rdf_res = f"{{{ns['rdf']}}}resource"

    def _attr_name(el, attr_key):
        v = el.get(attr_key, "")
        return v.replace(prefix, "") if v else None

    def _mappings(el):
        out = []
        for see in el.findall("rdfs:seeAlso", ns):
            r = see.get(rdf_res)
            if r: out.append(r)
        return out

    classes, obj_props, data_props, mappings = [], [], [], {}
    tree = ET.parse(fpath)
    root = tree.getroot()

    # Style 1: direct <owl:Class>, <owl:ObjectProperty>, <owl:DatatypeProperty> children
    for cls in root.findall("owl:Class", ns):
        name = _attr_name(cls, rdf_about)
        if not name: continue
        parent_el = cls.find("rdfs:subClassOf", ns)
        parent = _attr_name(parent_el, rdf_res) if parent_el is not None else None
        maps = _mappings(cls)
        classes.append({"name": name, "parent": parent, "mappings": maps})
        mappings[name] = maps
    for op in root.findall("owl:ObjectProperty", ns):
        name = _attr_name(op, rdf_about)
        if not name: continue
        d = op.find("rdfs:domain", ns); r = op.find("rdfs:range", ns)
        obj_props.append({"name": name,
                          "domain": _attr_name(d, rdf_res) if d is not None else None,
                          "range":  _attr_name(r, rdf_res) if r is not None else None})
    for dp in root.findall("owl:DatatypeProperty", ns):
        name = _attr_name(dp, rdf_about)
        if not name: continue
        d = dp.find("rdfs:domain", ns); r = dp.find("rdfs:range", ns)
        data_props.append({"name": name,
                           "domain": _attr_name(d, rdf_res) if d is not None else None,
                           "range":  _attr_name(r, rdf_res) if r is not None else None})

    # Style 2: <rdf:Description rdf:type="..."> (legacy ipkg_final_schema.owl)
    for desc in root.findall("rdf:Description", ns):
        name = _attr_name(desc, rdf_about)
        if not name: continue
        rdf_type = desc.find("rdf:type", ns)
        if rdf_type is None: continue
        type_val = rdf_type.get(rdf_res, "")
        if "Class" in type_val and not any(c["name"] == name for c in classes):
            parent_el = desc.find("rdfs:subClassOf", ns)
            parent = _attr_name(parent_el, rdf_res) if parent_el is not None else None
            maps = _mappings(desc)
            classes.append({"name": name, "parent": parent, "mappings": maps})
            mappings[name] = maps
        elif "ObjectProperty" in type_val and not any(p["name"] == name for p in obj_props):
            d = desc.find("rdfs:domain", ns); r = desc.find("rdfs:range", ns)
            obj_props.append({"name": name,
                              "domain": _attr_name(d, rdf_res) if d is not None else None,
                              "range":  _attr_name(r, rdf_res) if r is not None else None})
        elif "DatatypeProperty" in type_val and not any(p["name"] == name for p in data_props):
            d = desc.find("rdfs:domain", ns); r = desc.find("rdfs:range", ns)
            data_props.append({"name": name,
                               "domain": _attr_name(d, rdf_res) if d is not None else None,
                               "range":  _attr_name(r, rdf_res) if r is not None else None})

    return {"classes": classes, "object_properties": obj_props,
            "data_properties": data_props, "mappings": mappings}


# ============================================================================
# KNOWLEDGE GRAPH VISUALIZATION (vis.js)
# ============================================================================

def build_kg_visualization(kg_data, highlight_nodes=None, filter_types=None, height=600):
    """Build interactive Knowledge Graph visualization using vis.js Network."""

    # Unified-KG type palette (plus legacy type names for backwards compatibility
    # with the static AMIA Case 1 KG and the deprecated TTL output).
    type_colors = {
        # Unified KG primary types
        "Patient":        {"bg": "#3b82f6", "border": "#1d4ed8", "shape": "dot",      "size": 25},
        "Tumor":          {"bg": "#ef4444", "border": "#dc2626", "shape": "triangle", "size": 22},
        "Organ":          {"bg": "#22c55e", "border": "#16a34a", "shape": "dot",      "size": 16},
        "Metastasis":     {"bg": "#f97316", "border": "#ea580c", "shape": "star",     "size": 18},
        "MetastasisSite": {"bg": "#fb923c", "border": "#c2410c", "shape": "star",     "size": 14},
        "Treatment":      {"bg": "#a855f7", "border": "#9333ea", "shape": "square",   "size": 16},
        "Outcome":        {"bg": "#14b8a6", "border": "#0d9488", "shape": "hexagon",  "size": 16},
        "OntologyTerm":   {"bg": "#eab308", "border": "#a16207", "shape": "database", "size": 14},
        "ImagingCase":    {"bg": "#0ea5e9", "border": "#0369a1", "shape": "diamond",  "size": 14},
        # OAKG retrieval-KG types (Try 4 "OAKG Queries")
        "Query":          {"bg": "#8b5cf6", "border": "#6d28d9", "shape": "star",     "size": 28},
        "Condition":      {"bg": "#eab308", "border": "#a16207", "shape": "database",  "size": 15},
        "Candidate":      {"bg": "#0ea5e9", "border": "#0369a1", "shape": "diamond",   "size": 20},
        "Dataset":        {"bg": "#22c55e", "border": "#16a34a", "shape": "dot",       "size": 24},
        # Legacy/static types kept so the AMIA Case 1 tab still renders
        "CTScan":         {"bg": "#06b6d4", "border": "#0891b2", "shape": "diamond", "size": 18},
        "PancreaticHead": {"bg": "#22c55e", "border": "#16a34a", "shape": "dot", "size": 16},
        "PancreaticBody": {"bg": "#22c55e", "border": "#16a34a", "shape": "dot", "size": 16},
        "PancreaticTail": {"bg": "#22c55e", "border": "#16a34a", "shape": "dot", "size": 16},
        "Pancreas":       {"bg": "#22c55e", "border": "#16a34a", "shape": "dot", "size": 16},
        "Liver":          {"bg": "#f97316", "border": "#ea580c", "shape": "star", "size": 18},
        "Lung":           {"bg": "#f97316", "border": "#ea580c", "shape": "star", "size": 18},
        "LymphNode":      {"bg": "#f97316", "border": "#ea580c", "shape": "star", "size": 18},
        "Gemcitabine":    {"bg": "#a855f7", "border": "#9333ea", "shape": "square", "size": 16},
        "Abraxane":       {"bg": "#a855f7", "border": "#9333ea", "shape": "square", "size": 16},
        "FOLFIRINOX":     {"bg": "#a855f7", "border": "#9333ea", "shape": "square", "size": 16},
        "Oxaliplatin":    {"bg": "#a855f7", "border": "#9333ea", "shape": "square", "size": 16},
    }
    default_style = {"bg": "#94a3b8", "border": "#64748b", "shape": "dot", "size": 14}

    edge_colors = {
        "hasCTScan":         "#06b6d4",
        "hasLiverScan":      "#dc2626",
        "hasMultiOrganScan": "#6366f1",
        "hasTumor":          "#ef4444",
        "containsTumor":     "#f87171",
        "locatedIn":         "#22c55e",
        "hasMetastasis":     "#f97316",
        "isTypeOf":          "#fb923c",
        "receivedTreatment": "#a855f7",
        "hasOutcome":        "#14b8a6",
        "alignsTo":          "#eab308",
        "tumorSizeSimilar":  "#ec4899",
        "hasCondition":      "#eab308",
        "retrieves":         "#0ea5e9",
        "inDataset":         "#22c55e",
        "matches":           "#ec4899",
    }

    def _compact_label(nid, node):
        """Derive a human-friendly short label from colon-separated unified-KG IDs
        (e.g. `patient:pdac_000` -> `P:pdac_000`, `imgcase:pancreas:pancreas_123` ->
        `Pan:pancreas_123`) while still handling legacy underscore-style IDs."""
        if ":" in nid:
            parts = nid.split(":")
            prefix = parts[0]
            tail = parts[-1]
            pmap = {
                "patient": "P", "tumor": "T", "organ": "", "metsite": "Met",
                "drug": "Tx", "outcome": "Out", "metastasis": "Met",
                "onto": "Onto",
            }
            if prefix == "imgcase":
                sub = parts[1] if len(parts) >= 3 else ""
                sub_abbr = {"pancreas": "Pan", "lits": "LiTS", "flare23": "FLR"}.get(sub, sub[:3].title())
                return f"{sub_abbr}:{tail}"
            label_prefix = pmap.get(prefix, prefix[:3].title())
            return (label_prefix + ":" + tail) if label_prefix else tail
        # Legacy fallback
        label = nid.replace("Patient_", "P:").replace("CTScan_", "CT:").replace("Tumor_", "T:")
        label = label.replace("Organ_", "").replace("Metastasis_", "Met:").replace("Tx_", "Tx:")
        return label.replace("_pdac_", " #")

    def _tooltip(nid, node):
        """Build an HTML tooltip that surfaces the node's key attributes."""
        interesting = ["name", "site", "subtype", "dataset", "case_id",
                       "volume_cm3", "tumor_volume_cm3", "liver_volume_cm3",
                       "max_diameter_mm", "tumor_diameter_mm", "pancreas_volume_cm3",
                       "size_cm", "anatomic_location", "resectability", "outcome",
                       "datasetSource", "system", "code", "label"]
        # Properties dict (old format)
        props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
        extras = []
        for k in interesting:
            if k in node and node[k] not in (None, "", [], {}):
                extras.append(f"{k}: {node[k]}")
        for k, v in props.items():
            if v: extras.append(f"{k}: {v}")
        body = "<br>".join(extras[:8])
        return f"<b>{nid}</b><br>Type: {node.get('type', '?')}" + (f"<br>{body}" if body else "")

    vis_nodes = []
    vis_edges = []

    # Filter nodes
    active_nodes = set()
    for nid, node in kg_data["nodes"].items():
        ntype = node["type"]
        if filter_types and ntype not in filter_types:
            continue
        active_nodes.add(nid)

    # Also include connected nodes
    if filter_types:
        expanded = set(active_nodes)
        for edge in kg_data["edges"]:
            if edge["source"] in active_nodes or edge["target"] in active_nodes:
                expanded.add(edge["source"])
                expanded.add(edge["target"])
        active_nodes = expanded

    for nid, node in kg_data["nodes"].items():
        if nid not in active_nodes:
            continue
        ntype = node.get("type", "Unknown")
        style = type_colors.get(ntype, default_style)
        is_highlight = highlight_nodes and nid in highlight_nodes

        vis_nodes.append({
            "id": nid, "label": _compact_label(nid, node),
            "color": {"background": style["bg"], "border": "#fbbf24" if is_highlight else style["border"],
                      "highlight": {"background": style["bg"], "border": "#fbbf24"}},
            "shape": style["shape"],
            "size": style["size"] * (1.5 if is_highlight else 1),
            "font": {"color": "#1e293b", "size": 11, "face": "Inter"},
            "borderWidth": 3 if is_highlight else 1.5,
            "title": _tooltip(nid, node),
        })

    for edge in kg_data["edges"]:
        if edge["source"] not in active_nodes or edge["target"] not in active_nodes:
            continue
        color = edge_colors.get(edge["relation"], "#94a3b8")
        vis_edges.append({
            "from": edge["source"], "to": edge["target"],
            "label": edge["relation"].replace("has", "").replace("received", "rx:"),
            "color": {"color": color, "highlight": "#fbbf24"},
            "arrows": "to",
            "font": {"size": 9, "color": "#64748b", "strokeWidth": 0, "face": "Inter"},
            "width": 1.5,
            "smooth": {"type": "curvedCW", "roundness": 0.2},
        })

    nodes_json = json.dumps(vis_nodes)
    edges_json = json.dumps(vis_edges)

    html = f"""<!DOCTYPE html>
<html><head>
<script src="https://unpkg.com/vis-network@9.1.6/standalone/umd/vis-network.min.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: Inter, -apple-system, sans-serif; background: #f8fafc; }}
#graph {{ width: 100%; height: {height}px; border: 1px solid #e2e8f0; border-radius: 10px; background: white; }}
.legend {{
    position: absolute; top: 12px; right: 12px; background: rgba(255,255,255,0.95);
    border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px;
    font-size: 11px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); z-index: 10;
}}
.legend-title {{ font-weight: 700; color: #1e293b; margin-bottom: 6px; font-size: 11px; }}
.legend-item {{ display: flex; align-items: center; gap: 6px; padding: 2px 0; }}
.legend-dot {{ width: 10px; height: 10px; border-radius: 2px; flex-shrink: 0; }}
.legend-label {{ color: #475569; font-size: 10px; }}
#info {{ position: absolute; bottom: 12px; left: 12px; background: rgba(255,255,255,0.95);
    border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; font-size: 11px;
    max-width: 300px; display: none; box-shadow: 0 2px 8px rgba(0,0,0,0.06); z-index: 10; }}
#info h4 {{ color: #1e293b; margin: 0 0 4px 0; font-size: 12px; }}
#info p {{ color: #475569; margin: 0; line-height: 1.4; }}
#stats {{ position: absolute; bottom: 12px; right: 12px; color: #94a3b8; font-size: 10px;
    font-family: 'SF Mono', monospace; z-index: 10; }}
</style>
</head><body>
<div style="position:relative;">
    <div id="graph"></div>
    <div class="legend">
        <div class="legend-title">Knowledge Graph</div>
        <div class="legend-item"><div class="legend-dot" style="background:#3b82f6;border-radius:50%"></div><div class="legend-label">Patient</div></div>
        <div class="legend-item"><div class="legend-dot" style="background:#06b6d4"></div><div class="legend-label">CT Scan</div></div>
        <div class="legend-item"><div class="legend-dot" style="background:#ef4444"></div><div class="legend-label">Tumor</div></div>
        <div class="legend-item"><div class="legend-dot" style="background:#22c55e"></div><div class="legend-label">Organ</div></div>
        <div class="legend-item"><div class="legend-dot" style="background:#f97316"></div><div class="legend-label">Metastasis</div></div>
        <div class="legend-item"><div class="legend-dot" style="background:#a855f7"></div><div class="legend-label">Treatment</div></div>
    </div>
    <div id="info"></div>
    <div style="display:flex;justify-content:space-between;align-items:center;padding:2px 6px;">
        <div id="stats">{len(vis_nodes)} nodes | {len(vis_edges)} edges</div>
        <button id="recenterBtn" style="background:#1e40af;color:white;border:none;padding:3px 10px;border-radius:5px;font-size:10px;font-weight:600;cursor:pointer;z-index:20;">Fit</button>
    </div>
</div>
<script>
const nodes = new vis.DataSet({nodes_json});
const edges = new vis.DataSet({edges_json});
const container = document.getElementById('graph');
const data = {{ nodes, edges }};
const options = {{
    physics: {{
        solver: 'forceAtlas2Based',
        forceAtlas2Based: {{ gravitationalConstant: -80, centralGravity: 0.015, springLength: 160, springConstant: 0.03 }},
        stabilization: {{ iterations: 300 }}
    }},
    interaction: {{ hover: true, tooltipDelay: 200, navigationButtons: false, keyboard: true }},
    layout: {{ improvedLayout: true }}
}};
const network = new vis.Network(container, data, options);
const infoDiv = document.getElementById('info');
document.getElementById('recenterBtn').addEventListener('click', function() {{
    network.fit({{ animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
}});
network.once('stabilized', function() {{
    network.fit({{ animation: false }});
}});
network.on("click", function(params) {{
    if (params.nodes.length > 0) {{
        const nodeId = params.nodes[0];
        const node = nodes.get(nodeId);
        infoDiv.innerHTML = '<h4>' + node.label + '</h4><p>' + (node.title || '') + '</p>';
        infoDiv.style.display = 'block';
    }} else {{
        infoDiv.style.display = 'none';
    }}
}});
</script>
</body></html>"""
    return html


# ============================================================================
# ANALYTICS CHARTS
# ============================================================================

def build_treatment_distribution_chart(patients):
    """Plotly chart of treatment regimen distribution across cohort."""
    tx_counts = Counter()
    for p in patients.values():
        for tx in p["treatments"]:
            tx_counts[tx] += 1

    if not tx_counts:
        return None

    names = list(tx_counts.keys())
    counts = list(tx_counts.values())

    fig = go.Figure(go.Bar(
        x=counts, y=names, orientation='h',
        marker=dict(color=['#7c3aed', '#3b82f6', '#06b6d4', '#22c55e', '#f97316',
                           '#ef4444', '#ec4899', '#8b5cf6', '#14b8a6', '#eab308'][:len(names)]),
        text=counts, textposition='outside',
    ))
    fig.update_layout(
        title=dict(text="Treatment Regimen Distribution (N=20)", font=dict(size=14)),
        xaxis_title="Number of Patients", yaxis_title="",
        height=350, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white", yaxis=dict(autorange="reversed"),
    )
    return fig


def build_tumor_location_chart(patients):
    """Plotly pie chart of tumor locations."""
    loc_counts = Counter()
    for p in patients.values():
        for loc in p["tumor_locations"]:
            loc_counts[loc] += 1

    if not loc_counts:
        return None

    fig = go.Figure(go.Pie(
        labels=list(loc_counts.keys()),
        values=list(loc_counts.values()),
        marker=dict(colors=['#3b82f6', '#22c55e', '#f97316', '#ef4444', '#a855f7', '#06b6d4']),
        textinfo='label+percent', textfont=dict(size=12),
        hole=0.4,
    ))
    fig.update_layout(
        title=dict(text="Tumor Location Distribution", font=dict(size=14)),
        height=350, margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def build_metastasis_chart(patients):
    """Plotly chart of metastasis site distribution."""
    met_counts = Counter()
    for p in patients.values():
        for site in p["metastasis_sites"]:
            met_counts[site] += 1

    if not met_counts:
        return None

    fig = go.Figure(go.Bar(
        x=list(met_counts.keys()), y=list(met_counts.values()),
        marker=dict(color=['#ef4444', '#f97316', '#eab308', '#22c55e', '#3b82f6', '#a855f7'][:len(met_counts)]),
        text=list(met_counts.values()), textposition='outside',
    ))
    fig.update_layout(
        title=dict(text="Metastasis Site Distribution", font=dict(size=14)),
        xaxis_title="Site", yaxis_title="Number of Patients",
        height=350, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
    )
    return fig


def build_ca19_9_chart(patients):
    """Plotly chart of CA 19-9 values across patients."""
    pts = []
    vals = []
    for p in patients.values():
        if p["ca19_9_values"]:
            pts.append(f"P{p['id']:03d}")
            vals.append(max(p["ca19_9_values"]))

    if not pts:
        return None

    colors = ['#ef4444' if v > 1000 else '#f97316' if v > 100 else '#22c55e' for v in vals]

    fig = go.Figure(go.Bar(
        x=pts, y=vals,
        marker=dict(color=colors),
        text=[f"{v:,}" for v in vals], textposition='outside',
    ))
    fig.update_layout(
        title=dict(text="Peak CA 19-9 Levels (U/mL) | Normal <36 U/mL", font=dict(size=14)),
        xaxis_title="Patient", yaxis_title="CA 19-9 (U/mL)", yaxis_type="log",
        height=350, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
    )
    fig.add_hline(y=36, line_dash="dash", line_color="#94a3b8", annotation_text="Normal (<36)")
    return fig


def build_demographics_chart(patients):
    """Plotly chart of age and sex distribution."""
    ages = [p["age"] for p in patients.values() if p["age"]]
    sexes = [p["sex"] for p in patients.values() if p["sex"]]

    fig = go.Figure()
    if ages:
        fig.add_trace(go.Histogram(
            x=ages, nbinsx=8,
            marker=dict(color="#3b82f6", line=dict(color="white", width=1)),
            name="Age Distribution",
        ))
    fig.update_layout(
        title=dict(text=f"Age Distribution (N={len(ages)}, Mean={np.mean(ages):.0f} yrs)" if ages else "Age Distribution", font=dict(size=14)),
        xaxis_title="Age (years)", yaxis_title="Count",
        height=300, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white", bargap=0.1,
    )
    return fig


def build_kg_summary_chart(kg_data):
    """Plotly chart showing KG composition by node type."""
    type_counts = Counter()
    for node in kg_data["nodes"].values():
        ntype = node.get("type", "Unknown")
        # Legacy groupings for backwards compatibility with the TTL-only KG
        if ntype in ("PancreaticHead", "PancreaticBody", "PancreaticTail", "Pancreas"):
            ntype = "Organ"
        elif ntype in ("Liver", "Lung", "LymphNode"):
            ntype = "MetastasisSite"
        elif ntype in ("Gemcitabine", "Abraxane", "FOLFIRINOX", "Oxaliplatin"):
            ntype = "Treatment"
        type_counts[ntype] += 1

    if not type_counts:
        return None

    colors_map = {
        "Patient": "#3b82f6", "CTScan": "#06b6d4", "Tumor": "#ef4444",
        "Organ": "#22c55e", "Metastasis": "#f97316", "MetastasisSite": "#fb923c",
        "Treatment": "#a855f7", "Outcome": "#14b8a6",
        "ImagingCase": "#0ea5e9", "OntologyTerm": "#eab308", "Unknown": "#94a3b8",
    }

    fig = go.Figure(go.Bar(
        x=list(type_counts.keys()), y=list(type_counts.values()),
        marker=dict(color=[colors_map.get(k, "#94a3b8") for k in type_counts.keys()]),
        text=list(type_counts.values()), textposition='outside',
    ))
    fig.update_layout(
        title=dict(text=f"Knowledge Graph Composition ({sum(type_counts.values())} nodes, {len(kg_data['edges'])} edges)", font=dict(size=14)),
        xaxis_title="Entity Type", yaxis_title="Count",
        height=350, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
    )
    return fig


# ============================================================================
# QUERY ENGINE
# ============================================================================

def execute_query(query_type, patients, kg_data, custom_text=""):
    """Execute a clinical query and return results with evidence."""
    results = []

    if query_type == "Patients with liver metastases":
        for pid, p in patients.items():
            if "Liver" in p["metastasis_sites"]:
                evidence = extract_evidence(p["raw_text"], ["liver met", "hepatic met", "liver lesion", "hepatic lesion"])
                results.append({"patient": p, "evidence": evidence, "match": "Liver Metastasis"})

    elif query_type == "Patients with lymph node involvement":
        for pid, p in patients.items():
            if "Lymph Nodes" in p["metastasis_sites"]:
                evidence = extract_evidence(p["raw_text"], ["lymph node", "lymphadenopathy", "nodes were positive"])
                results.append({"patient": p, "evidence": evidence, "match": "Lymph Node Involvement"})

    elif query_type == "Patients on FOLFIRINOX":
        for pid, p in patients.items():
            if "FOLFIRINOX" in p["treatments"]:
                evidence = extract_evidence(p["raw_text"], ["FOLFIRINOX", "folfirinox"])
                results.append({"patient": p, "evidence": evidence, "match": "FOLFIRINOX"})

    elif query_type == "Patients on Gemcitabine + Abraxane":
        for pid, p in patients.items():
            if "Gemcitabine" in p["treatments"] and "Abraxane (nab-paclitaxel)" in p["treatments"]:
                evidence = extract_evidence(p["raw_text"], ["Gemcitabine", "Abraxane", "nab-paclitaxel", "Gem/Abrax"])
                results.append({"patient": p, "evidence": evidence, "match": "Gemcitabine + Abraxane"})

    elif query_type == "Tumors in pancreatic head":
        for pid, p in patients.items():
            if "Pancreatic Head" in p["tumor_locations"]:
                evidence = extract_evidence(p["raw_text"], ["pancreatic head", "head of the pancreas"])
                results.append({"patient": p, "evidence": evidence, "match": "Pancreatic Head"})

    elif query_type == "Tumors in pancreatic tail":
        for pid, p in patients.items():
            if "Pancreatic Tail" in p["tumor_locations"]:
                evidence = extract_evidence(p["raw_text"], ["pancreatic tail", "tail of the pancreas", "distal pancreas"])
                results.append({"patient": p, "evidence": evidence, "match": "Pancreatic Tail"})

    elif query_type == "Patients with CA 19-9 > 1000":
        for pid, p in patients.items():
            if any(v > 1000 for v in p["ca19_9_values"]):
                peak = max(p["ca19_9_values"])
                evidence = extract_evidence(p["raw_text"], ["CA 19-9", "Cancer Antigen 19-9"])
                results.append({"patient": p, "evidence": evidence, "match": f"CA 19-9: {peak:,} U/mL"})

    elif query_type == "Patients with genetic/molecular findings":
        for pid, p in patients.items():
            if p["genetic_findings"]:
                evidence = extract_evidence(p["raw_text"], p["genetic_findings"] + ["mutation", "KRAS", "BRCA", "molecular", "germline"])
                results.append({"patient": p, "evidence": evidence, "match": ", ".join(p["genetic_findings"])})

    elif query_type == "Locally advanced / unresectable cases":
        for pid, p in patients.items():
            if p["resectability"] and "Advanced" in p["resectability"]:
                evidence = extract_evidence(p["raw_text"], ["locally advanced", "unresectable"])
                results.append({"patient": p, "evidence": evidence, "match": p["resectability"]})

    elif query_type == "Metastatic disease at presentation":
        for pid, p in patients.items():
            if p["resectability"] == "Metastatic" or (p["stage"] and "IV" in p["stage"]):
                evidence = extract_evidence(p["raw_text"], ["metastatic", "Stage IV", "metastasized"])
                results.append({"patient": p, "evidence": evidence, "match": p["stage"] or "Metastatic"})

    elif query_type == "Patients with vascular involvement":
        for pid, p in patients.items():
            if p["vascular_involvement"]:
                evidence = extract_evidence(p["raw_text"], p["vascular_involvement"] + ["encasement", "invasion", "vascular"])
                results.append({"patient": p, "evidence": evidence, "match": ", ".join(p["vascular_involvement"])})

    elif query_type == "Family history of pancreatic cancer":
        for pid, p in patients.items():
            if any("pancreatic" in fh.lower() for fh in p["family_history"]):
                evidence = extract_evidence(p["raw_text"], ["pancreatic cancer", "family history"])
                results.append({"patient": p, "evidence": evidence, "match": "Family Hx: Pancreatic Cancer"})

    elif query_type == "Free text search" and custom_text:
        terms = custom_text.lower().split()
        for pid, p in patients.items():
            if all(term in p["raw_text"].lower() for term in terms):
                evidence = extract_evidence(p["raw_text"], terms)
                results.append({"patient": p, "evidence": evidence, "match": f"Contains: {custom_text}"})

    return results


def extract_evidence(text, keywords):
    """Extract relevant text excerpts containing the keywords."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    evidence_parts = []
    kw_lower = [k.lower() for k in keywords]

    for sent in sentences:
        if any(kw in sent.lower() for kw in kw_lower):
            clean = re.sub(r'\s+', ' ', sent).strip()
            if len(clean) > 20 and clean not in evidence_parts:
                evidence_parts.append(clean[:300])
            if len(evidence_parts) >= 3:
                break

    return " [...] ".join(evidence_parts) if evidence_parts else "No direct textual evidence extracted."


# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="platform-header">
    <div>
        <h1>PDAC Multi-Modal Knowledge Graph Platform</h1>
        <p>Visual KG (CT Scan) &middot; Textual KG (CORAL Clinical Notes) &middot; Multi-Modal KG (Integrated)</p>
    </div>
    <div class="platform-badge">MICCAI Research</div>
</div>
""", unsafe_allow_html=True)


# ============================================================================
# LOAD ALL DATA ONCE (cached)
# ============================================================================
@st.cache_data(show_spinner=False)
def _load_all():
    patients = load_all_patient_notes()
    kg_data = parse_ttl_knowledge_graph()
    schema = parse_owl_schema()
    return patients, kg_data, schema

patients, kg_data, schema = _load_all()


# ============================================================================
# FLARE22 — SHARED HELPERS
# ============================================================================
# FLARE22 patient-level volumes ship inside the FLARE24 Task2 (LaptopSeg)
# download because that release redistributes FLARE22 unchanged — the files are
# named FLARE22_Tr_*/FLARETs_*. mmkg_cache/flare22_index.json (built by
# build_flare22_index.py) carries the real FLARE22 identity and points each
# case at its already-meshed cache dir. These helpers are module-level so the
# FLARE22 module AND the OAKG retrieval panel render the same 3D from one path.

FLARE22_INDEX_PATH = os.path.join(BASE_DIR, "mmkg_cache", "flare22_index.json")


@st.cache_data(show_spinner=False)
def load_flare22_index():
    """Load the FLARE22 cohort index. Returns None if it has not been built."""
    if not os.path.exists(FLARE22_INDEX_PATH):
        return None
    with open(FLARE22_INDEX_PATH, encoding="utf-8") as f:
        return json.load(f)


def flare22_resolve(case_ref, index=None):
    """Resolve any FLARE22 reference to its case row.

    Accepts the canonical id (FLARE22_Val_0013) or the raw source id used in
    UD's OAKG delivery (FLARETs_0013) — the two name the same patient.
    """
    index = index if index is not None else load_flare22_index()
    if not index:
        return None
    for c in index.get("cases", []):
        if case_ref in (c.get("case_id"), c.get("source_id")):
            return c
    return None


def flare22_default_opacity(label_id):
    """Liver semi-transparent so the inner organs stay visible."""
    return 0.30 if int(label_id) == 1 else 0.85


def flare22_fmt_spacing(voxel_sizes):
    """Voxel spacing as readable mm, e.g. [0.742, 0.742, 2.5].

    NIfTI zooms carry float32 noise (0.7421879768371582), which is unreadable
    in a header strip; 3 decimals is well below sub-voxel relevance.
    """
    if not voxel_sizes:
        return "—"
    return "[" + ", ".join(f"{float(v):g}" for v in
                           (round(float(z), 3) for z in voxel_sizes)) + "]"


def render_flare22_case(case_row, key_prefix, three_h=520, slice_h=380,
                        show_slices=True, controls=True, slices_default=True,
                        cache_root="mmkg_cache"):
    """Render one FLARE22 case: interactive 3D organ surfaces + CT/mask slices.

    Reads the decoded mesh/volume cache the case was preprocessed into. Returns
    the case metadata dict, or None when the cache is missing.

    `cache_root` selects which cache tree `case_row["cache_dir"]` is resolved
    against — it defaults to the main `mmkg_cache`, and the UD delivery tabs
    point it at their own tree (e.g. `mmkg_cache_ud5`). Any cache written with
    the standard metadata/meshes/volume contract renders here unchanged.

    The slice viewer is gated behind a checkbox because volume.json is ~43 MB
    per case (256^3 CT + label, base64) versus ~5-10 MB for the meshes. The
    AAAI tab shows two cases at once, so rendering both slice volumes eagerly
    inlines >100 MB into the page and visibly stalls a live demo. A checkbox
    (not st.expander — expander bodies still execute and ship to the browser)
    is what actually defers that cost until asked for.
    """
    if not case_row or not case_row.get("cache_dir"):
        st.error("No 3D cache linked for this case — run `python build_flare22_index.py`.")
        return None
    cdir = os.path.join(BASE_DIR, cache_root, case_row["cache_dir"])
    mp = os.path.join(cdir, "metadata.json")
    xp = os.path.join(cdir, "meshes.json")
    vp = os.path.join(cdir, "volume.json")
    if not (os.path.exists(mp) and os.path.exists(xp)):
        st.error(f"Cache incomplete at `{cdir}`.")
        return None

    with open(mp) as f:
        meta = json.load(f)
    with open(xp) as f:
        mesh_blob = json.load(f)

    label_cfg = meta.get("label_config", {})
    meshes = {}
    for lid, mm in mesh_blob.items():
        meshes[lid] = {
            "verts":   np.frombuffer(base64.b64decode(mm["verts_b64"]),   dtype=np.float32).reshape(-1, 3),
            "faces":   np.frombuffer(base64.b64decode(mm["faces_b64"]),   dtype=np.int32).reshape(-1, 3),
            "normals": np.frombuffer(base64.b64decode(mm["normals_b64"]), dtype=np.float32).reshape(-1, 3),
            "n_verts": mm["n_verts"], "n_faces": mm["n_faces"],
        }
    label_map = {lid: {"name": cfg["name"], "rgb": cfg["rgb"]}
                 for lid, cfg in label_cfg.items()}

    if controls and meshes:
        lids = sorted(meshes.keys(), key=lambda x: int(x))
        b1, b2 = st.columns([1, 1])
        with b1:
            if st.button("All organs visible", key=f"{key_prefix}_allon"):
                for l in lids:
                    st.session_state[f"{key_prefix}_v_{l}"] = True
        with b2:
            if st.button("Reset opacity", key=f"{key_prefix}_reset"):
                for l in lids:
                    st.session_state[f"{key_prefix}_o_{l}"] = flare22_default_opacity(l)
        ncol = min(len(lids), 4)
        cols = st.columns(ncol)
        opacity, visible = {}, {}
        for i, lid in enumerate(lids):
            nm = label_map.get(lid, {}).get("name", f"Label {lid}")
            with cols[i % ncol]:
                visible[lid] = st.checkbox(nm, value=True, key=f"{key_prefix}_v_{lid}")
                opacity[lid] = st.slider(
                    f"{nm} opacity", 0.05, 1.0, flare22_default_opacity(lid), 0.05,
                    key=f"{key_prefix}_o_{lid}", label_visibility="collapsed",
                )
        shown = {lid: m for lid, m in meshes.items() if visible.get(lid, True)}
    else:
        opacity = {lid: flare22_default_opacity(lid) for lid in meshes}
        shown = meshes

    if not shown:
        st.info("All structures hidden — enable at least one above.")
    else:
        components.html(
            build_threejs_viewer(shown, label_map, opacity,
                                 bg_color="0a0e1a", height=three_h),
            height=three_h + 20, scrolling=False,
        )
    if show_slices and os.path.exists(vp):
        _mb = os.path.getsize(vp) / (1024 * 1024)
        if st.checkbox(f"Show CT slices with organ-mask overlay  (~{_mb:.0f} MB)",
                       value=slices_default, key=f"{key_prefix}_slices"):
            with open(vp) as f:
                vol = json.load(f)
            components.html(build_slice_viewer_html(vol, label_map, height=slice_h),
                            height=slice_h + 20, scrolling=False)
    return meta


def render_flare22_observation_scope(case_row, index):
    """The explicit OBSERVED / UNOBSERVED statement for a FLARE22 case.

    Stating tumor status as UNOBSERVED (rather than silently omitting it, or
    worse, implying absence) is the whole point: FLARE22 carries no tumor
    class, so a negative tumor claim from this dataset would be unfounded.
    """
    reason = index.get("unobserved_reason", "FLARE22 does not provide tumor annotations.")
    labels_present = set(case_row.get("labels_present", []))
    has_pancreas = 4 in labels_present

    pan_status = "OBSERVED" if has_pancreas else "NOT LABELLED IN CASE"
    pan_color = "#22c55e" if has_pancreas else "#94a3b8"
    rows = [
        ("Pancreas anatomy",         pan_status,   pan_color),
        ("Pancreatic morphology",    pan_status,   pan_color),
        ("Pancreatic tumor status",  "UNOBSERVED", "#f59e0b"),
    ]
    body = "".join(
        f"<div style='display:flex;justify-content:space-between;padding:5px 0;"
        f"border-bottom:1px solid rgba(148,163,184,0.18);'>"
        f"<span style='color:#cbd5e1;'>{n}</span>"
        f"<b style='color:{c};font-family:monospace;'>{s}</b></div>"
        for n, s, c in rows)
    st.markdown(f"""
    <div class="kg-panel" style="border-left:4px solid #f59e0b;">
        <h4 style="margin-top:0;">Observation scope — {case_row['case_id']}</h4>
        {body}
        <p style="margin-top:10px;color:#fbbf24;"><b>Reason:</b> {reason}</p>
        <p style="margin:4px 0 0;color:#94a3b8;font-size:0.85em;">
           UNOBSERVED means the dataset does not annotate this finding at all.
           It must not be read as ABSENT — no tumor claim, positive or negative,
           can be made from FLARE22.</p>
    </div>
    """, unsafe_allow_html=True)


def render_flare22_measurements(case_row, organs=None):
    """Per-organ measurement table (volume, max diameter, extent, centroid)."""
    stats = case_row.get("stats", {})
    if not stats:
        st.info("No measurements cached for this case.")
        return
    rows = []
    for lid_str, s in sorted(stats.items(), key=lambda x: int(x[0])):
        if organs and int(lid_str) not in organs:
            continue
        rows.append({
            "ID": int(lid_str),
            "Organ": s.get("name"),
            "Volume (cm³)": s.get("volume_cm3"),
            "Max diameter (mm)": s.get("max_diameter_mm"),
            "Extent X×Y×Z (mm)": " × ".join(str(e) for e in s.get("extent_mm", [])),
            "Centroid (mm)": s.get("centroid_mm"),
        })
    if rows:
        st.dataframe(rows, width='stretch', hide_index=True)


# ============================================================================
# MODULE NAVIGATION — LAZY SELECTOR (renders ONLY the active module)
# st.tabs renders every tab body eagerly on each run; with 10 heavy 3D tabs
# that meant a ~60s cold start. A segmented_control gates execution so only
# the selected module runs — cold start now paints a single tab.
# ============================================================================
_MOD_LABELS = {
    "vkg": "VKG: CT Scan Application",
    "tkg": "TKG: CORAL Application",
    "mmkg": "MMKG: Combined Application",
    "gioncotwin": "GI-OncoTwinBench (MMKG App)",
    # UD's 2026-08-03 handoff: three datasets (FLARE22 dropped), direct-triple KG.
    # Kept BESIDE gioncotwin rather than replacing it — the two read different
    # deliveries with incompatible KG schemas.
    "swog": "SWOG Imaging Twin (3 datasets)",
    # FLARE22 is the benchmark actually reported in OAKG, so it leads.
    # FLARE24 stays available but is explicitly marked as an external example.
    "flare22": "FLARE22: OAKG 3D (AAAI)",
    "flare24": "FLARE24: External Example",
    "semir": "SEMIR: GT ↔ Prediction",
    "4d": "4D: Temporal 3D",
    "try1": "Try 1/2: UD Deliveries",
    "cmh4d": "CMH 4D Airway",
    "difflab": "Diffusion Lab",
    "endo": "Airway Endoscopy 3D",
    "wholeairway": "Whole Airway (CT)",
    # Clinical-facing consolidation of the airway work for hospital demonstration.
    # Deliberately excludes the endoscopy SfM pipeline (`endo`) and the diffusion /
    # world-model bench (`difflab`) — those stay technical modules of their own.
    "airwaytwin": "Airway Digital Twin",
}
_active_module = st.segmented_control(
    "Module", list(_MOD_LABELS.keys()),
    format_func=lambda _k: _MOD_LABELS[_k],
    default="vkg", label_visibility="collapsed", key="active_module",
)
if _active_module is None:            # segmented_control returns None if fully deselected
    _active_module = "vkg"



# ============================================================================
# HELPER: build KG subgraph for a patient
# ============================================================================
# Shared categorical nodes that are connected to MANY patients. We include them
# (so the patient's drug/outcome/organ/etc. labels appear), but we never expand
# BACK OUT of them — that's what used to pull unrelated patients into a
# per-patient view.
_PATIENT_KG_TERMINAL_TYPES = {"Treatment", "Outcome", "MetastasisSite", "Organ", "OntologyTerm"}
# Relations considered "clutter" in a per-patient view
_PATIENT_KG_SKIP_RELATIONS = {"alignsTo", "tumorSizeSimilar"}

def _patient_kg_subgraph(kg_data, patient_id):
    """Subgraph centered on a single CORAL PDAC patient.

    Breadth-first from the patient node, at most 3 hops. Shared categorical
    nodes (Treatment/Outcome/MetastasisSite/Organ/OntologyTerm) are included
    but never expanded through, so other patients never enter the view.
    """
    patient_node = f"patient:pdac_{patient_id:03d}"
    nodes_map = kg_data.get("nodes", {})
    edges_list = kg_data.get("edges", [])
    if patient_node not in nodes_map:
        return {"nodes": {}, "edges": []}, set()

    include = {patient_node}
    frontier = {patient_node}
    for _ in range(3):
        next_frontier = set()
        for e in edges_list:
            if e.get("relation") in _PATIENT_KG_SKIP_RELATIONS:
                continue
            src, tgt = e.get("source"), e.get("target")
            if src in frontier and tgt not in include:
                next_frontier.add(tgt)
            elif tgt in frontier and src not in include:
                next_frontier.add(src)
        if not next_frontier:
            break
        include |= next_frontier
        # Only expand further from non-terminal types
        frontier = {n for n in next_frontier
                    if nodes_map.get(n, {}).get("type") not in _PATIENT_KG_TERMINAL_TYPES}

    return ({
        "nodes": {k: v for k, v in nodes_map.items() if k in include},
        "edges": [e for e in edges_list
                  if e["source"] in include and e["target"] in include
                  and e.get("relation") not in _PATIENT_KG_SKIP_RELATIONS],
    }, {patient_node})


# ============================================================================
# MODULE: GI-OncoTwinBench — MMKG Visualization & Query Application (advisor spec)
# LiTS · MSD Pancreas · FLARE22 (anatomy, tumor UNOBSERVED) · FLARE23 (11-subject
# tumor cohort). Implemented in gio_oncotwin_module.py; reuses this app's own
# renderers (render_flare22_case, build_kg_visualization) via a ctx dict so the
# 3D/slice/KG machinery is identical to the rest of the platform.
# ============================================================================
if _active_module == "gioncotwin":
    import gio_oncotwin_module as _gio
    _gio.render({
        "BASE_DIR": BASE_DIR,
        "render_flare22_case": render_flare22_case,
        "build_kg_visualization": build_kg_visualization,
    })


# ============================================================================
# MODULE: SWOG Imaging Twin — LiTS + MSD Pancreas + FLARE23 (FLARE22 dropped)
# Built on coworker UD's 2026-08-03 handoff, whose KG uses direct-triple
# categoricals instead of observation nodes. Implemented in swog_module.py; same
# ctx contract as gioncotwin so the 3D/CT/graph renderers are shared.
# ============================================================================
if _active_module == "airwaytwin":
    import airway_twin_module as _atw
    _atw.render({"BASE_DIR": BASE_DIR})
    st.stop()


if _active_module == "swog":
    import swog_module as _swog
    _swog.render({
        "BASE_DIR": BASE_DIR,
        "render_flare22_case": render_flare22_case,
        "build_kg_visualization": build_kg_visualization,
    })


# ============================================================================
# MODULE 1: VKG - CT Scan Application
# ============================================================================
if _active_module == "vkg":
    st.markdown("""
    <div class="section-hdr">
        <div><span class="pt-tag tag-vkg" style="font-size:0.8em;">VKG</span></div>
        <div><h3>Visual Knowledge Graph - CT Scan 3D Visualization</h3>
        <div class="sub">Interactive 3D reconstruction, volumetric analysis, and AJCC staging from NIfTI segmentation data</div></div>
    </div>""", unsafe_allow_html=True)

    # ── CASE LOADING CONTROLS (in main panel, not sidebar) ──────────────────
    with st.expander("Case Loading & Rendering Controls", expanded=("vkg_lbl_bytes" not in st.session_state)):
        # Dataset selector — Task07 Pancreas (NIfTI) or LiTs Liver (npy)
        vkg_dataset_kind = st.radio(
            "Dataset",
            ["Task07 Pancreas (NIfTI)", "LiTs Liver Tumor (npy)"],
            horizontal=True,
            key="vkg_dataset_kind",
        )

        vkg_selected_case = None
        vkg_can_load = False

        if vkg_dataset_kind.startswith("Task07"):
            vkg_c1, vkg_c2 = st.columns([2, 1])
            with vkg_c1:
                vkg_dataset_path = st.text_input(
                    "Dataset path",
                    value=os.path.join(BASE_DIR, "Task07_Pancreas"),
                    key="vkg_dataset_path_input",
                )
            vkg_images_dir = os.path.join(vkg_dataset_path, "imagesTr")
            vkg_labels_dir = os.path.join(vkg_dataset_path, "labelsTr")
            vkg_can_load = os.path.isdir(vkg_images_dir) and os.path.isdir(vkg_labels_dir)

            if vkg_can_load:
                vkg_image_files = sorted([f for f in os.listdir(vkg_images_dir) if f.endswith(".nii.gz")])
                with vkg_c2:
                    vkg_selected_case = st.selectbox(
                        "Case",
                        vkg_image_files,
                        format_func=lambda x: x.replace(".nii.gz", "").replace("pancreas_", "Case "),
                        key="vkg_case_select",
                    )
            else:
                st.warning("Dataset path not found. Check that imagesTr/ and labelsTr/ subdirectories exist.")
        elif vkg_dataset_kind.startswith("LiTs"):
            # LiTs npy dataset
            vkg_lc1, vkg_lc2 = st.columns([2, 1])
            with vkg_lc1:
                vkg_lits_root = st.text_input(
                    "LiTs path",
                    value=os.path.join(BASE_DIR, "LiTs"),
                    key="vkg_lits_path_input",
                )
            vkg_lits_ct_dir = os.path.join(vkg_lits_root, "ct")
            vkg_lits_seg_dir = os.path.join(vkg_lits_root, "seg")
            vkg_can_load = os.path.isdir(vkg_lits_ct_dir) and os.path.isdir(vkg_lits_seg_dir)
            if vkg_can_load:
                _vols = sorted(
                    [f for f in os.listdir(vkg_lits_ct_dir) if f.endswith(".npy")],
                    key=lambda n: int(n.replace("volume-", "").replace(".npy", ""))
                )
                with vkg_lc2:
                    vkg_selected_case = st.selectbox(
                        "Case",
                        _vols,
                        format_func=lambda x: "LiTs " + x.replace("volume-", "Vol-").replace(".npy", ""),
                        key="vkg_lits_case_select",
                    )
            else:
                st.warning("LiTs ct/ and seg/ subdirectories not found. Run `python -c \"import zipfile; [zipfile.ZipFile(f'LiTs/{n}.zip').extractall('LiTs') for n in ('ct','seg')]\"` to extract.")
        else:
            # Flare23 multi-organ NIfTI dataset (per-patient 3D volumes)
            # Images: Flare23/FLARE23_XXXX_0000.nii.gz
            # Labels: Flare23/lables/FLARE23_XXXX.nii.gz
            vkg_fc1, vkg_fc2 = st.columns([2, 1])
            with vkg_fc1:
                vkg_flare_root = st.text_input(
                    "Flare23 path",
                    value=os.path.join(BASE_DIR, "Flare23"),
                    key="vkg_flare_path_input",
                )
            vkg_flare_labels_dir = os.path.join(vkg_flare_root, "lables")
            vkg_can_load = os.path.isdir(vkg_flare_root) and os.path.isdir(vkg_flare_labels_dir)
            if vkg_can_load:
                _flare_imgs = sorted(
                    [f for f in os.listdir(vkg_flare_root)
                     if f.endswith(".nii.gz") and f.startswith("FLARE23")]
                )
                if not _flare_imgs:
                    vkg_can_load = False
                    st.warning(f"No FLARE23_*.nii.gz files found in {vkg_flare_root}")
                else:
                    with vkg_fc2:
                        vkg_selected_case = st.selectbox(
                            "Case",
                            _flare_imgs,
                            format_func=lambda x: x.replace("_0000.nii.gz", "").replace("FLARE23_", "FLARE23 Case "),
                            key="vkg_flare_case_select",
                        )
            else:
                st.warning(f"Flare23 directory or lables/ subfolder not found at {vkg_flare_root}")

        vkg_load_ct = st.checkbox(
            "Load CT volume (for slice viewer)",
            value=False,
            key="vkg_load_ct",
            help="Adds axial/coronal/sagittal slice views but transfers ~40 MB per case. Leave off to load only the 3D mesh + measurements (~2–5 MB).",
        )

        vkg_rc1, vkg_rc2, vkg_rc3 = st.columns(3)
        with vkg_rc1:
            vkg_label_preset = st.selectbox(
                "Label mapping",
                ["Auto-detect", "Task07 Pancreas", "LiTs Liver"],
                key="vkg_label_preset",
            )
        with vkg_rc2:
            vkg_smooth_iter = st.slider("Smoothing iterations", 0, 100, 50, 10, key="vkg_smooth")
        with vkg_rc3:
            vkg_decimate_pct = st.slider("Mesh reduction %", 0, 90, 60, 10, key="vkg_decimate")

        if vkg_can_load and vkg_selected_case:
            if st.button("Load Case", type="primary", key="vkg_load_btn"):
                if vkg_dataset_kind.startswith("Task07"):
                    vkg_lbl_path = os.path.join(vkg_labels_dir, vkg_selected_case)
                    vkg_ct_path = os.path.join(vkg_images_dir, vkg_selected_case)
                    if os.path.exists(vkg_lbl_path):
                        with open(vkg_lbl_path, "rb") as f:
                            st.session_state["vkg_lbl_bytes"] = f.read()
                        if vkg_load_ct and os.path.exists(vkg_ct_path):
                            with open(vkg_ct_path, "rb") as f:
                                st.session_state["vkg_ct_bytes"] = f.read()
                        else:
                            st.session_state.pop("vkg_ct_bytes", None)
                        st.session_state["vkg_case_name"] = vkg_selected_case
                        st.session_state["vkg_loaded_kind"] = "task07"
                        for k in ["vkg_meshes", "vkg_stats", "vkg_threejs_html", "vkg_plotly_fig", "vkg_slice_html"]:
                            st.session_state.pop(k, None)
                        st.rerun()
                    else:
                        st.error(f"Label file not found: {vkg_lbl_path}")
                elif vkg_dataset_kind.startswith("LiTs"):
                    # LiTs: ct file is volume-N.npy, seg is segmentation-N.npy
                    _idx_str = vkg_selected_case.replace("volume-", "").replace(".npy", "")
                    _seg_name = f"segmentation-{_idx_str}.npy"
                    vkg_lits_lbl = os.path.join(vkg_lits_seg_dir, _seg_name)
                    vkg_lits_ct = os.path.join(vkg_lits_ct_dir, vkg_selected_case)
                    if os.path.exists(vkg_lits_lbl):
                        with open(vkg_lits_lbl, "rb") as f:
                            st.session_state["vkg_lbl_bytes"] = f.read()
                        if vkg_load_ct and os.path.exists(vkg_lits_ct):
                            with open(vkg_lits_ct, "rb") as f:
                                st.session_state["vkg_ct_bytes"] = f.read()
                        else:
                            st.session_state.pop("vkg_ct_bytes", None)
                        st.session_state["vkg_case_name"] = vkg_selected_case
                        st.session_state["vkg_loaded_kind"] = "lits"
                        # Clear any leftover Flare23 path keys
                        for k in ["vkg_lbl_path", "vkg_ct_path"]:
                            st.session_state.pop(k, None)
                        for k in ["vkg_meshes", "vkg_stats", "vkg_threejs_html", "vkg_plotly_fig", "vkg_slice_html"]:
                            st.session_state.pop(k, None)
                        st.rerun()
                    else:
                        st.error(f"Segmentation file not found: {vkg_lits_lbl}")
                else:
                    # Flare23 NIfTI: images are FLARE23_XXXX_0000.nii.gz,
                    # labels are lables/FLARE23_XXXX.nii.gz (note folder typo).
                    _case_stem = vkg_selected_case.replace("_0000.nii.gz", "")
                    _lbl_name = f"{_case_stem}.nii.gz"
                    vkg_flare_lbl = os.path.join(vkg_flare_labels_dir, _lbl_name)
                    vkg_flare_img = os.path.join(vkg_flare_root, vkg_selected_case)
                    if os.path.exists(vkg_flare_lbl):
                        with open(vkg_flare_lbl, "rb") as f:
                            st.session_state["vkg_lbl_bytes"] = f.read()
                        if vkg_load_ct and os.path.exists(vkg_flare_img):
                            with open(vkg_flare_img, "rb") as f:
                                st.session_state["vkg_ct_bytes"] = f.read()
                        else:
                            st.session_state.pop("vkg_ct_bytes", None)
                        st.session_state["vkg_case_name"] = vkg_selected_case
                        # Use "task07" kind so the standard NIfTI loader runs;
                        # auto-detect will pick FLARE label map since max_label > 2.
                        st.session_state["vkg_loaded_kind"] = "task07"
                        for k in ["vkg_lbl_path", "vkg_ct_path"]:
                            st.session_state.pop(k, None)
                        for k in ["vkg_meshes", "vkg_stats", "vkg_threejs_html", "vkg_plotly_fig", "vkg_slice_html"]:
                            st.session_state.pop(k, None)
                        st.rerun()
                    else:
                        st.error(f"Label file not found: {vkg_flare_lbl}")

    # ── NO CASE LOADED: show preview ────────────────────────────────────────
    if "vkg_lbl_bytes" not in st.session_state:
        st.markdown("""
        <div class="info-box">
            <h4>Getting Started</h4>
            <p>Expand the <b>Case Loading &amp; Rendering Controls</b> panel above, select a case, and click <b>Load Case</b>.<br><br>
            The platform generates: interactive 3D surface models, multi-planar slice views (Axial/Coronal/Sagittal),
            volumetric measurements, automated AJCC T-staging, and export tools.</p>
        </div>
        """, unsafe_allow_html=True)
        vkg_prev_cols = st.columns(3)
        for _i, _cd in enumerate(["Case-2", "Case-5", "Case-8"]):
            _cp = os.path.join(BASE_DIR, _cd)
            if os.path.isdir(_cp):
                _imgs = sorted([f for f in os.listdir(_cp) if f.endswith(".png")])
                if _imgs:
                    with vkg_prev_cols[_i]:
                        with open(os.path.join(_cp, _imgs[0]), "rb") as _f:
                            st.image(_f.read(), caption=f"Pancreas Task07: {_cd}", use_column_width=True)

        # ── Additional cohort: LiTs (Liver Tumor Segmentation) ──────────────
        _LITS_PREV_DIR = os.path.join(BASE_DIR, "LiTs", "cases")
        _LITS_INDEX_PATH = os.path.join(BASE_DIR, "mmkg_cache", "lits_index.json")
        _lits_meta = None
        if os.path.exists(_LITS_INDEX_PATH):
            try:
                with open(_LITS_INDEX_PATH, "r") as _lf:
                    _lits_meta = json.load(_lf)
            except Exception:
                _lits_meta = None

        if os.path.isdir(_LITS_PREV_DIR) and _lits_meta:
            st.markdown("""<div style="margin-top:18px;padding:10px 14px;background:#fef2f2;border:1px solid #fecaca;border-left:3px solid #dc2626;border-radius:8px;">
                <b style="color:#991b1b;">Additional Cohort &mdash; LiTs (Liver Tumor Segmentation)</b>
                <span style="color:#7f1d1d;font-size:0.82em;">131 abdominal CT volumes with liver + liver-tumor segmentations &mdash; provides liver-metastasis imaging context for PDAC patients.</span>
            </div>""", unsafe_allow_html=True)
            _lits_cols = st.columns(3)
            for _li, _lc in enumerate(_lits_meta.get("selected", [])[:3]):
                _cid = _lc["case_id"]
                _snap = os.path.join(_LITS_PREV_DIR, _cid, "snap_ax.png")
                if os.path.exists(_snap):
                    with _lits_cols[_li]:
                        with open(_snap, "rb") as _f:
                            st.image(_f.read(),
                                     caption=f"LiTs {_cid} | Liver {_lc['liver_cm3']} cm³ | Tumor {_lc['tumor_cm3']} cm³ ({_lc['tumor_max_diameter_mm']} mm)",
                                     use_column_width=True)

    else:
        # ── CASE IS LOADED ───────────────────────────────────────────────────
        vkg_case_name = st.session_state.get("vkg_case_name", "unknown")
        vkg_loaded_kind = st.session_state.get("vkg_loaded_kind", "task07")

        # Load segmentation + CT — branch on dataset kind (NIfTI vs LiTs npy vs Flare23 path-mmap)
        if vkg_loaded_kind == "flare23":
            vkg_lbl_data, vkg_lbl_voxel = load_flare23_volume(
                st.session_state["vkg_lbl_path"], is_label=True
            )
            vkg_ct_data = None
            if "vkg_ct_path" in st.session_state:
                vkg_ct_data, _ = load_flare23_volume(
                    st.session_state["vkg_ct_path"], is_label=False
                )
        elif vkg_loaded_kind == "lits":
            vkg_lbl_data, vkg_lbl_voxel = load_npy_volume(
                st.session_state["vkg_lbl_bytes"], vkg_case_name, is_label=True
            )
            vkg_ct_data = None
            if "vkg_ct_bytes" in st.session_state:
                vkg_ct_data, _ = load_npy_volume(
                    st.session_state["vkg_ct_bytes"], vkg_case_name, is_label=False
                )
        else:
            vkg_lbl_data, vkg_lbl_voxel = load_nifti(st.session_state["vkg_lbl_bytes"], vkg_case_name)
            vkg_ct_data = None
            if "vkg_ct_bytes" in st.session_state:
                vkg_ct_data, _ = load_nifti(st.session_state["vkg_ct_bytes"], vkg_case_name)
        vkg_lbl_data = np.round(vkg_lbl_data).astype(np.int16)

        # Resolve label map
        vkg_unique_labels = sorted(np.unique(vkg_lbl_data).astype(int).tolist())
        vkg_max_label = max(vkg_unique_labels) if vkg_unique_labels else 0

        # Use the label_preset selected in the controls expander above
        _lp = st.session_state.get("vkg_label_preset", "Auto-detect")
        if _lp == "Auto-detect":
            if vkg_loaded_kind == "flare23":
                vkg_active_map = dict(LABEL_CONFIG["flare23"])
                # Per-class color & name override (so each loaded class is distinct)
                _cls_idx = int(vkg_case_name.replace("class_", "").replace("_images.npy", "")) if "class_" in vkg_case_name else 0
                _flare_palette = [
                    [180,90,90], [70,180,230], [230,175,45], [120,200,80], [230,80,160],
                    [255,140,0], [140,80,200], [80,200,180], [255,200,80], [200,60,60],
                    [60,180,60], [200,120,255], [80,140,255], [255,80,140], [180,180,80],
                ]
                _rgb = _flare_palette[_cls_idx % len(_flare_palette)]
                vkg_active_map[1] = dict(vkg_active_map[1])
                vkg_active_map[1]["name"] = FLARE23_CLASS_NAMES.get(_cls_idx, f"Class {_cls_idx}")
                vkg_active_map[1]["rgb"] = _rgb
                vkg_active_map[1]["hex"] = f"#{_rgb[0]:02x}{_rgb[1]:02x}{_rgb[2]:02x}"
            elif vkg_loaded_kind == "lits":
                vkg_active_map = dict(LABEL_CONFIG["lits"])
            elif vkg_max_label <= 2:
                vkg_active_map = dict(LABEL_CONFIG["task07"])
            else:
                vkg_active_map = dict(LABEL_CONFIG["flare"])
        elif "Task07" in _lp:
            vkg_active_map = dict(LABEL_CONFIG["task07"])
        elif "LiTs" in _lp:
            vkg_active_map = dict(LABEL_CONFIG["lits"])
        elif "Flare23" in _lp or "FLARE23" in _lp:
            vkg_active_map = dict(LABEL_CONFIG["flare23"])
        else:
            vkg_active_map = dict(LABEL_CONFIG["flare"])

        _generic_colors = [[233,30,99],[156,39,176],[103,58,183],[63,81,181],
            [33,150,243],[0,188,212],[0,150,136],[76,175,80],[139,195,74],[255,152,0]]
        for _lid in vkg_unique_labels:
            if _lid not in vkg_active_map and _lid != 0:
                _ci = (_lid - 1) % len(_generic_colors)
                _rgb = _generic_colors[_ci]
                vkg_active_map[_lid] = {
                    "name": f"Structure {_lid}", "rgb": _rgb,
                    "hex": f"#{_rgb[0]:02x}{_rgb[1]:02x}{_rgb[2]:02x}",
                    "description": "", "show": True,
                }

        # Structure toggles + opacity in main panel (columns)
        st.markdown("**Structures &amp; Opacity**")
        vkg_selected_labels = []
        vkg_opacity_map = {}
        _struct_lids = [l for l in vkg_unique_labels if l != 0 and l in vkg_active_map]
        if _struct_lids:
            _n_cols = min(len(_struct_lids), 4)
            _struct_cols = st.columns(_n_cols)
            for _idx, _lid in enumerate(_struct_lids):
                _cfg = vkg_active_map[_lid]
                with _struct_cols[_idx % _n_cols]:
                    _checked = st.checkbox(_cfg["name"], value=True, key=f"vkg_v_{_lid}")
                    if _checked:
                        vkg_selected_labels.append(_lid)
                    vkg_opacity_map[_lid] = st.slider(
                        "Opacity", 0.1, 1.0, 0.85, 0.05,
                        key=f"vkg_o_{_lid}", label_visibility="collapsed"
                    )

        # Precompute
        with st.spinner("Computing 3D surfaces and measurements..."):
            _vkg_smooth = st.session_state.get("vkg_smooth", 50)
            _vkg_decimate = st.session_state.get("vkg_decimate", 60)
            vkg_stats = compute_label_stats(vkg_lbl_data, vkg_lbl_voxel, vkg_active_map)
            vkg_meshes = extract_meshes_vtk(
                vkg_lbl_data, vkg_lbl_voxel, vkg_active_map, vkg_selected_labels,
                smooth_iter=_vkg_smooth, decimate_ratio=_vkg_decimate / 100.0,
            )
            vkg_threejs_html = build_threejs_viewer(vkg_meshes, vkg_active_map, vkg_opacity_map) if vkg_meshes else None
            vkg_plotly_fig = build_plotly_3d(vkg_meshes, vkg_active_map, vkg_opacity_map) if vkg_meshes else None
            vkg_slice_html = None
            if vkg_ct_data is not None:
                _vol_data = prepare_volume_data(vkg_ct_data, vkg_lbl_data, voxel_sizes=vkg_lbl_voxel)
                vkg_slice_html = build_slice_viewer_html(_vol_data, vkg_active_map, height=420)

        # Case info bar
        vkg_phys = [round(vkg_lbl_data.shape[i] * vkg_lbl_voxel[i], 1) for i in range(3)]
        st.markdown(f"""
        <div class="case-bar" style="background:#f1f5f9;border:1px solid #e2e8f0;border-radius:8px;
            padding:10px 20px;margin-bottom:14px;display:flex;gap:28px;font-size:0.83em;">
            <span><span style="color:#64748b;font-weight:500;">Case </span>
                  <span style="color:#1e293b;font-weight:600;font-family:'SF Mono',monospace;">{vkg_case_name.replace('.nii.gz','')}</span></span>
            <span><span style="color:#64748b;font-weight:500;">Matrix </span>
                  <span style="color:#1e293b;font-weight:600;font-family:'SF Mono',monospace;">{vkg_lbl_data.shape[0]}&times;{vkg_lbl_data.shape[1]}&times;{vkg_lbl_data.shape[2]}</span></span>
            <span><span style="color:#64748b;font-weight:500;">Voxel </span>
                  <span style="color:#1e293b;font-weight:600;font-family:'SF Mono',monospace;">{vkg_lbl_voxel[0]:.2f}&times;{vkg_lbl_voxel[1]:.2f}&times;{vkg_lbl_voxel[2]:.2f} mm</span></span>
            <span><span style="color:#64748b;font-weight:500;">FOV </span>
                  <span style="color:#1e293b;font-weight:600;font-family:'SF Mono',monospace;">{vkg_phys[0]}&times;{vkg_phys[1]}&times;{vkg_phys[2]} mm</span></span>
        </div>
        """, unsafe_allow_html=True)

        # 5 sub-tabs
        vkg_t1, vkg_t2, vkg_t3, vkg_t4, vkg_t5 = st.tabs([
            "3D Slicer View", "3D Model Only", "3D Grid View", "Clinical Report", "Export",
        ])

        # ── Tab 1: 3D Slicer View ──────────────────────────────────────────
        with vkg_t1:
            if vkg_threejs_html:
                components.html(vkg_threejs_html, height=560, scrolling=False)
            else:
                st.warning("No meshes could be generated. Check label data and selected structures.")

            if vkg_slice_html:
                components.html(vkg_slice_html, height=440, scrolling=False)
            elif vkg_ct_data is None:
                st.info("Enable 'Load CT volume (for slice viewer)' in the controls panel above and reload to see Axial/Coronal/Sagittal views.")

            # Compact legend + measurements
            if vkg_selected_labels:
                _leg_cols = st.columns(min(len(vkg_selected_labels), 2))
                for _i, _lid in enumerate(vkg_selected_labels):
                    _cfg = vkg_active_map.get(_lid, {})
                    _rgb = _cfg.get("rgb", [128,128,128])
                    _is_tumor = any(t in _cfg.get("name","").lower() for t in ["tumor","cancer","lesion"])
                    with _leg_cols[_i % len(_leg_cols)]:
                        st.markdown(f"""
                        <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:14px;margin:6px 0;">
                            <div style="display:flex;align-items:flex-start;gap:10px;">
                                <div style="width:14px;height:14px;border-radius:3px;flex-shrink:0;margin-top:2px;background:rgb({_rgb[0]},{_rgb[1]},{_rgb[2]})"></div>
                                <div>
                                    <div style="color:#1e293b;font-weight:600;font-size:0.88em;">{_cfg.get('name','')}
                                        {'<span style="display:inline-block;background:#fee2e2;color:#dc2626;border:1px solid #fca5a5;padding:1px 8px;border-radius:10px;font-size:0.68em;font-weight:700;margin-left:6px;">TUMOR</span>' if _is_tumor else ''}</div>
                                    <div style="color:#64748b;font-size:0.76em;line-height:1.4;margin-top:2px;">{_cfg.get('description','')}</div>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            if vkg_stats:
                _card_html = '<div style="display:flex;gap:10px;margin:10px 0;flex-wrap:wrap;">'
                for _lid, _s in vkg_stats.items():
                    _card_html += (
                        f'<div style="background:white;border:1px solid #e2e8f0;border-radius:10px;padding:14px;flex:1;text-align:center;min-width:120px;">'
                        f'<div style="color:#1e40af;font-size:1.6em;font-weight:700;font-family:monospace;">{_s["volume_cm3"]}</div>'
                        f'<div style="color:#64748b;font-size:0.75em;margin-top:3px;">{_s["name"]} Vol (cm³)</div></div>'
                        f'<div style="background:white;border:1px solid #e2e8f0;border-radius:10px;padding:14px;flex:1;text-align:center;min-width:120px;">'
                        f'<div style="color:#1e40af;font-size:1.6em;font-weight:700;font-family:monospace;">{_s["max_diameter_mm"]}</div>'
                        f'<div style="color:#64748b;font-size:0.75em;margin-top:3px;">{_s["name"]} Max Dim (mm)</div></div>'
                    )
                _card_html += '</div>'
                st.markdown(_card_html, unsafe_allow_html=True)

        # ── Tab 2: 3D Model Only ───────────────────────────────────────────
        with vkg_t2:
            if vkg_threejs_html:
                components.html(vkg_threejs_html, height=700, scrolling=False)
            else:
                st.warning("No meshes could be generated.")

        # ── Tab 3: 3D Grid View (Plotly) ───────────────────────────────────
        with vkg_t3:
            if vkg_plotly_fig:
                st.plotly_chart(vkg_plotly_fig, use_container_width=True)
            else:
                st.warning("No meshes to display.")

        # ── Tab 4: Clinical Report ─────────────────────────────────────────
        with vkg_t4:
            _report_html = ""
            for _lid, _s in vkg_stats.items():
                _cfg = vkg_active_map.get(_lid, {})
                _rgb = _cfg.get("rgb", [128,128,128])
                _is_tumor = any(t in _cfg.get("name","").lower() for t in ["tumor","cancer","lesion"])
                _desc = _cfg.get("description", "")
                _voxels_fmt = f"{_s['voxels']:,}"
                _report_html += f"""
                <div class="rp-card" style="border-left:3px solid rgb({_rgb[0]},{_rgb[1]},{_rgb[2]});">
                    <div class="rp-header">
                        <span class="rp-dot" style="background:rgb({_rgb[0]},{_rgb[1]},{_rgb[2]})"></span>
                        <span class="rp-name">{_cfg.get('name','')}</span>
                        {'<span class="rp-tumor">TUMOR</span>' if _is_tumor else ''}
                    </div>
                    <div class="rp-desc">{_desc}</div>
                    <div class="rp-stats">
                        <div class="rp-stat"><div class="rp-num">{_s['volume_cm3']}</div><div class="rp-unit">Volume (cm&sup3;/mL)</div></div>
                        <div class="rp-stat"><div class="rp-num">{_s['max_diameter_mm']}</div><div class="rp-unit">Max Diameter (mm)</div></div>
                        <div class="rp-stat"><div class="rp-num">{_s['extent_mm'][0]} &times; {_s['extent_mm'][1]} &times; {_s['extent_mm'][2]}</div><div class="rp-unit">Extent LR&times;AP&times;SI (mm)</div></div>
                        <div class="rp-stat"><div class="rp-num">{_voxels_fmt}</div><div class="rp-unit">Voxel Count</div></div>
                    </div>
                </div>"""

            # T-staging (Task07: label 1=pancreas, label 2=tumor)
            _staging_html = ""
            if vkg_max_label <= 2 and 2 in vkg_stats and 1 in vkg_stats:
                _ts, _ps = vkg_stats[2], vkg_stats[1]
                _ratio = _ts["volume_cm3"] / _ps["volume_cm3"] * 100 if _ps["volume_cm3"] > 0 else 0
                _max_d = _ts["max_diameter_mm"]
                if _max_d <= 20:
                    _t_stage = "T1"
                    _t_desc = "Limited to pancreas, &le;2 cm"
                    _t_sub = "T1a" if _max_d <= 5 else ("T1b" if _max_d <= 10 else "T1c")
                elif _max_d <= 40:
                    _t_stage, _t_desc, _t_sub = "T2", "Limited to pancreas, 2-4 cm", ""
                elif _max_d <= 60:
                    _t_stage, _t_desc, _t_sub = "T3", "Extends beyond pancreas", ""
                else:
                    _t_stage, _t_desc, _t_sub = "T4", "Involves celiac axis or SMA", ""
                _dist_mm = np.linalg.norm(np.array(_ts["centroid_mm"]) - np.array(_ps["centroid_mm"]))
                _t_sub_str = f" ({_t_sub})" if _t_sub else ""
                _staging_html = f"""
                <div class="rp-alert">
                    <h4>Automated Staging Assessment (AJCC 8th Edition)</h4>
                    <p>
                        <b>Tumor Volume:</b> {_ts['volume_cm3']} cm&sup3;<br>
                        <b>Max Tumor Dimension:</b> {_max_d} mm<br>
                        <b>Tumor/Pancreas Volume Ratio:</b> {_ratio:.1f}%<br>
                        <b>Centroid Distance:</b> {_dist_mm:.1f} mm<br>
                        <b>Size-Based T-Stage:</b> <span style="color:#dc2626;font-weight:700;font-size:1.15em;">{_t_stage}</span>{_t_sub_str} &mdash; {_t_desc}
                    </p>
                    <div class="rp-disclaimer">
                        Automated size-based approximation only (AJCC 8th Ed). Definitive staging requires vascular
                        involvement assessment, lymph node status (N), metastasis (M), and clinical/pathological correlation.
                    </div>
                </div>"""

            _full_report = f"""<!DOCTYPE html><html><head><style>
            * {{ margin:0; padding:0; box-sizing:border-box; }}
            body {{ font-family:Inter,-apple-system,sans-serif; background:#fafbfc; color:#1e293b; padding:16px; }}
            .rp-info {{ background:#f0f9ff; border:1px solid #bae6fd; border-radius:10px; padding:16px; margin-bottom:16px; }}
            .rp-info h4 {{ color:#0369a1; margin:0 0 8px 0; font-size:0.95em; }}
            .rp-info p {{ font-size:0.84em; line-height:1.5; margin:0; }}
            .rp-card {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:16px; margin-bottom:12px; }}
            .rp-header {{ display:flex; align-items:center; gap:10px; margin-bottom:8px; }}
            .rp-dot {{ width:14px; height:14px; border-radius:3px; flex-shrink:0; }}
            .rp-name {{ font-weight:700; font-size:0.95em; color:#1e293b; }}
            .rp-tumor {{ background:#fee2e2; color:#dc2626; border:1px solid #fca5a5; padding:1px 8px; border-radius:10px; font-size:0.68em; font-weight:700; }}
            .rp-desc {{ color:#64748b; font-size:0.8em; line-height:1.45; margin-bottom:12px; }}
            .rp-stats {{ display:flex; gap:10px; flex-wrap:wrap; }}
            .rp-stat {{ background:white; border:1px solid #e2e8f0; border-radius:8px; padding:12px; flex:1; text-align:center; min-width:110px; box-shadow:0 1px 2px rgba(0,0,0,0.04); }}
            .rp-num {{ color:#1e40af; font-size:1.4em; font-weight:700; font-family:'SF Mono','Fira Code',monospace; }}
            .rp-unit {{ color:#64748b; font-size:0.72em; margin-top:3px; }}
            .rp-alert {{ background:#fef2f2; border:1px solid #fecaca; border-left:3px solid #dc2626; border-radius:8px; padding:16px; margin-top:16px; }}
            .rp-alert h4 {{ color:#dc2626; margin:0 0 10px 0; font-size:0.92em; }}
            .rp-alert p {{ font-size:0.84em; line-height:1.6; margin:0; }}
            .rp-disclaimer {{ color:#94a3b8; font-size:0.76em; margin-top:10px; padding-top:10px; border-top:1px solid #fecaca; }}
            </style></head><body>
            <div class="rp-info">
                <h4>Scan Information</h4>
                <p><b>Case:</b> {vkg_case_name} &nbsp;|&nbsp;
                <b>Matrix:</b> {vkg_lbl_data.shape[0]}&times;{vkg_lbl_data.shape[1]}&times;{vkg_lbl_data.shape[2]} &nbsp;|&nbsp;
                <b>Voxel:</b> {vkg_lbl_voxel[0]:.3f}&times;{vkg_lbl_voxel[1]:.3f}&times;{vkg_lbl_voxel[2]:.3f} mm &nbsp;|&nbsp;
                <b>FOV:</b> {vkg_phys[0]}&times;{vkg_phys[1]}&times;{vkg_phys[2]} mm</p>
            </div>
            {_report_html}
            {_staging_html}
            </body></html>"""

            _report_height = 200 + len(vkg_stats) * 200 + (300 if _staging_html else 0)
            components.html(_full_report, height=_report_height, scrolling=True)

        # ── Tab 5: Export ──────────────────────────────────────────────────
        with vkg_t5:
            _ec1, _ec2 = st.columns(2)
            with _ec1:
                st.markdown("""<div class="info-box"><h4>Interactive HTML Export</h4>
                <p>Self-contained 3D viewer. Opens in any browser without Python.</p></div>""",
                            unsafe_allow_html=True)
                if st.button("Generate HTML Export", type="primary", key="vkg_gen_html"):
                    with st.spinner("Generating..."):
                        _exp_html = build_threejs_viewer(vkg_meshes, vkg_active_map, vkg_opacity_map, height=800)
                        _full_exp = (
                            f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
                            f"<title>{vkg_case_name} 3D</title></head>"
                            f"<body style='margin:0;background:#1a2332'>{_exp_html}</body></html>"
                        )
                    st.download_button(
                        "Download HTML",
                        data=_full_exp.encode("utf-8"),
                        file_name=f"{vkg_case_name.replace('.nii.gz','')}_3D.html",
                        mime="text/html",
                        key="vkg_dl_html",
                    )
            with _ec2:
                st.markdown("""<div class="info-box"><h4>STL Mesh Export (3D Print)</h4>
                <p>Export organ surfaces as ASCII STL files for 3D printing or surgical planning.</p></div>""",
                            unsafe_allow_html=True)
                for _lid in vkg_selected_labels:
                    _cfg = vkg_active_map.get(_lid, {})
                    if _lid in vkg_meshes:
                        _m = vkg_meshes[_lid]
                        if st.button(f"Export {_cfg.get('name','')} STL", key=f"vkg_stl_{_lid}"):
                            _verts, _faces = _m["verts"], _m["faces"]
                            _lines = ["solid organ"]
                            for _face in _faces:
                                _v0, _v1, _v2 = _verts[_face[0]], _verts[_face[1]], _verts[_face[2]]
                                _n = np.cross(_v1 - _v0, _v2 - _v0)
                                _nl = np.linalg.norm(_n)
                                if _nl > 0:
                                    _n = _n / _nl
                                _lines.append(f"  facet normal {_n[0]:.6f} {_n[1]:.6f} {_n[2]:.6f}")
                                _lines.append("    outer loop")
                                for _v in [_v0, _v1, _v2]:
                                    _lines.append(f"      vertex {_v[0]:.6f} {_v[1]:.6f} {_v[2]:.6f}")
                                _lines.append("    endloop")
                                _lines.append("  endfacet")
                            _lines.append("endsolid organ")
                            st.download_button(
                                f"Download {_cfg.get('name','organ')} STL",
                                data="\n".join(_lines).encode("utf-8"),
                                file_name=f"{_cfg.get('name','organ').replace(' ','_')}.stl",
                                mime="application/sla",
                                key=f"vkg_dl_{_lid}",
                            )


# ============================================================================
# MODULE 2: TKG - CORAL Application
# ============================================================================
if _active_module == "tkg":
    st.markdown("""
    <div class="section-hdr">
        <div><span class="pt-tag tag-tkg" style="font-size:0.8em;">TKG</span></div>
        <div><h3>Textual Knowledge Graph - CORAL Clinical Notes &amp; Knowledge Graph</h3>
        <div class="sub">NLP-extracted clinical entities from 20 PDAC patients | RDF/OWL Knowledge Graph | Queries with evidence trails</div></div>
    </div>""", unsafe_allow_html=True)

    n_patients = len(patients)
    n_with_met = sum(1 for p in patients.values() if p["metastasis_sites"])
    n_nodes = len(kg_data["nodes"])
    n_edges = len(kg_data["edges"])
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-card"><div class="number">{n_patients}</div><div class="unit">PDAC Patients</div></div>
        <div class="stat-card"><div class="number">{n_with_met}</div><div class="unit">With Metastases</div></div>
        <div class="stat-card"><div class="number">{n_nodes}</div><div class="unit">KG Nodes</div></div>
        <div class="stat-card"><div class="number">{n_edges}</div><div class="unit">KG Edges</div></div>
        <div class="stat-card"><div class="number">{len(schema['classes'])}</div><div class="unit">Ontology Classes</div></div>
    </div>""", unsafe_allow_html=True)

    tkg_t1, tkg_t2, tkg_t3, tkg_t4, tkg_t5 = st.tabs([
        "Patient Explorer", "Knowledge Graph", "Clinical Queries", "Cohort Analytics", "Ontology Schema",
    ])

    # -- TKG: Patient Explorer --
    with tkg_t1:
        selected_pid = st.selectbox(
            "Select Patient", sorted(patients.keys()),
            format_func=lambda x: f"PDAC-{x:03d} | {patients[x].get('age','?')}y {patients[x].get('sex','?')} | {', '.join(patients[x].get('tumor_locations',['Unknown']))}",
            key="tkg_pid")
        p = patients[selected_pid]
        age_str = f"{p['age']}y" if p['age'] else "Unknown"
        sex_str = p['sex'] or "Unknown"
        eth_str = p['ethnicity'] or ""
        _ecog = f'<span class="pt-tag pt-tag-ecog">ECOG {p["ecog"]}</span>' if p["ecog"] is not None else ''
        _stage = f'<span class="pt-tag pt-tag-stg">{p["stage"]}</span>' if p["stage"] else ''
        _resect = f'<span class="pt-tag pt-tag-stg">{p["resectability"]}</span>' if p["resectability"] else ''
        _locs = ''.join(f'<span class="pt-tag pt-tag-loc">{loc}</span>' for loc in p["tumor_locations"])
        _txs = ''.join(f'<span class="pt-tag pt-tag-tx">{tx}</span>' for tx in p["treatments"])
        _mets = ''.join(f'<span class="pt-tag pt-tag-met">Met: {m}</span>' for m in p["metastasis_sites"])
        _gens = ''.join(f'<span class="pt-tag pt-tag-gen">{g}</span>' for g in p["genetic_findings"])
        _card_css = """<style>.pt-card{background:white;border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin-bottom:10px;box-shadow:0 1px 3px rgba(0,0,0,0.04)}.pt-header{display:flex;align-items:center;gap:10px;margin-bottom:10px}.pt-id{background:#1e40af;color:white;padding:3px 10px;border-radius:6px;font-size:0.75em;font-weight:700;font-family:'SF Mono','Fira Code',monospace}.pt-demo{color:#475569;font-size:0.82em}.pt-demo b{color:#1e293b}.pt-tags{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}.pt-tag{padding:2px 8px;border-radius:6px;font-size:0.68em;font-weight:600}.pt-tag-tx{background:#ede9fe;color:#7c3aed}.pt-tag-met{background:#fee2e2;color:#dc2626}.pt-tag-loc{background:#dbeafe;color:#1d4ed8}.pt-tag-stg{background:#fef3c7;color:#d97706}.pt-tag-ecog{background:#dcfce7;color:#16a34a}.pt-tag-gen{background:#fce7f3;color:#db2777}</style>"""
        _card_html = f"""{_card_css}<div class="pt-card"><div class="pt-header"><span class="pt-id">PDAC-{p['id']:03d}</span><span class="pt-demo"><b>{age_str} {sex_str}</b> {eth_str}</span>{_ecog}{_stage}{_resect}</div><div class="pt-tags">{_locs}{_txs}{_mets}{_gens}</div></div>"""
        components.html(_card_html, height=120, scrolling=False)

        pt_t1, pt_t2, pt_t3, pt_t4, pt_t5 = st.tabs(["Clinical Summary", "KG Subgraph", "Lab Values", "Imaging", "Raw Notes"])
        with pt_t1:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Diagnosis & Staging**")
                st.markdown(f"- **Diagnosis:** {p['diagnosis']}")
                st.markdown(f"- **Tumor Location:** {', '.join(p['tumor_locations']) or 'Not specified'}")
                st.markdown(f"- **Tumor Size:** {p['tumor_size'] or 'Not specified'}")
                if p["stage"]:
                    st.markdown(f"- **Stage:** {p['stage']}")
                if p["t_stage"]:
                    st.markdown(f"- **TNM:** {p['t_stage']} {p['n_stage']} {p['m_stage']}")
                st.markdown(f"- **Resectability:** {p['resectability'] or 'Not classified'}")
                st.markdown("**Metastasis**")
                for m in (p["metastasis_sites"] or ["None documented"]):
                    st.markdown(f"- {m}")
            with c2:
                st.markdown("**Treatment History**")
                for tx in (p["treatments"] or ["None extracted"]):
                    st.markdown(f"- {tx}")
                st.markdown("**Vascular Involvement**")
                for v in (p["vascular_involvement"] or ["None documented"]):
                    st.markdown(f"- {v}")
                st.markdown("**Genetic / Molecular**")
                for g in (p["genetic_findings"] or ["No molecular data"]):
                    st.markdown(f"- {g}")
                st.markdown("**Family History**")
                for fh in (p["family_history"] or ["Non-contributory"]):
                    st.markdown(f"- {fh}")
            if p["assessment_plan"]:
                st.markdown("**Assessment & Plan**")
                components.html(f"<style>.qr-ev{{background:#fffbeb;border:1px solid #fde68a;border-radius:6px;padding:10px 12px;font-size:13px;color:#92400e;line-height:1.5;font-family:Inter,sans-serif}}</style><div class='qr-ev'>{p['assessment_plan'][:1500]}</div>", height=200, scrolling=True)
        with pt_t2:
            filtered_kg, hl = _patient_kg_subgraph(kg_data, p["id"])
            components.html(build_kg_visualization(filtered_kg, highlight_nodes=hl, height=450), height=470, scrolling=False)
        with pt_t3:
            st.markdown("**CA 19-9 Tumor Marker**")
            if p["ca19_9_values"]:
                for idx_ca, v in enumerate(p["ca19_9_values"]):
                    status = "HIGH" if v > 36 else "Normal"
                    color = "#dc2626" if v > 36 else "#22c55e"
                    st.markdown(f"- Value {idx_ca+1}: **{v:,} U/mL** <span style='color:{color};font-weight:700;font-size:0.8em;'>{status}</span> (Normal &lt;36)", unsafe_allow_html=True)
            else:
                st.info("No CA 19-9 values found in clinical notes.")
            st.markdown("**Comorbidities**")
            for cb in (p["comorbidities"] or ["None documented"]):
                st.markdown(f"- {cb}")
        with pt_t4:
            if p["key_imaging_findings"]:
                components.html(f"<style>.qr-ev{{background:#fffbeb;border:1px solid #fde68a;border-radius:6px;padding:10px 12px;font-size:13px;color:#92400e;line-height:1.5;font-family:Inter,sans-serif}}</style><div class='qr-ev'>{p['key_imaging_findings']}</div>", height=200, scrolling=True)
            else:
                st.info("No imaging findings extracted.")
        with pt_t5:
            st.text_area("Original Clinical Note (De-identified)", p["raw_text"][:5000], height=400, disabled=True, key=f"raw_{p['id']}")

    # -- TKG: Knowledge Graph --
    with tkg_t2:
        # Unified KG filter — default hides ImagingCase (571 nodes) for readability.
        fc1, fc2, fc3, fc4, fc5, fc6, fc7, fc8 = st.columns(8)
        show_pt  = fc1.checkbox("Patients",     True,  key="kg_pt")
        show_tm  = fc2.checkbox("Tumors",       True,  key="kg_tm")
        show_org = fc3.checkbox("Organs",       True,  key="kg_org")
        show_met = fc4.checkbox("Metastases",   True,  key="kg_met")
        show_txf = fc5.checkbox("Treatments",   True,  key="kg_tx")
        show_out = fc6.checkbox("Outcomes",     True,  key="kg_out")
        show_img = fc7.checkbox("Imaging Cases", False, key="kg_img",
                                help="Adds Task07 Pancreas + LiTS CT imaging cases — expect a dense graph.")
        show_ont = fc8.checkbox("Ontology",     False, key="kg_ont",
                                help="Show RadLex/SNOMED/ICD ontology terms + alignsTo edges.")
        ftypes = set()
        if show_pt:  ftypes.add("Patient")
        if show_tm:  ftypes.add("Tumor")
        if show_org: ftypes.add("Organ"); ftypes.update(["PancreaticHead", "PancreaticBody", "PancreaticTail", "Pancreas", "Liver"])  # include legacy
        if show_met: ftypes.update(["Metastasis", "MetastasisSite", "Liver", "Lung", "LymphNode"])  # include legacy
        if show_txf: ftypes.add("Treatment"); ftypes.update(["Gemcitabine", "Abraxane", "FOLFIRINOX", "Oxaliplatin"])  # legacy
        if show_out: ftypes.add("Outcome")
        if show_img: ftypes.add("ImagingCase")
        if show_ont: ftypes.add("OntologyTerm")
        components.html(build_kg_visualization(kg_data, filter_types=ftypes if ftypes else None, height=620), height=640, scrolling=False)
        with st.expander("KG Statistics"):
            fig = build_kg_summary_chart(kg_data)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            rel_counts = Counter(e["relation"] for e in kg_data["edges"])
            for rel, cnt in sorted(rel_counts.items(), key=lambda x: -x[1]):
                st.markdown(f"- **{rel}**: {cnt} edges")

    # -- TKG: Clinical Queries --
    with tkg_t3:
        query_options = [
            "Patients with liver metastases", "Patients with lymph node involvement",
            "Patients on FOLFIRINOX", "Patients on Gemcitabine + Abraxane",
            "Tumors in pancreatic head", "Tumors in pancreatic tail",
            "Patients with CA 19-9 > 1000", "Patients with genetic/molecular findings",
            "Locally advanced / unresectable cases", "Metastatic disease at presentation",
            "Patients with vascular involvement", "Family history of pancreatic cancer",
            "Free text search",
        ]
        qc1, qc2 = st.columns([3, 2])
        with qc1:
            selected_query = st.selectbox("Select Query", query_options, key="tkg_query")
        custom_text = ""
        if selected_query == "Free text search":
            with qc2:
                custom_text = st.text_input("Search terms", placeholder="e.g. neuropathy grade 1", key="tkg_search")
        results = execute_query(selected_query, patients, kg_data, custom_text)
        st.markdown(f"**{len(results)} patients matched**")
        if results:
            with st.expander("KG Subgraph of Matching Patients"):
                mn = set(f"patient:pdac_{r['patient']['id']:03d}" for r in results)
                exp = set(mn)
                for e in kg_data["edges"]:
                    if e["source"] in mn: exp.add(e["target"])
                    if e["target"] in mn: exp.add(e["source"])
                fkg = {"nodes": {k: v for k, v in kg_data["nodes"].items() if k in exp},
                       "edges": [e for e in kg_data["edges"] if e["source"] in exp and e["target"] in exp]}
                components.html(build_kg_visualization(fkg, highlight_nodes=mn, height=400), height=420, scrolling=False)
            for r in results:
                rp = r["patient"]
                _qr_css = "<style>.qr-card{background:white;border:1px solid #e2e8f0;border-left:3px solid #3b82f6;border-radius:8px;padding:14px 16px;margin-bottom:8px;font-family:Inter,sans-serif}.qr-card h4{color:#1e293b;margin:0 0 6px 0;font-size:0.88em}.qr-card p{color:#475569;font-size:0.8em;line-height:1.5;margin:0}.qr-evidence{background:#fffbeb;border:1px solid #fde68a;border-radius:6px;padding:10px 12px;margin-top:8px;font-size:0.76em;color:#92400e;line-height:1.5}.qr-evidence b{color:#78350f}.pt-id{background:#1e40af;color:white;padding:3px 10px;border-radius:6px;font-size:0.75em;font-weight:700;font-family:'SF Mono','Fira Code',monospace}</style>"
                _qr_h = f"""{_qr_css}<div class="qr-card"><h4><span class="pt-id">PDAC-{rp['id']:03d}</span> {rp.get('age','?')}y {rp.get('sex','?')} | {r['match']}</h4><p><b>Location:</b> {', '.join(rp['tumor_locations']) or 'N/A'} | <b>Treatments:</b> {', '.join(rp['treatments'][:3]) or 'N/A'} | <b>ECOG:</b> {rp['ecog'] if rp['ecog'] is not None else 'N/A'}</p><div class="qr-evidence"><b>CORAL Evidence:</b> {r['evidence'][:500]}</div></div>"""
                components.html(_qr_h, height=180, scrolling=True)

    # -- TKG: Cohort Analytics --
    with tkg_t4:
        at1, at2, at3, at4, at5, at6 = st.tabs(["Treatment", "Tumor Location", "Metastasis", "Biomarkers", "Demographics", "Liver Cohort (LiTs)"])
        with at1:
            fig = build_treatment_distribution_chart(patients)
            if fig: st.plotly_chart(fig, use_container_width=True)
            st.markdown("#### Treatment Combinations")
            combo_counts = Counter()
            for pp in patients.values():
                chemo = [tx for tx in pp["treatments"] if tx not in ("ERCP/Stent", "Whipple Procedure", "Radiation Therapy")]
                if chemo: combo_counts[" + ".join(sorted(chemo))] += 1
            for combo, cnt in sorted(combo_counts.items(), key=lambda x: -x[1]):
                st.markdown(f"- **{combo}**: {cnt} patients")
            st.markdown("""<div class="nccn-box"><h4>NCCN Guidelines Context (v1.2026)</h4>
            <p><b>First-line metastatic PDAC:</b> FOLFIRINOX or Gemcitabine + nab-Paclitaxel (Category 1)<br>
            <b>Second-line:</b> Gemcitabine-based if prior fluoropyrimidine, or 5-FU-based if prior gemcitabine<br>
            <b>Molecular:</b> Olaparib maintenance for germline BRCA1/2 (Cat 1). Pembrolizumab for MSI-H/dMMR.<br>
            <b>Emerging (2025-2026):</b> KRAS G12D inhibitors, anti-CTGF, MEKi + HCQ</p></div>""", unsafe_allow_html=True)
        with at2:
            fig = build_tumor_location_chart(patients)
            if fig: st.plotly_chart(fig, use_container_width=True)
        with at3:
            fig = build_metastasis_chart(patients)
            if fig: st.plotly_chart(fig, use_container_width=True)
        with at4:
            fig = build_ca19_9_chart(patients)
            if fig: st.plotly_chart(fig, use_container_width=True)
            st.markdown("#### Molecular Profiling Summary")
            for pp in patients.values():
                if pp["genetic_findings"]:
                    st.markdown(f"- **PDAC-{pp['id']:03d}**: {', '.join(pp['genetic_findings'])}")
        with at5:
            fig = build_demographics_chart(patients)
            if fig: st.plotly_chart(fig, use_container_width=True)
            sex_counts = Counter(pp["sex"] for pp in patients.values() if pp["sex"])
            st.markdown(f"**Sex:** {', '.join(f'{s}: {c}' for s, c in sex_counts.items())}")
            ecog_counts = Counter(pp["ecog"] for pp in patients.values() if pp["ecog"] is not None)
            st.markdown(f"**ECOG PS:** {', '.join(f'ECOG {e}: {c}' for e, c in sorted(ecog_counts.items()))}")

        # -- TKG: LiTs Liver Imaging Cohort (no clinical text, imaging-only) --
        with at6:
            _LITS_INDEX_PATH = os.path.join(BASE_DIR, "mmkg_cache", "lits_index.json")
            _LITS_PREV_DIR = os.path.join(BASE_DIR, "LiTs", "cases")
            if not os.path.exists(_LITS_INDEX_PATH):
                st.info("LiTs cohort not preprocessed. Run `python preprocess_lits.py` to generate cache.")
            else:
                with open(_LITS_INDEX_PATH, "r") as _lf:
                    _lits = json.load(_lf)
                _all = _lits.get("all", [])
                _sel = _lits.get("selected", [])
                _with_t = [c for c in _all if c.get("has_tumor")]
                _liver_vols = [c["liver_cm3"] for c in _all if c["liver_cm3"] > 0]
                _tumor_vols = [c["tumor_cm3"] for c in _with_t]
                st.markdown("""<div style="background:#fef2f2;border:1px solid #fecaca;border-left:3px solid #dc2626;border-radius:8px;padding:12px 16px;margin-bottom:14px;">
                    <b style="color:#991b1b;">LiTs &mdash; Liver Tumor Segmentation cohort.</b>
                    <span style="color:#7f1d1d;font-size:0.85em;">
                    Imaging-only dataset (no clinical text). 131 abdominal CT volumes with liver and liver-tumor segmentations.
                    Provides imaging context for the <b>Liver</b> metastasis nodes that appear in the CORAL/PDAC KG.</span>
                </div>""", unsafe_allow_html=True)
                _ls1, _ls2, _ls3, _ls4 = st.columns(4)
                with _ls1: st.metric("LiTs Volumes", len(_all))
                with _ls2: st.metric("With Liver Tumor", len(_with_t))
                with _ls3: st.metric("Median Liver Vol", f"{sorted(_liver_vols)[len(_liver_vols)//2]:.0f} cm³" if _liver_vols else "—")
                with _ls4: st.metric("Median Tumor Vol", f"{sorted(_tumor_vols)[len(_tumor_vols)//2]:.1f} cm³" if _tumor_vols else "—")

                # Histogram of tumor sizes
                if _tumor_vols:
                    fig_lt = go.Figure(go.Histogram(x=_tumor_vols, nbinsx=25, marker_color="#dc2626"))
                    fig_lt.update_layout(title="LiTs liver-tumor volume distribution (cm³)",
                                         height=280, margin=dict(l=20, r=20, t=40, b=20),
                                         xaxis_title="Tumor volume (cm³)", yaxis_title="Cases")
                    st.plotly_chart(fig_lt, use_container_width=True)

                # PDAC patients with liver mets — bridge to LiTs imaging
                _pdac_liver = [pp for pp in patients.values() if "Liver" in pp.get("metastasis_sites", [])]
                st.markdown(f"#### CORAL bridge &mdash; PDAC patients with liver metastasis ({len(_pdac_liver)})")
                if _pdac_liver:
                    for pp in _pdac_liver[:6]:
                        st.markdown(f"- **PDAC-{pp['id']:03d}** &middot; {pp.get('age','?')}y {pp.get('sex','?')} &middot; {', '.join(pp['tumor_locations']) or 'Unknown loc'} &rarr; matched LiTs case shown in MMKG Tab 1.")
                else:
                    st.info("No PDAC patients with documented liver metastases.")

                # Preview snapshots of the 3 representative LiTs cases
                if _sel and os.path.isdir(_LITS_PREV_DIR):
                    st.markdown("#### Representative LiTs cases (3D-cached)")
                    _pcols = st.columns(len(_sel))
                    for _li, _lc in enumerate(_sel):
                        _snap = os.path.join(_LITS_PREV_DIR, _lc["case_id"], "snap_ax.png")
                        if os.path.exists(_snap):
                            with _pcols[_li]:
                                with open(_snap, "rb") as _f:
                                    st.image(_f.read(),
                                             caption=f"{_lc['case_id']} | tumor {_lc['tumor_cm3']} cm³",
                                             use_column_width=True)

    # -- TKG: Ontology Schema --
    with tkg_t5:
        os1, os2, os3 = st.tabs(["Classes", "Object Properties", "Datatype Properties"])
        with os1:
            for cls in schema["classes"]:
                parent_str = f" (subclass of **{cls['parent']}**)" if cls["parent"] else ""
                maps_str = ", ".join([m.split("/")[-1] for m in cls["mappings"][:3]]) if cls["mappings"] else "None"
                st.markdown(f"**{cls['name']}**{parent_str} | Mappings: {maps_str}")
        with os2:
            for prop in schema["object_properties"]:
                st.markdown(f"**{prop['name']}**: {prop['domain'] or 'Any'} -> {prop['range'] or 'Any'}")
        with os3:
            for prop in schema["data_properties"]:
                rng = (prop["range"] or "").split("#")[-1] or "string"
                st.markdown(f"**{prop['name']}**: {prop['domain'] or 'Any'} -> `{rng}`")


# ============================================================================
# MODULE 3: MMKG - Combined Application
# ============================================================================
if _active_module == "mmkg":

    # ---- CT case mapping: assign representative CT images to patients by KG location ----
    _CT_CASES = {
        "Case-2": {"loc": "PancreaticHead", "imgs": sorted([f for f in os.listdir(os.path.join(BASE_DIR, "Case-2")) if f.endswith(".png")]) if os.path.isdir(os.path.join(BASE_DIR, "Case-2")) else []},
        "Case-5": {"loc": "PancreaticTail", "imgs": sorted([f for f in os.listdir(os.path.join(BASE_DIR, "Case-5")) if f.endswith(".png")]) if os.path.isdir(os.path.join(BASE_DIR, "Case-5")) else []},
        "Case-8": {"loc": "PancreaticBody", "imgs": sorted([f for f in os.listdir(os.path.join(BASE_DIR, "Case-8")) if f.endswith(".png")]) if os.path.isdir(os.path.join(BASE_DIR, "Case-8")) else []},
    }
    # LiTs liver-tumor cases — preprocessed by preprocess_lits.py, snapshots in LiTs/cases/
    _LITS_CASES = {}
    _LITS_PREV_DIR = os.path.join(BASE_DIR, "LiTs", "cases")
    if os.path.isdir(_LITS_PREV_DIR):
        for _lc_id in sorted(os.listdir(_LITS_PREV_DIR)):
            _lc_dir = os.path.join(_LITS_PREV_DIR, _lc_id)
            if os.path.isdir(_lc_dir):
                _snaps = sorted([f for f in os.listdir(_lc_dir) if f.endswith(".png")])
                if _snaps:
                    _LITS_CASES[_lc_id] = {"loc": "Liver", "imgs": _snaps, "dir": _lc_dir}

    # ---- Load LiTs cohort index (used by Tab 2 cohort analytics) ----
    _LITS_COHORT = {"selected": [], "all": []}
    _lits_idx_path = os.path.join(BASE_DIR, "mmkg_cache", "lits_index.json")
    if os.path.exists(_lits_idx_path):
        try:
            with open(_lits_idx_path, "r") as _lf:
                _LITS_COHORT = json.load(_lf)
        except Exception:
            pass

    # ---- Load Flare23 cohort index (used by both tabs) ----
    _FLARE23_COHORT = []
    _flare23_idx_path = os.path.join(BASE_DIR, "mmkg_cache", "flare23_index.json")
    if os.path.exists(_flare23_idx_path):
        try:
            with open(_flare23_idx_path, "r") as _f23f:
                _FLARE23_COHORT = json.load(_f23f)
        except Exception:
            pass

    # ---- Load pre-processed CT cache ----
    MMKG_CACHE_DIR = os.path.join(BASE_DIR, "mmkg_cache")

    @st.cache_data(show_spinner=False)
    def _load_case_cache(case_id, skip_volume=False):
        """Load pre-processed 3D mesh + slice data for a case.
        Set skip_volume=True to skip the heavy volume.json (40-50 MB) and only
        load metadata + meshes (3-8 MB) — much faster for secondary datasets
        like LiTs/FLARE23 in the MMKG result cards."""
        case_dir = os.path.join(MMKG_CACHE_DIR, case_id)
        result = {"meta": None, "meshes": None, "volume": None}
        meta_path = os.path.join(case_dir, "metadata.json")
        mesh_path = os.path.join(case_dir, "meshes.json")
        vol_path = os.path.join(case_dir, "volume.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f: result["meta"] = json.load(f)
        if os.path.exists(mesh_path):
            with open(mesh_path, "r") as f: result["meshes"] = json.load(f)
        if not skip_volume and os.path.exists(vol_path):
            with open(vol_path, "r") as f: result["volume"] = json.load(f)
        return result

    @st.cache_data(show_spinner=False)
    def _load_tumor_frames(case_id):
        """Load pre-extracted tumor-bearing slice PNGs (lightweight, ~100 KB - 2 MB)."""
        fp = os.path.join(MMKG_CACHE_DIR, case_id, "tumor_frames.json")
        if not os.path.exists(fp):
            return None
        with open(fp, "r") as f:
            return json.load(f)

    def _build_tumor_slider_html(frames_data, accent_color="#3b82f6", height=250):
        """Build a lightweight image-based tumor slice slider from pre-rendered PNG frames."""
        if not frames_data or not frames_data.get("frames"):
            return None
        frames = frames_data["frames"]
        n = len(frames)
        case_id = frames_data.get("case_id", "")
        total = frames_data.get("total_slices", 0)
        # Build JS array of {z, img} objects
        frames_js = json.dumps([{"z": f["z"], "img": f["img"]} for f in frames])
        return f"""<!DOCTYPE html><html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0a0a0a; font-family:Inter,sans-serif; overflow:hidden; }}
.wrap {{ display:flex; flex-direction:column; height:{height}px; }}
.hdr {{ display:flex; justify-content:space-between; padding:4px 8px;
    background:rgba(0,0,0,0.6); color:{accent_color}; font-size:11px;
    font-weight:600; border-bottom:1px solid {accent_color}33; }}
.hdr .info {{ color:#94a3b8; font-size:10px; font-family:monospace; }}
.cv {{ flex:1; display:flex; align-items:center; justify-content:center;
    background:#000; overflow:hidden; }}
.cv img {{ max-width:100%; max-height:100%; image-rendering:crisp-edges; }}
.sb {{ height:28px; background:rgba(0,0,0,0.5); display:flex;
    align-items:center; padding:0 8px; gap:6px; }}
.sb input {{ flex:1; cursor:pointer; accent-color:{accent_color}; }}
.sb span {{ color:{accent_color}; font-size:10px; font-family:monospace; }}
</style></head><body>
<div class="wrap">
    <div class="hdr">
        <span>Tumor Slices &mdash; {case_id}</span>
        <span class="info" id="tinfo">{n} tumor frames / {total} total</span>
    </div>
    <div class="cv"><img id="timg" src="" alt="tumor slice"></div>
    <div class="sb">
        <span>Frame</span>
        <input type="range" id="tsl" min="0" max="{n-1}" value="0">
        <span id="tsn">Z=0</span>
    </div>
</div>
<script>
const tf = {frames_js};
const img = document.getElementById('timg');
const sl = document.getElementById('tsl');
const sn = document.getElementById('tsn');
function show(i) {{
    img.src = 'data:image/png;base64,' + tf[i].img;
    sn.textContent = 'Z=' + tf[i].z + ' (' + (i+1) + '/' + tf.length + ')';
}}
sl.oninput = function() {{ show(+this.value); }};
show(0);
img.parentElement.onwheel = function(e) {{
    e.preventDefault();
    let v = +sl.value + (e.deltaY > 0 ? 1 : -1);
    v = Math.max(0, Math.min(tf.length - 1, v));
    sl.value = v;
    show(v);
}};
</script></body></html>"""

    # Load patient-to-case matching from preprocessing
    _PATIENT_CASE_MATCH = {}
    _match_path = os.path.join(MMKG_CACHE_DIR, "patient_case_matching.json")
    if os.path.exists(_match_path):
        with open(_match_path, "r") as _mf:
            _PATIENT_CASE_MATCH = json.load(_mf)

    # Load patient-to-LiTs matching (generated by build_patient_lits_matching.py)
    _PATIENT_LITS_MATCH = {}
    _lits_match_path = os.path.join(MMKG_CACHE_DIR, "patient_lits_matching.json")
    if os.path.exists(_lits_match_path):
        try:
            with open(_lits_match_path, "r") as _lmf:
                _PATIENT_LITS_MATCH = json.load(_lmf)
        except Exception:
            _PATIENT_LITS_MATCH = {}

    def _get_ct_for_patient(ep):
        """Map patient to their matched CT case from the 281-case dataset."""
        pid_str = str(ep["id"])
        if pid_str in _PATIENT_CASE_MATCH:
            return _PATIENT_CASE_MATCH[pid_str]
        # Fallback to old Case-2/5/8 mapping
        locs = ep.get("kg_locations", [])
        if "PancreaticHead" in locs: return "Case-2"
        elif "PancreaticTail" in locs: return "Case-5"
        elif "PancreaticBody" in locs: return "Case-8"
        return ["Case-2", "Case-5", "Case-8"][ep["id"] % 3]

    def _get_lits_for_patient(ep):
        """Map every PDAC patient to a cached LiTs case for liver imaging context.

        Liver is anatomically adjacent to the pancreas and is the #1 metastatic
        site for PDAC (>50% of patients). 18/20 CORAL notes mention liver/hepatic
        involvement. Rather than gating on KG hasMetastasis (which only captures
        6/20), we show LiTs evidence for every patient — the liver is always
        clinically relevant context for PDAC decision-making.

        Patients with KG-confirmed Liver metastasis get a tumor-heavy LiTs case;
        others get a standard liver reference case.
        """
        if not _LITS_CASES:
            return None
        pid_str = str(ep["id"])
        # Primary: persistent matching generated by build_patient_lits_matching.py
        if pid_str in _PATIENT_LITS_MATCH:
            cid = _PATIENT_LITS_MATCH[pid_str]
            if cid in _LITS_CASES:
                return cid

        # Fallback: dynamic ranking by tumor size from lits_index.json
        _tumor_by_cid = {
            f"LiTs-{c['lits_index']:03d}": c.get("tumor_cm3", 0.0)
            for c in _LITS_COHORT.get("all", [])
        }
        for _sel in _LITS_COHORT.get("selected", []):
            _tumor_by_cid.setdefault(_sel["case_id"], _sel.get("tumor_cm3", 0.0))

        available = [k for k in _LITS_CASES.keys()]
        if not available:
            return None
        available_sorted = sorted(available, key=lambda k: -_tumor_by_cid.get(k, 0.0))
        with_tumor = [k for k in available_sorted if _tumor_by_cid.get(k, 0.0) > 0]

        if "Liver" in ep.get("kg_metastasis", []):
            pool = (with_tumor[:5] or available_sorted)
            return pool[ep["id"] % len(pool)]
        pool = with_tumor or available_sorted
        return pool[ep["id"] % len(pool)]

    def _get_flare23_for_patient(ep):
        """Return the FLARE23 case that truly matches this patient's phenotype.

        Returns None when no FLARE23 case provides real cross-modal context —
        no round-robin padding. Matching rules (stop at first that fires):

          1. Patient has a documented tumor size  -> FLARE23 case with both
             pancreas AND tumor segmented (the only one is FLARE23_0491 which
             becomes a direct pancreas+tumor anatomy reference). Pick the
             FLARE23 pancreas+tumor case whose tumor volume is closest to the
             patient's estimated tumor volume (sphere from diameter).

          2. Patient has Liver metastasis in KG   -> FLARE23 case with both
             pancreas AND liver segmented (multi-organ anatomical context for
             the pancreas-liver relationship). Pick the richest one by organ
             count.

          3. Otherwise: return None. No FLARE23 card is shown.
        """
        if not _FLARE23_COHORT:
            return None

        # Rule 1: pancreas + tumor anatomy match.
        # Sanity-guard the size: pancreatic tumors on CT are typically 0.5–15 cm;
        # anything outside that band is almost certainly an NLP/TTL parse error
        # (patient height, weight, etc.) and should not trigger a match.
        _size = ep.get("tumor_size_cm")
        if _size is not None and 0.5 <= _size <= 15.0:
            pt_cases = [c for c in _FLARE23_COHORT
                        if c.get("has_pancreas") and c.get("has_tumor")]
            if pt_cases:
                patient_vol_cm3 = (4.0 / 3.0) * math.pi * ((_size / 2.0) ** 3)
                pt_cases.sort(key=lambda c: abs((c.get("tumor_cm3") or 0) - patient_vol_cm3))
                return pt_cases[0]["case_id"]

        # Rule 2: pancreas + liver anatomy reference for patients with liver mets
        if "Liver" in ep.get("kg_metastasis", []):
            pl_cases = [c for c in _FLARE23_COHORT
                        if c.get("has_pancreas") and c.get("has_liver")]
            if pl_cases:
                # Prefer case with most organs segmented (richer anatomy reference)
                pl_cases.sort(key=lambda c: -len(c.get("labels", [])))
                return pl_cases[0]["case_id"]

        # No genuine match
        return None

    def _build_3d_viewer_from_cache(meshes_data, label_config, height=300):
        """Build Three.js 3D viewer matching Part 1 quality: MeshStandardMaterial, ACES tone mapping, headlight, opacity controls."""
        if not meshes_data:
            return None
        # Identify the largest organ (by vertex count) to make semi-transparent
        # so tumors/smaller structures inside are visible.
        _largest_lid = None
        _largest_name = "Organ"
        _largest_verts = 0
        for lid_str, m in meshes_data.items():
            cfg = label_config.get(lid_str, {})
            name = cfg.get("name", "")
            # Skip tumors from transparency candidate
            if "tumor" in name.lower() or "cancer" in name.lower():
                continue
            if m.get("n_verts", 0) > _largest_verts:
                _largest_verts = m["n_verts"]
                _largest_lid = int(lid_str)
                _largest_name = name

        # Build mesh data array matching Part 1 format
        mesh_arr = []
        for lid_str, m in meshes_data.items():
            cfg = label_config.get(lid_str, {"name": f"Label {lid_str}", "rgb": [150, 150, 150]})
            opacity = 0.3 if int(lid_str) == _largest_lid else 0.95
            mesh_arr.append({
                "id": int(lid_str), "name": cfg["name"],
                "color": cfg["rgb"], "opacity": opacity,
                "vertices": m["verts_b64"], "faces": m["faces_b64"],
                "normals": m["normals_b64"],
                "n_verts": m["n_verts"], "n_faces": m["n_faces"],
            })
        mesh_json = json.dumps(mesh_arr)
        _op_label = f"{_largest_name} opacity" if _largest_lid is not None else "Organ opacity"
        _op_target_id = _largest_lid if _largest_lid is not None else 1
        # Reuse Part 1's build_threejs_viewer HTML but with compact height
        return f"""<!DOCTYPE html><html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
html, body {{ width:100%; height:100%; background:#1a2332; overflow:hidden; font-family:Inter,sans-serif; }}
#c {{ width:100%; height:100%; position:relative; }}
canvas {{ display:block; width:100% !important; height:100% !important; border-radius:6px; }}
.tb {{ position:absolute; top:6px; left:6px; display:flex; gap:3px; z-index:10; }}
.tb button {{ background:rgba(255,255,255,0.1); color:rgba(255,255,255,0.7);
    border:1px solid rgba(255,255,255,0.2); border-radius:4px;
    padding:3px 8px; cursor:pointer; font-size:9px; font-family:Inter,sans-serif; }}
.tb button:hover {{ background:rgba(255,255,255,0.2); color:#fff; }}
.lg {{ position:absolute; top:6px; right:6px; z-index:10;
    background:rgba(0,0,0,0.5); border:1px solid rgba(255,255,255,0.15);
    border-radius:6px; padding:6px 10px; backdrop-filter:blur(8px); }}
.le {{ display:flex; align-items:center; gap:5px; padding:2px 0; cursor:pointer; }}
.le .d {{ width:8px; height:8px; border-radius:2px; flex-shrink:0; }}
.le .n {{ color:rgba(255,255,255,0.8); font-size:10px; }}
.le.hid .n {{ color:rgba(255,255,255,0.3); text-decoration:line-through; }}
.le.hid .d {{ opacity:0.3; }}
.op {{ position:absolute; bottom:6px; left:6px; right:6px; z-index:10;
    background:rgba(0,0,0,0.6); padding:6px 10px; border-radius:6px;
    backdrop-filter:blur(8px); display:flex; flex-wrap:wrap; gap:4px 12px;
    max-height:60px; overflow-y:auto; }}
.op-row {{ display:flex; align-items:center; gap:4px; }}
.op-row .dot {{ width:6px; height:6px; border-radius:2px; flex-shrink:0; }}
.op-row label {{ color:#aaa; font-size:8px; white-space:nowrap; min-width:40px; }}
.op-row input {{ width:50px; cursor:pointer; accent-color:#60a5fa; }}
#loader {{ position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
    z-index:20; color:#60a5fa; font-size:12px; font-weight:600;
    text-align:center; pointer-events:none; }}
#loader .spin {{ width:24px; height:24px; border:3px solid rgba(96,165,250,0.2);
    border-top:3px solid #60a5fa; border-radius:50%; margin:0 auto 6px;
    animation:sp 0.8s linear infinite; }}
@keyframes sp {{ to {{ transform:rotate(360deg); }} }}
</style></head><body>
<div id="c">
    <div id="loader"><div class="spin"></div>Loading 3D...</div>
    <div class="tb">
        <button onclick="rv()">Reset</button>
        <button onclick="sv('A')">A</button><button onclick="sv('P')">P</button>
        <button onclick="sv('L')">L</button><button onclick="sv('R')">R</button>
        <button onclick="sv('S')">S</button><button onclick="sv('I')">I</button>
    </div>
    <div class="lg" id="lg"></div>
    <div class="op" id="opPanel"></div>
</div>
<script type="importmap">
{{ "imports": {{ "three": "https://cdn.jsdelivr.net/npm/three@0.162.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.162.0/examples/jsm/" }} }}
</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const ct = document.getElementById('c');
const md = {mesh_json};
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a2332);
// Use full container dimensions
const _w = Math.max(ct.clientWidth, 300);
const _h = Math.max(ct.clientHeight, {height});
const cam = new THREE.PerspectiveCamera(35, _w/_h, 0.1, 50000);
const ren = new THREE.WebGLRenderer({{ antialias:true, alpha:false }});
ren.setSize(_w, _h);
ren.setPixelRatio(Math.min(window.devicePixelRatio, 2));
ren.toneMapping = THREE.ACESFilmicToneMapping;
ren.toneMappingExposure = 1.3;
ct.appendChild(ren.domElement);
// Hide loader
const _ldr = document.getElementById('loader');
if (_ldr) _ldr.style.display = 'none';
// Resize handler
window.addEventListener('resize', () => {{
    const w2 = ct.clientWidth, h2 = ct.clientHeight;
    cam.aspect = w2/h2; cam.updateProjectionMatrix();
    ren.setSize(w2, h2);
}});

// Lighting: strong from all sides so backface is never dark
const hl = new THREE.DirectionalLight(0xffffff, 1.5); hl.position.set(0, 0.3, 1); cam.add(hl);
const fl = new THREE.DirectionalLight(0x8899bb, 0.6); fl.position.set(0, -0.3, -1); cam.add(fl);
const sl = new THREE.DirectionalLight(0xaabbcc, 0.4); sl.position.set(-1, 0, 0); cam.add(sl);
const sr = new THREE.DirectionalLight(0xaabbcc, 0.4); sr.position.set(1, 0, 0); cam.add(sr);
scene.add(new THREE.AmbientLight(0xffffff, 0.6));
scene.add(new THREE.HemisphereLight(0xeef4ff, 0x334455, 0.35));
scene.add(cam);

const ctrl = new OrbitControls(cam, ren.domElement);
ctrl.enableDamping = true; ctrl.dampingFactor = 0.08; ctrl.rotateSpeed = 0.7;
ctrl.minDistance = 0; ctrl.maxDistance = Infinity; // full zoom range
ctrl.minPolarAngle = 0; ctrl.maxPolarAngle = Math.PI; // full vertical rotation

function b2f(b) {{ const s=atob(b),a=new ArrayBuffer(s.length),v=new Uint8Array(a); for(let i=0;i<s.length;i++) v[i]=s.charCodeAt(i); return new Float32Array(a); }}
function b2i(b) {{ const s=atob(b),a=new ArrayBuffer(s.length),v=new Uint8Array(a); for(let i=0;i<s.length;i++) v[i]=s.charCodeAt(i); return new Int32Array(a); }}

const grp = new THREE.Group();
const mo = {{}};
md.forEach(m => {{
    const vt=b2f(m.vertices), fc=b2i(m.faces);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(vt, 3));
    const idx = new Uint32Array(fc.length); for(let i=0;i<fc.length;i++) idx[i]=fc[i];
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    if(m.normals) {{ g.setAttribute('normal', new THREE.Float32BufferAttribute(b2f(m.normals), 3)); }} else {{ g.computeVertexNormals(); }}
    const c = new THREE.Color(m.color[0]/255, m.color[1]/255, m.color[2]/255);
    // MeshPhysicalMaterial for better backface rendering + consistent color from all angles
    const mt = new THREE.MeshPhysicalMaterial({{
        color: c, metalness: 0.02, roughness: 0.45,
        transparent: m.opacity < 0.95, opacity: m.opacity,
        side: THREE.DoubleSide, depthWrite: m.opacity >= 0.95,
        clearcoat: 0.1, clearcoatRoughness: 0.3,
    }});
    const ms = new THREE.Mesh(g, mt);
    ms.userData = {{ id:m.id, name:m.name }}; grp.add(ms); mo[m.id] = ms;
}});
scene.add(grp);

const box = new THREE.Box3().setFromObject(grp);
const cen = box.getCenter(new THREE.Vector3());
const sz = box.getSize(new THREE.Vector3());
const mx = Math.max(sz.x, sz.y, sz.z);
ctrl.target.copy(cen);
const ds = mx * 2.2;
cam.position.set(cen.x+ds*0.7, cen.y-ds*0.7, cen.z+ds*0.5);
cam.near = mx*0.005; cam.far = mx*25; cam.updateProjectionMatrix();

// Legend
let lh='';
md.forEach(m => {{
    lh += '<div class="le" data-id="'+m.id+'" onclick="window.tm('+m.id+')">'+
        '<div class="d" style="background:rgb('+m.color+')"></div>'+
        '<div class="n">'+m.name+'</div></div>';
}});
document.getElementById('lg').innerHTML = lh;

window.tm = function(id) {{ const m=mo[id]; if(!m) return; m.visible=!m.visible; document.querySelector('.le[data-id="'+id+'"]').classList.toggle('hid',!m.visible); }};

// Per-organ opacity sliders — built dynamically for all meshes
(function() {{
    const panel = document.getElementById('opPanel');
    md.forEach(m => {{
        const initOp = Math.round(m.opacity * 100);
        const row = document.createElement('div');
        row.className = 'op-row';
        row.innerHTML = '<div class="dot" style="background:rgb('+m.color+')"></div>'
            + '<label>' + m.name.replace(/^(\\w{{6}}).+/, '$1…') + '</label>'
            + '<input type="range" min="0" max="100" value="' + initOp + '" data-id="' + m.id + '">';
        panel.appendChild(row);
        row.querySelector('input').oninput = function() {{
            if(mo[m.id]) {{
                mo[m.id].material.opacity = this.value / 100;
                mo[m.id].material.transparent = true;
                mo[m.id].material.needsUpdate = true;
            }}
        }};
    }});
}})();

function ac(p) {{ const sp=cam.position.clone(),st=ctrl.target.clone(),ep=new THREE.Vector3(p.x,p.y,p.z); let t=0;
    function s() {{ t+=0.04; if(t>1)t=1; const e=t*t*(3-2*t); cam.position.lerpVectors(sp,ep,e); ctrl.target.lerpVectors(st,cen,e); ctrl.update(); if(t<1) requestAnimationFrame(s); }} s(); }}
window.rv = () => ac({{x:cen.x+ds*0.7, y:cen.y-ds*0.7, z:cen.z+ds*0.5}});
window.sv = function(v) {{ const d=ds; const vs={{A:{{x:cen.x,y:cen.y-d,z:cen.z}},P:{{x:cen.x,y:cen.y+d,z:cen.z}},L:{{x:cen.x-d,y:cen.y,z:cen.z}},R:{{x:cen.x+d,y:cen.y,z:cen.z}},S:{{x:cen.x,y:cen.y,z:cen.z+d}},I:{{x:cen.x,y:cen.y,z:cen.z-d}}}}; if(vs[v]) ac(vs[v]); }};

function anim() {{ requestAnimationFrame(anim); ctrl.update(); ren.render(scene,cam); }} anim();
</script></body></html>"""

    def _build_slice_viewer_from_cache(vol_data, label_config, height=300):
        """Build multi-planar slice viewer (axial + coronal + sagittal) matching Part 1 quality."""
        if not vol_data:
            return None
        sx, sy, sz = vol_data["sx"], vol_data["sy"], vol_data["sz"]
        label_colors = {}
        for lid_str, cfg in label_config.items():
            label_colors[int(lid_str)] = {"r": cfg["rgb"][0], "g": cfg["rgb"][1], "b": cfg["rgb"][2], "name": cfg["name"]}
        lc_json = json.dumps(label_colors)
        return f"""<!DOCTYPE html><html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#1a1a1a; font-family:Inter,sans-serif; overflow:hidden; }}
.wrap {{ display:flex; width:100%; height:{height}px; gap:2px; padding:2px; }}
.panel {{ flex:1; display:flex; flex-direction:column; background:#000; border-radius:4px; overflow:hidden; }}
.panel .hdr {{ display:flex; justify-content:space-between; align-items:center;
    padding:3px 6px; background:#222; color:#aaa; font-size:10px; font-weight:600; flex-shrink:0; }}
.panel .hdr .info {{ color:#666; font-size:9px; font-family:monospace; }}
.cv-wrap {{ flex:1; display:flex; align-items:center; justify-content:center; background:#000; }}
.cv-wrap canvas {{ max-width:100%; max-height:100%; object-fit:contain; image-rendering:crisp-edges; -webkit-image-rendering:crisp-edges; -moz-image-rendering:crisp-edges; }}
.slider-bar {{ width:100%; height:18px; flex-shrink:0; background:#222; display:flex; align-items:center; padding:0 4px; }}
.slider-bar input {{ flex:1; height:3px; cursor:pointer; }}
</style></head><body>
<div class="wrap">
    <div class="panel"><div class="hdr"><span>Axial</span><span class="info" id="az">-</span></div>
        <div class="cv-wrap"><canvas id="ca"></canvas></div>
        <div class="slider-bar"><input type="range" id="sa" min="0" max="{sz-1}" value="{sz//2}"></div></div>
    <div class="panel"><div class="hdr"><span>Coronal</span><span class="info" id="cz">-</span></div>
        <div class="cv-wrap"><canvas id="cc"></canvas></div>
        <div class="slider-bar"><input type="range" id="sc" min="0" max="{sy-1}" value="{sy//2}"></div></div>
    <div class="panel"><div class="hdr"><span>Sagittal</span><span class="info" id="sz_">-</span></div>
        <div class="cv-wrap"><canvas id="cs"></canvas></div>
        <div class="slider-bar"><input type="range" id="ss" min="0" max="{sx-1}" value="{sx//2}"></div></div>
</div>
<script>
const sx={sx},sy={sy},sz={sz};
const ctRaw=Uint8Array.from(atob("{vol_data['ct_b64']}"),c=>c.charCodeAt(0));
const lbRaw=Uint8Array.from(atob("{vol_data['lb_b64']}"),c=>c.charCodeAt(0));
const lc={lc_json};
const alpha=0.45;

function getVoxel(x,y,z) {{ return x*sy*sz + y*sz + z; }}

function noSmooth(ctx) {{ ctx.imageSmoothingEnabled=false; ctx.webkitImageSmoothingEnabled=false; ctx.mozImageSmoothingEnabled=false; ctx.msImageSmoothingEnabled=false; }}

function drawAxial(z) {{
    const cv=document.getElementById('ca'); cv.width=sx; cv.height=sy;
    const ctx=cv.getContext('2d'); noSmooth(ctx);
    const img=ctx.createImageData(sx,sy);
    for(let y=0;y<sy;y++) for(let x=0;x<sx;x++) {{
        const i=getVoxel(x,y,z), p=(y*sx+x)*4, ct=ctRaw[i]||0, lb=lbRaw[i]||0;
        if(lb>0 && lc[lb]) {{ const c=lc[lb]; img.data[p]=ct*(1-alpha)+c.r*alpha|0; img.data[p+1]=ct*(1-alpha)+c.g*alpha|0; img.data[p+2]=ct*(1-alpha)+c.b*alpha|0; }}
        else {{ img.data[p]=ct; img.data[p+1]=ct; img.data[p+2]=ct; }}
        img.data[p+3]=255;
    }}
    ctx.putImageData(img,0,0);
    document.getElementById('az').textContent='Z:'+z+'/'+sz;
}}
function drawCoronal(y) {{
    const cv=document.getElementById('cc'); cv.width=sx; cv.height=sz;
    const ctx=cv.getContext('2d'); noSmooth(ctx);
    const img=ctx.createImageData(sx,sz);
    for(let z=0;z<sz;z++) for(let x=0;x<sx;x++) {{
        const i=getVoxel(x,y,z), p=(z*sx+x)*4, ct=ctRaw[i]||0, lb=lbRaw[i]||0;
        if(lb>0 && lc[lb]) {{ const c=lc[lb]; img.data[p]=ct*(1-alpha)+c.r*alpha|0; img.data[p+1]=ct*(1-alpha)+c.g*alpha|0; img.data[p+2]=ct*(1-alpha)+c.b*alpha|0; }}
        else {{ img.data[p]=ct; img.data[p+1]=ct; img.data[p+2]=ct; }}
        img.data[p+3]=255;
    }}
    ctx.putImageData(img,0,0);
    document.getElementById('cz').textContent='Y:'+y+'/'+sy;
}}
function drawSagittal(x) {{
    const cv=document.getElementById('cs'); cv.width=sy; cv.height=sz;
    const ctx=cv.getContext('2d'); noSmooth(ctx);
    const img=ctx.createImageData(sy,sz);
    for(let z=0;z<sz;z++) for(let y=0;y<sy;y++) {{
        const i=getVoxel(x,y,z), p=(z*sy+y)*4, ct=ctRaw[i]||0, lb=lbRaw[i]||0;
        if(lb>0 && lc[lb]) {{ const c=lc[lb]; img.data[p]=ct*(1-alpha)+c.r*alpha|0; img.data[p+1]=ct*(1-alpha)+c.g*alpha|0; img.data[p+2]=ct*(1-alpha)+c.b*alpha|0; }}
        else {{ img.data[p]=ct; img.data[p+1]=ct; img.data[p+2]=ct; }}
        img.data[p+3]=255;
    }}
    ctx.putImageData(img,0,0);
    document.getElementById('sz_').textContent='X:'+x+'/'+sx;
}}

const sa=document.getElementById('sa'),sc=document.getElementById('sc'),ss=document.getElementById('ss');
sa.oninput=function(){{drawAxial(+this.value)}};
sc.oninput=function(){{drawCoronal(+this.value)}};
ss.oninput=function(){{drawSagittal(+this.value)}};
drawAxial({sz//2}); drawCoronal({sy//2}); drawSagittal({sx//2});

// Mouse wheel on each canvas
document.getElementById('ca').onwheel=function(e){{e.preventDefault();let v=+sa.value+(e.deltaY>0?1:-1);v=Math.max(0,Math.min(sz-1,v));sa.value=v;drawAxial(v);}};
document.getElementById('cc').onwheel=function(e){{e.preventDefault();let v=+sc.value+(e.deltaY>0?1:-1);v=Math.max(0,Math.min(sy-1,v));sc.value=v;drawCoronal(v);}};
document.getElementById('cs').onwheel=function(e){{e.preventDefault();let v=+ss.value+(e.deltaY>0?1:-1);v=Math.max(0,Math.min(sx-1,v));ss.value=v;drawSagittal(v);}};
</script></body></html>"""

    def _highlight_coral_text(raw_text, ep, query_reasons=None):
        """Extract relevant clinical snippet and highlight terms that match the query reasons.
        query_reasons drives which words get highlighted so colors match the query."""
        # Build query-specific search terms from reasons
        query_terms = set()
        if query_reasons:
            for reason in query_reasons:
                # Extract meaningful words from reasons like "Vessels: SMA, SMV" or "KG Treatment: Gemcitabine"
                for word in re.findall(r'[A-Za-z][\w-]{2,}', reason):
                    if word.lower() not in {"the", "and", "with", "for", "from", "text", "treatment", "location",
                                              "phenotype", "resectability", "outcome", "metastasis", "confirmed",
                                              "documented", "performed", "positive", "node", "none", "n/a",
                                              "treated", "vessels", "match", "size"}:
                        query_terms.add(word)

        # Find the most relevant snippet — prioritize ASSESSMENT/PLAN, then query terms
        snippet = ""
        # First try clinical assessment sections (most relevant for oncologist)
        for marker in ["ASSESSMENT", "PLAN", "IMPRESSION", "FINDINGS"]:
            idx = raw_text.upper().find(marker)
            if idx >= 0:
                snippet = raw_text[idx:idx + 600]
                break
        # If no assessment section, search near query terms
        if not snippet and query_terms:
            best_idx = -1
            for term in query_terms:
                idx = raw_text.lower().find(term.lower())
                if idx >= 0 and (best_idx < 0 or idx < best_idx):
                    best_idx = idx
            if best_idx >= 0:
                start = max(0, best_idx - 100)
                snippet = raw_text[start:start + 600]
        if not snippet:
            snippet = raw_text[-600:] if len(raw_text) > 600 else raw_text

        # Escape HTML
        snippet = snippet.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        # Highlight query-matched terms in RED (primary - these match WHY the patient was retrieved)
        if query_terms:
            for term in sorted(query_terms, key=len, reverse=True):
                snippet = re.sub(
                    f'({re.escape(term)}\\w*)',
                    r'<mark style="background:rgba(239,68,68,0.2);color:#ef4444;padding:0 2px;border-radius:2px;font-weight:700;">\1</mark>',
                    snippet, flags=re.I)

        # Secondary highlights for context (visible on dark background)
        secondary = [
            (r'(?<!</mark>)\b(tumor|mass|lesion|adenocarcinoma)\b(?!<)', "#fca5a5", "rgba(239,68,68,0.1)"),
            (r'(?<!</mark>)\b(pancrea\w+)\b(?!<)', "#fde68a", "rgba(230,175,45,0.12)"),
        ]
        for pattern, fg, bg in secondary:
            snippet = re.sub(pattern, f'<mark style="background:{bg};color:{fg};padding:0 1px;border-radius:2px;">\\1</mark>', snippet, flags=re.I)

        return snippet

    def _build_integrated_kg(results, kg_data, max_patients=12):
        """Build a KG subgraph covering ONLY the matched patients.

        Uses the same terminal-type BFS as _patient_kg_subgraph: shared nodes
        (Treatment/Outcome/Organ/MetastasisSite/OntologyTerm) are included as
        hubs but never expanded through — so unrelated patients that happen to
        share a drug or organ never get pulled into the view.
        """
        patient_nodes = set(f"patient:pdac_{r['patient']['id']:03d}"
                            for r in results[:max_patients])
        nodes_map = kg_data.get("nodes", {})
        edges_list = kg_data.get("edges", [])
        if not patient_nodes:
            return {"nodes": {}, "edges": []}, patient_nodes

        include = set(patient_nodes)
        frontier = set(patient_nodes)
        for _ in range(3):
            nxt = set()
            for e in edges_list:
                if e.get("relation") in _PATIENT_KG_SKIP_RELATIONS:
                    continue
                src, tgt = e.get("source"), e.get("target")
                if src in frontier and tgt not in include:
                    nxt.add(tgt)
                elif tgt in frontier and src not in include:
                    nxt.add(src)
            if not nxt:
                break
            include |= nxt
            frontier = {n for n in nxt
                        if nodes_map.get(n, {}).get("type") not in _PATIENT_KG_TERMINAL_TYPES}

        fkg = {
            "nodes": {k: v for k, v in nodes_map.items() if k in include},
            "edges": [e for e in edges_list
                      if e["source"] in include and e["target"] in include
                      and e.get("relation") not in _PATIENT_KG_SKIP_RELATIONS],
        }
        return fkg, patient_nodes

    # ---- Build enhanced patient phenotype data using KG (curated) + context-checked NLP ----
    @st.cache_data(show_spinner=False)
    def _build_mmkg_phenotypes(_patients, _kg_data):
        """Build phenotype-enriched patient data using KG triples (curated) and
        context-checked NLP extraction. KG data is primary; NLP fills gaps."""
        enhanced = {}
        for pid, pp in _patients.items():
            tag = f"pdac_{pid:03d}"
            raw_lower = pp.get("raw_text", "").lower()

            # --- KG-derived phenotypes from unified MMKG ---
            # In unified KG: tumor locatedIn goes to `organ:PancreaticHead` etc with type="Organ", name="PancreaticHead";
            # Patient has direct `hasMetastasis` edges to `metastasis:pdac_XXX:Liver` nodes (type="Metastasis", site="Liver");
            # Patient receivedTreatment -> `drug:Gemcitabine` (type="Treatment", name="Gemcitabine").
            kg_locations = []
            kg_metastasis = []
            kg_treatments = []
            tn = f"tumor:{tag}"
            pn = f"patient:{tag}"
            nodes_lookup = _kg_data["nodes"]
            def _node_display(n):
                """Extract a human-readable label from a unified-KG node dict.
                Falls back from name → site → type so old-style nodes still work."""
                if not n: return ""
                return n.get("name") or n.get("site") or n.get("type", "")
            for e in _kg_data["edges"]:
                src, tgt, rel = e.get("source"), e.get("target"), e.get("relation")
                if src == tn and rel == "locatedIn":
                    loc_name = _node_display(nodes_lookup.get(tgt))
                    if loc_name and loc_name != "Organ": kg_locations.append(loc_name)
                elif src == pn and rel == "hasMetastasis":
                    # Patient -> Metastasis; read site from node
                    met_name = _node_display(nodes_lookup.get(tgt))
                    if met_name and met_name != "Metastasis": kg_metastasis.append(met_name)
                elif src == pn and rel == "receivedTreatment":
                    tx_name = _node_display(nodes_lookup.get(tgt))
                    if tx_name: kg_treatments.append(tx_name)

            # --- Context-checked vascular involvement (KG doesn't have this) ---
            vessels_involved = []
            if re.search(r'(sma|superior mesenteric artery).{0,50}(encas|abut|invad|involv|narrow|compres)', raw_lower) or \
               re.search(r'(encas|abut|invad|involv|narrow|compres).{0,50}(sma|superior mesenteric artery)', raw_lower):
                vessels_involved.append("SMA")
            if re.search(r'(smv|superior mesenteric vein).{0,50}(encas|abut|invad|involv|narrow|compres|thromb)', raw_lower) or \
               re.search(r'(encas|abut|invad|involv|narrow|compres|thromb).{0,50}(smv|superior mesenteric vein)', raw_lower):
                vessels_involved.append("SMV")
            if re.search(r'(celiac|celiac axis).{0,50}(encas|abut|invad|involv|narrow|compres)', raw_lower) or \
               re.search(r'(encas|abut|invad|involv|narrow|compres).{0,50}(celiac|celiac axis)', raw_lower):
                vessels_involved.append("Celiac Axis")
            if re.search(r'(portal vein).{0,50}(encas|abut|invad|involv|narrow|compres|thromb)', raw_lower) or \
               re.search(r'(encas|abut|invad|involv|narrow|compres|thromb).{0,50}(portal vein)', raw_lower):
                vessels_involved.append("Portal Vein")
            if re.search(r'(hepatic artery|common hepatic|cha\b).{0,50}(encas|abut|invad|involv|narrow|compres)', raw_lower) or \
               re.search(r'(encas|abut|invad|involv|narrow|compres).{0,50}(hepatic artery|common hepatic|cha\b)', raw_lower):
                vessels_involved.append("Hepatic Artery")

            # --- Resectability (context-checked) ---
            resectability = "Unknown"
            if re.search(r'borderline[\s-]*resectable', raw_lower):
                resectability = "Borderline Resectable"
            elif re.search(r'locally\s+advanced', raw_lower) and re.search(r'unresectable', raw_lower):
                resectability = "Locally Advanced (Unresectable)"
            elif re.search(r'locally\s+advanced', raw_lower):
                resectability = "Locally Advanced"
            elif "unresectable" in raw_lower:
                resectability = "Unresectable"
            elif "metastatic" in raw_lower:
                resectability = "Metastatic"

            # --- Outcome (context-checked, priority: Recurrence > Progression > Stable > Partial) ---
            outcome = "Unknown"
            if re.search(r'partial\s+response|partial\s+remission', raw_lower):
                outcome = "Partial Response"
            if re.search(r'stable\s+disease', raw_lower):
                outcome = "Stable Disease"
            if re.search(r'progressive\s+disease|disease\s+progression|progressed\s+on|worsening\s+metastatic|interval\s+increase|new\s+metastatic', raw_lower):
                outcome = "Progression"
            # Recurrence: confirm actual recurrence, not "r/o" or "no recurrence"
            if re.search(r'recurrence|recurrent\s+disease|cancer\s+recurred', raw_lower):
                # Check it's not negated
                _neg = re.search(r'(no\s+recurrence|r/o\s+recurrence|rule\s+out\s+recurrence|without\s+recurrence)', raw_lower)
                _pos = re.search(r'(evidence\s+of\s+recurrence|disease\s+recurrence|confirmed\s+recurrence|recurrent\s+disease|cancer\s+recurred)', raw_lower)
                if _pos or not _neg:
                    outcome = "Recurrence"

            # --- Biliary involvement ---
            biliary = bool(re.search(r'biliary\s+(obstruction|stent|dilat)|bile\s+duct\s+(obstruct|stent|dilat)|jaundice|cholangitis', raw_lower))

            # --- Aggressive phenotype ---
            aggressive = bool(re.search(r'infiltrative|diffuse|poorly\s+differentiated|undifferentiated|aggressive', raw_lower))

            # --- Neoadjuvant ---
            neoadjuvant = "neoadjuvant" in raw_lower

            # --- Surgery ---
            surgery = bool(re.search(r'whipple|pancreaticoduodenectomy|distal\s+pancreatectomy|surgical\s+resection', raw_lower))

            # --- Tumor size (numeric, validated - exclude patient height, non-tumor measurements) ---
            tumor_size_cm = None
            _raw_text = pp.get("raw_text", "")
            # Try to find tumor-specific size first (near "tumor", "mass", "lesion", "pancrea")
            _size_m = re.search(r'(?:tumor|mass|lesion|pancrea\w*).{0,40}?(\d+\.?\d*)\s*(?:x\s*\d+\.?\d*\s*(?:x\s*\d+\.?\d*)?)?\s*cm', _raw_text, re.I)
            if not _size_m:
                # Fallback: any cm measurement but exclude height/weight context
                _size_m = re.search(r'(?<!Ht\s)(?<!height\s)(?<!tall\s)(\d+\.?\d*)\s*(?:x\s*\d+\.?\d*\s*(?:x\s*\d+\.?\d*)?)?\s*cm', _raw_text, re.I)
            if _size_m:
                try:
                    val = float(_size_m.group(1))
                    if 0.5 <= val <= 15.0:  # tighter upper bound
                        tumor_size_cm = val
                except ValueError:
                    pass

            enhanced[pid] = {
                **pp,
                "kg_locations": kg_locations,
                "kg_metastasis": kg_metastasis,
                "kg_treatments": kg_treatments,
                "vessels_involved": vessels_involved,
                "resectability": resectability,
                "outcome": outcome,
                "biliary": biliary,
                "aggressive": aggressive,
                "neoadjuvant": neoadjuvant,
                "surgery": surgery,
                "tumor_size_cm": tumor_size_cm,
            }
        return enhanced

    enh_patients = _build_mmkg_phenotypes(patients, kg_data)

    # ========================================================================
    # DYNAMIC SEMANTIC QUERY PARSER
    # ========================================================================
    # Maps free-text user input to structured filters over the phenotype dict.
    # Every entry: (list of lowercase patterns, canonical value). Patterns use
    # word-boundary regex so "head" doesn't match "forehead".
    _MMKG_VOCAB = {
        "locations": [
            ([r"pancreatic\s*head", r"head\s*of\s*(?:the\s*)?pancreas", r"\bhead\s*(?:mass|tumor|lesion)\b", r"\bhead\b"], "PancreaticHead"),
            ([r"pancreatic\s*body", r"body\s*of\s*(?:the\s*)?pancreas", r"\bbody\s*(?:mass|tumor|lesion)\b"], "PancreaticBody"),
            ([r"pancreatic\s*tail", r"tail\s*of\s*(?:the\s*)?pancreas", r"distal\s*pancreas", r"\btail\s*(?:mass|tumor|lesion)\b"], "PancreaticTail"),
        ],
        "metastasis": [
            ([r"liver\s*met\w*", r"hepatic\s*met\w*", r"\bliver\s*(?:metastas|lesion|involvement|disease)", r"mets\s+to\s+(?:the\s+)?liver", r"\bhepatic\s+lesion"], "Liver"),
            ([r"lung\s*met\w*", r"pulmonary\s*met\w*", r"pulmonary\s*nodul", r"\blung\s*metastas"], "Lung"),
            ([r"lymph\s*node", r"\bnodal\b", r"\bLN\b", r"node[-\s]positive"], "LymphNode"),
        ],
        "treatments": [
            ([r"\bfolfirinox\b", r"\bfolfox\b"], "FOLFIRINOX"),
            ([r"\bgemcitabine\b", r"\bgemzar\b", r"\bgem\b(?!\w)"], "Gemcitabine"),
            ([r"\babraxane\b", r"nab[-\s]?paclitaxel", r"\bnab[-\s]?P\b"], "Abraxane"),
            ([r"\boxaliplatin\b"], "Oxaliplatin"),
            ([r"\birinotecan\b", r"\bonivyde\b", r"\bnal[-\s]?IRI\b"], "Irinotecan"),
            ([r"\b5[-\s]?FU\b", r"fluorouracil", r"leucovorin"], "Fluorouracil"),
        ],
        "vessels": [
            ([r"\bSMA\b", r"superior\s*mesenteric\s*artery"], "SMA"),
            ([r"\bSMV\b", r"superior\s*mesenteric\s*vein"], "SMV"),
            ([r"celiac\s*axis", r"\bceliac\b", r"celiac\s*trunk"], "Celiac Axis"),
            ([r"portal\s*vein", r"\bMPV\b"], "Portal Vein"),
            ([r"hepatic\s*artery", r"\bCHA\b", r"common\s*hepatic"], "Hepatic Artery"),
            # Generic vascular mentions imply "any vessel involvement"
        ],
        "resectability": [
            ([r"borderline"], "Borderline Resectable"),
            ([r"locally\s*advanced\b(?!.*unresectable)"], "Locally Advanced"),
            ([r"locally\s*advanced.*unresectable"], "Locally Advanced (Unresectable)"),
            ([r"\bmetastatic\b", r"stage\s*IV\b"], "Metastatic"),
            ([r"\bunresectable\b"], "Unresectable"),
            ([r"(?<!un)resectable"], "Resectable"),
        ],
        "outcome": [
            ([r"recurrence", r"recurred", r"recurrent\s*disease"], "Recurrence"),
            ([r"progression", r"progressed", r"progressive\s*disease"], "Progression"),
            ([r"stable\s*disease"], "Stable Disease"),
            ([r"partial\s*response", r"partial\s*remission"], "Partial Response"),
        ],
        "flags": [
            ([r"aggressive", r"infiltrative", r"poorly\s*differentiated", r"undifferentiated", r"high[-\s]*grade"], "aggressive"),
            ([r"biliary", r"jaundice", r"\bstent\b", r"cholangitis", r"bile\s*duct"], "biliary"),
            ([r"neoadjuvant"], "neoadjuvant"),
            ([r"\bwhipple\b", r"pancreaticoduodenectomy", r"distal\s*pancreatectomy", r"surgical\s*resection", r"\bsurgery\b"], "surgery"),
        ],
    }
    # Generic vessel-any: if user mentions "vascular" / "vessel" / "encasement"
    # without naming a specific vessel, interpret as "any vessel involved".
    _VESSEL_GENERIC_RE = re.compile(r"\bvascul(?:ar|ature)\b|\bvessels?\b|encas|abutment|invad", re.I)
    # Tumor size extractors — >N cm, <N cm, large/small
    _SIZE_GT_RE = re.compile(r">\s*(\d+(?:\.\d+)?)\s*cm", re.I)
    _SIZE_LT_RE = re.compile(r"<\s*(\d+(?:\.\d+)?)\s*cm", re.I)
    _SIZE_LARGE_RE = re.compile(r"\blarge\s+(?:tumor|mass|lesion)", re.I)
    _SIZE_SMALL_RE = re.compile(r"\bsmall\s+(?:tumor|mass|lesion)", re.I)

    def _parse_mmkg_query(text):
        """Parse a free-text clinical query into structured filters.

        Returns a dict like:
          {"locations": ["PancreaticHead"], "metastasis": ["Liver"],
           "treatments": ["FOLFIRINOX"], "vessels": ["SMA"], "vessel_any": True,
           "resectability": ["Borderline Resectable"], "outcome": ["Progression"],
           "flags": {"biliary"}, "size_min_cm": 4.0, "size_max_cm": None,
           "raw": "...", "unmatched_terms": [...]}
        """
        out = {
            "locations": [], "metastasis": [], "treatments": [], "vessels": [],
            "vessel_any": False, "resectability": [], "outcome": [],
            "flags": set(), "size_min_cm": None, "size_max_cm": None,
            "raw": text, "matched_spans": [],
        }
        if not text or not text.strip():
            return out
        low = text.lower()

        def _scan(field, canonical_list, dest_key, single_value=False):
            """Scan the query for each canonical. In single_value mode (for
            fields where a patient has exactly one value like resectability /
            outcome) the first match wins and subsequent canonicals are
            skipped. In multi-value mode (locations, treatments, etc.) every
            matching canonical is added."""
            for patterns, canonical in canonical_list:
                for pat in patterns:
                    if re.search(pat, low, re.I):
                        if canonical not in out[dest_key]:
                            out[dest_key].append(canonical)
                            out["matched_spans"].append((field, canonical))
                        if single_value:
                            return
                        break
        _scan("location",      _MMKG_VOCAB["locations"],     "locations")
        _scan("metastasis",    _MMKG_VOCAB["metastasis"],    "metastasis")
        _scan("treatment",     _MMKG_VOCAB["treatments"],    "treatments")
        _scan("vessel",        _MMKG_VOCAB["vessels"],       "vessels")
        _scan("resectability", _MMKG_VOCAB["resectability"], "resectability", single_value=True)
        _scan("outcome",       _MMKG_VOCAB["outcome"],       "outcome",       single_value=True)

        # Context rule: if the query mentions "metastatic"/"metastasis"/"mets"
        # and also names a metastasis-capable organ without the explicit "met"
        # suffix, infer that organ as a metastasis site.
        _is_met_context = bool(re.search(r"\bmetasta\w*\b|\bmets\b|stage\s*IV\b", low, re.I))
        if _is_met_context:
            if re.search(r"\bliver\b", low, re.I) and "Liver" not in out["metastasis"]:
                out["metastasis"].append("Liver")
                out["matched_spans"].append(("metastasis", "Liver (from context)"))
            if re.search(r"\blung\b", low, re.I) and "Lung" not in out["metastasis"]:
                out["metastasis"].append("Lung")
                out["matched_spans"].append(("metastasis", "Lung (from context)"))

        for patterns, flag in _MMKG_VOCAB["flags"]:
            if any(re.search(p, low, re.I) for p in patterns):
                out["flags"].add(flag)
                out["matched_spans"].append(("flag", flag))

        # Generic vessel mention (if no specific vessel named)
        if not out["vessels"] and _VESSEL_GENERIC_RE.search(low):
            out["vessel_any"] = True
            out["matched_spans"].append(("vessel", "any"))

        # Tumor size constraints
        m = _SIZE_GT_RE.search(low)
        if m:
            out["size_min_cm"] = float(m.group(1))
            out["matched_spans"].append(("size", f">{m.group(1)} cm"))
        m = _SIZE_LT_RE.search(low)
        if m:
            out["size_max_cm"] = float(m.group(1))
            out["matched_spans"].append(("size", f"<{m.group(1)} cm"))
        if _SIZE_LARGE_RE.search(low) and out["size_min_cm"] is None:
            out["size_min_cm"] = 4.0
            out["matched_spans"].append(("size", "large (>=4 cm)"))
        if _SIZE_SMALL_RE.search(low) and out["size_max_cm"] is None:
            out["size_max_cm"] = 2.0
            out["matched_spans"].append(("size", "small (<=2 cm)"))

        return out

    def _apply_mmkg_filters(enh_patients, F):
        """Apply a parsed filter dict to enh_patients. AND semantics across
        fields, OR semantics within a field (any of the listed drugs, etc.).

        Returns a list of {patient, reasons, phenotype_path, _pancreas_match,
        _lits_match, _flare_match} dicts compatible with the existing result
        card renderer.
        """
        has_any_filter = any([
            F["locations"], F["metastasis"], F["treatments"], F["vessels"],
            F["vessel_any"], F["resectability"], F["outcome"], F["flags"],
            F["size_min_cm"] is not None, F["size_max_cm"] is not None,
        ])
        results = []
        for pid, ep in enh_patients.items():
            if has_any_filter:
                # Strict AND everywhere — within a field every listed value must be
                # present on the patient, and across fields every listed field must
                # match. This gives precise, defensible retrieval for demos.
                reasons = []
                if F["locations"]:
                    req = set(F["locations"])
                    if not req.issubset(set(ep["kg_locations"])): continue
                    reasons.append(f"Location: {', '.join(sorted(req))}")
                if F["metastasis"]:
                    req = set(F["metastasis"])
                    if not req.issubset(set(ep["kg_metastasis"])): continue
                    reasons.append(f"Metastasis: {', '.join(sorted(req))}")
                if F["treatments"]:
                    req = set(F["treatments"])
                    if not req.issubset(set(ep["kg_treatments"])): continue
                    reasons.append(f"Treatment: {', '.join(sorted(req))}")
                if F["vessels"]:
                    req = set(F["vessels"])
                    if not req.issubset(set(ep["vessels_involved"])): continue
                    reasons.append(f"Vessel: {', '.join(sorted(req))}")
                elif F["vessel_any"]:
                    if not ep["vessels_involved"]: continue
                    reasons.append(f"Vessel (any): {', '.join(ep['vessels_involved'])}")
                if F["resectability"]:
                    if ep.get("resectability") not in F["resectability"]: continue
                    reasons.append(f"Resectability: {ep['resectability']}")
                if F["outcome"]:
                    if ep.get("outcome") not in F["outcome"]: continue
                    reasons.append(f"Outcome: {ep['outcome']}")
                if F["flags"]:
                    missing = [f for f in F["flags"] if not ep.get(f)]
                    if missing: continue
                    reasons.append(f"Phenotype: {', '.join(sorted(F['flags']))}")
                if F["size_min_cm"] is not None:
                    s = ep.get("tumor_size_cm")
                    if s is None or s < F["size_min_cm"]: continue
                    reasons.append(f"Size ≥ {F['size_min_cm']:.1f} cm (actual {s:.1f})")
                if F["size_max_cm"] is not None:
                    s = ep.get("tumor_size_cm")
                    if s is None or s > F["size_max_cm"]: continue
                    reasons.append(f"Size ≤ {F['size_max_cm']:.1f} cm (actual {s:.1f})")
            else:
                continue  # no filters → no match

            phenotype_path = ["Dynamic KG query"]
            if F["locations"]: phenotype_path.append(f"Location={'|'.join(F['locations'])}")
            if F["metastasis"]: phenotype_path.append(f"Met={'|'.join(F['metastasis'])}")
            if F["treatments"]: phenotype_path.append(f"Tx={'|'.join(F['treatments'])}")

            # Set display flags so LiTS/CT evidence blocks render appropriately
            wants_liver = "Liver" in F["metastasis"] or "Liver" in ep.get("kg_metastasis", [])
            results.append({
                "patient": ep,
                "reasons": reasons,
                "phenotype_path": phenotype_path,
                "_matched": True,
                "_pancreas_match": True,
                "_lits_match": bool(wants_liver),
                "_flare_match": False,
            })
        return results

    # ---- Structured query executor using KG + phenotype data ----
    def _execute_mmkg_query(query_id, enh_patients, kg_data):
        """Execute a structured MMKG query. Returns list of {patient, reasons, phenotype_path}."""
        results = []
        for pid, ep in enh_patients.items():
            reasons = []
            phenotype = []

            if query_id == 0:  # Borderline resectable with vascular involvement
                if "Borderline" not in ep["resectability"]: continue
                if not ep["vessels_involved"]: continue
                reasons.append(f"Resectability: {ep['resectability']}")
                reasons.append(f"Vessels: {', '.join(ep['vessels_involved'])}")
                phenotype = ["CT: Vascular proximity", "Text: Borderline resectable"]

            elif query_id == 1:  # Locally advanced unresectable with major vascular invasion
                if "Locally Advanced" not in ep["resectability"]: continue
                if not ep["vessels_involved"]: continue
                reasons.append(f"Resectability: {ep['resectability']}")
                reasons.append(f"Vessels: {', '.join(ep['vessels_involved'])}")
                phenotype = ["CT: Major vessel encasement", "Text: Locally advanced"]

            elif query_id == 2:  # Multifocal pancreatic disease (multiple KG segments)
                if len(ep["kg_locations"]) < 2: continue
                reasons.append(f"KG Locations: {', '.join(ep['kg_locations'])}")
                phenotype = ["CT: Multi-segment disease", "KG: Multiple locatedIn edges"]

            elif query_id == 3:  # Biliary obstruction / stent-related (head + biliary)
                has_head = "PancreaticHead" in ep["kg_locations"]
                if not has_head: continue
                if not ep["biliary"]: continue
                reasons.append("KG Location: Pancreatic Head")
                reasons.append("Text: Biliary obstruction/stent")
                phenotype = ["CT: Head mass phenotype", "Text: Biliary involvement"]

            elif query_id == 4:  # Aggressive local tumor phenotype
                is_aggressive = ep["aggressive"]
                is_large = ep["tumor_size_cm"] is not None and ep["tumor_size_cm"] >= 4.0
                if not (is_aggressive or is_large): continue
                if is_aggressive: reasons.append("Phenotype: Infiltrative/poorly differentiated")
                if is_large: reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                phenotype = ["CT: Large/infiltrative morphology", "Text: Aggressive features"]

            elif query_id == 5:  # First-line Gem + nab-paclitaxel (KG: Abraxane+Gem, no FOLFIRINOX)
                has_gem = "Gemcitabine" in ep["kg_treatments"]
                has_abr = "Abraxane" in ep["kg_treatments"]
                has_folf = "FOLFIRINOX" in ep["kg_treatments"]
                if not (has_gem and has_abr and not has_folf): continue
                reasons.append("KG Treatment: Gemcitabine + Abraxane (first-line)")
                reasons.append("No prior FOLFIRINOX in KG")
                phenotype = ["KG: receivedTreatment Gem+Abr", "Text: First-line regimen"]

            elif query_id == 6:  # Metastatic with liver metastasis (KG-confirmed)
                if "Liver" not in ep["kg_metastasis"]: continue
                if "Metastatic" not in ep["resectability"] and (ep.get("stage") or "") not in ["Stage IV"]: continue
                reasons.append("KG Metastasis: Liver (confirmed)")
                reasons.append(f"Resectability: {ep['resectability']}")
                if "LymphNode" in ep["kg_metastasis"]:
                    reasons.append("KG Metastasis: Lymph Node")
                phenotype = ["KG: hasMetastasis Liver", "Text: Metastatic disease"]

            elif query_id == 7:  # Vascular involvement + gemcitabine-based therapy
                if not ep["vessels_involved"]: continue
                has_gem = "Gemcitabine" in ep["kg_treatments"]
                if not has_gem: continue
                reasons.append(f"Vessels: {', '.join(ep['vessels_involved'])}")
                reasons.append("KG Treatment: Gemcitabine-based")
                phenotype = ["CT: Vascular encasement phenotype", "KG: receivedTreatment Gemcitabine"]

            elif query_id == 8:  # Node-positive + multi-agent chemo (KG: LymphNode + >=3 agents)
                if "LymphNode" not in ep["kg_metastasis"]: continue
                if len(ep["kg_treatments"]) < 3: continue
                reasons.append("KG Metastasis: Lymph Node positive")
                reasons.append(f"KG Treatments ({len(ep['kg_treatments'])}): {', '.join(ep['kg_treatments'])}")
                phenotype = ["KG: hasMetastasis LymphNode", "KG: Multiple treatment agents"]

            elif query_id == 9:  # Neoadjuvant therapy before surgery
                if not ep["neoadjuvant"]: continue
                reasons.append("Text: Neoadjuvant therapy documented")
                if ep["surgery"]:
                    reasons.append("Text: Surgical procedure performed")
                phenotype = ["Text: Neoadjuvant + surgery pathway", "KG: Treatment sequence"]

            elif query_id == 10:  # I2C: Vascular -> Treatment response
                if not ep["vessels_involved"]: continue
                has_gem = "Gemcitabine" in ep["kg_treatments"]
                if not has_gem: continue
                if ep["outcome"] == "Unknown": continue
                reasons.append(f"CT Phenotype: {', '.join(ep['vessels_involved'])}")
                reasons.append(f"Outcome: {ep['outcome']}")
                phenotype = ["CT: Vascular phenotype -> Text: Treatment + Outcome"]

            elif query_id == 11:  # I2C: Tumor size -> Treatment selection
                if ep["tumor_size_cm"] is None: continue
                if not ep["kg_treatments"]: continue
                reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                reasons.append(f"KG Treatments: {', '.join(ep['kg_treatments'])}")
                phenotype = ["CT: Tumor size phenotype -> KG: Treatment selection"]

            elif query_id == 12:  # I2C: Anatomical location -> Clinical decisions (Head vs Tail contrast)
                has_head = "PancreaticHead" in ep["kg_locations"]
                has_tail = "PancreaticTail" in ep["kg_locations"]
                if not (has_head or has_tail): continue
                # Only include patients with clear head OR tail (not both, to show contrast)
                if has_head and has_tail: continue
                loc_label = "Head" if has_head else "Tail"
                reasons.append(f"KG Location: Pancreatic {loc_label}")
                reasons.append(f"KG Treatments: {', '.join(ep['kg_treatments'])}")
                phenotype = [f"CT: Pancreatic {loc_label} phenotype -> KG: Treatment decisions"]

            elif query_id == 13:  # C2I: Recurrence -> Imaging patterns
                if ep["outcome"] != "Recurrence": continue
                reasons.append("Outcome: Recurrence")
                reasons.append(f"KG Location: {', '.join(ep['kg_locations']) or 'N/A'}")
                if ep["tumor_size_cm"]:
                    reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                phenotype = ["Text: Recurrence outcome -> CT: Imaging phenotype"]

            elif query_id == 14:  # C2I: Treatment response -> CT changes
                if "FOLFIRINOX" not in ep["kg_treatments"]: continue
                if ep["outcome"] == "Unknown": continue
                # Focus on patients with documented size to show CT phenotype change
                if ep["tumor_size_cm"] is None: continue
                reasons.append(f"KG Treatment: FOLFIRINOX")
                reasons.append(f"Outcome: {ep['outcome']}")
                reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                phenotype = ["Text: FOLFIRINOX response -> CT: Tumor phenotype changes"]

            # --- NEW I2C queries (17-23) ---
            elif query_id == 17:  # I2C: Multi-segment -> Metastasis burden
                if len(ep["kg_locations"]) < 2: continue
                if not ep["kg_metastasis"]: continue
                reasons.append(f"KG Locations: {', '.join(ep['kg_locations'])}")
                reasons.append(f"KG Metastasis: {', '.join(ep['kg_metastasis'])}")
                phenotype = ["CT: Multi-segment phenotype -> KG: Metastasis burden"]
            elif query_id == 18:  # I2C: Large tumor -> Outcome
                if ep["tumor_size_cm"] is None or ep["tumor_size_cm"] < 4.0: continue
                if ep["outcome"] == "Unknown": continue
                reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                reasons.append(f"Outcome: {ep['outcome']}")
                phenotype = ["CT: Large tumor phenotype -> Text: Outcome correlation"]
            elif query_id == 19:  # I2C: Head location -> Biliary
                if "PancreaticHead" not in ep["kg_locations"]: continue
                if not ep["biliary"]: continue
                reasons.append("KG Location: PancreaticHead")
                reasons.append("Text: Biliary complication")
                phenotype = ["CT: Head mass phenotype -> Text: Biliary complications"]
            elif query_id == 20:  # I2C: Aggressive morphology -> Treatment intensity
                if not ep["aggressive"]: continue
                if len(ep["kg_treatments"]) < 2: continue
                reasons.append("Phenotype: Aggressive morphology")
                reasons.append(f"KG Treatments: {', '.join(ep['kg_treatments'])}")
                phenotype = ["CT: Aggressive phenotype -> KG: Treatment intensity"]
            elif query_id == 21:  # I2C: Vascular encasement -> Resectability
                if not ep["vessels_involved"]: continue
                reasons.append(f"Vessels: {', '.join(ep['vessels_involved'])}")
                reasons.append(f"Resectability: {ep['resectability']}")
                phenotype = ["CT: Vascular encasement -> Text: Resectability determination"]
            elif query_id == 22:  # I2C: Tumor size -> Surgical candidacy
                if ep["tumor_size_cm"] is None: continue
                if not ep["surgery"]: continue
                reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                reasons.append("Text: Surgical procedure performed")
                phenotype = ["CT: Tumor size phenotype -> Text: Surgical candidacy"]
            elif query_id == 23:  # I2C: Multi-vessel -> Outcome
                if len(ep["vessels_involved"]) < 2: continue
                if ep["outcome"] == "Unknown": continue
                reasons.append(f"Vessels: {', '.join(ep['vessels_involved'])}")
                reasons.append(f"Outcome: {ep['outcome']}")
                phenotype = ["CT: Multi-vessel phenotype -> Text: Outcome"]

            # --- NEW C2I queries (24-31) ---
            elif query_id == 24:  # C2I: Neoadjuvant -> Tumor size
                if not ep["neoadjuvant"]: continue
                if ep["tumor_size_cm"] is None: continue
                reasons.append("Text: Neoadjuvant therapy")
                reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                phenotype = ["Text: Neoadjuvant treatment -> CT: Tumor size phenotype"]
            elif query_id == 25:  # C2I: Gem+Abraxane -> Imaging
                if "Gemcitabine" not in ep["kg_treatments"]: continue
                if "Abraxane" not in ep["kg_treatments"]: continue
                if ep["tumor_size_cm"] is None: continue
                reasons.append("KG Treatment: Gemcitabine + Abraxane")
                reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                phenotype = ["KG: Gem+Abraxane treatment -> CT: Imaging patterns"]
            elif query_id == 26:  # C2I: Stable disease -> CT features
                if ep["outcome"] != "Stable Disease": continue
                reasons.append("Outcome: Stable Disease")
                reasons.append(f"KG Location: {', '.join(ep['kg_locations']) or 'N/A'}")
                phenotype = ["Text: Stable disease outcome -> CT: Imaging features"]
            elif query_id == 27:  # C2I: Progression -> Imaging
                if ep["outcome"] != "Progression": continue
                reasons.append("Outcome: Progression")
                reasons.append(f"KG Location: {', '.join(ep['kg_locations']) or 'N/A'}")
                phenotype = ["Text: Disease progression -> CT: Imaging evolution"]
            elif query_id == 28:  # C2I: Node-positive -> Anatomical distribution
                if "LymphNode" not in ep["kg_metastasis"]: continue
                if not ep["kg_locations"]: continue
                reasons.append("KG Metastasis: Lymph Node")
                reasons.append(f"KG Location: {', '.join(ep['kg_locations'])}")
                phenotype = ["KG: Node-positive -> CT: Anatomical distribution"]
            elif query_id == 29:  # C2I: Biliary -> Head imaging
                if not ep["biliary"]: continue
                if "PancreaticHead" not in ep["kg_locations"]: continue
                reasons.append("Text: Biliary intervention")
                reasons.append("KG Location: PancreaticHead")
                phenotype = ["Text: Biliary complication -> CT: Head imaging phenotype"]
            elif query_id == 30:  # C2I: Multi-agent chemo -> Tumor response
                if len(ep["kg_treatments"]) < 3: continue
                if ep["tumor_size_cm"] is None: continue
                reasons.append(f"KG Treatments ({len(ep['kg_treatments'])}): {', '.join(ep['kg_treatments'])}")
                reasons.append(f"CT Size: {ep['tumor_size_cm']:.1f} cm")
                phenotype = ["KG: Multi-agent chemo -> CT: Tumor response imaging"]
            elif query_id == 31:  # C2I: Surgery -> Post-op imaging
                if not ep["surgery"]: continue
                if not ep["kg_locations"]: continue
                reasons.append("Text: Surgical resection")
                reasons.append(f"KG Location: {', '.join(ep['kg_locations'])}")
                phenotype = ["Text: Post-surgical -> CT: Imaging phenotype"]

            else:
                continue  # unknown query_id — skip patient

            # Per-modality match flags: each modality block renders only if its data
            # contributes evidence to the query.
            _ph_joined = " | ".join(phenotype).lower()
            _reasons_joined = " | ".join(reasons).lower()
            _both = _ph_joined + " " + _reasons_joined
            _pancreas_match = any(tok in _both for tok in (
                "ct:", "ct ", "pancreatic", "location", "size", "vessel", "morphology",
                "phenotype", "infiltrative", "head mass", "tail", "body"
            ))
            _lits_match = ("Liver" in ep.get("kg_metastasis", [])
                           or "liver" in _both or "metasta" in _both)
            # FLARE23 is fully disabled — the application is scoped to Task07
            # Pancreas + LiTS + CORAL PDAC only. Leaving the flag false
            # short-circuits every downstream FLARE23 card/metric/expander.
            _flare_match = False

            results.append({
                "patient": ep,
                "reasons": reasons,
                "phenotype_path": phenotype,
                "_matched": True,
                "_pancreas_match": _pancreas_match or True,  # pancreas CT is primary; always show for matched
                "_lits_match": _lits_match,
                "_flare_match": _flare_match,
            })

        return results

    # ---- Query definitions (from docx) ----
    MMKG_QUERIES = [
        # --- 10 Cohort queries ---
        {"id": 0, "type": "Cohort", "title": "Borderline resectable with vascular involvement",
         "query": "Find pancreatic cancer patients with borderline resectable disease showing vascular abutment or encasement"},
        {"id": 1, "type": "Cohort", "title": "Locally advanced unresectable with major vascular invasion",
         "query": "Which patients have locally advanced pancreatic cancer with major vascular invasion?"},
        {"id": 2, "type": "Cohort", "title": "Multifocal pancreatic disease",
         "query": "Show patients with multifocal pancreatic lesions involving more than one pancreatic segment"},
        {"id": 3, "type": "Cohort", "title": "Biliary obstruction / stent-related disease",
         "query": "Which patients have a pancreatic head mass causing or threatening biliary obstruction?"},
        {"id": 4, "type": "Cohort", "title": "Aggressive local tumor phenotype",
         "query": "Show patients with large infiltrative pancreatic mass concerning for aggressive local disease"},
        {"id": 5, "type": "Cohort", "title": "First-line gemcitabine plus nab-paclitaxel",
         "query": "Find pancreatic cancer patients who received first-line gemcitabine plus nab-paclitaxel"},
        {"id": 6, "type": "Cohort", "title": "Metastatic disease with liver involvement",
         "query": "Show patients with metastatic pancreatic cancer with KG-confirmed liver metastasis"},
        {"id": 7, "type": "Cohort", "title": "Vascular involvement + gemcitabine therapy",
         "query": "Find pancreatic cancer patients with vascular involvement who received gemcitabine-based chemotherapy"},
        {"id": 8, "type": "Cohort", "title": "Node-positive disease + multi-agent chemotherapy",
         "query": "Show patients with node-positive pancreatic cancer who received 3+ agent combination chemotherapy"},
        {"id": 9, "type": "Cohort", "title": "Neoadjuvant therapy before surgery",
         "query": "Find pancreatic cancer patients who received neoadjuvant chemotherapy prior to surgical evaluation"},
        # --- 10 Imaging-to-Clinical queries ---
        {"id": 10, "type": "I2C", "title": "Vascular phenotype -> Treatment response",
         "query": "Identify patients with vascular involvement who were treated with gemcitabine-based therapy and assess outcomes"},
        {"id": 11, "type": "I2C", "title": "Tumor size phenotype -> Treatment selection",
         "query": "How does tumor size influence treatment selection in pancreatic cancer?"},
        {"id": 12, "type": "I2C", "title": "Anatomical location -> Clinical decisions",
         "query": "What treatment decisions are associated with tumor location in the pancreatic head vs tail?"},
        {"id": 17, "type": "I2C", "title": "Multi-segment disease -> Metastasis burden",
         "query": "Do patients with tumors spanning multiple pancreatic segments show higher metastasis burden?"},
        {"id": 18, "type": "I2C", "title": "Large tumor (>4cm) -> Outcome correlation",
         "query": "How does large tumor size (>4cm on CT) correlate with clinical outcomes?"},
        {"id": 19, "type": "I2C", "title": "Head location -> Biliary complications",
         "query": "Which pancreatic head tumors are associated with biliary obstruction or stenting?"},
        {"id": 20, "type": "I2C", "title": "Aggressive morphology -> Treatment intensity",
         "query": "Do patients with aggressive tumor morphology receive more intensive treatment regimens?"},
        {"id": 21, "type": "I2C", "title": "Vascular encasement -> Resectability",
         "query": "How does vascular encasement on CT determine resectability classification?"},
        {"id": 22, "type": "I2C", "title": "Tumor size -> Surgical candidacy",
         "query": "What tumor size range is associated with surgical candidacy?"},
        {"id": 23, "type": "I2C", "title": "Multi-vessel involvement -> Outcome",
         "query": "How does involvement of multiple vessels affect patient outcomes?"},
        # --- 10 Clinical-to-Imaging queries ---
        {"id": 13, "type": "C2I", "title": "Recurrence -> Imaging phenotype patterns",
         "query": "Identify imaging features associated with patients who developed recurrence after chemotherapy"},
        {"id": 14, "type": "C2I", "title": "FOLFIRINOX response -> CT phenotype changes",
         "query": "What imaging changes are observed in patients responding to FOLFIRINOX?"},
        {"id": 24, "type": "C2I", "title": "Neoadjuvant response -> Tumor size phenotype",
         "query": "What are the imaging tumor size patterns in patients who received neoadjuvant therapy?"},
        {"id": 25, "type": "C2I", "title": "Gem+Abraxane therapy -> Imaging patterns",
         "query": "What imaging features are seen in patients treated with gemcitabine plus abraxane?"},
        {"id": 26, "type": "C2I", "title": "Stable disease -> CT features",
         "query": "What CT imaging features characterize patients with stable disease?"},
        {"id": 27, "type": "C2I", "title": "Progressive disease -> Imaging evolution",
         "query": "What imaging changes are associated with disease progression?"},
        {"id": 28, "type": "C2I", "title": "Node-positive -> Anatomical distribution",
         "query": "What is the anatomical distribution of tumors in node-positive patients?"},
        {"id": 29, "type": "C2I", "title": "Biliary intervention -> Imaging changes",
         "query": "What imaging phenotypes are seen in patients requiring biliary intervention?"},
        {"id": 30, "type": "C2I", "title": "Multi-agent chemo -> Tumor response imaging",
         "query": "What tumor size patterns are seen in patients receiving 3+ agent chemotherapy?"},
        {"id": 31, "type": "C2I", "title": "Surgical resection -> Post-op imaging",
         "query": "What are the imaging phenotypes of patients who underwent surgical resection?"},
    ]

    # ---- Phenotype bridge header ----
    _n_nodes = len(kg_data['nodes'])
    _n_edges = len(kg_data['edges'])
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0d1b2a,#132742);border-radius:12px;padding:14px 20px;border:1px solid rgba(255,255,255,0.06);margin-bottom:10px;">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
            <div style="width:28px;height:28px;border-radius:7px;background:linear-gradient(135deg,#3b82f6,#8b5cf6);display:flex;align-items:center;justify-content:center;font-weight:800;font-size:10px;color:white;">MM</div>
            <span style="font-size:1.05em;font-weight:700;color:#f1f5f9;">MMKG</span>
            <span style="background:rgba(217,119,6,0.15);color:#fbbf24;padding:2px 10px;border-radius:12px;font-size:0.7em;font-weight:600;">Phenotype-Driven Fusion</span>
        </div>
        <p style="color:#94a3b8;font-size:0.76em;line-height:1.5;margin:0;">
        <b style="color:#fbbf24;">Phenotype</b> bridges CT imaging (VKG) and clinical notes (TKG).
        Imaging phenotypes from <b style="color:#3b82f6;">281 Task07 Pancreas</b> + <b style="color:#60a5fa;">131 LiTS</b> CT volumes align with clinical phenotypes from
        <b style="color:#22c55e;">20 CORAL notes</b> via <b style="color:#d97706;">{_n_nodes} KG nodes</b> / <b style="color:#d97706;">{_n_edges} edges</b>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ---- Three tabs: Query Engine | Cohort Analytics | AMIA Case 1 ----
    mmkg_tab1, mmkg_tab2, mmkg_tab3 = st.tabs([
        "MMKG Query Engine",
        "Cohort Analytics & Integrated KG",
        "AMIA Case 1: Pancreas_409 \u2194 PDAC_000",
    ])

    # ================================================================
    # TAB 1: MMKG QUERY ENGINE (paper-figure-style results)
    # ================================================================
    with mmkg_tab1:
        # ---- Top query bar: type selector + query + filters ----
        _qbar1, _qbar2, _qbar3 = st.columns([1.5, 3.5, 1])

        with _qbar1:
            _qtypes = ["Cohort", "I2C", "C2I"]
            _sel_type = st.selectbox("Query Type", _qtypes, key="mmkg_qtype")
        with _qbar2:
            _type_queries = [q for q in MMKG_QUERIES if q["type"] == _sel_type]
            _sel_q_idx = st.selectbox("Select Query", range(len(_type_queries)),
                                      format_func=lambda i: _type_queries[i]["title"], key="mmkg_qsel")
            selected_query_idx = _type_queries[_sel_q_idx]["id"]
        with _qbar3:
            mm_outcome = st.selectbox("Outcome", ["Any", "Recurrence", "Stable Disease", "Progression", "Partial Response", "Unknown"], key="mmkg_outcome")

        # ---- Dynamic semantic query — parses free text against the KG schema ----
        _user_query = st.text_input(
            "Dynamic Query (free text — parsed against the KG)",
            placeholder="e.g. pancreatic head tumor with liver metastasis on FOLFIRINOX and SMA encasement",
            key="mmkg_user_query",
            help="Type any combination of: anatomy (head/body/tail), metastasis (liver/lung/lymph node), "
                 "drugs (FOLFIRINOX, Gemcitabine, Abraxane, Oxaliplatin), vessels (SMA, SMV, celiac, portal, hepatic artery), "
                 "resectability (borderline, locally advanced, metastatic), outcome (recurrence, progression, stable), "
                 "phenotype flags (aggressive, biliary, neoadjuvant, surgery), or size (>3 cm, large, small).",
        )
        with st.expander("Example dynamic queries", expanded=False):
            st.markdown("""
- `pancreatic head tumor with biliary obstruction on Gemcitabine`
- `liver metastasis FOLFIRINOX`
- `borderline resectable SMA encasement`
- `aggressive tumor > 3 cm with progression`
- `neoadjuvant therapy before Whipple`
- `metastatic disease liver lymph node Gemcitabine Abraxane`
- `pancreatic tail tumor Oxaliplatin`
            """)

        # Execute query — dynamic semantic parser if user typed; else dropdown
        if _user_query and _user_query.strip():
            _parsed = _parse_mmkg_query(_user_query)
            results = _apply_mmkg_filters(enh_patients, _parsed)
            # Transparent chip display so user sees exactly what the parser understood.
            # Color-coded per field type so location/metastasis/treatment/etc.
            # are instantly distinguishable — same palette as the KG viewer.
            _CHIP_STYLES = {
                "location":      {"bg": "#1e40af", "fg": "#eff6ff", "label_fg": "#93c5fd"},
                "metastasis":    {"bg": "#9a3412", "fg": "#fff7ed", "label_fg": "#fdba74"},
                "treatment":     {"bg": "#6b21a8", "fg": "#faf5ff", "label_fg": "#d8b4fe"},
                "vessel":        {"bg": "#991b1b", "fg": "#fef2f2", "label_fg": "#fca5a5"},
                "resectability": {"bg": "#92400e", "fg": "#fffbeb", "label_fg": "#fcd34d"},
                "outcome":       {"bg": "#065f46", "fg": "#ecfdf5", "label_fg": "#6ee7b7"},
                "flag":          {"bg": "#334155", "fg": "#f1f5f9", "label_fg": "#94a3b8"},
                "size":          {"bg": "#831843", "fg": "#fdf2f8", "label_fg": "#f9a8d4"},
            }
            if _parsed["matched_spans"]:
                _chip_parts = []
                for field, value in _parsed["matched_spans"]:
                    s = _CHIP_STYLES.get(field, {"bg": "#374151", "fg": "#ffffff", "label_fg": "#9ca3af"})
                    _chip_parts.append(
                        f'<span style="display:inline-flex;align-items:center;gap:8px;'
                        f'background:{s["bg"]};border:1px solid rgba(255,255,255,0.12);'
                        f'border-radius:6px;padding:5px 12px;margin:4px 6px 4px 0;'
                        f'font-family:Inter,sans-serif;font-size:13px;'
                        f'box-shadow:0 1px 3px rgba(0,0,0,0.4);">'
                        f'<span style="color:{s["label_fg"]};font-size:10px;font-weight:700;'
                        f'letter-spacing:0.08em;text-transform:uppercase;">{field}</span>'
                        f'<span style="color:{s["fg"]};font-weight:600;">{value}</span>'
                        f'</span>'
                    )
                _chips_html = "".join(_chip_parts)
                st.markdown(
                    f'<div style="background:#0f172a;border:1px solid #1e293b;'
                    f'border-radius:10px;padding:12px 16px;margin:10px 0;'
                    f'box-shadow:0 2px 8px rgba(0,0,0,0.2);">'
                    f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">'
                    f'<span style="color:#f1f5f9;font-size:13px;font-weight:700;">Parsed filters</span>'
                    f'<span style="color:#94a3b8;font-size:11px;font-weight:500;">'
                    f'every chip must match &middot; AND semantics</span>'
                    f'</div>'
                    f'<div style="line-height:2.2;">{_chips_html}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning(
                    "No structured filters extracted from your query. Try keywords like 'liver metastasis', "
                    "'FOLFIRINOX', 'PancreaticHead', 'SMA encasement', 'aggressive', '>3 cm'."
                )
            active_q = {"id": -1, "type": "Custom", "title": "Dynamic KG Query",
                        "query": _user_query}
        else:
            results = _execute_mmkg_query(selected_query_idx, enh_patients, kg_data)
            active_q = [q for q in MMKG_QUERIES if q["id"] == selected_query_idx][0]

        if mm_outcome != "Any":
            results = [r for r in results if r["patient"]["outcome"] == mm_outcome]
        qtype_colors = {"Cohort": ("#3b82f6", "rgba(59,130,246,0.15)"),
                        "I2C":    ("#10b981", "rgba(16,185,129,0.15)"),
                        "C2I":    ("#f59e0b", "rgba(251,191,36,0.15)"),
                        "Custom": ("#06b6d4", "rgba(6,182,212,0.15)")}
        qc_fg, qc_bg = qtype_colors.get(active_q["type"], ("#94a3b8", "rgba(148,163,184,0.15)"))

        st.markdown(f"""
        <div style="background:rgba(15,29,50,0.95);border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:14px 18px;margin:8px 0;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
                <span style="background:{qc_bg};color:{qc_fg};padding:2px 8px;border-radius:4px;font-size:0.72em;font-weight:600;">{active_q['type']}</span>
                <span style="color:#f1f5f9;font-size:0.88em;font-weight:600;">{active_q['title']}</span>
                <span style="color:#60a5fa;font-size:0.82em;font-weight:700;margin-left:auto;">{len(results)} / {len(enh_patients)} matched</span>
            </div>
            <p style="color:#94a3b8;font-size:0.78em;margin:0;">{active_q['query']}</p>
        </div>
        """, unsafe_allow_html=True)

        # ---- Paper-figure result cards: CT img | KG phenotype | CORAL text ----
        # Only MATCHED patients are shown. Inside each card, the Pancreas / LiTs /
        # FLARE23 blocks are conditionally rendered based on per-modality match flags
        # set by the query executor — modalities that don't contribute evidence are hidden.
        if results:
            for ri, r in enumerate(results):
                rp = r["patient"]
                pid_str = f"PDAC-{rp['id']:03d}"
                tnm = ""
                _t, _n, _m = rp.get("t_stage"), rp.get("n_stage"), rp.get("m_stage")
                if _t and _n and _m: tnm = f"{_t}{_n}{_m}"
                elif rp.get("stage"): tnm = rp["stage"]

                oc_colors = {"Recurrence": "#f87171", "Progression": "#fbbf24", "Stable Disease": "#4ade80", "Partial Response": "#60a5fa", "Unknown": "#94a3b8"}
                oc = oc_colors.get(rp["outcome"], "#94a3b8")
                case_id = _get_ct_for_patient(rp)
                case_cache = _load_case_cache(case_id, skip_volume=True) if case_id else {"meta": None, "meshes": None, "volume": None}
                lits_case_id = _get_lits_for_patient(rp)
                lits_cache = _load_case_cache(lits_case_id, skip_volume=True) if lits_case_id else None
                flare23_case_id = _get_flare23_for_patient(rp)
                flare23_cache = _load_case_cache(flare23_case_id, skip_volume=True) if flare23_case_id else None
                # Load lightweight tumor-only frames for all 3 datasets
                _ct_tumor_frames = _load_tumor_frames(case_id) if case_id else None
                _lits_tumor_frames = _load_tumor_frames(lits_case_id) if lits_case_id else None
                _f23_tumor_frames = _load_tumor_frames(flare23_case_id) if flare23_case_id else None

                # Modality match flags computed in _execute_mmkg_query
                _pancreas_ok = r.get("_pancreas_match", True)
                _lits_ok = r.get("_lits_match", False)
                _flare_ok = r.get("_flare_match", False)

                # Modality pills (only shown for modalities that match the query)
                _modality_pills = []
                if _pancreas_ok:
                    _modality_pills.append('<span style="background:rgba(253,224,71,0.15);color:#fde68a;padding:2px 8px;border-radius:5px;font-weight:600;font-size:0.72em;">Pancreas</span>')
                if _lits_ok:
                    _modality_pills.append('<span style="background:rgba(220,38,38,0.15);color:#fca5a5;padding:2px 8px;border-radius:5px;font-weight:600;font-size:0.72em;">LiTs</span>')
                if _flare_ok:
                    _modality_pills.append('<span style="background:rgba(99,102,241,0.15);color:#a5b4fc;padding:2px 8px;border-radius:5px;font-weight:600;font-size:0.72em;">FLARE23</span>')
                _modality_html = " ".join(_modality_pills)

                # Patient card with professional grid border
                st.markdown(f"""<div style="background:linear-gradient(135deg,#0d1b2a,#132742);border:1px solid rgba(59,130,246,0.2);border-radius:12px;padding:12px 16px;margin-top:14px;box-shadow:0 4px 20px rgba(0,0,0,0.3);">
                    <div style="display:flex;align-items:center;gap:10px;padding-bottom:8px;border-bottom:1px solid rgba(255,255,255,0.08);margin-bottom:8px;flex-wrap:wrap;">
                        <span style="background:linear-gradient(135deg,#3b82f6,#6366f1);color:white;padding:4px 12px;border-radius:6px;font-family:monospace;font-weight:700;font-size:0.9em;">{pid_str}</span>
                        {_modality_html}
                        <span style="color:#e2e8f0;font-size:0.9em;font-weight:500;">{rp.get('age','?')}{'y' if rp.get('age') else ''} {rp.get('sex','?') or '?'}</span>
                        <span style="background:rgba(255,255,255,0.06);padding:3px 10px;border-radius:5px;font-family:monospace;color:#e2e8f0;font-weight:600;font-size:0.85em;">{tnm or 'N/A'}</span>
                        <span style="background:rgba({'239,68,68' if rp['outcome']=='Recurrence' else '74,222,128' if rp['outcome']=='Stable Disease' else '251,191,36' if rp['outcome']=='Progression' else '148,163,184'},0.15);color:{oc};padding:3px 10px;border-radius:5px;font-weight:600;font-size:0.8em;">{rp['outcome']}</span>
                        <span style="color:#60a5fa;font-size:0.78em;margin-left:auto;">{rp['resectability']} &middot; {case_id}</span>
                    </div>
                </div>""", unsafe_allow_html=True)

                # ---- ROW 1: 3D Model (35%) | Axial Slice (30%) | KG Graph (35%) ----
                _r1_3d, _r1_ax, _r1_kg = st.columns([35, 30, 35])

                with _r1_3d:
                    st.markdown('<div style="color:#3b82f6;font-size:13px;font-weight:700;margin-bottom:4px;">3D Reconstruction</div>', unsafe_allow_html=True)
                    if case_cache["meshes"] and case_cache["meta"]:
                        lbl_cfg = case_cache["meta"].get("label_config", {})
                        viewer_html = _build_3d_viewer_from_cache(case_cache["meshes"], lbl_cfg, height=330)
                        if viewer_html:
                            components.html(viewer_html, height=350, scrolling=False)
                    else:
                        st.info("3D model not cached")

                with _r1_ax:
                    st.markdown('<div style="color:#06b6d4;font-size:13px;font-weight:700;margin-bottom:4px;">Tumor Slices</div>', unsafe_allow_html=True)
                    if _ct_tumor_frames:
                        _ct_thtml = _build_tumor_slider_html(_ct_tumor_frames, accent_color="#3b82f6", height=330)
                        if _ct_thtml:
                            components.html(_ct_thtml, height=350, scrolling=False)
                    else:
                        st.info("No tumor frames for this case")

                with _r1_kg:
                    st.markdown('<div style="color:#d97706;font-size:13px;font-weight:700;margin-bottom:4px;">Patient Knowledge Graph</div>', unsafe_allow_html=True)
                    _p_kg, _p_hl = _patient_kg_subgraph(kg_data, rp["id"])
                    components.html(build_kg_visualization(_p_kg, highlight_nodes=_p_hl, height=330), height=350, scrolling=False)

                # ---- ROW 2: CORAL Text + Phenotype (65%) | CT & KG Data (35%) ----
                _r2_text, _r2_data = st.columns([65, 35])

                with _r2_text:
                    raw = rp.get("raw_text", "")
                    highlighted = _highlight_coral_text(raw, rp, query_reasons=r.get("reasons")) if raw else "<em>No clinical notes</em>"
                    ph_html = " &rarr; ".join(r.get("phenotype_path", []))
                    reasons_short = ' | '.join(r['reasons'][:3])
                    components.html(f"""<html><body style="margin:0;background:#0f172a;font-family:'Inter',-apple-system,sans-serif;">
                    <div>
                        <div style="background:#1e3a5f;border:1px solid #2563eb;border-radius:8px 8px 0 0;padding:6px 12px;">
                            <span style="color:#93c5fd;font-size:13px;font-weight:700;">CORAL Clinical Evidence</span>
                            <span style="color:#fca5a5;font-size:10px;margin-left:8px;">(red = query-matched terms)</span>
                        </div>
                        <div style="font-size:12px;line-height:1.7;max-height:115px;overflow-y:auto;padding:10px 12px;
                            background:#0f172a;border:1px solid #1e3a5f;border-top:none;color:#e2e8f0;">
                            {highlighted}
                        </div>
                        <div style="background:#451a03;border:1px solid #92400e;border-top:none;
                            border-radius:0 0 8px 8px;padding:8px 12px;">
                            <span style="color:#fcd34d;font-size:13px;font-weight:700;">Phenotype Bridge:</span>
                            <span style="color:#ffffff;font-size:12px;margin-left:4px;">{ph_html}</span><br>
                            <span style="color:#93c5fd;font-size:12px;font-weight:700;">Match:</span>
                            <span style="color:#e2e8f0;font-size:12px;">{reasons_short}</span>
                        </div>
                    </div>
                    </body></html>""", height=220, scrolling=False)

                # ---- ROW 1.5: LiTs liver-tumor evidence — only when LiTs contributes to the query
                if _lits_ok and lits_case_id and lits_cache and (lits_cache.get("meshes") or lits_cache.get("volume")):
                    _lits_meta = lits_cache.get("meta") or {}
                    _lits_stats = _lits_meta.get("stats", {})
                    _liver_v = _lits_stats.get("1", {}).get("volume_cm3", 0)
                    _ltum_v = _lits_stats.get("2", {}).get("volume_cm3", 0)
                    _ltum_d = _lits_stats.get("2", {}).get("max_diameter_mm", 0)
                    st.markdown(f"""<div style="background:linear-gradient(135deg,#1a0505,#2a0a0a);border:1px solid rgba(220,38,38,0.3);border-radius:10px;padding:14px 18px;margin-top:14px;box-shadow:0 4px 20px rgba(0,0,0,0.3);">
                        <div style="display:flex;align-items:center;gap:10px;padding-bottom:8px;border-bottom:1px solid rgba(220,38,38,0.15);margin-bottom:10px;">
                            <div style="width:24px;height:24px;border-radius:6px;background:linear-gradient(135deg,#dc2626,#991b1b);display:flex;align-items:center;justify-content:center;font-weight:800;font-size:9px;color:white;">Li</div>
                            <span style="font-size:0.92em;font-weight:700;color:#fecaca;">LiTs Liver Imaging Evidence</span>
                            <span style="background:rgba(220,38,38,0.15);color:#fca5a5;padding:2px 10px;border-radius:12px;font-size:0.7em;font-weight:600;">{lits_case_id}</span>
                            <span style="color:#94a3b8;font-size:0.72em;margin-left:auto;">{"KG: Liver metastasis confirmed" if "Liver" in rp.get("kg_metastasis", []) else "Anatomical context: liver adjacent to pancreas"}</span>
                        </div>
                        <div style="display:flex;gap:20px;font-size:0.82em;">
                            <div><span style="color:#94a3b8;">Liver Vol</span> <span style="color:#fca5a5;font-weight:700;font-family:'SF Mono',monospace;">{_liver_v} cm³</span></div>
                            <div><span style="color:#94a3b8;">Tumor Vol</span> <span style="color:#f87171;font-weight:700;font-family:'SF Mono',monospace;">{_ltum_v} cm³</span></div>
                            <div><span style="color:#94a3b8;">Max Diameter</span> <span style="color:#f87171;font-weight:700;font-family:'SF Mono',monospace;">{_ltum_d} mm</span></div>
                        </div>
                    </div>""", unsafe_allow_html=True)
                    _l3d_col, _l_tframes_col = st.columns([1, 1])
                    with _l3d_col:
                        st.markdown('<div style="color:#dc2626;font-size:13px;font-weight:700;margin-bottom:4px;">3D Liver + Tumor</div>', unsafe_allow_html=True)
                        if lits_cache.get("meshes") and _lits_meta:
                            _llbl = _lits_meta.get("label_config", {})
                            _lhtml = _build_3d_viewer_from_cache(lits_cache["meshes"], _llbl, height=280)
                            if _lhtml:
                                components.html(_lhtml, height=300, scrolling=False)
                    with _l_tframes_col:
                        st.markdown('<div style="color:#dc2626;font-size:13px;font-weight:700;margin-bottom:4px;">Liver Tumor Slices</div>', unsafe_allow_html=True)
                        if _lits_tumor_frames:
                            _lt_html = _build_tumor_slider_html(_lits_tumor_frames, accent_color="#dc2626", height=280)
                            if _lt_html:
                                components.html(_lt_html, height=300, scrolling=False)
                        else:
                            st.info("No tumor frames")
                    if False:
                            _llbl = _lits_meta.get("label_config", {})
                            _lvol = lits_cache["volume"]
                            _lsx, _lsy, _lsz = _lvol["sx"], _lvol["sy"], _lvol["sz"]
                            _llc = {}
                            for _lid_s, _cfg in _llbl.items():
                                _llc[int(_lid_s)] = {"r": _cfg["rgb"][0], "g": _cfg["rgb"][1], "b": _cfg["rgb"][2], "name": _cfg["name"]}
                            _lits_axial = f"""<!DOCTYPE html><html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0a0a0a; font-family:Inter,sans-serif; overflow:hidden; }}
.wrap {{ display:flex; flex-direction:column; height:300px; }}
.hdr {{ display:flex; justify-content:space-between; padding:4px 8px; background:rgba(127,29,29,0.25); color:#fca5a5; font-size:11px; font-weight:600; border-bottom:1px solid rgba(220,38,38,0.3); }}
.cv {{ flex:1; display:flex; align-items:center; justify-content:center; background:#000; }}
.cv canvas {{ max-width:100%; max-height:100%; image-rendering:crisp-edges; }}
.sb {{ height:28px; background:rgba(127,29,29,0.15); display:flex; align-items:center; padding:0 8px; gap:6px; }}
.sb input {{ flex:1; cursor:pointer; accent-color:#dc2626; }}
.sb span {{ color:#fca5a5; font-size:10px; font-family:monospace; }}
</style></head><body>
<div class="wrap">
    <div class="hdr"><span>LiTs Axial &mdash; {lits_case_id}</span><span id="laz">Slice {_lsz//2}/{_lsz}</span></div>
    <div class="cv"><canvas id="lca"></canvas></div>
    <div class="sb"><span>Z</span><input type="range" id="lsa" min="0" max="{_lsz-1}" value="{_lsz//2}"><span id="lsn">{_lsz//2}</span></div>
</div>
<script>
const lsx={_lsx},lsy={_lsy},lsz={_lsz};
const lctR=Uint8Array.from(atob("{_lvol['ct_b64']}"),c=>c.charCodeAt(0));
const llbR=Uint8Array.from(atob("{_lvol['lb_b64']}"),c=>c.charCodeAt(0));
const llc={json.dumps(_llc)}; const lalpha=0.45;
function ldraw(z){{
    const cv=document.getElementById('lca'); cv.width=lsx; cv.height=lsy;
    const ctx=cv.getContext('2d'); ctx.imageSmoothingEnabled=false;
    const img=ctx.createImageData(lsx,lsy);
    for(let y=0;y<lsy;y++) for(let x=0;x<lsx;x++) {{
        const i=x*lsy*lsz+y*lsz+z, p=(y*lsx+x)*4, ct=lctR[i]||0, lb=llbR[i]||0;
        if(lb>0&&llc[lb]){{const c=llc[lb];img.data[p]=ct*(1-lalpha)+c.r*lalpha|0;img.data[p+1]=ct*(1-lalpha)+c.g*lalpha|0;img.data[p+2]=ct*(1-lalpha)+c.b*lalpha|0;}}
        else{{img.data[p]=ct;img.data[p+1]=ct;img.data[p+2]=ct;}}
        img.data[p+3]=255;
    }}
    ctx.putImageData(img,0,0);
    document.getElementById('laz').textContent='Slice '+z+'/'+lsz;
    document.getElementById('lsn').textContent=z;
}}
const lsa=document.getElementById('lsa');
lsa.oninput=function(){{ldraw(+this.value);}};
ldraw({_lsz//2});
document.getElementById('lca').onwheel=function(e){{e.preventDefault();let v=+lsa.value+(e.deltaY>0?1:-1);v=Math.max(0,Math.min(lsz-1,v));lsa.value=v;ldraw(v);}};
</script></body></html>"""
                            components.html(_lits_axial, height=340, scrolling=False)

                # ---- ROW 1.6: FLARE23 multi-organ evidence — only when FLARE contributes to the query
                _f23_meta_guard = (flare23_cache or {}).get("meta") or {}
                _f23_labels_guard = set(_f23_meta_guard.get("labels_present", []))
                _f23_relevant = bool(_f23_labels_guard & {1, 4, 14})  # liver | pancreas | tumor
                if _flare_ok and _f23_relevant and flare23_case_id and flare23_cache and flare23_cache.get("meshes"):
                    _f23_meta = flare23_cache.get("meta") or {}
                    _f23_labels = _f23_meta.get("labels_present", [])
                    _f23_organs = [LABEL_CONFIG["flare"].get(l, {}).get("name", f"L{l}") for l in _f23_labels if l in LABEL_CONFIG["flare"]]
                    _f23_stats = _f23_meta.get("stats", {})
                    _panc_v = _f23_stats.get("4", {}).get("volume_cm3", 0)
                    _tum_v = _f23_stats.get("14", {}).get("volume_cm3", 0)
                    _liver_v23 = _f23_stats.get("1", {}).get("volume_cm3", 0)
                    _organs_str = " &middot; ".join(_f23_organs[:6])
                    if len(_f23_organs) > 6:
                        _organs_str += f" &middot; +{len(_f23_organs)-6} more"
                    st.markdown(f"""<div style="background:linear-gradient(135deg,#0a0520,#120835);border:1px solid rgba(99,102,241,0.3);border-radius:10px;padding:14px 18px;margin-top:14px;box-shadow:0 4px 20px rgba(0,0,0,0.3);">
                        <div style="display:flex;align-items:center;gap:10px;padding-bottom:8px;border-bottom:1px solid rgba(99,102,241,0.15);margin-bottom:10px;">
                            <div style="width:24px;height:24px;border-radius:6px;background:linear-gradient(135deg,#6366f1,#4338ca);display:flex;align-items:center;justify-content:center;font-weight:800;font-size:8px;color:white;">F23</div>
                            <span style="font-size:0.92em;font-weight:700;color:#c4b5fd;">FLARE23 Multi-Organ Anatomy</span>
                            <span style="background:rgba(99,102,241,0.15);color:#a5b4fc;padding:2px 10px;border-radius:12px;font-size:0.7em;font-weight:600;">{flare23_case_id}</span>
                            <span style="color:#94a3b8;font-size:0.72em;margin-left:auto;">{len(_f23_labels)} organs segmented</span>
                        </div>
                        <div style="display:flex;gap:20px;font-size:0.82em;flex-wrap:wrap;">
                            {'<div><span style="color:#94a3b8;">Pancreas</span> <span style="color:#fde68a;font-weight:700;font-family:SF Mono,monospace;">' + str(_panc_v) + ' cm³</span></div>' if _panc_v else ''}
                            {'<div><span style="color:#94a3b8;">Liver</span> <span style="color:#fca5a5;font-weight:700;font-family:SF Mono,monospace;">' + str(_liver_v23) + ' cm³</span></div>' if _liver_v23 else ''}
                            {'<div><span style="color:#94a3b8;">Tumor</span> <span style="color:#f87171;font-weight:700;font-family:SF Mono,monospace;">' + str(_tum_v) + ' cm³</span></div>' if _tum_v else ''}
                        </div>
                        <div style="color:#64748b;font-size:0.72em;margin-top:6px;">{_organs_str}</div>
                    </div>""", unsafe_allow_html=True)
                    _f23_3d_col, _f23_tframes_col = st.columns([1, 1])
                    with _f23_3d_col:
                        st.markdown('<div style="color:#6366f1;font-size:13px;font-weight:700;margin-bottom:4px;">3D Multi-Organ Anatomy</div>', unsafe_allow_html=True)
                        _f23_lbl_cfg = _f23_meta.get("label_config", {})
                        _f23_html = _build_3d_viewer_from_cache(flare23_cache["meshes"], _f23_lbl_cfg, height=280)
                        if _f23_html:
                            components.html(_f23_html, height=300, scrolling=False)
                    with _f23_tframes_col:
                        st.markdown('<div style="color:#6366f1;font-size:13px;font-weight:700;margin-bottom:4px;">Tumor Slices</div>', unsafe_allow_html=True)
                        if _f23_tumor_frames:
                            _f23t_html = _build_tumor_slider_html(_f23_tumor_frames, accent_color="#6366f1", height=280)
                            if _f23t_html:
                                components.html(_f23t_html, height=300, scrolling=False)
                        else:
                            st.info("No tumor in this FLARE23 case")
                    if False:
                            _f23_vol = flare23_cache["volume"]
                            _f23sx, _f23sy, _f23sz = _f23_vol["sx"], _f23_vol["sy"], _f23_vol["sz"]
                            _f23lc = {}
                            for _lid_s, _cfg in _f23_lbl_cfg.items():
                                _f23lc[int(_lid_s)] = {"r": _cfg["rgb"][0], "g": _cfg["rgb"][1], "b": _cfg["rgb"][2], "name": _cfg["name"]}
                            _f23_axial = f"""<!DOCTYPE html><html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0a0a0a; font-family:Inter,sans-serif; overflow:hidden; }}
.wrap {{ display:flex; flex-direction:column; height:300px; }}
.hdr {{ display:flex; justify-content:space-between; padding:4px 8px; background:rgba(99,102,241,0.2); color:#a5b4fc; font-size:11px; font-weight:600; border-bottom:1px solid rgba(99,102,241,0.3); }}
.cv {{ flex:1; display:flex; align-items:center; justify-content:center; background:#000; }}
.cv canvas {{ max-width:100%; max-height:100%; image-rendering:crisp-edges; }}
.sb {{ height:28px; background:rgba(99,102,241,0.1); display:flex; align-items:center; padding:0 8px; gap:6px; }}
.sb input {{ flex:1; cursor:pointer; accent-color:#6366f1; }}
.sb span {{ color:#a5b4fc; font-size:10px; font-family:monospace; }}
</style></head><body>
<div class="wrap">
    <div class="hdr"><span>FLARE23 Axial &mdash; {flare23_case_id}</span><span id="f23az">Slice {_f23sz//2}/{_f23sz}</span></div>
    <div class="cv"><canvas id="f23ca"></canvas></div>
    <div class="sb"><span>Z</span><input type="range" id="f23sa" min="0" max="{_f23sz-1}" value="{_f23sz//2}"><span id="f23sn">{_f23sz//2}</span></div>
</div>
<script>
const f23sx={_f23sx},f23sy={_f23sy},f23sz={_f23sz};
const f23ct=Uint8Array.from(atob("{_f23_vol['ct_b64']}"),c=>c.charCodeAt(0));
const f23lb=Uint8Array.from(atob("{_f23_vol['lb_b64']}"),c=>c.charCodeAt(0));
const f23lc={json.dumps(_f23lc)}; const f23a=0.45;
function f23draw(z){{
    const cv=document.getElementById('f23ca'); cv.width=f23sx; cv.height=f23sy;
    const ctx=cv.getContext('2d'); ctx.imageSmoothingEnabled=false;
    const img=ctx.createImageData(f23sx,f23sy);
    for(let y=0;y<f23sy;y++) for(let x=0;x<f23sx;x++) {{
        const i=x*f23sy*f23sz+y*f23sz+z, p=(y*f23sx+x)*4, ct=f23ct[i]||0, lb=f23lb[i]||0;
        if(lb>0&&f23lc[lb]){{const c=f23lc[lb];img.data[p]=ct*(1-f23a)+c.r*f23a|0;img.data[p+1]=ct*(1-f23a)+c.g*f23a|0;img.data[p+2]=ct*(1-f23a)+c.b*f23a|0;}}
        else{{img.data[p]=ct;img.data[p+1]=ct;img.data[p+2]=ct;}}
        img.data[p+3]=255;
    }}
    ctx.putImageData(img,0,0);
    document.getElementById('f23az').textContent='Slice '+z+'/'+f23sz;
    document.getElementById('f23sn').textContent=z;
}}
const f23sa=document.getElementById('f23sa');
f23sa.oninput=function(){{f23draw(+this.value);}};
f23draw({_f23sz//2});
document.getElementById('f23ca').onwheel=function(e){{e.preventDefault();let v=+f23sa.value+(e.deltaY>0?1:-1);v=Math.max(0,Math.min(f23sz-1,v));f23sa.value=v;f23draw(v);}};
</script></body></html>"""
                            components.html(_f23_axial, height=340, scrolling=False)

                with _r2_data:
                    _ct_info = ""
                    if case_cache.get("meta") and case_cache["meta"].get("stats"):
                        _stats = case_cache["meta"]["stats"]
                        if "2" in _stats:
                            ts = _stats["2"]
                            _ct_info += f'<tr style="background:#1e293b;"><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Tumor Volume</td><td style="color:#f87171;font-weight:700;padding:5px 10px;">{ts["volume_cm3"]} cm&sup3;</td></tr>'
                            _ct_info += f'<tr><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Max Diameter</td><td style="color:#f87171;font-weight:700;padding:5px 10px;">{ts["max_diameter_mm"]} mm</td></tr>'
                        if "1" in _stats:
                            ps = _stats["1"]
                            _ct_info += f'<tr style="background:#1e293b;"><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Pancreas Vol</td><td style="color:#fde68a;font-weight:700;padding:5px 10px;">{ps["volume_cm3"]} cm&sup3;</td></tr>'
                    _kg_loc = ', '.join(rp['kg_locations']) or 'N/A'
                    _kg_tx = ', '.join(rp['kg_treatments']) or 'N/A'
                    _kg_met = ', '.join(rp['kg_metastasis']) or 'None'
                    _vasc = ', '.join(rp.get('vessels_involved', [])) or 'None'
                    components.html(f"""<html><body style="margin:0;background:#0f172a;font-family:'Inter',-apple-system,sans-serif;">
                    <table style="width:100%;border-collapse:collapse;font-size:12px;">
                        <tr><td colspan="2" style="background:#164e63;color:#22d3ee;font-size:13px;font-weight:700;padding:7px 10px;border-radius:8px 8px 0 0;">CT Measurements</td></tr>
                        {_ct_info}
                        <tr><td colspan="2" style="height:6px;"></td></tr>
                        <tr><td colspan="2" style="background:#451a03;color:#fbbf24;font-size:13px;font-weight:700;padding:7px 10px;">KG Data</td></tr>
                        <tr style="background:#1e293b;"><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Location</td><td style="color:#4ade80;font-weight:600;padding:5px 10px;">{_kg_loc}</td></tr>
                        <tr><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Treatment</td><td style="color:#c084fc;font-weight:600;padding:5px 10px;">{_kg_tx}</td></tr>
                        <tr style="background:#1e293b;"><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Metastasis</td><td style="color:#fb923c;font-weight:600;padding:5px 10px;">{_kg_met}</td></tr>
                        <tr><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Vascular</td><td style="color:#fbbf24;font-weight:600;padding:5px 10px;">{_vasc}</td></tr>
                        <tr style="background:#1e293b;"><td style="color:#94a3b8;padding:5px 10px;font-weight:500;">Resect.</td><td style="color:#60a5fa;font-weight:600;padding:5px 10px;">{rp['resectability']}</td></tr>
                        <tr><td style="color:#94a3b8;padding:5px 10px;border-radius:0 0 0 8px;font-weight:500;">Outcome</td><td style="color:{oc};font-weight:700;padding:5px 10px;border-radius:0 0 8px 0;">{rp['outcome']}</td></tr>
                    </table>
                    </body></html>""", height=280, scrolling=False)

            st.markdown("---")

            # ---- Bottom: Integrated KG + Cohort Charts (opt-in to save bandwidth) ----
            # Default OFF: toggling only renders on demand, so the vis.js KG
            # and Plotly chart aren't transferred on every query.
            if st.toggle("Show integrated KG + cohort charts", value=False, key="mmkg_show_integrated",
                         help="Optional: renders a KG subgraph of just the matched patients + a treatment/outcome summary. Off by default to keep page weight low."):
                _bk1, _bk2 = st.columns([1.6, 1])
                with _bk1:
                    st.markdown(f"#### Integrated Knowledge Graph ({len(results)} patients)")
                    fkg, highlight_pnodes = _build_integrated_kg(results, kg_data)
                    components.html(build_kg_visualization(fkg, highlight_nodes=highlight_pnodes, height=450), height=470, scrolling=False)
                with _bk2:
                    st.markdown("#### Cohort Treatment Distribution")
                    cohort_tx = Counter()
                    for r in results:
                        for tx in r["patient"]["kg_treatments"]:
                            cohort_tx[tx] += 1
                    if cohort_tx:
                        fig_ctx = go.Figure(go.Pie(labels=list(cohort_tx.keys()), values=list(cohort_tx.values()),
                                                   marker=dict(colors=["#7c3aed", "#3b82f6", "#06b6d4", "#22c55e", "#f59e0b"]),
                                                   textinfo="label+percent+value", hole=0.35,
                                                   textposition="inside", insidetextorientation="horizontal"))
                        fig_ctx.update_layout(height=320, margin=dict(l=20, r=20, t=10, b=10), showlegend=True,
                                              legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(size=11)))
                        st.plotly_chart(fig_ctx, use_container_width=True)
                    st.markdown("#### Cohort Outcomes")
                    cohort_oc = Counter(r["patient"]["outcome"] for r in results)
                    for oc_name, oc_count in cohort_oc.most_common():
                        oc_color = {"Recurrence": "#f87171", "Progression": "#fbbf24", "Stable Disease": "#4ade80", "Partial Response": "#60a5fa", "Unknown": "#94a3b8"}.get(oc_name, "#94a3b8")
                        st.markdown(f'<span style="color:{oc_color};font-weight:600;">{oc_name}</span>: {oc_count}', unsafe_allow_html=True)

            csv_lines = ["ID,Age,Gender,Stage,KG_Location,KG_Treatment,KG_Metastasis,Vascular,Resectability,Outcome,Match_Reason"]
            for r in results:
                rp = r["patient"]
                reason_safe = "; ".join(r["reasons"]).replace('"', "'")
                _age = rp.get("age") or ""
                _sex = rp.get("sex") or ""
                _stage = rp.get("stage") or ""
                csv_lines.append(f'PDAC-{rp["id"]:03d},{_age},{_sex},"{_stage}","{"; ".join(rp["kg_locations"])}","{"; ".join(rp["kg_treatments"])}","{"; ".join(rp["kg_metastasis"])}","{"; ".join(rp.get("vessels_involved",[]))}","{rp["resectability"]}","{rp["outcome"]}","{reason_safe}"')
            st.download_button("Download CSV", "\n".join(csv_lines), "mmkg_matched_patients.csv", "text/csv", key="mmkg_csv")
        else:
            st.info("No patients matched this query with current filters.")

        # ---- Query Type Reference (30 queries: 10 per type × 3 types) ----
        with st.expander("MMKG Query Types Reference (30 queries: 10 per type)", expanded=False):
            _qtype_badge_colors = {
                "Cohort": ("#3b82f6", "rgba(59,130,246,0.15)"),
                "I2C":    ("#10b981", "rgba(16,185,129,0.15)"),
                "C2I":    ("#f59e0b", "rgba(251,191,36,0.15)"),
            }
            for q in MMKG_QUERIES:
                fg, bg = _qtype_badge_colors.get(q["type"], ("#94a3b8", "rgba(148,163,184,0.15)"))
                st.markdown(f"""
                <div style="background:rgba(15,29,50,0.8);border:1px solid rgba(255,255,255,0.06);border-left:3px solid {fg};border-radius:8px;padding:10px 14px;margin-bottom:6px;">
                    <span style="background:{bg};color:{fg};padding:1px 6px;border-radius:3px;font-size:0.7em;font-weight:600;">{q['type']}</span>
                    <span style="color:#f1f5f9;font-size:0.82em;font-weight:600;margin-left:4px;">{q['title']}</span>
                    <p style="color:#94a3b8;font-size:0.75em;margin:4px 0 0 0;font-style:italic;">&ldquo;{q['query']}&rdquo;</p>
                </div>
                """, unsafe_allow_html=True)

    # ================================================================
    # TAB 2: COHORT ANALYTICS & INTEGRATED KG
    # ================================================================
    with mmkg_tab2:
        st.markdown("### Cohort Analytics & Evidence Fusion")
        _lits_n_all = len(_LITS_COHORT.get("all", []))
        _lits_n_tum = sum(1 for c in _LITS_COHORT.get("all", []) if c.get("has_tumor"))
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        with s1: st.metric("CORAL Patients", len(enh_patients))
        with s2: st.metric("Pancreas CT (Task07)", "281")
        with s3: st.metric("LiTs Liver", _lits_n_all if _lits_n_all else "—")
        with s4: st.metric("KG Nodes", _n_nodes)
        with s5: st.metric("KG Edges", _n_edges)
        with s6: st.metric("Ontology Classes", len(schema['classes']))

        # ── LiTs cohort summary panel ──
        if _lits_n_all:
            with st.expander(f"LiTs Liver Imaging Cohort ({_lits_n_all} CT volumes, {_lits_n_tum} with tumor)", expanded=False):
                _all_l = _LITS_COHORT["all"]
                _liv = [c["liver_cm3"] for c in _all_l if c["liver_cm3"] > 0]
                _tum = [c["tumor_cm3"] for c in _all_l if c.get("has_tumor")]
                _ml1, _ml2, _ml3, _ml4 = st.columns(4)
                with _ml1: st.metric("Total Volumes", _lits_n_all)
                with _ml2: st.metric("With Tumor", _lits_n_tum)
                with _ml3: st.metric("Median Liver Vol", f"{sorted(_liv)[len(_liv)//2]:.0f} cm³" if _liv else "—")
                with _ml4: st.metric("Median Tumor Vol", f"{sorted(_tum)[len(_tum)//2]:.1f} cm³" if _tum else "—")
                if _tum:
                    fig_lt = go.Figure(go.Histogram(x=_tum, nbinsx=25, marker_color="#dc2626"))
                    fig_lt.update_layout(title="LiTs liver-tumor volume distribution",
                                         height=260, margin=dict(l=20, r=20, t=40, b=20),
                                         xaxis_title="Tumor volume (cm³)", yaxis_title="Cases",
                                         paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
                                         font=dict(color="#e2e8f0"))
                    st.plotly_chart(fig_lt, use_container_width=True)
                # PDAC ↔ LiTs bridge stats
                _pdac_liver_n = sum(1 for ep in enh_patients.values() if "Liver" in ep.get("kg_metastasis", []))
                st.markdown(f"**Cross-modal bridge:** {_pdac_liver_n} CORAL/PDAC patients have **Liver** metastasis in the KG &mdash; each is paired with a LiTs liver-tumor case in MMKG Tab 1 result cards.")

        # NLP vs KG Concordance
        with st.expander("NLP vs KG Concordance Table", expanded=True):
            concordance = []
            for pid in sorted(enh_patients.keys()):
                ep = enh_patients[pid]
                nlp_locs = ep.get("tumor_locations", [])
                kg_locs = ep["kg_locations"]
                nlp_set = set(l.replace("Pancreatic ", "Pancreatic").replace(" ", "") for l in nlp_locs)
                kg_set = set(kg_locs)
                loc_status = "CONCORDANT" if nlp_set & kg_set else ("DISCORDANT" if nlp_set and kg_set else "Partial")
                nlp_mets = ep.get("metastasis_sites", [])
                kg_mets = ep["kg_metastasis"]
                nlp_met_set = set()
                for m in nlp_mets:
                    if m == "Liver": nlp_met_set.add("Liver")
                    elif m == "Lung": nlp_met_set.add("Lung")
                    elif m == "Lymph Nodes": nlp_met_set.add("LymphNode")
                kg_met_set = set(kg_mets)
                met_status = "CONCORDANT" if nlp_met_set & kg_met_set else ("DISCORDANT" if nlp_met_set and kg_met_set else ("None" if not nlp_met_set and not kg_met_set else "Partial"))
                concordance.append({"Patient": f"PDAC-{pid:03d}", "NLP Locations": ", ".join(nlp_locs) or "-",
                    "KG Locations": ", ".join(kg_locs) or "-", "Loc Match": loc_status,
                    "NLP Met": ", ".join(nlp_mets) or "-", "KG Met": ", ".join(kg_mets) or "-", "Met Match": met_status})
            st.dataframe(concordance, use_container_width=True, height=400)
            loc_conc = sum(1 for c in concordance if c["Loc Match"] == "CONCORDANT")
            met_conc = sum(1 for c in concordance if c["Met Match"] == "CONCORDANT")
            total = len(concordance)
            c1, c2 = st.columns(2)
            with c1: st.metric("Location Concordance", f"{loc_conc}/{total}", f"{loc_conc/total*100:.0f}%" if total > 0 else "N/A")
            with c2: st.metric("Metastasis Concordance", f"{met_conc}/{total}", f"{met_conc/total*100:.0f}%" if total > 0 else "N/A")

        # Treatment distribution
        st.markdown("#### Treatment Distribution (KG)")
        tx_counter = Counter()
        for ep in enh_patients.values():
            for tx in ep["kg_treatments"]: tx_counter[tx] += 1
        if tx_counter:
            fig_tx = go.Figure(go.Pie(labels=list(tx_counter.keys()), values=list(tx_counter.values()),
                marker=dict(colors=["#7c3aed", "#3b82f6", "#06b6d4", "#22c55e", "#f59e0b"]), textinfo="label+percent+value", hole=0.35))
            fig_tx.update_layout(title="KG Treatment Distribution", height=350, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_tx, use_container_width=True)

        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("#### Resectability")
            resect_counter = Counter(ep["resectability"] for ep in enh_patients.values())
            if resect_counter:
                fig_r = go.Figure(go.Bar(x=list(resect_counter.keys()), y=list(resect_counter.values()),
                    marker_color=["#3b82f6", "#22c55e", "#f59e0b", "#ef4444", "#8b5cf6"][:len(resect_counter)]))
                fig_r.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_r, use_container_width=True)
        with rc2:
            st.markdown("#### Outcomes & Vascular")
            outcome_counter = Counter(ep["outcome"] for ep in enh_patients.values())
            for outcome, count in outcome_counter.most_common():
                color = {"Recurrence": "#f87171", "Progression": "#fbbf24", "Stable Disease": "#4ade80", "Partial Response": "#60a5fa", "Unknown": "#94a3b8"}.get(outcome, "#94a3b8")
                st.markdown(f'<span style="color:{color};font-weight:600;">{outcome}</span>: {count}', unsafe_allow_html=True)
            st.markdown("---")
            vasc_counter = Counter(v for ep in enh_patients.values() for v in ep["vessels_involved"])
            for v, c in vasc_counter.most_common():
                st.markdown(f"- {v}: {c}")

        st.markdown("#### Full Integrated Knowledge Graph")
        components.html(build_kg_visualization(kg_data, height=500), height=520, scrolling=False)

        st.markdown("""<div class="nccn-box"><h4>NCCN Treatment Guidelines (2026)</h4>
        <p><b>1st-line metastatic (PS 0-1):</b> FOLFIRINOX / mFOLFIRINOX or Gem + nab-P (Category 1)<br>
        <b>2nd-line:</b> Gem/nab-P if prior FOLFIRINOX; 5-FU/LV + nal-IRI if prior Gem (Cat 1)<br>
        <b>Targeted:</b> Olaparib for gBRCA1/2 (Cat 1); Pembrolizumab for MSI-H/dMMR (Cat 2A)<br>
        <b>Emerging:</b> KRAS G12D inhibitors, anti-CTGF, MEKi + HCQ</p></div>""", unsafe_allow_html=True)

    # ================================================================
    # TAB 3: AMIA CASE 1 - STATIC ONTOLOGY ALIGNMENT RECREATION
    # ================================================================
    with mmkg_tab3:
        st.markdown("### Case 1: Pancreas_409 (Imaging Phenotype) \u2194 PDAC_000 (CORAL Clinical) \u2014 Ontology Alignment")
        st.caption("Static recreation of the AMIA case study. Layout mirrors the reference figure: CT modality (top-left), clinical note (bottom-left), dual-panel KG with ontology bridge (right).")

        # ---- Layout matching reference: LEFT = CT + note stacked, RIGHT = dual KG ----
        _amia_left, _amia_right = st.columns([35, 65])

        with _amia_left:
            # --- TOP-LEFT: Case 1 Pancreas_409 CT modality ---
            st.markdown(
                "<div style='background:#0f172a;color:#fca5a5;font-weight:700;padding:6px 10px;"
                "border-radius:6px 6px 0 0;font-size:14px;letter-spacing:.3px;'>Case 1: Pancreas_409</div>",
                unsafe_allow_html=True,
            )
            _amia_ct_path = os.path.join(BASE_DIR, "new rab image.jpeg")
            if os.path.exists(_amia_ct_path):
                try:
                    with open(_amia_ct_path, "rb") as _amia_fh:
                        st.image(_amia_fh.read(), use_column_width=True)
                except Exception as _e:
                    st.error(f"Failed to load CT image: {_e}")
            else:
                st.info(f"CT image not found: {_amia_ct_path}")

            # Compact caption block (no Streamlit spacing between lines)
            st.markdown(
                "<div style='background:#f1f5f9;border:1px solid #cbd5e1;border-top:none;border-radius:0;"
                "padding:8px 12px;font-size:16px;color:#334155;line-height:1.5;margin-top:-8px;'>"
                "<div><b>Pancreas_409</b> \u2014 axial / 3D / coronal / sagittal \u2022 Pancreas (green) + Tumor (yellow)</div>"
                "<div>Vol = 80,985 vox \u2022 Cov = 138.6% \u2022 connectedToOrgan = Pancreas [dist=30.7mm]</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            # --- BOTTOM-LEFT: Case 1 PDAC_000 clinical note ---
            st.markdown(
                "<div style='background:#0f172a;color:#93c5fd;font-weight:700;padding:6px 10px;"
                "border-radius:6px 6px 0 0;font-size:14px;letter-spacing:.3px;margin-top:10px;'>Case 1: PDAC_000</div>",
                unsafe_allow_html=True,
            )
            _pdac_path = os.path.join(CORAL_DIR, "0.txt")
            _pdac_text = ""
            if os.path.exists(_pdac_path):
                try:
                    with open(_pdac_path, "r", encoding="utf-8", errors="ignore") as _fh:
                        _pdac_text = _fh.read()
                except Exception:
                    _pdac_text = ""
            if not _pdac_text:
                _pdac_text = "SUBJECTIVE: 47-year-old African-American gentleman with locally advanced adenocarcinoma of the pancreas..."

            # --- Highlight ontology-alignment concepts (yellow) and alignment terms (red) ---
            import html as _html_mod
            _pdac_safe = _html_mod.escape(_pdac_text[:4000])
            # Yellow: clinical concepts that align with imaging phenotype ontology
            _yellow_patterns = [
                r"\bpancreatic cancer\b", r"\bpancreatic mass\b", r"\blocally advanced\b",
                r"\badenocarcinoma\b", r"\bpancreas\b", r"\bpancreatic\b",
                r"\btumor\b", r"\bmass\b", r"\bmetasta\w+\b",
                r"\bgemcitabine\b", r"\babraxane\b", r"\bFOLFIRINOX\b",
                r"\bliver\b", r"\blymph\b", r"\bCA ?19[- ]?9\b", r"\bCancer Antigen 19-?9\b",
                r"\bbiliary\b", r"\bERCP\b", r"\bEUS\b", r"\bfine[- ]needle aspiration\b",
            ]
            for _pat in _yellow_patterns:
                _pdac_safe = re.sub(
                    _pat,
                    lambda m: f"<mark style='background:#fef08a;color:#78350f;font-weight:600;padding:0 2px;border-radius:2px;'>{m.group(0)}</mark>",
                    _pdac_safe,
                    flags=re.IGNORECASE,
                )
            # Red: explicit alignment/ontology/phenotype terminology
            _red_patterns = [r"\baligned?\b", r"\balignment\b", r"\bontolog\w+\b", r"\bphenotyp\w+\b", r"\bSNOMED\b", r"\bRadLex\b", r"\bICD\b"]
            for _pat in _red_patterns:
                _pdac_safe = re.sub(
                    _pat,
                    lambda m: f"<span style='color:#dc2626;font-weight:700;'>{m.group(0)}</span>",
                    _pdac_safe,
                    flags=re.IGNORECASE,
                )

            st.markdown(
                f"<div style='background:#f8fafc;border:1px solid #cbd5e1;border-top:none;border-radius:0 0 6px 6px;"
                f"padding:10px 12px;height:370px;overflow:auto;font-family:\"Courier New\",monospace;font-size:18px;"
                f"color:#334155;line-height:1.55;white-space:pre-wrap;'>{_pdac_safe}\u2026</div>",
                unsafe_allow_html=True,
            )


        # Build AMIA Case 1 KG data using the same schema as the main application KG
        _amia_kg_data = {
            "nodes": {
                # ---- Imaging Phenotype KG (Pancreas-CT) ----
                "Patient_panc_409": {"type": "Patient", "properties": {"source": "Pancreas-CT", "case": "panc_409"}},
                "Patient_panc_415": {"type": "Patient", "properties": {"source": "Pancreas-CT", "case": "panc_415"}},
                "Patient_panc_414": {"type": "Patient", "properties": {"source": "Pancreas-CT", "case": "panc_414"}},
                "Tumor_panc_409": {"type": "Tumor", "properties": {"volume_vox": 80985, "coverage_pct": 138.6, "shape": "diffuse/scattered"}},
                "Tumor_panc_415": {"type": "Tumor", "properties": {"volume_vox": 47413, "shape": "elongated/irregular"}},
                "Tumor_panc_414": {"type": "Tumor", "properties": {"volume_vox": 19156, "shape": "diffuse"}},
                "Pancreas": {"type": "Pancreas", "properties": {}},

                # ---- CORAL Clinical KG ----
                "Patient_pdac_000": {"type": "Patient", "properties": {"source": "CORAL PDAC", "case": "pdac_000"}},
                "Patient_pdac_001": {"type": "Patient", "properties": {"source": "CORAL PDAC", "case": "pdac_001"}},
                "Patient_pdac_008": {"type": "Patient", "properties": {"source": "CORAL PDAC", "case": "pdac_008"}},
                "Tumor_pdac_000": {"type": "Tumor", "properties": {"tumorSize": "1.82 cm", "snomed": "272741003"}},
                "Tumor_pdac_001": {"type": "Tumor", "properties": {"tumorSize": "1.6 cm"}},
                "Organ_PancTail_000": {"type": "PancreaticTail", "properties": {"snomed": "54239005"}},
                "Organ_PancHead_000": {"type": "PancreaticHead", "properties": {"snomed": "64163001", "icd": "C25.8"}},
                "Met_Liver_000": {"type": "Liver", "properties": {"snomed": "315004001", "icd": "C78.7"}},
                "Met_LN_000": {"type": "LymphNode", "properties": {"snomed": "414123001", "icd": "C77"}},
                "Met_Liver_001": {"type": "Liver", "properties": {"icd": "C78.7"}},
                "Met_LN_001": {"type": "LymphNode", "properties": {"icd": "C77"}},
                "Tx_Gemcitabine_000": {"type": "Gemcitabine", "properties": {"snomed": "387316004", "code": "#D4882A"}},
                "Tx_Abraxane_000": {"type": "Abraxane", "properties": {"code": "#D4882A"}},
                "Tx_FOLFIRINOX_001": {"type": "FOLFIRINOX", "properties": {"snomed": "387316004", "code": "#D4882A Combination"}},
                "Tx_Oxaliplatin_001": {"type": "Oxaliplatin", "properties": {"code": "#D4882A"}},
            },
            "edges": [
                # Imaging Phenotype
                {"source": "Patient_panc_409", "target": "Tumor_panc_409", "relation": "hasTumor"},
                {"source": "Patient_panc_415", "target": "Tumor_panc_415", "relation": "hasTumor"},
                {"source": "Patient_panc_414", "target": "Tumor_panc_414", "relation": "hasTumor"},
                {"source": "Tumor_panc_409", "target": "Pancreas", "relation": "connectedToOrgan"},
                {"source": "Tumor_panc_415", "target": "Pancreas", "relation": "connectedToOrgan"},
                {"source": "Tumor_panc_414", "target": "Pancreas", "relation": "connectedToOrgan"},

                # CORAL Clinical
                {"source": "Patient_pdac_000", "target": "Tumor_pdac_000", "relation": "hasTumor"},
                {"source": "Tumor_pdac_000", "target": "Organ_PancTail_000", "relation": "locatedIn"},
                {"source": "Tumor_pdac_000", "target": "Organ_PancHead_000", "relation": "locatedIn"},
                {"source": "Tumor_pdac_000", "target": "Met_Liver_000", "relation": "hasMetastasis"},
                {"source": "Tumor_pdac_000", "target": "Met_LN_000", "relation": "hasMetastasis"},
                {"source": "Patient_pdac_000", "target": "Tx_Gemcitabine_000", "relation": "receivedTreatment"},
                {"source": "Patient_pdac_000", "target": "Tx_Abraxane_000", "relation": "receivedTreatment"},

                {"source": "Patient_pdac_001", "target": "Tumor_pdac_001", "relation": "hasTumor"},
                {"source": "Tumor_pdac_001", "target": "Met_Liver_001", "relation": "hasMetastasis"},
                {"source": "Tumor_pdac_001", "target": "Met_LN_001", "relation": "hasMetastasis"},
                {"source": "Patient_pdac_001", "target": "Tx_FOLFIRINOX_001", "relation": "receivedTreatment"},
                {"source": "Patient_pdac_001", "target": "Tx_Oxaliplatin_001", "relation": "receivedTreatment"},

                # Cross-modal ontology alignment (Pancreas_409 <-> PDAC_000)
                {"source": "Tumor_panc_409", "target": "Tumor_pdac_000", "relation": "alignsTo"},
                {"source": "Patient_panc_409", "target": "Patient_pdac_000", "relation": "alignsTo"},
            ],
        }

        with _amia_right:
            # Ontology Alignment annotation banner (above the KG, tab-3 specific)
            st.markdown(
                """<div style='background:linear-gradient(90deg,rgba(254,243,199,0.9) 0%,rgba(254,215,170,0.9) 100%);
                border:2px dashed #d97706;border-radius:10px;padding:16px 22px;margin-bottom:10px;font-size:16px;color:#78350f;line-height:1.6;'>
                <b style='color:#92400e;'>Ontology Alignment:</b>
                &nbsp;<span style='color:#b45309;font-weight:600;'>RadLex tumorVolume</span>
                &nbsp;&harr;&nbsp;<span style='color:#0f766e;font-weight:600;'>SNOMED tumorSize</span>
                &nbsp;|&nbsp;<span style='color:#b91c1c;font-weight:600;'>ICD C78 (metastatic)</span>
                &nbsp;|&nbsp;cross-modal bridge <code style='font-size:15px;'>panc_409 \u2194 pdac_000</code>
                </div>""",
                unsafe_allow_html=True,
            )
            components.html(
                build_kg_visualization(
                    _amia_kg_data,
                    highlight_nodes=["Patient_panc_409", "Patient_pdac_000",
                                     "Tumor_panc_409", "Tumor_pdac_000"],
                    height=900,
                ),
                height=930,
                scrolling=False,
            )

        # ---- Ontology bridges table (full width, below) ----
        st.markdown("#### Ontology bridges in this case")
        st.markdown(
            """
| Imaging (RadLex) | Clinical (SNOMED / ICD) | Relation |
|---|---|---|
| `tumorVolume` (80,985 vox) | `tumorSize` (1.82 cm) \u2013 SNOMED&nbsp;272741003 | equivalentTo |
| `connectedToOrgan \u2192 Pancreas` | `locatedIn \u2192 Pancreatic Head` \u2013 ICD&nbsp;C25.8 | sameAs |
| `tumorShape = diffuse/scattered` | `hasMetastasis` \u2013 ICD&nbsp;C78 (metastatic) | impliedBy |
| `Pancreas-CT (panc_409)` | `CORAL PDAC (pdac_000)` | cross-modal link |
            """
        )

# ============================================================================
# MODULE 4: FLARE24 — Multi-Organ Abdominal Atlas
# ============================================================================
# 100 cases with 13-organ FLARE22 GT segmentations (50 train_gt_label +
# 50 Validation-Public). Preprocessed into mmkg_cache/FLARE24_{Tr|Val}_NNNN/
# by preprocess_flare24.py. No tumor label — purely multi-organ anatomy.
# Distinct from FLARE23 (single-organ binary masks aggregated across cohort).
if _active_module == "flare24":
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>FLARE24: Multi-Organ Abdominal Atlas</h1>
            <p>13-organ segmentation (Liver, Kidneys, Spleen, Pancreas, Aorta, IVC, Adrenals, Gallbladder, Esophagus, Stomach, Duodenum)
               · MICCAI FLARE 2024 Task2 LaptopSeg · 100 cases (50 train_gt + 50 validation public)
               · GT ↔ SSL comparison (SSL ingestion pending coworker delivery)
               · FLARE24-vs-FLARE23 side-by-side (FLARE23 adds the Tumor label FLARE24 lacks)</p>
        </div>
        <div class="platform-badge">FLARE24 · external example</div>
    </div>
    """, unsafe_allow_html=True)

    # FLARE24 is NOT part of the reported OAKG benchmark. It is kept as an
    # external visualization example only; FLARE22 is the reported benchmark
    # and has its own module.
    st.warning(
        "**External visualization example — not part of the reported OAKG benchmark.** "
        "FLARE24 Task2 (LaptopSeg) redistributes the FLARE22 volumes, so the cases here "
        "are the same scans shown under their FLARE24 release identity. For AAAI "
        "reporting use the **FLARE22: OAKG 3D (AAAI)** module, which carries the real "
        "FLARE22 case IDs and the OAKG query/retrieval results."
    )

    _F24_INDEX_PATH = os.path.join(BASE_DIR, "mmkg_cache", "flare24_index.json")
    _F24_LABEL_NAMES = {
        1: "Liver", 2: "Right Kidney", 3: "Spleen", 4: "Pancreas", 5: "Aorta",
        6: "IVC", 7: "R. Adrenal", 8: "L. Adrenal", 9: "Gallbladder",
        10: "Esophagus", 11: "Stomach", 12: "Duodenum", 13: "Left Kidney",
    }

    if not os.path.exists(_F24_INDEX_PATH):
        st.warning(
            "FLARE24 index not found. Run `python preprocess_flare24.py` to generate "
            "`mmkg_cache/flare24_index.json` and per-case meshes/volumes."
        )
    else:
        with open(_F24_INDEX_PATH, "r") as _f:
            _f24_index = json.load(_f)
        _f24_cases = _f24_index.get("cases", [])

        if not _f24_cases:
            st.warning("flare24_index.json exists but lists 0 cases. Run preprocess_flare24.py.")
        else:
            # ---- Cohort summary strip ----
            _n_tr  = sum(1 for c in _f24_cases if c.get("split") == "train_gt")
            _n_val = sum(1 for c in _f24_cases if c.get("split") == "validation_public")
            _n_pan = sum(1 for c in _f24_cases if c.get("has_pancreas"))
            _n_liv = sum(1 for c in _f24_cases if c.get("has_liver"))
            st.markdown(f"""
            <div class="stat-row">
                <div class="stat-card"><div class="number">{len(_f24_cases)}</div><div class="unit">total cases</div></div>
                <div class="stat-card"><div class="number">{_n_tr}</div><div class="unit">train_gt</div></div>
                <div class="stat-card"><div class="number">{_n_val}</div><div class="unit">validation public</div></div>
                <div class="stat-card"><div class="number">{_n_pan}</div><div class="unit">with pancreas</div></div>
                <div class="stat-card"><div class="number">{_n_liv}</div><div class="unit">with liver</div></div>
            </div>
            """, unsafe_allow_html=True)

            # ---- Case picker ----
            f24_t1, f24_t2, f24_t3 = st.tabs([
                "Case Viewer (3D + Slices)",
                "Cohort Analytics",
                "Label Schema",
            ])

            with f24_t1:
                # --- Reusable renderer: decode a cached case dir → 3D mesh (+ slices) ---
                # Works for any cache dir with the standard {metadata,meshes,volume}.json
                # layout, so it serves both ground-truth (mmkg_cache/) and, once the
                # coworker delivers SSL predictions, SSL cache (mmkg_cache_ssl/).
                def _f24_default_opacity(_lid):
                    # Liver (1) semi-transparent so inner organs show through;
                    # Tumor (14) opaque so the lesion stands out; others mid-high.
                    _i = int(_lid)
                    return 0.30 if _i == 1 else (0.95 if _i == 14 else 0.85)

                def _f24_render_case(_cdir, _three_h=520, _slice_h=380,
                                     _show_slices=True, _kp="f24", _controls=True):
                    # _kp = unique widget-key prefix (required when two viewers render on the
                    # same page, e.g. side-by-side). _controls toggles the per-structure
                    # visibility checkbox + opacity slider panel.
                    _mp = os.path.join(_cdir, "metadata.json")
                    _xp = os.path.join(_cdir, "meshes.json")
                    _vp = os.path.join(_cdir, "volume.json")
                    if not (os.path.exists(_mp) and os.path.exists(_xp)):
                        st.error(f"Cache missing at `{_cdir}`. Run `python preprocess_flare24.py`.")
                        return None
                    with open(_mp) as _f: _m = json.load(_f)
                    with open(_xp) as _f: _mb = json.load(_f)
                    _lc = _m.get("label_config", {})
                    _np_meshes = {}
                    for _lid, _mm in _mb.items():
                        _np_meshes[_lid] = {
                            "verts":   np.frombuffer(base64.b64decode(_mm["verts_b64"]),   dtype=np.float32).reshape(-1, 3),
                            "faces":   np.frombuffer(base64.b64decode(_mm["faces_b64"]),   dtype=np.int32).reshape(-1, 3),
                            "normals": np.frombuffer(base64.b64decode(_mm["normals_b64"]), dtype=np.float32).reshape(-1, 3),
                            "n_verts": _mm["n_verts"], "n_faces": _mm["n_faces"],
                        }
                    _lm = {lid: {"name": cfg["name"], "rgb": cfg["rgb"]} for lid, cfg in _lc.items()}

                    # --- Per-structure visibility + opacity controls ---
                    if _controls and _np_meshes:
                        _lids = sorted(_np_meshes.keys(), key=lambda x: int(x))
                        _ac1, _ac2 = st.columns([1, 1])
                        with _ac1:
                            if st.button("All organs visible", key=f"{_kp}_allon"):
                                for _l in _lids: st.session_state[f"{_kp}_v_{_l}"] = True
                        with _ac2:
                            if st.button("Reset opacity", key=f"{_kp}_reset"):
                                for _l in _lids: st.session_state[f"{_kp}_o_{_l}"] = _f24_default_opacity(_l)
                        _ncol = min(len(_lids), 4)
                        _cols = st.columns(_ncol)
                        _op, _vis = {}, {}
                        for _i, _lid in enumerate(_lids):
                            _nm = _lm.get(_lid, {}).get("name", f"Label {_lid}")
                            _rgb = _lm.get(_lid, {}).get("rgb", [128, 128, 128])
                            with _cols[_i % _ncol]:
                                _on = st.checkbox(_nm, value=True, key=f"{_kp}_v_{_lid}")
                                _op[_lid] = st.slider(
                                    f"{_nm} opacity", 0.05, 1.0, _f24_default_opacity(_lid), 0.05,
                                    key=f"{_kp}_o_{_lid}", label_visibility="collapsed",
                                )
                            _vis[_lid] = _on
                        _meshes_show = {lid: mm for lid, mm in _np_meshes.items() if _vis.get(lid, True)}
                    else:
                        _op = {lid: _f24_default_opacity(lid) for lid in _np_meshes}
                        _meshes_show = _np_meshes

                    if not _meshes_show:
                        st.info("All structures hidden — enable at least one above.")
                    else:
                        components.html(
                            build_threejs_viewer(_meshes_show, _lm, _op, bg_color="0a0e1a", height=_three_h),
                            height=_three_h + 20, scrolling=False,
                        )
                    if _show_slices and os.path.exists(_vp):
                        with open(_vp) as _f: _v = json.load(_f)
                        components.html(
                            build_slice_viewer_html(_v, _lm, height=_slice_h),
                            height=_slice_h + 20, scrolling=False,
                        )
                    return _m

                # --- Placeholder shown until SSL predictions are ingested ---
                def _f24_ssl_placeholder(_mode_label, _cid):
                    st.markdown(f"""
                    <div class="kg-panel" style="border:1px dashed #f59e0b; background:rgba(245,158,11,0.06);">
                        <h4>⏳ Awaiting SSL delivery — {_mode_label}</h4>
                        <p>SSL predictions for <b>{_cid}</b> are not ingested yet. Your coworker is
                           producing them per <code>SSL_HANDOFF_REQUEST.md</code>. The moment a
                           <code>mmkg_cache_ssl/{_cid}/</code> cache (metadata + meshes + volume) lands,
                           this panel renders the SSL-predicted 13-organ segmentation automatically —
                           no code change needed.</p>
                    </div>
                    """, unsafe_allow_html=True)

                # --- Split filter ---
                _split_filter = st.radio(
                    "Split filter", ["All", "train_gt", "validation_public"],
                    horizontal=True, key="f24_split",
                )
                _pool = (_f24_cases if _split_filter == "All"
                         else [c for c in _f24_cases if c.get("split") == _split_filter])

                if not _pool:
                    st.info("No cases in this split.")
                else:
                    # --- Cohort table on top (sortable, click a row to load it below) ---
                    st.markdown("#### Cohort — click a row to load it in the viewer")
                    _table_rows = [{
                        "Case": c["case_id"],
                        "Split": c.get("split"),
                        "# Organs": len(c.get("labels_present", [])),
                        "Pancreas cm³": c.get("pancreas_cm3", 0),
                        "Liver cm³": c.get("liver_cm3", 0),
                        "Spleen cm³": c.get("spleen_cm3", 0),
                    } for c in _pool]
                    _event = st.dataframe(
                        _table_rows, key="f24_cohort_table",
                        on_select="rerun", selection_mode="single-row",
                        hide_index=True, width='stretch', height=300,
                    )
                    _sel_rows = getattr(getattr(_event, "selection", None), "rows", []) or []
                    _sel_idx = _sel_rows[0] if _sel_rows else 0
                    _sel_meta = _pool[_sel_idx]
                    _sel_case = _sel_meta["case_id"]

                    # --- Selected-case info strip ---
                    st.markdown(f"""
                    <div class="kg-panel">
                        <h4>{_sel_case} <span style="font-weight:400;color:#94a3b8;">· {_sel_meta.get("split")}</span></h4>
                        <p>
                          <b>Shape:</b> {_sel_meta.get("shape")} &nbsp;·&nbsp;
                          <b>Voxel (mm):</b> {_sel_meta.get("voxel_sizes")} &nbsp;·&nbsp;
                          <b>Organs labeled:</b> {len(_sel_meta.get("labels_present", []))}/13
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    # --- GT | SSL | Side-by-side | Diff | FLARE24 vs FLARE23 toggle ---
                    _mode = st.radio(
                        "View", ["Ground Truth", "SSL Prediction", "Side-by-side",
                                 "Diff", "FLARE24 vs FLARE23"],
                        horizontal=True, key="f24_viewmode",
                    )
                    _gt_dir  = os.path.join(BASE_DIR, "mmkg_cache", _sel_case)
                    _ssl_dir = os.path.join(BASE_DIR, "mmkg_cache_ssl", _sel_case)
                    _ssl_avail = os.path.exists(os.path.join(_ssl_dir, "meshes.json"))

                    if _mode == "Ground Truth":
                        _f24_render_case(_gt_dir, _three_h=520, _slice_h=380, _kp="f24gt")
                    elif _mode == "SSL Prediction":
                        if _ssl_avail:
                            _f24_render_case(_ssl_dir, _three_h=520, _slice_h=380, _kp="f24ssl")
                        else:
                            _f24_ssl_placeholder("SSL Prediction", _sel_case)
                    elif _mode == "Side-by-side":
                        _cL, _cR = st.columns(2)
                        with _cL:
                            st.caption("Ground Truth")
                            _f24_render_case(_gt_dir, _three_h=420, _slice_h=300, _kp="f24sbsL")
                        with _cR:
                            st.caption("SSL Prediction")
                            if _ssl_avail:
                                _f24_render_case(_ssl_dir, _three_h=420, _slice_h=300, _kp="f24sbsR")
                            else:
                                _f24_ssl_placeholder("SSL Prediction", _sel_case)
                    elif _mode == "Diff":
                        if _ssl_avail:
                            st.info(
                                "Both GT and SSL caches exist for this case. The voxel-level "
                                "diff overlay (highlighting where GT and SSL disagree) will be "
                                "wired in once SSL predictions are delivered and validated."
                            )
                        else:
                            _f24_ssl_placeholder("Diff overlay", _sel_case)
                        st.caption("Reference: Ground Truth")
                        _f24_render_case(_gt_dir, _three_h=460, _show_slices=False, _kp="f24diff")
                    else:  # FLARE24 vs FLARE23
                        # FLARE24 (13-organ, NO tumor) on the left vs FLARE23 (pan-cancer,
                        # HAS a Tumor label) on the right — so the tumor FLARE24 lacks is
                        # visible. FLARE23 GT is sparse per case (some cases are tumor-only),
                        # so the picker flags which structures each case actually contains.
                        _f23_idx_p = os.path.join(BASE_DIR, "mmkg_cache", "flare23_index.json")
                        _f23_cases = (json.load(open(_f23_idx_p))
                                      if os.path.exists(_f23_idx_p) else [])
                        _cL, _cR = st.columns(2)
                        with _cL:
                            st.caption(f"FLARE24 · {_sel_case} — 13 organs, no tumor label")
                            _f24_render_case(_gt_dir, _three_h=440, _slice_h=300, _kp="f24v23L")
                        with _cR:
                            if not _f23_cases:
                                st.warning("flare23_index.json not found — no FLARE23 cases to compare.")
                            else:
                                _f23_filter = st.radio(
                                    "FLARE23 filter", ["All", "With tumor", "No tumor"],
                                    horizontal=True, key="f23_filter",
                                )
                                _pool23 = _f23_cases
                                if _f23_filter == "With tumor":
                                    _pool23 = [c for c in _f23_cases if c.get("has_tumor")]
                                elif _f23_filter == "No tumor":
                                    _pool23 = [c for c in _f23_cases if not c.get("has_tumor")]
                                if not _pool23:
                                    st.info("No FLARE23 cases match this filter.")
                                else:
                                    def _f23_label(c):
                                        _organs = []
                                        if c.get("pancreas_cm3"): _organs.append("pancreas")
                                        if c.get("liver_cm3"):    _organs.append("liver")
                                        _t = (f"tumor {c.get('tumor_cm3')} cm³"
                                              if c.get("has_tumor") else "no tumor")
                                        _ctx = ("+".join(_organs) if _organs else "tumor-only")
                                        return f"{c['case_id']} · {_t} · {_ctx}"
                                    _f23_sel = st.selectbox(
                                        "FLARE23 case", _pool23,
                                        format_func=_f23_label, key="f23_case",
                                    )
                                    st.caption(f"FLARE23 · {_f23_label(_f23_sel)}")
                                    if not (_f23_sel.get("pancreas_cm3") or _f23_sel.get("liver_cm3")):
                                        st.caption("⚠️ This FLARE23 case annotates the tumor only "
                                                   "(no surrounding organs) — renders as an isolated lesion.")
                                    _f23_dir = os.path.join(BASE_DIR, "mmkg_cache", _f23_sel["case_id"])
                                    _f24_render_case(_f23_dir, _three_h=440, _slice_h=300, _kp="f23v23R")

                    # --- Per-organ measurements (ground truth) ---
                    st.markdown("#### Per-organ measurements (ground truth)")
                    _gt_meta_p = os.path.join(_gt_dir, "metadata.json")
                    _stats = {}
                    if os.path.exists(_gt_meta_p):
                        with open(_gt_meta_p) as _f:
                            _stats = json.load(_f).get("stats", {})
                    if _stats:
                        _rows = []
                        for _lid_str, _s in sorted(_stats.items(), key=lambda x: int(x[0])):
                            _rows.append({
                                "ID": int(_lid_str),
                                "Organ": _s.get("name"),
                                "Volume (cm³)": _s.get("volume_cm3"),
                                "Max diameter (mm)": _s.get("max_diameter_mm"),
                                "Extent X×Y×Z (mm)": " × ".join(str(e) for e in _s.get("extent_mm", [])),
                                "Centroid (mm)": _s.get("centroid_mm"),
                            })
                        st.dataframe(_rows, width='stretch', hide_index=True)

            with f24_t2:
                st.markdown("#### Cohort distribution")
                import plotly.graph_objects as _go
                # Pancreas + liver volume scatter
                _xs = [c.get("pancreas_cm3", 0) for c in _f24_cases]
                _ys = [c.get("liver_cm3", 0) for c in _f24_cases]
                _colors = ["#3b82f6" if c.get("split") == "train_gt" else "#f59e0b"
                           for c in _f24_cases]
                _labels = [c["case_id"] for c in _f24_cases]
                _fig = _go.Figure(data=_go.Scatter(
                    x=_xs, y=_ys, mode="markers",
                    marker=dict(size=10, color=_colors, line=dict(width=1, color="#1e293b")),
                    text=_labels, hovertemplate="%{text}<br>Pancreas %{x} cm³<br>Liver %{y} cm³<extra></extra>",
                ))
                _fig.update_layout(
                    xaxis_title="Pancreas volume (cm³)", yaxis_title="Liver volume (cm³)",
                    height=380, margin=dict(l=10, r=10, t=10, b=10),
                    plot_bgcolor="#f8fafc",
                )
                st.plotly_chart(_fig, width='stretch')
                st.caption("Blue = train_gt_label · Orange = Validation-Public")

                # Per-organ presence bar
                _present = {}
                for c in _f24_cases:
                    for _lid in c.get("labels_present", []):
                        _present[_lid] = _present.get(_lid, 0) + 1
                _names = [_F24_LABEL_NAMES.get(k, f"label_{k}") for k in sorted(_present)]
                _counts = [_present[k] for k in sorted(_present)]
                _fig2 = _go.Figure(data=_go.Bar(x=_names, y=_counts, marker_color="#3b82f6"))
                _fig2.update_layout(
                    xaxis_title="Organ", yaxis_title="# cases with this organ labeled",
                    height=340, margin=dict(l=10, r=10, t=10, b=10),
                    plot_bgcolor="#f8fafc",
                )
                st.plotly_chart(_fig2, width='stretch')

            with f24_t3:
                st.markdown("#### FLARE22 / FLARE24 label schema")
                _schema_rows = [
                    {"ID": k, "Organ": v,
                     "Color": f"<span style='display:inline-block;width:14px;height:14px;"
                              f"background:rgb({','.join(str(x) for x in LABEL_CONFIG['flare'].get(k, {}).get('rgb', [128,128,128]))});"
                              f"border-radius:3px;vertical-align:middle;'></span>"}
                    for k, v in _F24_LABEL_NAMES.items()
                ]
                _html = "<table style='font-size:0.85em;'><tr><th>ID</th><th>Organ</th><th>Color</th></tr>"
                for r in _schema_rows:
                    _html += f"<tr><td>{r['ID']}</td><td>{r['Organ']}</td><td>{r['Color']}</td></tr>"
                _html += "</table>"
                st.markdown(_html, unsafe_allow_html=True)
                st.caption(
                    "FLARE24 Task2 LaptopSeg uses the FLARE22 13-organ schema. "
                    "GT labels come from the 50-case FLARE22 ground truth. "
                    "**No tumor label** — this dataset is purely multi-organ anatomy."
                )


# ============================================================================
# MODULE 4b: FLARE22 — OAKG patient-level 3D (AAAI reporting module)
# ============================================================================
# The benchmark actually reported in OAKG. Renders the real FLARE22 patient-
# level NIfTI pairs (50 train_gt + 50 validation public) under their true
# FLARE22 case IDs, driven by mmkg_cache/flare22_index.json.
#
# Tumor is deliberately reported as UNOBSERVED rather than absent: FLARE22
# carries no tumor class, so neither a positive nor a negative tumor claim is
# supportable from this dataset.
if _active_module == "flare22":
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>FLARE22 — Patient-Level 3D for OAKG</h1>
            <p>MICCAI FLARE 2022 · 13-organ abdominal segmentation · 100 patient-level CT/mask pairs
               · CT slice overlays, interactive 3D organ surfaces, organ measurements
               · OAKG query anchor and retrieval results · tumor status reported as UNOBSERVED</p>
        </div>
        <div class="platform-badge">FLARE22 · reported benchmark</div>
    </div>
    """, unsafe_allow_html=True)

    _f22 = load_flare22_index()
    if not _f22:
        st.error(
            "`mmkg_cache/flare22_index.json` not found. Build it with:\n\n"
            "```\npython verify_flare22_geometry.py --json mmkg_cache/flare22_geometry_report.json\n"
            "python build_flare22_index.py\n```"
        )
    else:
        _f22_cases = _f22.get("cases", [])
        _f22_counts = _f22.get("counts", {})
        _f22_by_id = {c["case_id"]: c for c in _f22_cases}
        _f22_labels = {int(k): v for k, v in _f22.get("label_schema", {}).items()}

        st.markdown(f"""
        <div class="stat-row">
            <div class="stat-card"><div class="number">{_f22_counts.get('total', 0)}</div><div class="unit">FLARE22 cases</div></div>
            <div class="stat-card"><div class="number">{_f22_counts.get('with_3d', 0)}</div><div class="unit">with 3D</div></div>
            <div class="stat-card"><div class="number">{_f22_counts.get('train_gt', 0)}</div><div class="unit">train_gt</div></div>
            <div class="stat-card"><div class="number">{_f22_counts.get('validation_public', 0)}</div><div class="unit">validation public</div></div>
            <div class="stat-card"><div class="number">{_f22_counts.get('in_oakg', 0)}</div><div class="unit">used in OAKG</div></div>
        </div>
        """, unsafe_allow_html=True)

        _f22_t1, _f22_t2, _f22_t3, _f22_t4, _f22_t5 = st.tabs([
            "AAAI · OAKG Query & Retrieval",
            "Case Viewer (3D + Slices)",
            "Cohort Analytics",
            "Label Schema & Observation Scope",
            "Provenance & Geometry QC",
        ])

        # ------------------------------------------------------------------
        # TAB 1 — the AAAI demonstration: query anchor + its top retrieved cases
        # ------------------------------------------------------------------
        with _f22_t1:
            _queries = _f22.get("oakg", {}).get("queries", [])
            if not _queries:
                st.warning(
                    "No OAKG queries returning FLARE cases were found in "
                    "`mmkg_cache_ud4/oakg_queries.json`."
                )
            else:
                st.caption(
                    "UD's OAKG (ontology-aware KG) retrieval, restricted to the queries whose "
                    "results are FLARE22 cases. Every case below is a real FLARE22 patient-level "
                    "volume rendered from its own CT and segmentation. 3D surfaces load "
                    "immediately; tick **Show CT slices** under either case to add the "
                    "slice-by-slice mask overlay (~43 MB per case, so it is off by default here)."
                )
                _qi = st.selectbox(
                    "Information need (natural-language query)", range(len(_queries)),
                    format_func=lambda i: f"{_queries[i]['id']} · {_queries[i]['need']}",
                    key="f22_qsel",
                )
                _q = _queries[_qi]

                _chips = "".join(
                    f"<span style='background:#1e293b;border:1px solid #334155;border-radius:6px;"
                    f"padding:3px 9px;margin:3px 5px 3px 0;display:inline-block;font-family:monospace;"
                    f"font-size:12px;color:#e2e8f0;'>{_c['feature']} "
                    f"<b style='color:#fbbf24;'>{_c['op']} {_c['value']}</b></span>"
                    for _c in _q.get("conditions", []))
                st.markdown(f"**Parsed conditions** ({_q.get('n_conditions')}) &nbsp; {_chips}",
                            unsafe_allow_html=True)

                # ---- Query case (anchor) ----
                _anchor_row = flare22_resolve(_q.get("anchor"), _f22)
                st.markdown("### Query case (anchor)")
                if not _anchor_row:
                    st.warning(f"Anchor `{_q.get('anchor')}` is not a FLARE22 case in the index.")
                else:
                    st.markdown(f"""
                    <div class="kg-panel">
                        <h4 style="margin-top:0;">{_anchor_row['case_id']}
                          <span style="font-weight:400;color:#94a3b8;">
                          · source file <code>{_anchor_row['source_id']}</code>
                          · {_anchor_row['split']}</span></h4>
                        <p><b>Shape:</b> {_anchor_row.get('shape')} &nbsp;·&nbsp;
                           <b>Voxel (mm):</b> {flare22_fmt_spacing(_anchor_row.get('voxel_sizes'))} &nbsp;·&nbsp;
                           <b>Organs labelled:</b> {_anchor_row.get('n_organs')}/13</p>
                    </div>
                    """, unsafe_allow_html=True)
                    render_flare22_observation_scope(_anchor_row, _f22)
                    render_flare22_case(_anchor_row, key_prefix="f22anchor",
                                        three_h=480, slice_h=340,
                                        slices_default=False)
                    st.markdown("**Organ measurements — query case**")
                    render_flare22_measurements(_anchor_row)

                # ---- Retrieved cases ----
                st.markdown("### Top retrieved cases")
                _res = _q.get("results", [])
                _rrows = []
                for _r in _res:
                    _row_case = flare22_resolve(_r["candidate"], _f22)
                    _entry = {
                        "Rank": _r["rank"],
                        "Retrieved case": (_row_case["case_id"] if _row_case
                                           else _r["candidate"]),
                        "Source ID": _r["candidate"],
                        "Matched": f"{_r['conditions_matched']}/{_q.get('n_conditions')}",
                        "3D": "yes" if (_row_case and _row_case.get("has_3d")) else "no",
                    }
                    for _k, _v in _r.get("feature_values", {}).items():
                        _entry[_k] = round(_v, 1) if isinstance(_v, float) else _v
                    _rrows.append(_entry)
                st.markdown("Click a row to load that retrieved case in 3D below.")
                _rev = st.dataframe(_rrows, key="f22_res_table", on_select="rerun",
                                    selection_mode="single-row", hide_index=True,
                                    width="stretch", height=230)
                _rsel = getattr(getattr(_rev, "selection", None), "rows", []) or []
                _rc = _res[_rsel[0] if _rsel else 0]
                _rc_row = flare22_resolve(_rc["candidate"], _f22)

                if not _rc_row:
                    st.error(f"Retrieved case `{_rc['candidate']}` not found in the FLARE22 index.")
                else:
                    st.markdown(
                        f"#### Retrieved · `{_rc_row['case_id']}` "
                        f"(source `{_rc_row['source_id']}`) · rank {_rc['rank']} · "
                        f"matched {_rc['conditions_matched']}/{_q.get('n_conditions')}"
                    )
                    render_flare22_observation_scope(_rc_row, _f22)
                    render_flare22_case(_rc_row, key_prefix="f22ret",
                                        three_h=480, slice_h=340,
                                        slices_default=False)
                    st.markdown("**Organ measurements — retrieved case**")
                    render_flare22_measurements(_rc_row)

                    # Query-vs-retrieved comparison on the queried features only
                    if _anchor_row:
                        st.markdown("**Query vs retrieved — queried organs**")
                        _feat_to_lid = {
                            "liver_volume_cm3": 1, "right_kidney_volume_cm3": 2,
                            "spleen_volume_cm3": 3, "pancreas_volume_cm3": 4,
                            "left_kidney_volume_cm3": 13,
                        }
                        _cmp = []
                        for _c in _q.get("conditions", []):
                            _lid = _feat_to_lid.get(_c["feature"])
                            if not _lid:
                                continue
                            _a = _anchor_row.get("stats", {}).get(str(_lid), {}).get("volume_cm3")
                            _b = _rc_row.get("stats", {}).get(str(_lid), {}).get("volume_cm3")
                            _cmp.append({
                                "Organ": _f22_labels.get(_lid, str(_lid)),
                                "Condition": f"{_c['op']} {_c['value']}",
                                "Query case (cm³)": _a,
                                "Retrieved (cm³)": _b,
                                "Δ (cm³)": (round(_b - _a, 2)
                                            if isinstance(_a, (int, float))
                                            and isinstance(_b, (int, float)) else None),
                            })
                        if _cmp:
                            st.dataframe(_cmp, width='stretch', hide_index=True)

        # ------------------------------------------------------------------
        # TAB 2 — free browse of all 100 FLARE22 cases
        # ------------------------------------------------------------------
        with _f22_t2:
            _sf = st.radio("Split filter", ["All", "train_gt", "validation_public",
                                            "Used in OAKG"],
                           horizontal=True, key="f22_split")
            if _sf == "All":
                _pool22 = _f22_cases
            elif _sf == "Used in OAKG":
                _pool22 = [c for c in _f22_cases if c.get("in_oakg")]
            else:
                _pool22 = [c for c in _f22_cases if c.get("split") == _sf]

            if not _pool22:
                st.info("No cases in this split.")
            else:
                st.markdown("#### Cohort — click a row to load it in the viewer")
                _t22 = [{
                    "Case": c["case_id"],
                    "Source ID": c["source_id"],
                    "Split": c.get("split"),
                    "# Organs": c.get("n_organs", 0),
                    "Pancreas cm³": c.get("pancreas_cm3", 0),
                    "Liver cm³": c.get("liver_cm3", 0),
                    "Spleen cm³": c.get("spleen_cm3", 0),
                    "In OAKG": "yes" if c.get("in_oakg") else "",
                } for c in _pool22]
                _ev22 = st.dataframe(_t22, key="f22_cohort_table", on_select="rerun",
                                     selection_mode="single-row", hide_index=True,
                                     width='stretch', height=300)
                _sr = getattr(getattr(_ev22, "selection", None), "rows", []) or []
                _sc = _pool22[_sr[0] if _sr else 0]

                _geo = _sc.get("geometry", {})
                _geo_ok = _geo.get("verified") and not _geo.get("needs_resample")
                st.markdown(f"""
                <div class="kg-panel">
                    <h4 style="margin-top:0;">{_sc['case_id']}
                      <span style="font-weight:400;color:#94a3b8;">
                      · <code>{_sc['source_id']}</code> · {_sc.get('split')}</span></h4>
                    <p><b>Shape:</b> {_sc.get('shape')} &nbsp;·&nbsp;
                       <b>Voxel (mm):</b> {flare22_fmt_spacing(_sc.get('voxel_sizes'))} &nbsp;·&nbsp;
                       <b>Orientation:</b> {_geo.get('ct_orientation', '?')} &nbsp;·&nbsp;
                       <b>Organs:</b> {_sc.get('n_organs')}/13 &nbsp;·&nbsp;
                       <b>CT/mask geometry:</b>
                       <span style="color:{'#22c55e' if _geo_ok else '#f59e0b'};">
                       {'verified aligned' if _geo_ok else 'see Geometry QC tab'}</span></p>
                    <p style="font-size:0.85em;color:#94a3b8;margin:0;">
                       CT <code>{_sc.get('source_ct')}</code><br>
                       Mask <code>{_sc.get('source_seg')}</code></p>
                </div>
                """, unsafe_allow_html=True)

                render_flare22_observation_scope(_sc, _f22)
                # slices_default=False here too: st.tabs executes EVERY tab body
                # on every rerun (only the active panel is shown), so a slice
                # viewer defaulted on in this tab would pull its ~43 MB volume
                # even while the user is looking at the AAAI tab.
                render_flare22_case(_sc, key_prefix="f22view", three_h=520,
                                    slice_h=380, slices_default=False)
                st.markdown("#### Per-organ measurements")
                render_flare22_measurements(_sc)

        # ------------------------------------------------------------------
        # TAB 3 — cohort analytics
        # ------------------------------------------------------------------
        with _f22_t3:
            import plotly.graph_objects as _go22
            st.markdown("#### Cohort distribution")
            _oakg_ids = {c["case_id"] for c in _f22_cases if c.get("in_oakg")}
            _xs = [c.get("pancreas_cm3", 0) for c in _f22_cases]
            _ys = [c.get("liver_cm3", 0) for c in _f22_cases]
            _cols22 = ["#ef4444" if c["case_id"] in _oakg_ids
                       else ("#3b82f6" if c.get("split") == "train_gt" else "#f59e0b")
                       for c in _f22_cases]
            _sizes = [16 if c["case_id"] in _oakg_ids else 9 for c in _f22_cases]
            _fig22 = _go22.Figure(data=_go22.Scatter(
                x=_xs, y=_ys, mode="markers",
                marker=dict(size=_sizes, color=_cols22, line=dict(width=1, color="#1e293b")),
                text=[c["case_id"] for c in _f22_cases],
                hovertemplate="%{text}<br>Pancreas %{x} cm³<br>Liver %{y} cm³<extra></extra>",
            ))
            _fig22.update_layout(
                xaxis_title="Pancreas volume (cm³)", yaxis_title="Liver volume (cm³)",
                height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#f8fafc",
            )
            st.plotly_chart(_fig22, width='stretch')
            st.caption("Red (enlarged) = case used in an OAKG query · "
                       "Blue = train_gt · Orange = validation public")

            _present22 = {}
            for c in _f22_cases:
                for _lid in c.get("labels_present", []):
                    _present22[_lid] = _present22.get(_lid, 0) + 1
            _fig22b = _go22.Figure(data=_go22.Bar(
                x=[_f22_labels.get(k, f"label_{k}") for k in sorted(_present22)],
                y=[_present22[k] for k in sorted(_present22)],
                marker_color="#3b82f6",
            ))
            _fig22b.update_layout(
                xaxis_title="Organ", yaxis_title="# cases with this organ labelled",
                height=340, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#f8fafc",
            )
            st.plotly_chart(_fig22b, width='stretch')
            st.caption("No bar exists for a tumor class — FLARE22 does not annotate tumors.")

        # ------------------------------------------------------------------
        # TAB 4 — label schema + the dataset-level observation scope
        # ------------------------------------------------------------------
        with _f22_t4:
            st.markdown("#### FLARE22 label schema (13 organs, no tumor class)")
            _sh = "<table style='font-size:0.85em;'><tr><th>ID</th><th>Organ</th><th>Colour</th></tr>"
            for _k in sorted(_f22_labels):
                _rgb = LABEL_CONFIG['flare'].get(_k, {}).get('rgb', [128, 128, 128])
                _sh += (f"<tr><td>{_k}</td><td>{_f22_labels[_k]}</td><td>"
                        f"<span style='display:inline-block;width:14px;height:14px;"
                        f"background:rgb({','.join(str(x) for x in _rgb)});border-radius:3px;"
                        f"vertical-align:middle;'></span></td></tr>")
            _sh += "</table>"
            st.markdown(_sh, unsafe_allow_html=True)

            st.markdown("#### Dataset-level observation scope")
            st.markdown(f"""
            <div class="kg-panel" style="border-left:4px solid #22c55e;">
                <h4 style="margin-top:0;color:#22c55e;">OBSERVED</h4>
                <p>Abdominal organ anatomy (13 classes) · organ morphology and shape ·
                   organ volumetry (volume, max diameter, extent, centroid) ·
                   inter-organ spatial relationships.</p>
            </div>
            <div class="kg-panel" style="border-left:4px solid #f59e0b;">
                <h4 style="margin-top:0;color:#f59e0b;">UNOBSERVED</h4>
                <p>{" · ".join(_f22.get("unobserved_findings", []))}</p>
                <p style="color:#fbbf24;"><b>Reason:</b> {_f22.get("unobserved_reason")}</p>
                <p style="color:#94a3b8;font-size:0.9em;margin-bottom:0;">
                   UNOBSERVED is not ABSENT. A FLARE22 case with no tumor annotation
                   is a case whose tumor status was never assessed, so it must not be
                   counted as a tumor-negative example.</p>
            </div>
            """, unsafe_allow_html=True)

        # ------------------------------------------------------------------
        # TAB 5 — provenance + the CT/mask geometry verification evidence
        # ------------------------------------------------------------------
        with _f22_t5:
            _prov = _f22.get("provenance", {})
            st.markdown("#### Data provenance")
            st.info(_prov.get("note", ""))
            st.markdown(f"""
            - **Root:** `{_prov.get('root')}`
            - **Training (labelled):** `{_prov.get('train_gt')}`
            - **Validation:** `{_prov.get('validation')}`
            - **Geometry report:** `{_prov.get('geometry_report')}`
            """)

            st.markdown("#### CT ↔ segmentation geometry verification")
            st.caption(
                "Every case is checked header-only for matching dimensions, voxel spacing, "
                "orientation (which also catches reversed slice order), origin and full affine "
                "before any mesh is generated. Nearest-neighbour resampling is applied only to "
                "cases that fail — resampling an already-aligned mask would just degrade labels."
            )
            _ng = sum(1 for c in _f22_cases if c.get("geometry", {}).get("verified"))
            _nr = sum(1 for c in _f22_cases if c.get("geometry", {}).get("needs_resample"))
            _c1, _c2, _c3 = st.columns(3)
            _c1.metric("Cases verified", f"{_ng}/{len(_f22_cases)}")
            _c2.metric("Geometry aligned", f"{_ng - _nr}/{_ng}" if _ng else "—")
            _c3.metric("Needed resampling", _nr)

            _grows = [{
                "Case": c["case_id"],
                "Source ID": c["source_id"],
                "CT shape": str(c.get("geometry", {}).get("ct_shape")),
                "Spacing (mm)": str(c.get("geometry", {}).get("ct_spacing")),
                "Orientation": c.get("geometry", {}).get("ct_orientation"),
                "Dims": "ok" if c.get("geometry", {}).get("checks", {}).get("dimensions") else "FAIL",
                "Spacing✓": "ok" if c.get("geometry", {}).get("checks", {}).get("voxel_spacing") else "FAIL",
                "Orient✓": "ok" if c.get("geometry", {}).get("checks", {}).get("orientation") else "FAIL",
                "Origin✓": "ok" if c.get("geometry", {}).get("checks", {}).get("origin") else "FAIL",
                "Affine✓": "ok" if c.get("geometry", {}).get("checks", {}).get("affine") else "FAIL",
                "Resampled": "yes" if c.get("geometry", {}).get("needs_resample") else "no",
            } for c in _f22_cases]
            st.dataframe(_grows, width='stretch', hide_index=True, height=320)

            st.markdown("#### Cache provenance")
            st.caption(
                "Each FLARE22 case is linked to its 3D cache only when that cache records "
                "the FLARE22 source file as its own `source_image`. The cache directories "
                "carry FLARE24_* names because they were first built under the FLARE24 "
                "release identity — the underlying scans are FLARE22."
            )
            _pv = [{"Case": c["case_id"], "Source ID": c["source_id"],
                    "Cache dir": c.get("cache_dir"),
                    "Provenance verified": "yes" if c.get("cache_provenance_verified") else "NO",
                    "3D mesh": "yes" if c.get("has_3d") else "no"}
                   for c in _f22_cases]
            st.dataframe(_pv, width='stretch', hide_index=True, height=280)


# ============================================================================
# MODULE 5: SEMIR — Ground Truth vs Prediction (coworker's GNN/graph-minor model)
# ============================================================================
# Renders SEMIR (Miller & Lee, ICML 2026) predicted segmentations side-by-side
# with ground truth, for the Task07 pancreas + LiTS cases that have both a GT
# cache (mmkg_cache/<case>/) and an ingested prediction cache
# (mmkg_cache_ssl/<case>/, built by ingest_semir.py). Dice: pancreas recomputed
# vs Task07 GT; LiTS from the model's prediction_summary.json.
if _active_module == "semir":
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>SEMIR: Ground Truth ↔ Prediction</h1>
            <p>Side-by-side 3D comparison of ground-truth segmentation vs the SEMIR graph-minor/GNN
               prediction · MSD Task07 pancreas + LiTS liver · Dice + volume agreement per case</p>
        </div>
        <div class="platform-badge">SEMIR · GT vs Pred</div>
    </div>
    """, unsafe_allow_html=True)

    _SEMIR_INDEX = os.path.join(BASE_DIR, "mmkg_cache", "semir_index.json")
    if not os.path.exists(_SEMIR_INDEX):
        st.warning(
            "No SEMIR predictions ingested yet. Run `python ingest_semir.py` to mesh the "
            "coworker's masks into `mmkg_cache_ssl/` and build `semir_index.json`."
        )
    else:
        with open(_SEMIR_INDEX) as _f:
            _semir_cases = json.load(_f).get("cases", [])

        def _semir_render(_cdir, _kp, _three_h=440, _controls=True):
            """Render a cached case (GT or prediction) — meshes.json + metadata.json."""
            _mp = os.path.join(_cdir, "metadata.json")
            _xp = os.path.join(_cdir, "meshes.json")
            if not (os.path.exists(_mp) and os.path.exists(_xp)):
                st.info(f"No cache at `{os.path.basename(_cdir)}`.")
                return None
            with open(_mp) as _f: _m = json.load(_f)
            with open(_xp) as _f: _mb = json.load(_f)
            _lc = _m.get("label_config", {})
            _np = {}
            for _lid, _mm in _mb.items():
                try:
                    _np[_lid] = {
                        "verts":   np.frombuffer(base64.b64decode(_mm["verts_b64"]),   dtype=np.float32).reshape(-1, 3),
                        "faces":   np.frombuffer(base64.b64decode(_mm["faces_b64"]),   dtype=np.int32).reshape(-1, 3),
                        "normals": np.frombuffer(base64.b64decode(_mm["normals_b64"]), dtype=np.float32).reshape(-1, 3),
                        "n_verts": _mm["n_verts"], "n_faces": _mm["n_faces"],
                    }
                except Exception:
                    continue
            _lm = {lid: {"name": cfg.get("name", lid), "rgb": cfg.get("rgb", [200, 120, 60])}
                   for lid, cfg in _lc.items()}
            _op = {lid: (0.35 if int(lid) == 1 else 0.95) for lid in _np}
            if _controls and _np:
                _cols = st.columns(len(_np))
                for _i, _lid in enumerate(sorted(_np, key=lambda x: int(x))):
                    with _cols[_i]:
                        _nm = _lm.get(_lid, {}).get("name", _lid)
                        _on = st.checkbox(_nm, value=True, key=f"{_kp}_v_{_lid}")
                        _op[_lid] = st.slider(f"{_nm} op", 0.05, 1.0, _op[_lid], 0.05,
                                              key=f"{_kp}_o_{_lid}", label_visibility="collapsed")
                        if not _on:
                            _op[_lid] = None
                _np = {lid: m for lid, m in _np.items() if _op.get(lid) is not None}
            if not _np:
                st.info("All structures hidden.")
                return _m
            components.html(
                build_threejs_viewer(_np, _lm, {k: v for k, v in _op.items() if v is not None},
                                     bg_color="0a0e1a", height=_three_h),
                height=_three_h + 20, scrolling=False,
            )
            return _m

        # ---- Dataset selector ----
        _ds_label = st.radio("Dataset", ["Pancreas (Task07)", "LiTS (liver)"],
                             horizontal=True, key="semir_ds")
        _dskey = "pancreas" if _ds_label.startswith("Pancreas") else "lits"
        _pool = [c for c in _semir_cases if c.get("dataset") == _dskey]

        if not _pool:
            st.info(f"No ingested {_dskey} predictions. Run `python ingest_semir.py`.")
        else:
            # ---- Cohort table: Dice + predicted volumes ----
            st.markdown("#### Cohort — click a row to compare it below")
            _rows = [{
                "Case": c["case_id"],
                "Organ Dice": c.get("organ_dice"),
                "Tumor Dice": c.get("tumor_dice"),
                "Pred organ cm³": c.get("pred_organ_cm3"),
                "Pred tumor cm³": c.get("pred_tumor_cm3"),
                "Tumor predicted": "yes" if c.get("has_pred_tumor") else "no",
            } for c in _pool]
            _ev = st.dataframe(_rows, key="semir_table", on_select="rerun",
                               selection_mode="single-row", hide_index=True,
                               width='stretch', height=260)
            _sel_rows = getattr(getattr(_ev, "selection", None), "rows", []) or []
            _sel = _pool[_sel_rows[0] if _sel_rows else 0]
            _cid = _sel["case_id"]

            # ---- GT volumes (from GT cache) for the metrics card ----
            _gt_dir = os.path.join(BASE_DIR, "mmkg_cache", _cid)
            _gt_stats = {}
            _gt_meta_p = os.path.join(_gt_dir, "metadata.json")
            if os.path.exists(_gt_meta_p):
                with open(_gt_meta_p) as _f:
                    _gt_stats = json.load(_f).get("stats", {})

            def _vol(stats, lid):
                return stats.get(lid, {}).get("volume_cm3", 0)

            _od = _sel.get("organ_dice"); _td = _sel.get("tumor_dice")
            def _dcol(d):
                if d is None: return "#94a3b8"
                return "#16a34a" if d >= 0.7 else ("#d97706" if d >= 0.4 else "#dc2626")
            st.markdown(f"""
            <div class="stat-row">
                <div class="stat-card"><div class="number" style="color:{_dcol(_od)}">{_od if _od is not None else '—'}</div><div class="unit">organ Dice</div></div>
                <div class="stat-card"><div class="number" style="color:{_dcol(_td)}">{_td if _td is not None else '—'}</div><div class="unit">tumor Dice</div></div>
                <div class="stat-card"><div class="number">{_vol(_gt_stats,'1')} / {_sel.get('pred_organ_cm3',0)}</div><div class="unit">organ cm³ (GT / pred)</div></div>
                <div class="stat-card"><div class="number">{_vol(_gt_stats,'2')} / {_sel.get('pred_tumor_cm3',0)}</div><div class="unit">tumor cm³ (GT / pred)</div></div>
            </div>
            """, unsafe_allow_html=True)
            st.caption(
                "Dice colour: green ≥0.70 · amber 0.40–0.69 · red <0.40. "
                + ("Pancreas Dice recomputed vs Task07 GT." if _dskey == "pancreas"
                   else "LiTS Dice from the model's prediction_summary.json.")
            )

            # ---- Side-by-side 3D ----
            _cL, _cR = st.columns(2)
            with _cL:
                st.markdown(f"**Ground Truth** · {_cid}")
                if os.path.exists(_gt_meta_p):
                    _semir_render(_gt_dir, _kp="semgt", _three_h=460)
                else:
                    st.info(f"No GT cache for {_cid} (run the GT preprocessor for this case).")
            with _cR:
                st.markdown(f"**SEMIR Prediction** · {_cid}")
                _semir_render(os.path.join(BASE_DIR, "mmkg_cache_ssl", _cid),
                              _kp="sempred", _three_h=460)


if _active_module == "try1":
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>UD Deliveries — Try 1 / Try 2</h1>
            <p>Coworker UD's ground-truth vs prediction deliveries meshed to 3D. <b>Try 1</b> was the
               first raw delivery (single-label); <b>Try 2</b> is the second batch — a new model that is
               <b>multi-label</b> (pancreas <i>and</i> tumor) across the Task07 pancreas set.</p>
        </div>
        <div class="platform-badge">UD · GT vs Pred</div>
    </div>
    """, unsafe_allow_html=True)

    def _ud_render(_cdir, _kp, _h=470, _opacity=None):
        _mp = os.path.join(_cdir, "metadata.json")
        _xp = os.path.join(_cdir, "meshes.json")
        if not (os.path.exists(_mp) and os.path.exists(_xp)):
            st.info("No cache for this side.")
            return
        with open(_mp) as _f:
            _m = json.load(_f)
        with open(_xp) as _f:
            _mb = json.load(_f)
        _meshes = {}
        for _lid, _mm in _mb.items():
            try:
                _meshes[_lid] = {
                    "verts": np.frombuffer(base64.b64decode(_mm["verts_b64"]), np.float32).reshape(-1, 3),
                    "faces": np.frombuffer(base64.b64decode(_mm["faces_b64"]), np.int32).reshape(-1, 3),
                    "normals": np.frombuffer(base64.b64decode(_mm["normals_b64"]), np.float32).reshape(-1, 3),
                    "n_verts": _mm["n_verts"], "n_faces": _mm["n_faces"]}
            except Exception:
                continue
        if not _meshes:
            st.info("Empty mesh (structure too small).")
            return
        _lc = _m.get("label_config", {})
        _lm = {lid: {"name": cfg.get("name", lid), "rgb": cfg.get("rgb", [200, 120, 60])}
               for lid, cfg in _lc.items()}
        _op = {lid: (_opacity.get(lid, 0.9) if isinstance(_opacity, dict) else 0.92) for lid in _meshes}
        components.html(build_threejs_viewer(_meshes, _lm, _op, bg_color="0a0e1a", height=_h),
                        height=_h + 20, scrolling=False)

    def _ud_multi_render(_cdir, _kp, _h=460):
        """Multi-label GT/pred renderer with per-label visibility + opacity (organ translucent)."""
        _mp = os.path.join(_cdir, "metadata.json"); _xp = os.path.join(_cdir, "meshes.json")
        if not (os.path.exists(_mp) and os.path.exists(_xp)):
            st.info("No cache for this side."); return
        _m = json.load(open(_mp)); _mb = json.load(open(_xp))
        _meshes = {}
        for _lid, _mm in _mb.items():
            try:
                _meshes[_lid] = {
                    "verts": np.frombuffer(base64.b64decode(_mm["verts_b64"]), np.float32).reshape(-1, 3),
                    "faces": np.frombuffer(base64.b64decode(_mm["faces_b64"]), np.int32).reshape(-1, 3),
                    "normals": np.frombuffer(base64.b64decode(_mm["normals_b64"]), np.float32).reshape(-1, 3),
                    "n_verts": _mm["n_verts"], "n_faces": _mm["n_faces"]}
            except Exception:
                continue
        if not _meshes:
            st.info("Empty mesh (structure too small)."); return
        _lc = _m.get("label_config", {})
        _lm = {lid: {"name": cfg.get("name", lid), "rgb": cfg.get("rgb", [200, 120, 60])}
               for lid, cfg in _lc.items()}
        _op = {lid: (0.35 if int(lid) == 1 else 0.95) for lid in _meshes}
        _cols = st.columns(len(_meshes))
        for _i, _lid in enumerate(sorted(_meshes, key=lambda x: int(x))):
            with _cols[_i]:
                _nm = _lm.get(_lid, {}).get("name", _lid)
                _on = st.checkbox(_nm, value=True, key=f"{_kp}_v_{_lid}")
                _op[_lid] = st.slider(f"{_nm} op", 0.05, 1.0, _op[_lid], 0.05,
                                      key=f"{_kp}_o_{_lid}", label_visibility="collapsed")
                if not _on:
                    _op[_lid] = None
        _show = {lid: m for lid, m in _meshes.items() if _op.get(lid) is not None}
        if not _show:
            st.info("All structures hidden."); return
        components.html(build_threejs_viewer(_show, _lm, {k: v for k, v in _op.items() if v is not None},
                                             bg_color="0a0e1a", height=_h), height=_h + 20, scrolling=False)

    def _flare_player(frames_b64, h=560):
        """Compact 2D slice player (slider + play) for the FLARE GT-vs-pred overlay frames."""
        uris = "[" + ",".join('"data:image/jpeg;base64,' + f + '"' for f in frames_b64) + "]"
        return ("""<div style="width:100%;height:__H__px;background:#0a0e1a;border-radius:10px;overflow:hidden;
     display:flex;flex-direction:column;font-family:system-ui">
  <div style="flex:1;min-height:0;display:flex;align-items:center;justify-content:center;position:relative">
    <img id="fp" draggable="false" style="max-width:100%;max-height:100%;object-fit:contain"/>
    <div id="fc" style="position:absolute;top:8px;right:12px;color:#9fb2d0;font:12px monospace;
         background:rgba(0,0,0,.5);padding:2px 8px;border-radius:10px"></div>
  </div>
  <div style="display:flex;align-items:center;gap:8px;padding:8px 12px;background:rgba(255,255,255,.04)">
    <button id="pp" style="background:rgba(255,255,255,.12);color:#dfe8f5;border:1px solid rgba(255,255,255,.2);
        border-radius:5px;padding:4px 12px;cursor:pointer;font-size:13px">&#9654; play</button>
    <input id="sl" type="range" min="0" max="0" value="0" style="flex:1;cursor:pointer"/>
  </div>
</div>
<script>
const F=__URIS__; const im=document.getElementById('fp'),sl=document.getElementById('sl'),
  fc=document.getElementById('fc'),pp=document.getElementById('pp');
let i=0,playing=false,timer=null; sl.max=F.length-1;
function show(k){ i=((k%F.length)+F.length)%F.length; im.src=F[i]; sl.value=i; fc.textContent='slice '+(i+1)+' / '+F.length; }
function play(){ playing=!playing; pp.innerHTML=playing?'&#10074;&#10074; pause':'&#9654; play';
  if(playing){ timer=setInterval(()=>show(i+1),140);} else { clearInterval(timer);} }
pp.onclick=play; sl.oninput=()=>{ if(playing)play(); show(parseInt(sl.value)); };
show(0);
</script>""".replace("__H__", str(h)).replace("__URIS__", uris))

    _ud_batch = st.radio("Delivery batch", ["Try 1", "Try 2", "Try 3", "Try 4", "Try 5"], index=4,
                         horizontal=True, key="ud_batch")

    if _ud_batch == "Try 1":
        _UD_INDEX = os.path.join(BASE_DIR, "mmkg_cache_ud", "ud_index.json")
        if not os.path.exists(_UD_INDEX):
            st.warning("No UD deliveries ingested yet. Drop each delivery (a folder containing "
                       "`ct_volume.nii.gz` + `gt_segmentation.nii.gz` + `pred_segmentation.nii.gz`) "
                       "under `Coworker outputs/`, then run `python ingest_ud.py`.")
        else:
            _ud = json.load(open(_UD_INDEX)).get("cases", [])
            if not _ud:
                st.info("UD index is empty — run `python ingest_ud.py`.")
            else:
                st.caption("UD's first raw delivery — each folder under `Coworker outputs/` is one case. "
                           "Organ is auto-detected from laterality + elongation + size; single label, "
                           "no organ/tumor split.")
                _sel_name = st.selectbox(
                    "Delivery / case", [c["name"] for c in _ud], key="ud_case",
                    format_func=lambda n: f"{n}  ·  {next(c['organ_name'] for c in _ud if c['name'] == n)}")
                _c = next(x for x in _ud if x["name"] == _sel_name)

                _dc = _c.get("dice")
                _dcol = ("#16a34a" if (_dc or 0) >= 0.7 else "#d97706" if (_dc or 0) >= 0.4 else "#dc2626")
                _grid = "×".join(str(s) for s in _c.get("shape", []))
                st.markdown(f"""
                <div class="stat-row">
                    <div class="stat-card"><div class="number">{_c['organ_name']}</div><div class="unit">auto-detected organ</div></div>
                    <div class="stat-card"><div class="number" style="color:{_dcol}">{_dc if _dc is not None else '—'}</div><div class="unit">Dice (GT vs pred)</div></div>
                    <div class="stat-card"><div class="number">{_c.get('gt_cm3', 0)} / {_c.get('pred_cm3', 0)}</div><div class="unit">cm³ (GT / pred)</div></div>
                    <div class="stat-card"><div class="number">{_grid}</div><div class="unit">grid (voxels)</div></div>
                </div>
                """, unsafe_allow_html=True)
                _g = _c.get("geom", {})
                st.caption(
                    f"Organ guess from laterality {_g.get('laterality')} · elongation {_g.get('elongation')} · "
                    f"volume {_g.get('volume_cm3')} cm³. CT is "
                    + ("Hounsfield." if _c.get("ct_is_hu") else "**normalized [0,1]** (not HU).")
                    + " Single label — no organ/tumor split in this delivery.")

                _cL, _cR = st.columns(2)
                with _cL:
                    st.markdown(f"**Ground Truth** · {_sel_name}")
                    _ud_render(os.path.join(BASE_DIR, "mmkg_cache_ud", _c["key"], "gt"), "udgt")
                with _cR:
                    st.markdown(f"**UD Prediction** · {_sel_name}  ·  Dice {_dc if _dc is not None else '—'}")
                    _ud_render(os.path.join(BASE_DIR, "mmkg_cache_ud", _c["key"], "pred"), "udpred")

    elif _ud_batch == "Try 2":
        # ============================ TRY 2 ============================
        _UD2 = os.path.join(BASE_DIR, "mmkg_cache_ud2", "ud2_index.json")
        if not os.path.exists(_UD2):
            st.warning("No Try 2 deliveries ingested yet. Run `python ingest_ud2.py` over "
                       "`Coworker outputs/try 2/.../delivery_v2` — it meshes the multi-label "
                       "(pancreas + tumor) GT/pred masks and recomputes Dice.")
        else:
            _d2 = json.load(open(_UD2))
            _cases2 = _d2.get("cases", [])
            _S = _d2.get("summary", {})
            if not _cases2:
                st.info("Try 2 index is empty — run `python ingest_ud2.py`.")
            else:
                # Per-side renderer with visibility + opacity controls (like the SEMIR tab).
                def _ud2_render(_cdir, _kp, _h=460):
                    _mp = os.path.join(_cdir, "metadata.json")
                    _xp = os.path.join(_cdir, "meshes.json")
                    if not (os.path.exists(_mp) and os.path.exists(_xp)):
                        st.info("No cache for this side.")
                        return
                    with open(_mp) as _f:
                        _m = json.load(_f)
                    with open(_xp) as _f:
                        _mb = json.load(_f)
                    _meshes = {}
                    for _lid, _mm in _mb.items():
                        try:
                            _meshes[_lid] = {
                                "verts": np.frombuffer(base64.b64decode(_mm["verts_b64"]), np.float32).reshape(-1, 3),
                                "faces": np.frombuffer(base64.b64decode(_mm["faces_b64"]), np.int32).reshape(-1, 3),
                                "normals": np.frombuffer(base64.b64decode(_mm["normals_b64"]), np.float32).reshape(-1, 3),
                                "n_verts": _mm["n_verts"], "n_faces": _mm["n_faces"]}
                        except Exception:
                            continue
                    if not _meshes:
                        st.info("Empty mesh (structure too small).")
                        return
                    _lc = _m.get("label_config", {})
                    _lm = {lid: {"name": cfg.get("name", lid), "rgb": cfg.get("rgb", [200, 120, 60])}
                           for lid, cfg in _lc.items()}
                    _op = {lid: (0.35 if int(lid) == 1 else 0.95) for lid in _meshes}
                    _cols = st.columns(len(_meshes))
                    for _i, _lid in enumerate(sorted(_meshes, key=lambda x: int(x))):
                        with _cols[_i]:
                            _nm = _lm.get(_lid, {}).get("name", _lid)
                            _on = st.checkbox(_nm, value=True, key=f"{_kp}_v_{_lid}")
                            _op[_lid] = st.slider(f"{_nm} op", 0.05, 1.0, _op[_lid], 0.05,
                                                  key=f"{_kp}_o_{_lid}", label_visibility="collapsed")
                            if not _on:
                                _op[_lid] = None
                    _show = {lid: m for lid, m in _meshes.items() if _op.get(lid) is not None}
                    if not _show:
                        st.info("All structures hidden.")
                        return
                    components.html(
                        build_threejs_viewer(_show, _lm, {k: v for k, v in _op.items() if v is not None},
                                             bg_color="0a0e1a", height=_h),
                        height=_h + 20, scrolling=False)

                if _S.get("building"):
                    st.info(f"Ingest in progress — {_S.get('n_cases')}/{_S.get('n_total_to_mesh')} cases meshed. "
                            "Press R to rerun and pull in more.")

                # ---- summary (plain text, percentages) ----
                def _pct(v):
                    return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "—"

                _sm = _S.get("semir_matched", {})
                _lines = [
                    "UD's **second** delivery — a new, **multi-label** model (pancreas **+** tumor) over the "
                    "Task07 pancreas set. Dice is **recomputed from the delivered masks**; his GT is "
                    "byte-identical to Task07 ground truth.",
                    f"**Cases delivered:** {_S.get('n_cases', 0)} &nbsp;·&nbsp; "
                    f"**in manifest, not delivered:** {_S.get('n_undelivered', 0)} &nbsp;·&nbsp; "
                    f"**mean pancreas Dice:** {_pct(_S.get('mean_organ_dice'))} &nbsp;·&nbsp; "
                    f"**mean tumor Dice:** {_pct(_S.get('mean_tumor_dice'))}",
                ]
                if _sm.get("n"):
                    _lines.append(
                        f"**Improvement vs his first SEMIR attempt** (same {_sm['n']} cases, same Task07 GT): "
                        f"pancreas {_pct(_sm['mean_organ_dice_then'])} → {_pct(_sm['mean_organ_dice_now'])}, "
                        f"tumor {_pct(_sm['mean_tumor_dice_then'])} → {_pct(_sm['mean_tumor_dice_now'])}.")
                if _S.get("manifest_matches_recompute"):
                    _lines.append("His reported Dice **matches the recomputed Dice** on every delivered case "
                                  "(metrics file is accurate this time).")
                _nopred_tum = [c for c in _cases2 if c.get("gt_tumor_present") and not c.get("pred_tumor_present")]
                if _nopred_tum:
                    _lines.append(f"**Tumor entirely missed (GT tumor, no predicted tumor):** {len(_nopred_tum)} "
                                  f"case(s) — {', '.join(c['case_id'] for c in _nopred_tum[:8])}.")
                _und = _S.get("undelivered", [])
                if _und:
                    _lines.append(f"**Not delivered ({len(_und)}):** {', '.join(_und[:16])}"
                                  f"{' …' if len(_und) > 16 else ''}.")
                st.markdown("\n\n".join(_lines))

                # ---- sortable cohort table (click a row to compare; click a header to sort) ----
                st.markdown("#### Cohort — click a row to compare it below · click a column header to sort")

                def _p1(v):
                    return round(v * 100, 1) if isinstance(v, (int, float)) else None

                _rows = []
                for c in _cases2:
                    _sb = c.get("semir") or {}
                    _o, _t = c.get("organ_dice"), c.get("tumor_dice")
                    _o0, _t0 = _sb.get("organ_dice"), _sb.get("tumor_dice")
                    _rows.append({
                        "Case": c["case_id"],
                        "Organ %": _p1(_o),
                        "Prev organ %": _p1(_o0),
                        "Δ organ %": (round((_o - _o0) * 100, 1) if (_o is not None and _o0 is not None) else None),
                        "Tumor %": _p1(_t),
                        "Prev tumor %": _p1(_t0),
                        "Δ tumor %": (round((_t - _t0) * 100, 1) if (_t is not None and _t0 is not None) else None),
                        "GT organ cm³": c.get("gt_organ_cm3"),
                        "Pred organ cm³": c.get("pred_organ_cm3"),
                        "GT tumor cm³": c.get("gt_tumor_cm3"),
                        "Pred tumor cm³": c.get("pred_tumor_cm3"),
                        "Tumor pred": "yes" if c.get("pred_tumor_present") else "no",
                    })
                _ev = st.dataframe(_rows, key="ud2_table", on_select="rerun",
                                   selection_mode="single-row", hide_index=True,
                                   width="stretch", height=340)
                st.caption("`Organ %` / `Tumor %` = Dice ×100 recomputed from the delivered masks. "
                           "`Prev` = his first SEMIR attempt on the same case; `Δ` = improvement (now − prev). "
                           "Sort ascending on a Dice column to surface his weakest cases.")

                _selrows = getattr(getattr(_ev, "selection", None), "rows", []) or []
                _c2 = _cases2[_selrows[0] if _selrows else 0]
                _cid2 = _c2["case_id"]

                # ---- selected-case info (plain text) ----
                _od, _td = _c2.get("organ_dice"), _c2.get("tumor_dice")
                _grid2 = "×".join(str(s) for s in _c2.get("shape", []))
                _sb2 = _c2.get("semir") or {}
                _info = (f"**{_cid2}** — pancreas Dice **{_pct(_od)}**, tumor Dice **{_pct(_td)}**. "
                         f"Organ cm³ (GT / pred) {_c2.get('gt_organ_cm3', 0)} / {_c2.get('pred_organ_cm3', 0)} · "
                         f"tumor cm³ (GT / pred) {_c2.get('gt_tumor_cm3', 0)} / {_c2.get('pred_tumor_cm3', 0)} · "
                         f"grid {_grid2}.")
                if _sb2.get("organ_dice") is not None:
                    _info += (f" First attempt → now: pancreas {_pct(_sb2.get('organ_dice'))} → {_pct(_od)}, "
                              f"tumor {_pct(_sb2.get('tumor_dice'))} → {_pct(_td)}.")
                st.markdown(_info)

                # ---- side-by-side 3D with visibility + opacity controls ----
                _cL2, _cR2 = st.columns(2)
                with _cL2:
                    st.markdown(f"**Ground Truth** · {_cid2}")
                    _ud2_render(os.path.join(BASE_DIR, "mmkg_cache_ud2", _cid2, "gt"), "ud2gt")
                with _cR2:
                    st.markdown(f"**UD Prediction** · {_cid2}")
                    _ud2_render(os.path.join(BASE_DIR, "mmkg_cache_ud2", _cid2, "pred"), "ud2pred")

    elif _ud_batch == "Try 3":
        # ============================ TRY 3 (SAM3) ============================
        _UD3 = os.path.join(BASE_DIR, "mmkg_cache_ud3", "ud3_index.json")
        if not os.path.exists(_UD3):
            st.warning("No Try 3 (SAM3) deliveries ingested yet. Run `python ingest_ud3.py` over "
                       "`Coworker outputs/try 3/...` — it meshes the multi-label (organ + tumor) GT/pred "
                       "masks for both the pancreas and LiTS sets and recomputes Dice.")
        else:
            _d3 = json.load(open(_UD3))
            _S3 = _d3.get("summary", {})
            _all3 = _d3.get("cases", [])
            if not _all3:
                st.info("Try 3 index is empty — run `python ingest_ud3.py`.")
            else:
                st.caption(f"UD's **third** delivery — model: **{_d3.get('model', 'SAM3')}**. Two datasets "
                           "(pancreas + LiTS), **multi-label** (organ + tumor). Dice is **recomputed from the "
                           "delivered masks**; his reported Dice is shown alongside as a trust check.")

                def _pct3(v):
                    return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "—"

                def _p13(v):
                    return round(v * 100, 1) if isinstance(v, (int, float)) else None

                _dslabels = {"Pancreas": "pancreas", "LiTS (liver)": "lits"}
                _avail = [k for k, v in _dslabels.items() if any(c["dataset"] == v for c in _all3)]
                _flare = None
                _flare_p = os.path.join(BASE_DIR, "mmkg_cache_ud3", "flare_sam3.json")
                if os.path.exists(_flare_p):
                    _flare = json.load(open(_flare_p))
                    _avail = _avail + ["FLARE (abdominal)"]
                _dspick = st.radio("Dataset", _avail, horizontal=True, key="ud3_ds")

                if _dspick == "FLARE (abdominal)":
                    st.caption("UD ran SAM3 on the **FLARE** abdominal dataset. This delivery is **stacked "
                               "2D test slices** per structure (not 3D volumes), so it is shown as a "
                               "**per-slice GT vs prediction overlay** — the honest view of a 2D slice model. "
                               "CT here is 8-bit (not Hounsfield).")
                    _fst = st.radio("Structure", [s["name"].title() for s in _flare["structures"]],
                                    horizontal=True, key="flare_struct")
                    _fs = next(s for s in _flare["structures"] if s["name"].title() == _fst)
                    st.markdown(f"**{_fst}** (FLARE class {_fs['class_id']}) — per-slice Dice "
                                f"**{_fs['dice_reported_slice'] * 100:.1f}%** (reported), volumetric Dice "
                                f"**{(_fs.get('dice_recomputed_volume') or 0) * 100:.1f}%** (recomputed over "
                                f"{_fs['n_test_slices']:,} test slices).")
                    st.caption("Overlay — Green = GT only (missed) · Red = prediction only (false positive) "
                               "· Yellow = overlap (correct). Scrub the sampled test slices below.")
                    components.html(_flare_player(_fs["frames_b64"], 560), height=590, scrolling=False)
                    st.info("FLARE CT is 8-bit (normalized, not Hounsfield) and the delivery is 2D test "
                            "slices, so there is no 3D mesh here — a patient-specific 3D organ would need "
                            "the real volumetric CT per case. This is UD's SAM3 result on the abdominal "
                            "multi-organ set.")
                else:
                    _dskey = _dslabels[_dspick]
                    _cases3 = [c for c in _all3 if c["dataset"] == _dskey]
                    _b = (_S3.get("by_dataset") or {}).get(_dskey, {})

                    if _S3.get("building"):
                        st.info(f"Ingest in progress — {_S3.get('n_cases')}/{_S3.get('n_total_to_mesh')} cases meshed "
                                "across both datasets. Press R to pull in more.")

                    _organ = _b.get("organ_name", "Organ")
                    _sc = _b.get("split_counts") or {}
                    _lines3 = [
                        f"**{_organ} Dice — test split ({_b.get('n_test', 0)} held-out cases), the honest "
                        f"headline:** organ **{_pct3(_b.get('mean_organ_dice_test'))}**, tumor "
                        f"**{_pct3(_b.get('mean_tumor_dice_test'))}** &nbsp;(he reported "
                        f"{_pct3(_b.get('reported_organ_dice'))} / {_pct3(_b.get('reported_tumor_dice'))}).",
                        f"All {_b.get('n_cases', 0)} delivered (train {_sc.get('train', 0)} · val "
                        f"{_sc.get('val', 0)} · test {_sc.get('test', 0)}): organ "
                        f"{_pct3(_b.get('mean_organ_dice'))}, tumor {_pct3(_b.get('mean_tumor_dice'))} — "
                        f"**includes train cases the model saw; read the test row, not this one.**",
                    ]
                    if _b.get("reported_matches_recompute"):
                        _lines3.append("His reported per-case Dice **matches the recomputed Dice** — the metrics "
                                       "file is accurate.")
                    _v2 = _b.get("vs_ud2")
                    if _v2 and _v2.get("n"):
                        _lines3.append(f"**vs Try 2** (same {_v2['n']} pancreas cases): organ "
                                       f"{_pct3(_v2['organ_then'])} → {_pct3(_v2['organ_now'])}, tumor "
                                       f"{_pct3(_v2['tumor_then'])} → {_pct3(_v2['tumor_now'])}.")
                    _vs = _b.get("vs_semir")
                    if _vs and _vs.get("n"):
                        _lines3.append(f"**vs first SEMIR attempt** ({_vs['n']} cases): organ "
                                       f"{_pct3(_vs['organ_then'])} → {_pct3(_vs['organ_now'])}, tumor "
                                       f"{_pct3(_vs['tumor_then'])} → {_pct3(_vs['tumor_now'])}.")
                    st.markdown("\n\n".join(_lines3))

                    st.warning(
                        "**Read these Dice with his model-card caveats.** (1) **Semi-oracle:** every SAM3 "
                        "prediction was handed a **ground-truth-derived bounding box** (±3 px) around each "
                        "structure — the model was told *where* to look, so detection/localisation (the hard "
                        "part) was given away and the Dice is **optimistic, not autonomous** segmentation "
                        "(his CRISP-SAM prompt-generator is meant to close this). "
                        + ("(2) **LiTS liver (label 1) is copied from ground truth** — only the tumor is "
                           "actually predicted, so liver GT vs pred are identical and its ~100% Dice is not a "
                           "real result." if _dskey == "lits" else
                           "(2) Predictions are **2D per-slice** (256×256) stacked to a volume, not 3D."))

                    st.markdown("#### Cohort — click a row to compare it below · click a column header to sort")
                    _rows3 = []
                    for c in _cases3:
                        _u2 = c.get("ud2") or {}
                        _o, _o2 = c.get("organ_dice"), _u2.get("organ_dice")
                        _rows3.append({
                            "Case": c["case_id"],
                            "Split": c.get("split") or "—",
                            "Organ %": _p13(_o),
                            "Reported organ %": _p13(c.get("reported_organ_dice")),
                            "Tumor %": _p13(c.get("tumor_dice")),
                            "Reported tumor %": _p13(c.get("reported_tumor_dice")),
                            "Δ organ vs Try2": (round((_o - _o2) * 100, 1)
                                                if (_o is not None and _o2 is not None) else None),
                            "GT organ cm³": c.get("gt_organ_cm3"),
                            "Pred organ cm³": c.get("pred_organ_cm3"),
                            "GT tumor cm³": c.get("gt_tumor_cm3"),
                            "Pred tumor cm³": c.get("pred_tumor_cm3"),
                            "Tumor pred": "yes" if c.get("pred_tumor_present") else "no",
                        })
                    _ev3 = st.dataframe(_rows3, key="ud3_table", on_select="rerun",
                                        selection_mode="single-row", hide_index=True, width="stretch", height=340)
                    st.caption("`Organ %` / `Tumor %` = Dice ×100 recomputed from the delivered masks; "
                               "`Reported` = his SAM3 metrics file; `Δ organ vs Try2` = SAM3 − Try 2 on the same "
                               "pancreas case. Sort ascending on a Dice column to surface the weakest cases.")

                    _sel3 = getattr(getattr(_ev3, "selection", None), "rows", []) or []
                    _c3 = _cases3[_sel3[0] if _sel3 else 0]
                    _cid3 = _c3["case_id"]
                    _grid3 = "×".join(str(s) for s in _c3.get("shape", []))
                    _ph = _c3.get("phenotype") or {}
                    _info3 = (f"**{_cid3}** — {_organ} Dice **{_pct3(_c3.get('organ_dice'))}**, tumor Dice "
                              f"**{_pct3(_c3.get('tumor_dice'))}** (reported {_pct3(_c3.get('reported_organ_dice'))} / "
                              f"{_pct3(_c3.get('reported_tumor_dice'))}). Organ cm³ (GT / pred) "
                              f"{_c3.get('gt_organ_cm3', 0)} / {_c3.get('pred_organ_cm3', 0)} · tumor cm³ "
                              f"{_c3.get('gt_tumor_cm3', 0)} / {_c3.get('pred_tumor_cm3', 0)} · grid {_grid3}.")
                    if _ph.get("tumor_diameter_mm"):
                        _info3 += (f" Phenotype: tumor Ø {_ph.get('tumor_diameter_mm')} mm, "
                                   f"{_ph.get('anatomic_location', '?')}.")
                    st.markdown(_info3)

                    _cL3, _cR3 = st.columns(2)
                    with _cL3:
                        st.markdown(f"**Ground Truth** · {_cid3}")
                        _ud_multi_render(os.path.join(BASE_DIR, "mmkg_cache_ud3", _cid3, "gt"), "ud3gt")
                    with _cR3:
                        st.markdown(f"**SAM3 Prediction** · {_cid3}")
                        _ud_multi_render(os.path.join(BASE_DIR, "mmkg_cache_ud3", _cid3, "pred"), "ud3pred")

    elif _ud_batch == "Try 4":
        # ============================ TRY 4 (SAM3 v2 response) ============================
        _UD4 = os.path.join(BASE_DIR, "mmkg_cache_ud4", "ud4_index.json")
        if not os.path.exists(_UD4):
            st.warning("No Try 4 (SAM3 v2) delivery ingested yet. Run `python ingest_ud4.py` over "
                       "`Coworker outputs/try 4/...` — it parses the autonomous-vs-oracle metrics and "
                       "meshes the LiTS tumor-only predictions.")
        else:
            import math as _math
            _d4 = json.load(open(_UD4))
            _all4 = _d4.get("cases", [])
            _sm4 = _d4.get("summary", {})
            if not _all4:
                st.info("Try 4 index is empty — run `python ingest_ud4.py`.")
            else:
                def _num4(v):
                    return v if isinstance(v, (int, float)) and _math.isfinite(v) else None

                def _pc4(v):
                    v = _num4(v)
                    return f"{v * 100:.1f}%" if v is not None else "—"

                def _p14(v):
                    v = _num4(v)
                    return round(v * 100, 1) if v is not None else None

                _names4 = {"pancreas": {"organ": "Pancreas", "tumor": "Pancreatic Tumor"},
                           "lits": {"organ": "Liver", "tumor": "Liver Tumor"}}

                st.caption(f"UD's **FINAL SSL handoff** (FLARE24) — {_d4.get('model', 'SAM3')}. Ships full GT + "
                           "SSL predictions for **both** datasets, with **autonomous** numbers (GT box removed) "
                           "beside the **semi-oracle** ones. The 3D below is the **real delivered prediction**. "
                           "Held-out **test split** (57 pancreas, 27 LiTS).")

                _ov4 = _d4.get("overview", {}) or {}
                if _ov4:
                    _ocs = st.columns(len(_ov4))
                    for _oi, (_okey, _ovd) in enumerate(_ov4.items()):
                        with _ocs[_oi]:
                            _tds = _ovd.get("test_dice_by_structure", {}) or {}
                            _tds_txt = " · ".join(
                                f"{_k} **{_v * 100:.0f}%**" for _k, _v in _tds.items()
                                if isinstance(_v, (int, float)))
                            _spc = _ovd.get("split_counts", {}) or {}
                            _spc_txt = ", ".join(f"{_k} {_v}" for _k, _v in _spc.items())
                            st.markdown(
                                f"**{_ovd.get('dataset_name', _okey)}**  \n"
                                f"`{_ovd.get('architecture', '?')}`  \n"
                                f"SSL pretrain — {_ovd.get('ssl_pretrain_method', '?')}  \n"
                                f"Split: {_spc_txt}"
                                + (f"  \nTest Dice — {_tds_txt}" if _tds_txt else ""))

                with st.expander("What the FINAL handoff delivers (point by point)"):
                    for _a in _d4.get("addressed", []):
                        st.markdown(f"- {_a}")

                _dsl4 = {"Pancreas": "pancreas", "LiTS (liver)": "lits"}
                _av4 = [k for k, v in _dsl4.items() if any(c["dataset"] == v for c in _all4)]
                # FLARE (abdominal) SAM3 delivery ships in this Try-4 batch (sam3_delivery/) —
                # 2D test slices per organ, ingested to mmkg_cache_ud3/flare_sam3.json.
                _flare4_p = os.path.join(BASE_DIR, "mmkg_cache_ud3", "flare_sam3.json")
                _flare4 = json.load(open(_flare4_p)) if os.path.exists(_flare4_p) else None
                if _flare4:
                    _av4 = _av4 + ["FLARE (abdominal)"]
                # OAKG retrieval queries (Try 4 queries/) — natural-language cross-dataset search
                _oakg_p = os.path.join(BASE_DIR, "mmkg_cache_ud4", "oakg_queries.json")
                _oakg = json.load(open(_oakg_p, encoding="utf-8")) if os.path.exists(_oakg_p) else None
                if _oakg:
                    _av4 = _av4 + ["OAKG Queries"]
                _dp4 = st.radio("Dataset", _av4, horizontal=True, key="ud4_ds")

                if _dp4 == "OAKG Queries":
                    st.caption("UD's **OAKG** (ontology-aware KG) retrieval — natural-language, multi-condition "
                               "queries over the 512-case cross-dataset benchmark. Each need returns OAKG's "
                               "top-5, spanning **pancreas, LiTS and FLARE**. Mean conditions-matched@5 = **0.86**.")
                    _qlist = _oakg["queries"]
                    _qi = st.selectbox("Information need (natural-language query)", range(len(_qlist)),
                                       format_func=lambda i: f"{_qlist[i]['id']} · {_qlist[i]['need']}",
                                       key="oakg_qsel")
                    _q = _qlist[_qi]
                    _chips = "".join(
                        f"<span style='background:#1e293b;border:1px solid #334155;border-radius:6px;"
                        f"padding:3px 9px;margin:3px 5px 3px 0;display:inline-block;font-family:monospace;"
                        f"font-size:12px;color:#e2e8f0;'>{_c['feature']} "
                        f"<b style='color:#fbbf24;'>{_c['op']} {_c['value']}</b></span>"
                        for _c in _q["conditions"])
                    st.markdown(f"**Parsed conditions** ({_q['n_conditions']}) &nbsp; {_chips}",
                                unsafe_allow_html=True)
                    _dsc = " · ".join(f"{_k} {_v}" for _k, _v in _q.get("dataset_counts", {}).items())
                    # Recount rather than trusting the delivered n_meshed: UD's count
                    # missed the FLARE22 cases, which do have 3D (see flare22_index).
                    _n3d = sum(1 for _r in _q["results"]
                               if _r["has_mesh"]
                               or (_r["dataset"] == "FLARE"
                                   and (flare22_resolve(_r["candidate"]) or {}).get("has_3d")))
                    st.caption(f"Query anchor: `{_q.get('anchor', '?')}` · result mix: {_dsc} · "
                               f"{_n3d}/{len(_q['results'])} retrieved cases have a 3D mesh.")

                    st.markdown("#### Knowledge graph — need → conditions → retrieved cases → dataset")
                    components.html(build_kg_visualization(_q["kg"], height=430), height=450, scrolling=False)

                    st.markdown("#### OAKG top-5 — click a row to view that case below")
                    _orows = []
                    for _r in _q["results"]:
                        _f22r = (flare22_resolve(_r["candidate"])
                                 if _r["dataset"] == "FLARE" else None)
                        _has3d = _r["has_mesh"] or bool(_f22r and _f22r.get("has_3d"))
                        _row = {"Rank": _r["rank"], "Candidate": _r["candidate"], "Dataset": _r["dataset"],
                                "Matched": f"{_r['conditions_matched']}/{_q['n_conditions']}",
                                "View": "3D" if _has3d else "cards"}
                        for _k, _v in _r["feature_values"].items():
                            _row[_k] = round(_v, 1) if isinstance(_v, float) else _v
                        _orows.append(_row)
                    _oev = st.dataframe(_orows, key="oakg_table", on_select="rerun",
                                        selection_mode="single-row", hide_index=True,
                                        width="stretch", height=240)
                    _os4 = getattr(getattr(_oev, "selection", None), "rows", []) or []
                    _rc = _q["results"][_os4[0] if _os4 else 0]

                    st.markdown(f"#### Retrieved case · `{_rc['candidate']}` · {_rc['dataset']} · "
                                f"matched {_rc['conditions_matched']}/{_q['n_conditions']}")
                    # UD's delivery sets has_mesh=false for every FLARE result
                    # because its lookup only covered mmkg_cache_ud3/. The FLARE22
                    # volumes are on disk and already meshed, so resolve them
                    # through the FLARE22 index rather than falling back to cards.
                    _f22_hit = (flare22_resolve(_rc["candidate"])
                                if _rc["dataset"] == "FLARE" else None)
                    if _rc["has_mesh"]:
                        _ud_multi_render(os.path.join(BASE_DIR, "mmkg_cache_ud3", _rc["candidate"], "gt"),
                                         "oakg_view")
                        st.caption("Ground-truth 3D (organ + tumor) of the retrieved case — the same public "
                                   "Task07 / LiTS labels used across the Try tabs.")
                    elif _f22_hit and _f22_hit.get("has_3d"):
                        st.success(
                            f"**FLARE22 patient-level 3D** — resolved `{_rc['candidate']}` to "
                            f"`{_f22_hit['case_id']}`. Rendered from the case's own CT and "
                            f"segmentation NIfTI (13-organ FLARE22 schema). Full controls, "
                            f"slice overlays and measurements are in the "
                            f"**FLARE22: OAKG 3D (AAAI)** module."
                        )
                        render_flare22_observation_scope(_f22_hit, load_flare22_index())
                        render_flare22_case(_f22_hit, key_prefix="oakg_f22",
                                            three_h=460, slice_h=320)
                        render_flare22_measurements(_f22_hit)
                    else:
                        st.info("This retrieved case has no 3D cache yet — the delivered organ "
                                "volumes are shown below.")
                        _fv = _rc["feature_values"]
                        if _fv:
                            _fc = st.columns(len(_fv))
                            for _ci, (_k, _v) in enumerate(_fv.items()):
                                with _fc[_ci]:
                                    st.markdown(
                                        f"**{_k.replace('_volume_cm3', '').replace('_', ' ').title()}**  \n"
                                        f"<span style='font-size:1.4em;font-family:monospace;'>{_v}</span> cm³",
                                        unsafe_allow_html=True)
                    st.stop()

                if _dp4 == "FLARE (abdominal)":
                    st.caption("UD's SAM3 on the **FLARE** abdominal multi-organ set — delivered in this Try 4 "
                               "batch (`sam3_delivery/`). Stacked **2D test slices** per structure (not 3D "
                               "volumes), shown as a **per-slice GT vs prediction overlay** — the honest view of "
                               "a 2D slice model. CT is 8-bit (not Hounsfield).")
                    _fcols = st.columns(len(_flare4["structures"]))
                    for _fi, _sfl in enumerate(_flare4["structures"]):
                        with _fcols[_fi]:
                            st.markdown(
                                f"**{_sfl['name'].title()}** · FLARE class {_sfl['class_id']}  \n"
                                f"slice Dice **{_sfl['dice_reported_slice'] * 100:.1f}%** · vol "
                                f"**{(_sfl.get('dice_recomputed_volume') or 0) * 100:.1f}%**  \n"
                                f"{_sfl['n_test_slices']:,} test slices")
                    _fst4 = st.radio("Structure", [s["name"].title() for s in _flare4["structures"]],
                                     horizontal=True, key="ud4_flare_struct")
                    _fs4 = next(s for s in _flare4["structures"] if s["name"].title() == _fst4)
                    st.markdown(f"**{_fst4}** (FLARE class {_fs4['class_id']}) — per-slice Dice "
                                f"**{_fs4['dice_reported_slice'] * 100:.1f}%** (reported), volumetric Dice "
                                f"**{(_fs4.get('dice_recomputed_volume') or 0) * 100:.1f}%** (recomputed over "
                                f"{_fs4['n_test_slices']:,} test slices).")
                    st.caption("Overlay — Green = GT only (missed) · Red = prediction only (false positive) "
                               "· Yellow = overlap (correct). Scrub the sampled test slices below.")
                    components.html(_flare_player(_fs4["frames_b64"], 560), height=590, scrolling=False)
                    st.stop()

                _dk4 = _dsl4[_dp4]
                _cases4 = [c for c in _all4 if c["dataset"] == _dk4]
                _s4 = _sm4.get(_dk4, {})

                st.markdown("#### Semi-oracle (GT box given) vs Autonomous (GT box removed) — test split")
                _structs4 = [s for s in ("organ", "tumor") if (_s4.get("gtbox") or {}).get(s)]
                _tbl = ("| Structure | Semi-oracle Dice | Autonomous Dice | Change | HD95 oracle → auto |\n"
                        "|---|---|---|---|---|\n")
                for s in _structs4:
                    g = (_s4.get("gtbox") or {}).get(s, {})
                    f = (_s4.get("fullbox") or {}).get(s, {})
                    _gd, _fd = _num4(g.get("dice")), _num4(f.get("dice"))
                    _chg = f"{(_fd - _gd) * 100:+.1f} pts" if (_gd is not None and _fd is not None) else "—"
                    _tbl += (f"| {_names4[_dk4][s]} | {_pc4(_gd)} | **{_pc4(_fd)}** | {_chg} | "
                             f"{_num4(g.get('hd95_mm'))} → {_num4(f.get('hd95_mm'))} mm |\n")
                st.markdown(_tbl)
                st.caption("Autonomous = full-image box, no GT localization hint — the honest deployable "
                           "number. The gap shows how much the semi-oracle box was doing: pancreatic tumor "
                           "essentially collapses (0.91 → 0.11) — the model can't localize small tumors on "
                           "its own. HD95/NSD/sensitivity/specificity are per case in the JSON.")

                st.markdown("#### Cohort (test split) — click a row to view its 3D below")
                _rows4 = []
                for c in _cases4:
                    g, f = c.get("gtbox") or {}, c.get("fullbox") or {}
                    r = {"Case": c["case_id"]}
                    if _dk4 == "pancreas":
                        r["Organ oracle %"] = _p14((g.get("organ") or {}).get("dice"))
                        r["Organ auto %"] = _p14((f.get("organ") or {}).get("dice"))
                    r["Tumor oracle %"] = _p14((g.get("tumor") or {}).get("dice"))
                    r["Tumor auto %"] = _p14((f.get("tumor") or {}).get("dice"))
                    r["Tumor HD95 auto (mm)"] = _num4((f.get("tumor") or {}).get("hd95_mm"))
                    r["Tumor NSD auto"] = _num4((f.get("tumor") or {}).get("nsd_2mm"))
                    _rows4.append(r)
                _ev4 = st.dataframe(_rows4, key="ud4_table", on_select="rerun",
                                    selection_mode="single-row", hide_index=True, width="stretch", height=320)
                st.caption("`oracle` = GT-box prompt · `auto` = GT box removed (autonomous). Sort ascending "
                           "on an `auto` column to surface where autonomy fails hardest.")

                _sel4 = getattr(getattr(_ev4, "selection", None), "rows", []) or []
                _c4 = _cases4[_sel4[0] if _sel4 else 0]
                _cid4 = _c4["case_id"]
                _g4, _f4 = _c4.get("gtbox") or {}, _c4.get("fullbox") or {}
                _info4 = f"**{_cid4}** — tumor Dice: semi-oracle **{_pc4((_g4.get('tumor') or {}).get('dice'))}**, autonomous **{_pc4((_f4.get('tumor') or {}).get('dice'))}**."
                if _dk4 == "pancreas":
                    _info4 += f" Organ: {_pc4((_g4.get('organ') or {}).get('dice'))} → {_pc4((_f4.get('organ') or {}).get('dice'))}."
                st.markdown(_info4)

                _gtdir4 = os.path.join(BASE_DIR, "mmkg_cache_ud3", _cid4, "gt")
                _prcache = "mmkg_cache_ud4" if _c4.get("pred_cache") == "ud4" else "mmkg_cache_ud3"
                _prdir4 = os.path.join(BASE_DIR, _prcache, _cid4, "pred")
                _cL4, _cR4 = st.columns(2)
                with _cL4:
                    st.markdown(f"**Ground Truth** · {_cid4}")
                    _ud_multi_render(_gtdir4, "ud4gt")
                with _cR4:
                    _plabel = ("SAM3 pred · tumor-only" if _dk4 == "lits" else "SAM3 pred · organ + tumor")
                    st.markdown(f"**{_plabel}** · {_cid4}")
                    _ud_multi_render(_prdir4, "ud4pred")
                st.caption("3D shows the **FINAL delivered prediction** vs ground truth — LiTS predicted "
                           "tumor-only (liver taken from GT), pancreas predicts organ + tumor. GT meshes are "
                           "the identical public labels (reused); the **autonomous** run is reported as "
                           "metrics. Inference to reproduce either mode ships in `inference/`.")

    elif _ud_batch == "Try 5":
        # ============================ TRY 5 ============================
        # First FLARE delivery carrying full 3D volumes — Try 4's FLARE component
        # was 2D test slices only (mmkg_cache_ud3/flare_sam3.json). Because
        # ingest_ud5.py writes the standard metadata/meshes/volume contract, both
        # sides render through render_flare22_case, i.e. the same 3D + axial /
        # coronal / sagittal viewer the pancreas, LiTS and FLARE GT cases use.
        _UD5 = os.path.join(BASE_DIR, "mmkg_cache_ud5", "ud5_index.json")
        if not os.path.exists(_UD5):
            st.warning("No Try 5 (`flare23_full`) delivery ingested yet — run "
                       "`python ingest_ud5.py` over `Coworker outputs/try 5/"
                       "flare23_full-.../flare23_full`.")
        else:
            _u5 = json.load(open(_UD5, encoding="utf-8"))
            _c5s = _u5.get("cases", [])
            if not _c5s:
                st.info("Try 5 index is empty — run `python ingest_ud5.py`.")
            else:
                _fv5 = _u5.get("flare_version", {})
                _gap5 = _u5.get("gaps", {})
                _pl5 = _u5.get("per_label", {})
                _nm5 = _u5.get("label_ids", {})

                st.caption(
                    "UD's **Try 5** — `flare23_full`: the first FLARE delivery that ships **full 3D "
                    "volumes** (CT + ground truth + SSL prediction) rather than 2D test slices. CT is "
                    "int16 Hounsfield; GT and prediction share the CT grid and affine on all 9 cases "
                    "— checked in the voxels, not the headers.")

                st.markdown(
                    "<div style='background:#0f172a;border-left:4px solid #38bdf8;border-radius:8px;"
                    "padding:12px 14px;margin:8px 0;'>"
                    "<b style='color:#e2e8f0;'>Which FLARE this actually is</b>"
                    "<ul style='color:#cbd5e1;font-size:.87em;margin:8px 0 0;'>"
                    f"<li><b style='color:#38bdf8;'>Data — FLARE23.</b> {_fv5.get('data','')}</li>"
                    f"<li><b style='color:#f59e0b;'>Organ model — FLARE22.</b> {_fv5.get('organ_model','')}</li>"
                    f"<li><b style='color:#22c55e;'>Tumor model — FLARE23.</b> {_fv5.get('tumor_model','')}</li>"
                    "</ul><p style='color:#94a3b8;font-size:.82em;margin:8px 0 0;'>"
                    "The organ predictions are FLARE22-derived and only the tumor is FLARE23-derived — "
                    "this is not one model over one dataset, and the two should not be reported as a "
                    "single 'FLARE23 result'.</p></div>", unsafe_allow_html=True)

                _ntum5 = sum(1 for c in _c5s if c.get("has_tumor"))
                _nmiss5 = len(_gap5.get("cases_in_our_cohort_not_delivered", []))
                _nnp5 = len(_gap5.get("labels_never_predicted", []))
                st.markdown(f"""
                <div class="stat-row">
                    <div class="stat-card"><div class="number">{len(_c5s)}</div><div class="unit">cases (CT+GT+pred)</div></div>
                    <div class="stat-card"><div class="number">{_ntum5}</div><div class="unit">with tumor (label 14)</div></div>
                    <div class="stat-card"><div class="number" style="color:#f59e0b">{_nmiss5}</div><div class="unit">of our 11 not delivered</div></div>
                    <div class="stat-card"><div class="number" style="color:#f59e0b">{_nnp5}</div><div class="unit">organ classes never predicted</div></div>
                </div>
                """, unsafe_allow_html=True)

                # ---------------- what is missing ----------------
                st.markdown("#### What's missing in this delivery")
                _mc5 = _gap5.get("cases_in_our_cohort_not_delivered", [])
                _mn5 = _gap5.get("labels_never_predicted_names", [])
                st.markdown(
                    "<div style='background:#0f172a;border-left:4px solid #f59e0b;border-radius:8px;"
                    "padding:12px 14px;'>"
                    "<b style='color:#e2e8f0;'>Gaps against our FLARE23 cohort and against the GT it ships</b>"
                    "<ul style='color:#cbd5e1;font-size:.87em;margin:8px 0 0;'>"
                    f"<li><b>{len(_mc5)} of our 11 FLARE23 subjects are not in this delivery:</b> "
                    f"{', '.join(_mc5) if _mc5 else 'none'} — the 9 delivered cases match our own GT "
                    f"label sets exactly.</li>"
                    f"<li><b>{len(_mn5)} organ classes are delivered as GT but never predicted:</b> "
                    f"{', '.join(_mn5) if _mn5 else 'none'}. Two whole-abdomen cases carry all 13 organs "
                    f"in GT, but the model only ever outputs liver / right kidney / spleen / pancreas / "
                    f"left kidney (+ tumor), so those 8 have no prediction to score against.</li>"
                    "<li><b>Prompting:</b> predictions are GT-box prompted (semi-oracle). There is no "
                    "autonomous/full-box run here, unlike Try 4 — so these Dice values are an upper "
                    "bound, not a deployable number.</li>"
                    "</ul></div>", unsafe_allow_html=True)

                # ---------------- per-label coverage ----------------
                st.markdown("#### Per-label coverage & agreement")
                _rows5 = []
                for _lid, _d in sorted(_pl5.items(), key=lambda kv: int(kv[0])):
                    # keep numeric columns numeric — a mixed float/str column
                    # fails Arrow serialization and Streamlit only recovers by
                    # coercing the whole column to text
                    _rows5.append({
                        "Label": f"{_lid} · {_d.get('name')}",
                        "Cases with GT": _d.get("n_cases_gt"),
                        "Cases predicted": _d.get("n_cases_predicted"),
                        "Mean Dice": _d.get("mean_dice"),
                        "Status": ("predicted" if _d.get("n_cases_predicted")
                                   else "GT ONLY — never predicted"),
                    })
                st.dataframe(_rows5, width="stretch", hide_index=True)
                st.caption("Dice is recomputed here from the delivered volumes, independently of the "
                           "manifest — the two agree to <0.006 on every case.")

                # ---------------- per-case viewer ----------------
                st.divider()
                _ids5 = [c["case_id"] for c in _c5s]
                _sel5 = st.selectbox(
                    "Case", _ids5, key="ud5_case",
                    format_func=lambda i: (
                        f"{i} — " + (f"tumor {next(c for c in _c5s if c['case_id']==i).get('tumor_cm3')} cm³"
                                     if next(c for c in _c5s if c["case_id"] == i).get("has_tumor")
                                     else f"{len(next(c for c in _c5s if c['case_id']==i)['gt_labels'])} organs, no tumor")))
                _c5 = next(c for c in _c5s if c["case_id"] == _sel5)

                _grid5 = "×".join(str(s) for s in _c5.get("shape", []))
                _sp5 = "×".join(str(s) for s in _c5.get("voxel_spacing_mm", []))
                st.markdown(f"""
                <div class="stat-row">
                    <div class="stat-card"><div class="number">{_grid5}</div><div class="unit">grid (voxels)</div></div>
                    <div class="stat-card"><div class="number">{_sp5}</div><div class="unit">spacing (mm)</div></div>
                    <div class="stat-card"><div class="number">{_c5.get('orientation','—')}</div><div class="unit">orientation</div></div>
                    <div class="stat-card"><div class="number">{_c5.get('tumor_cm3') if _c5.get('has_tumor') else '—'}</div><div class="unit">tumor cm³ (GT)</div></div>
                    <div class="stat-card"><div class="number">{_c5.get('tumor_lesions') if _c5.get('has_tumor') else '—'}</div><div class="unit">lesion count</div></div>
                </div>
                """, unsafe_allow_html=True)

                _dr5 = []
                for _lid in _c5.get("gt_labels", []):
                    _d = (_c5.get("dice") or {}).get(str(_lid))
                    _gv = (_c5.get("gt_volumes_cm3") or {}).get(str(_lid))
                    _pv = (_c5.get("pred_volumes_cm3") or {}).get(str(_lid))
                    _dr5.append({
                        "Label": f"{_lid} · {_nm5.get(str(_lid), _lid)}",
                        "Dice": _d,
                        "GT cm³": _gv,
                        "Pred cm³": _pv,
                        "Δ cm³": (round(_pv - _gv, 2)
                                  if (_pv is not None and _gv is not None) else None),
                        "Predicted": "yes" if _d is not None else "NO — GT only",
                    })
                st.dataframe(_dr5, width="stretch", hide_index=True)
                if _c5.get("not_predicted_names"):
                    st.warning(f"**{len(_c5['not_predicted_names'])} structures in this case's ground "
                               f"truth have no prediction:** {', '.join(_c5['not_predicted_names'])}. "
                               f"They are shown in the GT view below and are simply absent from the "
                               f"prediction view — that gap is the delivery's, not a rendering failure.")

                _view5 = st.radio("View", ["Ground truth", "SSL prediction", "Side-by-side 3D"],
                                  horizontal=True, key="ud5_view")
                if _view5 == "Side-by-side 3D":
                    # controls=False: render_flare22_case lays its toggles out in
                    # st.columns, which cannot be nested inside these columns
                    _s1, _s2 = st.columns(2)
                    with _s1:
                        st.markdown(f"**Ground truth** · {_sel5}")
                        render_flare22_case({"cache_dir": os.path.join(_sel5, "gt")},
                                            key_prefix="ud5cmpg", three_h=430,
                                            show_slices=False, controls=False,
                                            cache_root="mmkg_cache_ud5")
                    with _s2:
                        st.markdown(f"**SSL prediction** · {_sel5}")
                        render_flare22_case({"cache_dir": os.path.join(_sel5, "pred")},
                                            key_prefix="ud5cmpp", three_h=430,
                                            show_slices=False, controls=False,
                                            cache_root="mmkg_cache_ud5")
                    st.caption("Same camera, same label colours. Structures present on the left and "
                               "missing on the right are the never-predicted classes listed above.")
                else:
                    _side5 = "gt" if _view5 == "Ground truth" else "pred"
                    st.markdown(f"**{_view5}** · {_sel5} — 3D surfaces, per-structure visibility and "
                                f"opacity, plus axial / coronal / sagittal CT with the mask overlay.")
                    render_flare22_case({"cache_dir": os.path.join(_sel5, _side5)},
                                        key_prefix=f"ud5_{_side5}", three_h=520,
                                        show_slices=True, controls=True, slices_default=False,
                                        cache_root="mmkg_cache_ud5")

                _prev5 = os.path.join(BASE_DIR, "Coworker outputs", "try 5",
                                      "flare23_full-20260725T082046Z-1-001", "flare23_full",
                                      "previews", f"{_sel5}_triplanar.png")
                if os.path.exists(_prev5):
                    with st.expander("UD's own triplanar preview for this case", expanded=False):
                        st.image(_prev5, width="stretch")


if _active_module == "cmh4d":
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>CMH: 4D Dynamic Airway</h1>
            <p>The airway moving over its real dynamic cycle — each pressure's axial cine is
               ~15 measured timepoints × a 64-slice sweep. The motion is real (not synthesized).</p>
        </div>
        <div class="platform-badge">CMH · real 4D motion</div>
    </div>
    """, unsafe_allow_html=True)

    _4dx = os.path.join(BASE_DIR, "mmkg_cache_4d", "index.json")
    _cmh4 = []
    if os.path.exists(_4dx):
        _cmh4 = [s for s in json.load(open(_4dx)).get("series", []) if s.get("dataset") == "cmh4d"]
    if not _cmh4:
        st.warning("No dynamic 4D airway built yet. Run `python -m airway3d.build cmh4d` "
                   "(reshapes each `Axial PEEP N.avi` cine into ~15 real phases and segments the trachea per phase).")
    else:
        st.caption(
            "**Real dynamic airway motion.** The trachea is reconstructed once (a clean cast from the "
            "high-res z-sweep), and its **caliber is animated across ~15 phases by the measured per-phase "
            "lumen signal** from the 960-frame cine — so the airway expands and contracts with the *actual* "
            "dynamic. Verified coherent (the lumen rises/falls with lag-1 autocorr ≈ 0.8 for PEEP 7/8). The "
            "**shape is the reconstruction; the motion timing/pattern is the data** (amplitude magnified "
            "~2.6× for visibility). 8-bit video → geometry only, trachea-level — **not for clinical use.**")
        _byp = {s["peep"]: s for s in _cmh4}
        _peeps = sorted(_byp)
        _c1, _c2 = st.columns([3, 1])
        with _c1:
            _selp = st.radio("Applied pressure (case)", _peeps, horizontal=True,
                             format_func=lambda p: f"PEEP {p} cm H₂O", key="cmh4d_peep")
        with _c2:
            _fps4 = st.slider("Play FPS", 1, 15, 6, key="cmh4d_fps")
        with open(os.path.join(BASE_DIR, "mmkg_cache_4d", _byp[_selp]["name"], "series.json")) as _f:
            _ser = json.load(_f)
        _lc = _ser.get("label_config", {})
        _lmap = {lid: {"name": c.get("name", lid), "rgb": c.get("rgb", [200, 120, 60]), "show": True}
                 for lid, c in _lc.items()}
        _opac = {lid: (0.97 if int(lid) == 1 else 0.22) for lid in _lc}

        def _orient_cmh4(a):
            o = a.copy(); o[:, 0] = a[:, 2]; o[:, 1] = -a[:, 0]; o[:, 2] = -a[:, 1]
            return o

        def _dec4(m):
            _nb = m.get("normals_b64")
            return {"verts": _orient_cmh4(np.frombuffer(base64.b64decode(m["verts_b64"]), np.float32).reshape(-1, 3)),
                    "faces": np.frombuffer(base64.b64decode(m["faces_b64"]), np.int32).reshape(-1, 3),
                    "normals": _orient_cmh4(np.frombuffer(base64.b64decode(_nb), np.float32).reshape(-1, 3)) if _nb else None,
                    "n_verts": m["n_verts"], "n_faces": m["n_faces"]}

        _frs = _ser["frames"]
        _f3 = [{lid: _dec4(m) for lid, m in fr["meshes"].items()} for fr in _frs]
        _flabels = [fr.get("label", f"t{fr['t']}") for fr in _frs]
        _anat_views = [
            {"name": "Anterior", "dir": [0, 0, 1], "up": [0, 1, 0]},
            {"name": "Posterior", "dir": [0, 0, -1], "up": [0, 1, 0]},
            {"name": "Left", "dir": [1, 0, 0], "up": [0, 1, 0]},
            {"name": "Right", "dir": [-1, 0, 0], "up": [0, 1, 0]},
            {"name": "Superior", "dir": [0, 1, 0], "up": [0, 0, 1]},
            {"name": "Inferior", "dir": [0, -1, 0], "up": [0, 0, -1]},
        ]
        components.html(
            build_4d_viewer_html({}, _f3, _lmap, _opac, frame_labels=_flabels,
                                 height=580, fps=_fps4, views=_anat_views),
            height=605, scrolling=False)
        st.caption(f"**{len(_frs)} phases** at PEEP {_selp}. Press **Play** to watch the trachea widen and "
                   "narrow across the measured dynamic cycle; drag to orbit; views A/P/L/R/Sup/Inf (top-left). "
                   "The *pattern* of widening/narrowing is the measured lumen signal — only its amplitude is "
                   "magnified for visibility.")


if _active_module == "difflab":
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>Diffusion Lab</h1>
            <p>A real latent-diffusion model run on the airway data — diffusion restoration of the
               degraded 8-bit CT and enhancement of the airway-tree renders. Demo of the capability.</p>
        </div>
        <div class="platform-badge">Stable Diffusion · img2img</div>
    </div>
    """, unsafe_allow_html=True)

    _dp = os.path.join(BASE_DIR, "mmkg_cache_diffusion", "diffusion_demo.json")
    if not os.path.exists(_dp):
        st.warning("No diffusion demo built yet. Run `python diffusion_airway.py` — it runs **SD-Turbo** "
                   "(img2img) on the GTX 1080 Ti over the de-identified airway frames and caches before/after pairs.")
    else:
        with open(_dp) as _f:
            _dd = json.load(_f)
        _items = _dd.get("items", [])
        st.caption(
            f"A **real latent-diffusion model** (`{_dd.get('model')}`) was run on the **{_dd.get('device')}** over the "
            "CMH airway data — diffusion **restoration** of the degraded 8-bit airway CT and **enhancement** of the "
            "airway-tree renders. ⚠️ Diffusion is trained on natural images and **adds synthetic detail** (img2img): "
            "this demonstrates the capability, it is **not** a faithful medical reconstruction. The *faithful* "
            "diffusion-CT methods (DiffusionMBIR/SWORD/…) need raw sinograms + HU we don't have — see `airway_4d_summary.md`.")
        _kinds = sorted({i["kind"] for i in _items})
        _k = st.radio("Demo", _kinds, horizontal=True, key="diff_kind")
        _pool = [i for i in _items if i["kind"] == _k]
        if not _pool:
            st.info("No items for this demo.")
        else:
            _sel = st.selectbox("Example", [i["label"] for i in _pool], key="diff_ex")
            _it = next(i for i in _pool if i["label"] == _sel)
            _ca, _cb = st.columns(2)
            with _ca:
                st.markdown("**Input** · raw 8-bit, de-identified")
                st.markdown(f'<img src="{_it["before"]}" style="width:100%;border-radius:8px;border:1px solid #1f2937;">',
                            unsafe_allow_html=True)
            with _cb:
                st.markdown(f"**Diffusion output** · {_dd.get('model')}")
                st.markdown(f'<img src="{_it["after"]}" style="width:100%;border-radius:8px;border:1px solid #1f2937;">',
                            unsafe_allow_html=True)
            st.caption("Left = the raw frame fed in; right = the diffusion model's output. Note the added "
                       "sharpness/detail — and that some of it is **invented** by the model, not measured. "
                       "This is the runnable-on-1080Ti instance of the diffusion family; the heavier 3D/4D "
                       "generative methods (GaussianObject for the branching tree, video/world models) are larger lifts.")

    # ---- 3D reconstruction FROM the diffusion output ----------------------
    # The per-slice restoration above is what the slices were always for: run it
    # over the whole z-sweep, stack the restored slices, reconstruct a 3D object.
    st.markdown("---")
    st.markdown("### From slices → a 3D object")
    _d3p = os.path.join(BASE_DIR, "mmkg_cache_diffusion", "diffusion_3d.json")
    if not os.path.exists(_d3p):
        st.info("No diffusion 3D reconstruction built yet. Run `python diffusion_airway_3d.py` — it runs the "
                "same SD-Turbo restoration over the **whole axial z-sweep** (every slice, per PEEP), stacks the "
                "restored slices, and reconstructs a real 3D airway object from that diffusion-restored stack.")
    else:
        with open(_d3p) as _f:
            _d3 = json.load(_f)
        _cases3 = {c["peep"]: c for c in _d3.get("cases", [])}
        st.caption(
            "The per-slice restoration above is run over the **entire axial sweep**, the restored slices are "
            "**stacked into a volume**, and a real **3D airway object is reconstructed** from that stack (central-"
            "airway / trachea cast, same pipeline as the CMH 3D/4D tabs). Below: the reconstruction from the **raw** "
            "8-bit stack vs. from the **diffusion-restored** stack — Play morphs between them. ⚠️ SD-Turbo is trained "
            "on natural images and **does not preserve the air-lumen signal** the segmentation needs (it fills the dark "
            "lumen with invented texture), so the diffusion reconstruction **fuses** the restored stack with the "
            "measured stack to re-anchor the lumen; the per-case **diffusion weight** is shown on the viewer. The "
            "geometry is genuine, but this is a **capability demo, not a faithful medical reconstruction** "
            "(no HU, 8-bit video → trachea-level geometry only).")
        if not _cases3:
            st.warning("No cases in diffusion_3d.json.")
        else:
            _pp3 = sorted(_cases3)
            _cc1, _cc2 = st.columns([3, 1])
            with _cc1:
                _selp3 = st.radio("PEEP case", _pp3, horizontal=True,
                                  format_func=lambda p: f"PEEP {p} cm H₂O", key="diff3d_peep")
            with _cc2:
                _fps3 = st.slider("Play FPS", 1, 6, 2, key="diff3d_fps")
            _case3 = _cases3[_selp3]

            _mca, _mcb = st.columns(2)
            with _mca:
                st.markdown("**Raw stack** · air-inverted coronal MIP")
                st.markdown(f'<img src="{_case3["raw_mip"]}" style="width:100%;border-radius:8px;border:1px solid #1f2937;">',
                            unsafe_allow_html=True)
            with _mcb:
                st.markdown("**Diffusion-restored stack** · same MIP")
                st.markdown(f'<img src="{_case3["diff_mip"]}" style="width:100%;border-radius:8px;border:1px solid #1f2937;">',
                            unsafe_allow_html=True)
            st.caption(f"The {_case3['n_slices']} stacked axial slices the 3D object is reconstructed from "
                       "(trachea = bright central column).")

            _lc3 = _d3.get("label_config", {})
            _lmap3 = {lid: {"name": c.get("name", lid), "rgb": c.get("rgb", [95, 180, 240]), "show": True}
                      for lid, c in _lc3.items()}
            _opac3 = {lid: 0.97 for lid in _lc3}

            def _orient3(a):
                o = a.copy(); o[:, 0] = a[:, 2]; o[:, 1] = -a[:, 0]; o[:, 2] = -a[:, 1]
                return o

            def _dec3(m):
                _nb = m.get("normals_b64")
                return {"verts": _orient3(np.frombuffer(base64.b64decode(m["verts_b64"]), np.float32).reshape(-1, 3)),
                        "faces": np.frombuffer(base64.b64decode(m["faces_b64"]), np.int32).reshape(-1, 3),
                        "normals": _orient3(np.frombuffer(base64.b64decode(_nb), np.float32).reshape(-1, 3)) if _nb else None,
                        "n_verts": m["n_verts"], "n_faces": m["n_faces"]}

            _wcfg = _case3.get("diff_cfg", {}).get("w")
            _difflab = "Diffusion-restored stack" + (f" (w={_wcfg:g})" if isinstance(_wcfg, (int, float)) else "")
            _frames3, _flabels3 = [], []
            for _src3, _lab3 in [("raw", "Raw 8-bit stack"), ("diff", _difflab)]:
                _mset3 = _case3.get(_src3, {}).get("meshes", {})
                if _mset3:
                    _frames3.append({lid: _dec3(m) for lid, m in _mset3.items()})
                    _flabels3.append(_lab3)
            if not _frames3:
                st.warning("No airway mesh could be reconstructed for this case.")
            else:
                _views3 = [
                    {"name": "Anterior", "dir": [0, 0, 1], "up": [0, 1, 0]},
                    {"name": "Posterior", "dir": [0, 0, -1], "up": [0, 1, 0]},
                    {"name": "Left", "dir": [1, 0, 0], "up": [0, 1, 0]},
                    {"name": "Right", "dir": [-1, 0, 0], "up": [0, 1, 0]},
                    {"name": "Superior", "dir": [0, 1, 0], "up": [0, 0, 1]},
                    {"name": "Inferior", "dir": [0, -1, 0], "up": [0, 0, -1]},
                ]
                components.html(
                    build_4d_viewer_html({}, _frames3, _lmap3, _opac3, frame_labels=_flabels3,
                                         height=560, fps=_fps3, views=_views3),
                    height=585, scrolling=False)
                st.caption("Drag to orbit; views A/P/L/R/Sup/Inf (top-left). **Play** morphs raw-stack ↔ "
                           "diffusion-stack reconstruction. The geometry tracks the measured trachea (it has to — the "
                           "lumen signal is re-anchored from the raw stack); the diffusion contributes the restored "
                           "caliber/detail. The **collapsed cases need a lower diffusion weight** to stay on the "
                           "trachea axis — the more collapsed the airway, the less the per-slice diffusion can "
                           "contribute before its invented texture corrupts the recovered geometry.")

    # ---- 4D fly-through: per-phase diffusion objects + endoluminal camera --------
    st.markdown("---")
    st.markdown("### 4D fly-through — per-phase 3D objects + endoluminal camera")
    _d4p = os.path.join(BASE_DIR, "mmkg_cache_diffusion", "diffusion_4d.json")
    if not os.path.exists(_d4p):
        st.info("No 4D fly-through built yet. Run `python diffusion_airway_4d.py` — it diffusion-restores "
                "the z-sweep (clean trachea + body) and every phase of the cine (the real motion), then builds "
                "a per-phase parametric airway tube + an endoluminal camera path.")
    else:
        with open(_d4p) as _f:
            _d4 = json.load(_f)
        _cases4 = {c["peep"]: c for c in _d4.get("cases", [])}
        _lc4 = _d4.get("label_config", {})
        if not _cases4:
            st.warning("No cases in diffusion_4d.json.")
        else:
            st.caption(
                "Each cine phase is **diffusion-restored and reconstructed into its own 3D airway object** — the "
                "sequence is the **4D**. Three panels play on **one clock**: (1) the original measured cine "
                "(air-inverted), (2) the 4D airway object morphing across phases with a marker showing the camera "
                "location, (3) an **endoluminal fly-through** — a camera travelling down the centerline *inside* "
                "the airway as it widens/narrows, with the translucent surrounding tissue around it. ⚠️ 8-bit "
                "video, no HU: geometry is trachea-level and the diffusion invents texture (lumen re-anchored from "
                "the measured stack) — capability demo, **not clinical**. The body shell is the de-identified "
                "tissue slab (corner PHI cropped), shown translucent.")
            _pp4 = sorted(_cases4)
            _c41, _c42 = st.columns([3, 1])
            with _c41:
                _selp4 = st.radio("PEEP case", _pp4, horizontal=True,
                                  format_func=lambda p: f"PEEP {p} cm H₂O", key="diff4d_peep")
            with _c42:
                _fps4 = st.slider("Play FPS", 1, 15, 6, key="diff4d_fps")
            _case4 = _cases4[_selp4]
            components.html(build_airway_flythrough_html(_case4, _lc4, height=520, fps=_fps4),
                            height=520 + 120, scrolling=False)
            st.caption(f"PEEP {_selp4}: **{_case4.get('n_phases')} phases**, "
                       f"{_case4.get('station_count')}×{_case4.get('ring_count')} tube, caliber amplitude "
                       f"×{_case4.get('ampl')}. In-viewer sliders set body/airway opacity, fly-through FOV and "
                       "speed; drag panel 2 to orbit; press Pause to scrub the time slider.")


def build_airway_scrub_html(frames_b64, height=440, fps=6):
    """Client-side scrubber over a rotation series of DE-IDENTIFIED airway VR frames.
    Frames are embedded as base64 JPEG data URIs and cycled entirely in-browser
    (slider + play), so the payload ships once and scrubbing/animation never hits
    the server (matters over the ngrok tunnel). Used by the 4D 'Dynamic airway' view."""
    uris = ["data:image/jpeg;base64," + b for b in frames_b64]
    n = len(uris)
    html = """
<div style="background:#000;border:1px solid #1f2937;border-radius:10px;padding:8px;">
  <div style="display:flex;justify-content:center;align-items:center;height:__IMGH__px;background:#000;">
    <img id="awimg" style="max-height:100%;max-width:100%;object-fit:contain;" />
  </div>
  <div style="display:flex;align-items:center;gap:10px;padding:8px 6px 2px;">
    <button id="awplay" style="background:#1d4ed8;color:#fff;border:none;border-radius:6px;
       padding:6px 14px;font-weight:700;cursor:pointer;font-family:sans-serif;">&#9654; Play</button>
    <input id="awslider" type="range" min="0" max="__MAX__" value="0" style="flex:1;accent-color:#3b82f6;">
    <span id="awlabel" style="color:#9ca3af;font-family:sans-serif;font-size:13px;min-width:78px;
       text-align:right;">rot 1/__N__</span>
  </div>
</div>
<script>
(function(){
  var frames = __DATA__;
  var img = document.getElementById('awimg');
  var sl = document.getElementById('awslider');
  var lab = document.getElementById('awlabel');
  var btn = document.getElementById('awplay');
  var n = frames.length, timer = null;
  function show(i){ img.src = frames[i]; lab.textContent = 'rot ' + (i+1) + '/' + n; }
  sl.addEventListener('input', function(){ show(parseInt(sl.value)); });
  function stop(){ clearInterval(timer); timer=null; btn.innerHTML='&#9654; Play'; btn.style.background='#1d4ed8'; }
  function step(){ var i=(parseInt(sl.value)+1)%n; sl.value=i; show(i); }
  btn.addEventListener('click', function(){
    if(timer){ stop(); } else { btn.innerHTML='&#9208; Pause'; btn.style.background='#b91c1c'; timer=setInterval(step, __INT__); }
  });
  show(0);
})();
</script>
"""
    return (html.replace("__IMGH__", str(int(height)))
                .replace("__MAX__", str(n - 1))
                .replace("__N__", str(n))
                .replace("__DATA__", json.dumps(uris))
                .replace("__INT__", str(int(1000 / max(1, fps)))))


def build_airway_compare_html(vr_frames_b64, mesh_md, peep_label="", height=470, fps=6, bg="0a0e1a"):
    """Side-by-side: workstation VR-render scrub (LEFT) vs the airway3d reconstructed
    mesh (RIGHT) for ONE PEEP case, driven by a SINGLE play/slider. The shared index
    advances the VR rotation frame AND spins the 3D mesh by the matching angle, so both
    turn together and the difference is read at a glance. Mesh ships once (base64) and
    spins client-side; the VR frames cycle client-side too (no server hits while playing)."""
    uris = ["data:image/jpeg;base64," + b for b in vr_frames_b64]
    html = r'''<!DOCTYPE html><html><head><style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#__BG__; overflow:hidden; font-family:Inter,sans-serif; }
#wrap { width:100%; height:__H__px; display:flex; flex-direction:column; }
#panes { flex:1; display:flex; gap:8px; }
.pane { flex:1; position:relative; height:__PANEH__px; background:#000; border:1px solid #1f2937;
  border-radius:8px; overflow:hidden; display:flex; align-items:center; justify-content:center; }
.pane img { max-width:100%; max-height:100%; object-fit:contain; }
.pane #rp { width:100%; height:100%; }
.cap { position:absolute; top:8px; left:8px; z-index:5; background:rgba(0,0,0,0.55);
  color:#cbd5e1; font-size:11px; font-weight:600; padding:3px 8px; border-radius:5px;
  border:1px solid rgba(255,255,255,0.12); }
.bar { display:flex; align-items:center; gap:12px; background:rgba(0,0,0,0.5);
  border:1px solid rgba(255,255,255,0.15); border-radius:8px; padding:8px 14px; margin-top:8px; }
.bar button { background:#1d4ed8; color:#fff; border:none; border-radius:6px; padding:6px 16px;
  font-weight:700; cursor:pointer; min-width:90px; }
.bar input[type=range] { flex:1; accent-color:#3b82f6; }
.bar .lab { color:#fff; font-size:12px; font-family:'SF Mono',monospace; min-width:140px; text-align:right; }
</style></head><body>
<div id="wrap">
  <div id="panes">
    <div class="pane"><div class="cap">Workstation VR reconstruction</div><img id="vrimg"/></div>
    <div class="pane"><div class="cap">airway3d reconstructed mesh</div><div id="rp"></div></div>
  </div>
  <div class="bar">
    <button id="pb">&#9654; Play</button>
    <input id="sl" type="range" min="0" max="__MAXVR__" value="0" step="1"/>
    <div class="lab" id="lab"></div>
  </div>
</div>
<script type="importmap">
{ "imports": { "three": "https://cdn.jsdelivr.net/npm/three@0.162.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.162.0/examples/jsm/" } }
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const VR=__VR__, MESH=__MESH__, NVR=VR.length, FPS=__FPS__, PEEP=__PEEP__;
const img=document.getElementById('vrimg');
const sl=document.getElementById('sl'), lab=document.getElementById('lab'), pb=document.getElementById('pb');
// ---- right pane: three.js airway mesh ----
const rp=document.getElementById('rp');
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x__BG__);
let W=rp.clientWidth||400, H=rp.clientHeight||400;
const cam=new THREE.PerspectiveCamera(35, W/H, 0.1, 50000);
const ren=new THREE.WebGLRenderer({antialias:true}); ren.setSize(W,H);
ren.setPixelRatio(Math.min(window.devicePixelRatio,2)); ren.toneMapping=THREE.ACESFilmicToneMapping;
ren.toneMappingExposure=1.2; rp.appendChild(ren.domElement);
const hl=new THREE.DirectionalLight(0xffffff,1.5); hl.position.set(0,0.3,1); cam.add(hl);
const fl=new THREE.DirectionalLight(0x8899bb,0.4); fl.position.set(0,-0.2,-0.8); cam.add(fl);
scene.add(new THREE.AmbientLight(0xffffff,0.5));
scene.add(new THREE.HemisphereLight(0xeef4ff,0x334455,0.25)); scene.add(cam);
const ctrl=new OrbitControls(cam,ren.domElement); ctrl.enableDamping=true; ctrl.dampingFactor=0.08;
function b2f(b){const s=atob(b),a=new ArrayBuffer(s.length),v=new Uint8Array(a);for(let i=0;i<s.length;i++)v[i]=s.charCodeAt(i);return new Float32Array(a);}
function b2i(b){const s=atob(b),a=new ArrayBuffer(s.length),v=new Uint8Array(a);for(let i=0;i<s.length;i++)v[i]=s.charCodeAt(i);return new Int32Array(a);}
const grp=new THREE.Group();
MESH.forEach(m=>{
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.Float32BufferAttribute(b2f(m.vertices),3));
  const fc=b2i(m.faces); const idx=new Uint32Array(fc.length); for(let i=0;i<fc.length;i++)idx[i]=fc[i];
  g.setIndex(new THREE.BufferAttribute(idx,1));
  if(m.normals) g.setAttribute('normal',new THREE.Float32BufferAttribute(b2f(m.normals),3)); else g.computeVertexNormals();
  const c=new THREE.Color(m.color[0]/255,m.color[1]/255,m.color[2]/255);
  const mt=new THREE.MeshStandardMaterial({color:c,metalness:0.05,roughness:0.5,transparent:m.opacity<0.95,opacity:m.opacity,side:THREE.DoubleSide,depthWrite:m.opacity>=0.95});
  grp.add(new THREE.Mesh(g,mt));
});
scene.add(grp);
// recenter geometry at origin so the turntable spin is about the airway's own axis
const box=new THREE.Box3().setFromObject(grp);
const cen=box.getCenter(new THREE.Vector3()), szv=box.getSize(new THREE.Vector3());
grp.children.forEach(m=>m.geometry.translate(-cen.x,-cen.y,-cen.z));
const mx=Math.max(szv.x,szv.y,szv.z)||1, ds=mx*2.4;
cam.up.set(0,1,0); cam.position.set(0,0,ds); ctrl.target.set(0,0,0);
cam.near=mx*0.005; cam.far=mx*25; cam.updateProjectionMatrix(); ctrl.update();
// ---- shared index drives BOTH ----
let t=0, timer=null;
function show(i){
  t=((i%NVR)+NVR)%NVR;
  img.src=VR[t];
  grp.rotation.y = t/NVR*Math.PI*2;          // spin mesh in lockstep with the VR rotation
  sl.value=t; lab.textContent=PEEP+' · rot '+(t+1)+'/'+NVR;
}
function stop(){ if(timer){clearInterval(timer); timer=null;} pb.innerHTML='&#9654; Play'; pb.style.background='#1d4ed8'; }
function play(){ pb.innerHTML='&#9208; Pause'; pb.style.background='#b91c1c'; timer=setInterval(()=>show(t+1), 1000/FPS); }
pb.addEventListener('click', ()=>{ timer?stop():play(); });
sl.addEventListener('input', ()=>show(parseInt(sl.value)));
window.addEventListener('resize', ()=>{ W=rp.clientWidth; H=rp.clientHeight; cam.aspect=W/H; cam.updateProjectionMatrix(); ren.setSize(W,H); });
(function loop(){ requestAnimationFrame(loop); ctrl.update(); ren.render(scene,cam); })();
show(0);
</script></body></html>'''
    paneh = max(120, int(height) - 54)
    return (html.replace("__BG__", bg).replace("__H__", str(int(height)))
                .replace("__PANEH__", str(paneh))
                .replace("__MAXVR__", str(len(uris) - 1))
                .replace("__VR__", json.dumps(uris))
                .replace("__MESH__", json.dumps(mesh_md))
                .replace("__FPS__", str(int(fps)))
                .replace("__PEEP__", json.dumps(peep_label)))


# ============================================================================
# MODULE: AIRWAY ENDOSCOPY 3D  (new endoscopy cohort — DIFFERENT subject from CT)
# placed BEFORE MODULE 6 because the 4D block calls st.stop() (which would halt
# the whole script before this tab's content renders).
# ============================================================================
@st.cache_data(show_spinner=False)
def _load_endoscopy():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "mmkg_cache_endoscopy", "endoscopy_3d.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


@st.cache_data(show_spinner=False)
def _load_endo_frames(scope):
    p = os.path.join(BASE_DIR, "mmkg_cache_endoscopy", "frames", scope + ".json")
    return json.load(open(p))["frames_b64"] if os.path.exists(p) else None


@st.cache_data(show_spinner=False)
def _load_mast3r_recovery():
    """Additive foundation-model (MASt3R) recovery of clips COLMAP couldn't solve. Separate cache;
    endoscopy_3d.json (the COLMAP reconstructions) is never touched. Returns (by_scope, meta)."""
    p = os.path.join(BASE_DIR, "mmkg_cache_endoscopy", "mast3r_recovery.json")
    if not os.path.exists(p):
        return {}, None
    j = json.load(open(p, encoding="utf-8"))
    by_scope = {c["scope"]: c for c in j.get("cases", [])}
    return by_scope, j


def _decode_endo_mesh(m):
    """mesh['1'] dict (base64) -> viewer arrays."""
    return {"1": {
        "verts":   np.frombuffer(base64.b64decode(m["verts_b64"]), np.float32).reshape(-1, 3),
        "faces":   np.frombuffer(base64.b64decode(m["faces_b64"]), np.int32).reshape(-1, 3),
        "normals": np.frombuffer(base64.b64decode(m["normals_b64"]), np.float32).reshape(-1, 3),
        "n_verts": m["n_verts"], "n_faces": m["n_faces"]}}


def _frame_player_html(frames_b64, h=520):
    """Linear frame-by-frame player: slider + prev/next + play/pause + counter. Shows the exact
    undistorted frames that built the 3D, so surface texture ties back to the source clip."""
    uris = "[" + ",".join('"data:image/jpeg;base64,' + f + '"' for f in frames_b64) + "]"
    return ("""
<div style="width:100%;height:__H__px;background:#0a0e1a;border-radius:10px;overflow:hidden;
     display:flex;flex-direction:column;font-family:system-ui">
  <div style="flex:1;min-height:0;display:flex;align-items:center;justify-content:center;position:relative">
    <img id="fp" draggable="false" style="max-width:100%;max-height:100%;object-fit:contain"/>
    <div id="fc" style="position:absolute;top:8px;right:12px;color:#9fb2d0;font:12px monospace;
         background:rgba(0,0,0,.5);padding:2px 8px;border-radius:10px"></div>
  </div>
  <div style="display:flex;align-items:center;gap:8px;padding:8px 12px;background:rgba(255,255,255,.04)">
    <button id="pp" style="background:rgba(255,255,255,.12);color:#dfe8f5;border:1px solid rgba(255,255,255,.2);
        border-radius:5px;padding:4px 12px;cursor:pointer;font-size:13px">&#9654; play</button>
    <button id="pv" style="background:rgba(255,255,255,.1);color:#cfd8e5;border:1px solid rgba(255,255,255,.18);
        border-radius:5px;padding:4px 11px;cursor:pointer">&#9664;</button>
    <input id="sl" type="range" min="0" max="0" value="0" style="flex:1;cursor:pointer"/>
    <button id="nx" style="background:rgba(255,255,255,.1);color:#cfd8e5;border:1px solid rgba(255,255,255,.18);
        border-radius:5px;padding:4px 11px;cursor:pointer">&#9654;</button>
  </div>
</div>
<script>
const F=__URIS__; const im=document.getElementById('fp'),sl=document.getElementById('sl'),
  fc=document.getElementById('fc'),pp=document.getElementById('pp');
let i=0,playing=false,timer=null;
sl.max=F.length-1;
function show(k){ i=((k%F.length)+F.length)%F.length; im.src=F[i]; sl.value=i; fc.textContent=(i+1)+' / '+F.length; }
function play(){ playing=!playing; pp.innerHTML=playing?'&#10074;&#10074; pause':'&#9654; play';
  if(playing){ timer=setInterval(()=>show(i+1),120);} else { clearInterval(timer);} }
document.getElementById('pv').onclick=()=>{ if(playing)play(); show(i-1); };
document.getElementById('nx').onclick=()=>{ if(playing)play(); show(i+1); };
pp.onclick=play;
sl.oninput=()=>{ if(playing)play(); show(parseInt(sl.value)); };
show(0);
</script>""".replace("__H__", str(h)).replace("__URIS__", uris))


if _active_module == "endo":
    st.markdown("### Airway Endoscopy 3D — faithful reconstruction from calibrated video")
    st.caption(
        "New hospital cohort: flexible **airway endoscopy** (HD) with a per-scope checkerboard "
        "calibration. Pick a patient to see the clip, its calibration, and — where reconstructed — "
        "a faithful **dense multi-view-stereo** 3D **airway-wall surface** — a patch of the inner "
        "wall the scope filmed. Up-to-scale, not clinical, "
        "and a different subject from the CT airway tabs."
    )
    _endo = _load_endoscopy()
    _mrec, _mmeta = _load_mast3r_recovery()   # additive foundation-model recovery (never touches COLMAP cache)
    if not _endo:
        st.info("Cache missing — run `python endoscopy_ingest.py` to build "
                "`mmkg_cache_endoscopy/endoscopy_3d.json`.")
    else:
        _cases = _endo["cases"]
        def _endo_mark(c):
            if c["recon"]["status"] == "done":
                return "  ●3D"
            if _mrec.get(c["scope"], {}).get("recon", {}).get("status") == "done":
                return "  ◆M"          # recovered by the MASt3R foundation model
            return ""
        _opts = [c["scope"] + _endo_mark(c) for c in _cases]
        _pick = st.radio("Patient   ( ●3D = COLMAP dense recon · ◆M = MASt3R foundation-model recovery )",
                         _opts, horizontal=True, key="endo_pick")
        _c = _cases[_opts.index(_pick)]
        _cal, _clip, _rec = _c["calib"], _c["clip"], _c["recon"]

        _colA, _colB = st.columns([3, 2])
        with _colA:
            st.markdown("**Endoscopy clip** — undistorted endoluminal frames")
            for _sc, _s in zip(st.columns(len(_clip["stills_b64"])), _clip["stills_b64"]):
                _sc.image(base64.b64decode(_s), use_container_width=True)
            if _clip.get("undistort_b64"):
                st.image(base64.b64decode(_clip["undistort_b64"]),
                         caption="lens-distortion correction — original (left) vs undistorted (right)",
                         use_container_width=True)
            st.caption(f"{_clip['duration_s']}s · {_clip['fps']} fps · "
                       f"{_clip['frame_wh'][0]}×{_clip['frame_wh'][1]}")
        with _colB:
            st.markdown("**Scope calibration**")
            _bd = _cal.get("board") or [0, 0]
            st.markdown(
                f"- focal length: **{_cal['fx']:.0f} / {_cal['fy']:.0f}** px  \n"
                f"- optical centre: {_cal['cx']:.0f}, {_cal['cy']:.0f}  \n"
                f"- checkerboard: {_bd[0]}×{_bd[1]} inner corners  \n"
                f"- reprojection RMS: **{_cal['rms_px']:.2f} px**  \n"
                f"- rational distortion model"
            )
            st.caption("Up-to-scale — the board fixes lens shape, not absolute size. "
                       "Metric mm needs a known in-frame object (pending from the hospital).")

        st.markdown("**Airway-wall surface (endoscopy)** — a reconstructed *patch of the inner wall* "
                    "the scope filmed, not a whole airway")
        if _rec["status"] == "done":
            _m = _rec["mesh"]["1"]
            _meshes = {"1": {
                "verts":   np.frombuffer(base64.b64decode(_m["verts_b64"]), np.float32).reshape(-1, 3),
                "faces":   np.frombuffer(base64.b64decode(_m["faces_b64"]), np.int32).reshape(-1, 3),
                "normals": np.frombuffer(base64.b64decode(_m["normals_b64"]), np.float32).reshape(-1, 3),
                "n_verts": _m["n_verts"], "n_faces": _m["n_faces"]}}
            _frames = _load_endo_frames(_c["scope"])
            _fcol, _mcol = st.columns(2)
            with _fcol:
                st.caption("**Source frames** — step through the exact frames that built the surface")
                if _frames:
                    components.html(_frame_player_html(_frames, h=520), height=545, scrolling=False)
                else:
                    st.info("Frame cache missing — run `python endoscopy_frames_cache.py`.")
            with _mcol:
                st.caption("**Reconstructed 3D** — drag to orbit · buttons are camera views, **not anatomical**")
                components.html(
                    build_threejs_viewer(_meshes, {"1": _endo["label_config"]["1"]}, {"1": 1.0}, height=520,
                                         views=[("Front", "A"), ("Back", "P"), ("Left", "L"),
                                                ("Right", "R"), ("Top", "S"), ("Bottom", "I")]),
                    height=545, scrolling=False)
            st.caption(f"{_rec['n_frames_reg']} frames registered · {_rec['n_pts_dense']:,} dense MVS points · "
                       f"Poisson surface {_m['n_faces']:,} faces · **up-to-scale** (no metric size) · an open "
                       f"wall patch in its own coordinate frame — not a closed tube, not anatomically oriented.")
        elif _rec["status"] == "attempted":
            st.info("Reconstruction **attempted** — this clip did **not** yield a faithful surface "
                    "(low parallax / diffuse or degenerate dense cloud). Not shown, to avoid "
                    "displaying misleading geometry — the honest outcome for a hard monocular clip.")
            if _rec.get("reason"):
                st.caption(_rec["reason"])
        else:
            st.info("Reconstruction **pending** for this patient — calibration is ready; the "
                    "SfM → dense-MVS pilot just hasn't been run on this clip yet.")

        # --- Additive foundation-model (MASt3R) recovery / trust cross-check ---
        _mr = _mrec.get(_c["scope"]) if _mrec else None
        if _mr and _mr.get("recon", {}).get("status") == "done" and _mmeta:
            _mrc = _mr["recon"]
            _mmeshes = _decode_endo_mesh(_mrc["mesh"]["1"])
            _val = _mmeta.get("validation") or {}
            _cc = _val.get("cross_check") or {}
            _is_val = (_c["scope"] == _val.get("scope"))
            st.divider()
            if _is_val:
                st.markdown("**Trust cross-check — the *same* clip, solved independently by MASt3R**")
                st.caption("COLMAP solved this clip (surface above). We also ran the foundation model on the "
                           "very same frames: if two independent engines agree here, that is the evidence "
                           "MASt3R is *measuring*, not inventing, on the clips COLMAP could not solve.")
            else:
                st.markdown("**Recovered with a foundation model (MASt3R)** — COLMAP produced no usable "
                            "surface for this clip; a feed-forward SfM model recovered a candidate")
            _fc2, _mc2 = st.columns(2)
            with _fc2:
                st.caption("**Source frames**")
                for _s in (_mr.get("clip", {}).get("stills_b64") or []):
                    st.image(base64.b64decode(_s), use_container_width=True)
            with _mc2:
                st.caption("**MASt3R 3D** — drag to orbit · camera views, not anatomical")
                components.html(
                    build_threejs_viewer(_mmeshes, {"1": _mmeta["label_config"]["1"]}, {"1": 1.0},
                                         height=460, bg_color="16202f",
                                         views=[("Front", "A"), ("Back", "P"), ("Left", "L"),
                                                ("Right", "R"), ("Top", "S"), ("Bottom", "I")]),
                    height=485, scrolling=False)
            _q = _mrc.get("qc", {})
            _ptl = "points (percentile fallback)" if _mrc.get("confidence") == "low" else "confident points"
            _cap = (f"{_mrc.get('n_frames_reg', 0)} views · {_mrc.get('n_pts_dense', 0):,} {_ptl} · "
                    f"{_q.get('n_faces', 0):,} faces · extent {_q.get('extent')} · **up-to-scale**")
            if _cc.get("available"):
                _fit = int(100 * _cc.get("overlap_fitness", 0))
                _cap += ("  \n**Trust cross-check vs COLMAP on 16-V1** (align + overlap): inlier RMSE **"
                         f"{_cc.get('inlier_rmse_norm')}** of object size at ~{_fit}% overlap — "
                         + ("the two independent engines **agree** where both reconstructed → MASt3R is "
                            "*measuring*, not inventing." if _cc.get("agree")
                            else "the engines **differ** — treat this recovered geometry as a candidate only."))
            st.caption(_cap)
            if _mrc.get("confidence") == "low":
                st.warning(f"**Low-confidence recovery** — no point cleared the standard confidence gate "
                           f"(max {_mrc.get('conf_max')}); the surface used the percentile fallback. Shown "
                           f"for completeness; the weakest of the MASt3R recoveries. COLMAP also failed here.")
            st.info("MASt3R is a **feed-forward foundation model** (naver, CC BY-NC-SA, non-commercial "
                    "research). It is **additive**: the COLMAP reconstructions are unchanged and COLMAP "
                    "remains the cross-check. Up-to-scale — **not** a metric clinical measurement.")

        st.warning(
            "**Faithful** dense multi-view-stereo from calibrated endoscopy — geometry from real "
            "image correspondences, **no generative infill / hallucination**. **Up-to-scale** (not "
            "metric). Research/demo, **not clinical**. This is a **different subject** from the CT "
            "airway (PEEP) tabs — shared patient labels are coincidental."
        )


# ============================================================================
# MODULE: WHOLE AIRWAY (CT) — the complete airway tree, real 0.6mm CT.
# Endoscopy shows local mucosa; this shows how the WHOLE airway is built:
#   (1) the patient's actual clinical VR segmentation (de-identified rotation),
#   (2) an interactive reference bronchial tree from a public CT.
# ============================================================================
def _airway_360_html(frames_b64, h=470):
    """Drag-to-rotate turntable of the de-identified VR airway rotation frames."""
    uris = "[" + ",".join('"data:image/jpeg;base64,' + f + '"' for f in frames_b64) + "]"
    return ("""
<div id="w" style="position:relative;width:100%;height:__H__px;background:#0a0e1a;border-radius:10px;
     overflow:hidden;cursor:ew-resize;user-select:none;display:flex;align-items:center;justify-content:center">
  <img id="im" draggable="false" style="max-width:100%;max-height:100%;object-fit:contain"/>
  <div id="hint" style="position:absolute;bottom:10px;left:50%;transform:translateX(-50%);color:#9fb2d0;
       font:13px system-ui;background:rgba(0,0,0,.45);padding:4px 12px;border-radius:12px">◄ drag to rotate ►</div>
</div>
<script>
const F=__URIS__; let i=0,drag=false,lx=0,auto=true;
const im=document.getElementById('im'),w=document.getElementById('w'),hint=document.getElementById('hint');
function show(k){i=((k%F.length)+F.length)%F.length; im.src=F[i];}
show(0);
function step(){ if(auto){ show(i+1); setTimeout(step,140);} }
setTimeout(step,500);
function start(x){drag=true;lx=x;auto=false;hint.style.opacity=.4;}
function move(x){ if(!drag)return; const d=x-lx; if(Math.abs(d)>9){ show(i+(d>0?1:-1)); lx=x; } }
w.addEventListener('mousedown',e=>start(e.clientX));
window.addEventListener('mouseup',()=>drag=false);
window.addEventListener('mousemove',e=>move(e.clientX));
w.addEventListener('touchstart',e=>start(e.touches[0].clientX),{passive:true});
w.addEventListener('touchmove',e=>move(e.touches[0].clientX),{passive:true});
window.addEventListener('touchend',()=>drag=false);
</script>""".replace("__H__", str(h)).replace("__URIS__", uris))


@st.cache_data(show_spinner=False)
def _load_airway_rot():
    base = os.path.join(BASE_DIR, "mmkg_cache_4d", "cmh_airway")
    out = {}
    for peep in ("5", "7", "8"):
        d = os.path.join(base, "peep" + peep)
        if not os.path.isdir(d):
            continue
        fs = sorted([x for x in os.listdir(d) if x.startswith("rot_") and x.endswith(".jpg")],
                    key=lambda p: int("".join(c for c in p if c.isdigit()) or 0))
        frames = [base64.b64encode(open(os.path.join(d, f), "rb").read()).decode() for f in fs]
        if frames:
            out[peep] = frames
    return out


@st.cache_data(show_spinner=False)
def _load_airway_ref():
    p = os.path.join(BASE_DIR, "mmkg_cache_airway", "reference_tree.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


@st.cache_data(show_spinner=False)
def _load_cmh_slice4d():
    base = os.path.join(BASE_DIR, "mmkg_cache_4d", "cmh_slice4d")
    out = {}
    for peep in ("5", "7", "8"):
        p = os.path.join(base, "peep" + peep + ".json")
        if os.path.exists(p):
            out[peep] = json.load(open(p))["frames_b64"]
    return out


@st.cache_data(show_spinner=False)
def _load_cmh_cast():
    """Per-PEEP airway cast (from cmh3d_airway), oriented + recentered like the 4D-tab compare."""
    p = os.path.join(BASE_DIR, "mmkg_cache_4d", "cmh3d_airway", "series.json")
    if not os.path.exists(p):
        return {}
    d = json.load(open(p))
    out = {}
    for fr in d.get("frames", []):
        m = fr.get("meshes", {}).get("1")
        if not m:
            continue
        v = np.frombuffer(base64.b64decode(m["verts_b64"]), np.float32).reshape(-1, 3)
        o = np.empty_like(v); o[:, 0] = v[:, 2]; o[:, 1] = -v[:, 0]; o[:, 2] = -v[:, 1]
        o = o - o.mean(0)
        no = None
        if m.get("normals_b64"):
            nn = np.frombuffer(base64.b64decode(m["normals_b64"]), np.float32).reshape(-1, 3)
            no = np.empty_like(nn); no[:, 0] = nn[:, 2]; no[:, 1] = -nn[:, 0]; no[:, 2] = -nn[:, 1]
        f = np.frombuffer(base64.b64decode(m["faces_b64"]), np.int32).reshape(-1, 3)
        peep = fr.get("label", "").replace("PEEP", "").strip()
        out[peep] = {
            "verts_b64": base64.b64encode(np.ascontiguousarray(o, np.float32).tobytes()).decode(),
            "faces_b64": base64.b64encode(np.ascontiguousarray(f, np.int32).tobytes()).decode(),
            "normals_b64": (base64.b64encode(np.ascontiguousarray(no, np.float32).tobytes()).decode()
                            if no is not None else ""),
        }
    return out


def _slice4d_html(frames_b64, mesh, color=(212, 180, 140), height=520, bg="0f1524"):
    """Synced side-by-side: LEFT = de-identified axial CT slice player; RIGHT = 3D airway cast
    with a blue cut-plane that sweeps along the airway's long axis in lockstep with the slice.
    One slider/play drives both. PEEP is chosen upstream in Streamlit (the real 4th axis)."""
    uris = "[" + ",".join('"data:image/jpeg;base64,' + f + '"' for f in frames_b64) + "]"
    tpl = """
<div style="font-family:system-ui">
  <div style="display:flex;gap:10px;height:__H__px">
    <div style="flex:1;position:relative;background:#0a0e1a;border-radius:8px;overflow:hidden;display:flex;align-items:center;justify-content:center">
      <img id="im" draggable="false" style="max-width:100%;max-height:100%;object-fit:contain"/>
      <div style="position:absolute;top:8px;left:10px;color:#9fb2d0;font:11px system-ui;background:rgba(0,0,0,.5);padding:3px 9px;border-radius:9px">AXIAL CT SLICE &middot; de-identified &middot; head&rarr;toe</div>
      <div id="lc" style="position:absolute;top:8px;right:10px;color:#bfe;font:12px monospace;background:rgba(0,0,0,.5);padding:2px 8px;border-radius:9px"></div>
    </div>
    <div id="rp" style="flex:1;position:relative;background:#__BG__;border-radius:8px;overflow:hidden">
      <canvas id="cv" style="display:block"></canvas>
      <div style="position:absolute;top:8px;left:10px;color:#9fb2d0;font:11px system-ui;background:rgba(0,0,0,.45);padding:3px 9px;border-radius:9px">3D AIRWAY CAST &middot; blue plane = this slice&#39;s level &middot; drag to orbit</div>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:8px;padding:9px 2px">
    <button id="pp" style="background:rgba(255,255,255,.14);color:#eaf1fb;border:1px solid rgba(255,255,255,.25);border-radius:5px;padding:5px 14px;cursor:pointer;font-size:13px">&#9654; play</button>
    <button id="pv" style="background:rgba(255,255,255,.1);color:#cfd8e5;border:1px solid rgba(255,255,255,.2);border-radius:5px;padding:5px 10px;cursor:pointer">&#9664;</button>
    <input id="sl" type="range" min="0" max="0" value="0" style="flex:1;cursor:pointer"/>
    <button id="nx" style="background:rgba(255,255,255,.1);color:#cfd8e5;border:1px solid rgba(255,255,255,.2);border-radius:5px;padding:5px 10px;cursor:pointer">&#9654;</button>
  </div>
</div>
<script type="importmap">{ "imports": { "three":"https://cdn.jsdelivr.net/npm/three@0.162.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.162.0/examples/jsm/" } }</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const F=__URIS__;
const im=document.getElementById('im'),sl=document.getElementById('sl'),lc=document.getElementById('lc'),pp=document.getElementById('pp');
sl.max=F.length-1;
function b64f(s){const b=atob(s),a=new Uint8Array(b.length);for(let k=0;k<b.length;k++)a[k]=b.charCodeAt(k);return new Float32Array(a.buffer);}
function b64i(s){const b=atob(s),a=new Uint8Array(b.length);for(let k=0;k<b.length;k++)a[k]=b.charCodeAt(k);return new Uint32Array(a.buffer);}
const verts=b64f("__VERTS__"),faces=b64i("__FACES__"),nrmB="__NORMALS__";
const cv=document.getElementById('cv'),rp=document.getElementById('rp');
const ren=new THREE.WebGLRenderer({canvas:cv,antialias:true});
ren.setPixelRatio(Math.min(window.devicePixelRatio,2));
const scene=new THREE.Scene();scene.background=new THREE.Color(0x__BG__);
const cam=new THREE.PerspectiveCamera(35,1,0.01,100000);
function rsize(){const w=rp.clientWidth,h=rp.clientHeight;ren.setSize(w,h);cam.aspect=w/h;cam.updateProjectionMatrix();}
const geo=new THREE.BufferGeometry();
geo.setAttribute('position',new THREE.BufferAttribute(verts,3));
geo.setIndex(new THREE.BufferAttribute(faces,1));
if(nrmB){geo.setAttribute('normal',new THREE.BufferAttribute(b64f(nrmB),3));}else{geo.computeVertexNormals();}
const mat=new THREE.MeshStandardMaterial({color:new THREE.Color(__CR__/255,__CG__/255,__CB__/255),roughness:0.62,metalness:0.05,side:THREE.DoubleSide});
scene.add(new THREE.Mesh(geo,mat));
geo.computeBoundingBox();const bb=geo.boundingBox;const size=new THREE.Vector3().subVectors(bb.max,bb.min);const ctr=new THREE.Vector3().addVectors(bb.min,bb.max).multiplyScalar(0.5);
const ext=[size.x,size.y,size.z];let ax=0;if(ext[1]>ext[ax])ax=1;if(ext[2]>ext[ax])ax=2;
const amin=[bb.min.x,bb.min.y,bb.min.z][ax],amax=[bb.max.x,bb.max.y,bb.max.z][ax];
const S=Math.max(size.x,size.y,size.z)*1.25;
const pl=new THREE.Mesh(new THREE.PlaneGeometry(S,S),new THREE.MeshBasicMaterial({color:0x39d0ff,transparent:true,opacity:0.26,side:THREE.DoubleSide,depthWrite:false}));
const eg=new THREE.Mesh(new THREE.PlaneGeometry(S,S),new THREE.MeshBasicMaterial({color:0x7fe3ff,wireframe:true,transparent:true,opacity:0.55}));
if(ax===0){pl.rotation.y=Math.PI/2;eg.rotation.y=Math.PI/2;}else if(ax===1){pl.rotation.x=Math.PI/2;eg.rotation.x=Math.PI/2;}
scene.add(pl);scene.add(eg);
scene.add(new THREE.HemisphereLight(0xffffff,0x222233,0.55));
scene.add(new THREE.AmbientLight(0xffffff,0.35));
const key=new THREE.DirectionalLight(0xffffff,0.85);scene.add(key);
const controls=new OrbitControls(cam,cv);controls.target.copy(ctr);
const dd=Math.max(size.x,size.y,size.z)||1;cam.position.set(ctr.x+dd*1.7,ctr.y+dd*0.25,ctr.z+dd*1.9);controls.update();
rsize();window.addEventListener('resize',rsize);
function setPlane(t){const p=amax-t*(amax-amin);const q=[ctr.x,ctr.y,ctr.z];q[ax]=p;pl.position.set(q[0],q[1],q[2]);eg.position.set(q[0],q[1],q[2]);}
let i=0,playing=false,timer=null;
function show(k){i=((k%F.length)+F.length)%F.length;im.src=F[i];sl.value=i;lc.textContent='slice '+(i+1)+' / '+F.length;setPlane(F.length>1?i/(F.length-1):0);}
function play(){playing=!playing;pp.innerHTML=playing?'&#10074;&#10074; pause':'&#9654; play';if(playing)timer=setInterval(()=>show(i+1),130);else clearInterval(timer);}
document.getElementById('pv').onclick=()=>{if(playing)play();show(i-1);};
document.getElementById('nx').onclick=()=>{if(playing)play();show(i+1);};
pp.onclick=play;sl.oninput=()=>{if(playing)play();show(parseInt(sl.value));};
function loop(){requestAnimationFrame(loop);key.position.copy(cam.position);controls.update();ren.render(scene,cam);}
show(0);loop();
</script>"""
    return (tpl.replace("__URIS__", uris).replace("__VERTS__", mesh["verts_b64"])
            .replace("__FACES__", mesh["faces_b64"]).replace("__NORMALS__", mesh.get("normals_b64") or "")
            .replace("__H__", str(height)).replace("__BG__", bg)
            .replace("__CR__", str(color[0])).replace("__CG__", str(color[1])).replace("__CB__", str(color[2])))


if _active_module == "wholeairway":
    st.markdown("### Whole Airway — how the real airway is built")
    st.caption("The complete airway tree — trachea → carina → main bronchi → lobar branches — from real "
               "0.6 mm chest CT. This is the whole-airway context the endoscopy tab (local mucosal "
               "surfaces) can't give: it shows where any scope view actually sits in the airway.")

    st.markdown("#### 1 · Patient airway (CMH 16-V1) — clinical CT segmentation, de-identified")
    _rot = _load_airway_rot()
    if not _rot:
        st.info("Rotation frames not found (mmkg_cache_4d/cmh_airway/peep*/rot_*.jpg).")
    else:
        _pe = st.radio("PEEP airway pressure (cmH₂O) — the airway changes with pressure",
                       [p for p in ("5", "7", "8") if p in _rot], horizontal=True,
                       format_func=lambda p: "PEEP " + p, key="airway_peep")
        components.html(_airway_360_html(_rot[_pe]), height=490, scrolling=False)
        st.caption("Real **Vitrea VR** airway cast from the 0.6 mm CT (CT THORAX W/O CONTRAST · "
                   "AIRWAY 0.6 ST AXIAL · PEEP " + _pe + ") — " + str(len(_rot[_pe])) + " rotation views, "
                   "de-identified. Drag to rotate. This is the patient's **actual** airway anatomy "
                   "(a clinical segmentation, not something we reconstructed).")
        st.warning("Real clinical CT airway cast (hospital Vitrea segmentation), de-identified — the "
                   "patient's own anatomy. **Different subject** from the endoscopy cohort. PEEP 5/7/8 "
                   "are three airway-pressure states of the same child (dynamic airway).")

    st.markdown("#### 2 · Build the airway from its slices — axial CT ↔ 3D (per PEEP)")
    st.caption("For each **2D axial CT slice** (left, playing head→toe) the blue plane on the **3D airway "
               "cast** (right) marks where that slice sits — so you watch the whole airway assemble from its "
               "cross-sections. The **PEEP** switch is the real 4th axis: change the airway pressure and the 3D "
               "shape changes. Honest note: the sweep axis is *slice position* (space), **not time** — a true "
               "breathing-cycle 4D would need a time-resolved 4D-CT.")
    _s4 = _load_cmh_slice4d(); _cast4 = _load_cmh_cast()
    if not _s4 or not _cast4:
        st.info("Slice↔3D cache pending — run `python ingest_cmh_slice4d.py` (de-identified axial slices); "
                "needs `mmkg_cache_4d/cmh3d_airway/series.json` for the cast.")
    else:
        _peeps4 = [p for p in ("5", "7", "8") if p in _s4 and p in _cast4]
        _pe4 = st.radio("PEEP airway pressure (cmH₂O) — the real 4th axis", _peeps4, horizontal=True,
                        format_func=lambda p: "PEEP " + p, key="slice4d_peep")
        components.html(_slice4d_html(_s4[_pe4], _cast4[_pe4], height=520), height=620, scrolling=False)
        st.caption("Left: **real de-identified axial CT** (0.6 mm, PHI cropped off). Right: our **airway cast** "
                   "reconstructed from that stack (trachea resolves; fine bronchi don't in 8-bit video). Blue "
                   "plane ≈ the current slice's level along the airway. **Up-to-scale, research, not clinical.**")
        st.warning("Axial CT frames are **de-identified** — patient name / MRN / DOB / accession cropped off. "
                   "The sweep is **slice position (space), not time** (honest labeling). Real CT segmentation, "
                   "no generative infill.")

    st.markdown("#### 3 · Reference bronchial-tree anatomy — interactive 3D")
    _ref = _load_airway_ref()
    if not _ref:
        st.info("Reference airway mesh pending — being segmented from a public chest CT "
                "(TotalSegmentator) and will render here as a rotatable/zoomable bronchial tree.")
    else:
        _rm = _ref["mesh"]["1"]
        _rmesh = {"1": {
            "verts":   np.frombuffer(base64.b64decode(_rm["verts_b64"]), np.float32).reshape(-1, 3),
            "faces":   np.frombuffer(base64.b64decode(_rm["faces_b64"]), np.int32).reshape(-1, 3),
            "normals": np.frombuffer(base64.b64decode(_rm["normals_b64"]), np.float32).reshape(-1, 3),
            "n_verts": _rm["n_verts"], "n_faces": _rm["n_faces"]}}
        components.html(build_threejs_viewer(_rmesh, {"1": _ref["label_config"]["1"]}, {"1": 1.0}, height=520),
                        height=540, scrolling=False)
        st.caption(_ref.get("caption", ""))
        st.warning("Reference anatomy segmented from a **public** chest CT (TotalSegmentator airway model) — "
                   "how a normal bronchial tree branches. **Not this patient**; anatomical reference only.")


# ============================================================================
# MODULE 6: 4D — Temporal 3D (array of 3D volumes scrubbed over time)
# ============================================================================
# 4D = a time-series of 3D segmentations. Like the 2D slice slider drags through
# slices of one volume, this drags through TIME across a stack of 3D meshes.
# Until real 4D data (CINE / longitudinal series) arrives, we synthesize a
# placeholder time-series from a ground-truth case by evolving the tumor over T
# frames (the organ stays as a static anchor). Real frames drop straight into
# build_4d_viewer_html(frames=...).
if _active_module == "4d":
    st.markdown("""
    <div class="platform-header">
        <div>
            <h1>4D: Temporal 3D Viewer</h1>
            <p>A time-series of 3D segmentations — scrub or play through time the way the slice
               slider scrubs through 2D slices. Each timepoint is a full 3D mesh frame.</p>
        </div>
        <div class="platform-badge">4D · 3D-over-time</div>
    </div>
    """, unsafe_allow_html=True)

    _src = st.radio("Data source",
                    ["Synthetic placeholder (mesh scaling)",
                     "Ingested 4D series",
                     "4D-Lung (respiratory CT)",
                     "4D Airway (segmented)",
                     "Airway 3D (CMH PEEP)",
                     "Dynamic airway (PEEP)",
                     "Compare: VR ↔ 3D (PEEP)"],
                    horizontal=True, key="f4_src")
    _4d_index = os.path.join(BASE_DIR, "mmkg_cache_4d", "index.json")

    # ---------- Compare: workstation VR scrub vs reconstructed 3D mesh, per PEEP ----------
    # One play/slider drives BOTH: the index advances the VR rotation frame AND spins the
    # airway3d mesh by the matching angle, so the two turn together for side-by-side compare.
    if _src == "Compare: VR ↔ 3D (PEEP)":
        _vr_p = os.path.join(BASE_DIR, "mmkg_cache_4d", "cmh_airway", "meta.json")
        _m3_p = os.path.join(BASE_DIR, "mmkg_cache_4d", "cmh3d_airway", "series.json")
        if not (os.path.exists(_vr_p) and os.path.exists(_m3_p)):
            st.info("Needs both caches: `python ingest_cmh_airway.py` (VR scrub) and "
                    "`python -m airway3d.build cmh3d` (3D mesh).")
            st.stop()
        with open(_vr_p) as _f:
            _vr = json.load(_f)
        with open(_m3_p) as _f:
            _m3 = json.load(_f)
        st.caption(
            "**Same case, two reconstructions, one play button.** LEFT = the workstation's "
            "VR-rendered airway (pre-rendered rotation). RIGHT = the `airway3d` **trachea cast** "
            "reconstructed from the de-identified axial cine (trachea only — the bronchi aren't "
            "resolved in the 8-bit video), spun in lockstep. Pick a pressure and press Play to "
            "compare the two. (Mesh is geometry only — measured calibers live in *Dynamic airway (PEEP)*.)")
        _peeps = _vr["peeps"]
        _by_peep = {fr["label"]: fr for fr in _m3["frames"]}     # "PEEP 5" -> reconstructed mesh frame
        _lc = _m3.get("label_config", {})
        _labels = [f"PEEP {p['peep']} cm H₂O" for p in _peeps]
        _ca, _cb = st.columns([3, 1])
        with _ca:
            _sel = st.radio("Applied airway pressure", _labels, horizontal=True, key="cmp_peep")
        with _cb:
            _cfps = st.slider("Play FPS", 1, 12, 6, key="cmp_fps")
        _pe = _peeps[_labels.index(_sel)]
        _fr3 = _by_peep.get(f"PEEP {_pe['peep']}")
        if _fr3 is None:
            st.warning(f"No reconstructed mesh for PEEP {_pe['peep']} — run `python -m airway3d.build cmh3d`.")
            st.stop()

        def _orient_cmh3d(a):
            o = a.copy(); o[:, 0] = a[:, 2]; o[:, 1] = -a[:, 0]; o[:, 2] = -a[:, 1]
            return o

        def _mesh_md(fr):
            md = []
            for lid, m in fr["meshes"].items():
                v = _orient_cmh3d(np.frombuffer(base64.b64decode(m["verts_b64"]), np.float32).reshape(-1, 3))
                f = np.frombuffer(base64.b64decode(m["faces_b64"]), np.int32).reshape(-1, 3)
                _nb = m.get("normals_b64")
                nrm = _orient_cmh3d(np.frombuffer(base64.b64decode(_nb), np.float32).reshape(-1, 3)) if _nb else None
                cfg = _lc.get(lid, {})
                md.append({
                    "id": int(lid), "name": cfg.get("name", f"L{lid}"),
                    "color": cfg.get("rgb", [200, 120, 60]), "opacity": 0.97 if int(lid) == 1 else 0.22,
                    "vertices": base64.b64encode(np.ascontiguousarray(v, np.float32).tobytes()).decode(),
                    "faces": base64.b64encode(np.ascontiguousarray(f, np.int32).tobytes()).decode(),
                    "normals": base64.b64encode(np.ascontiguousarray(nrm, np.float32).tobytes()).decode() if nrm is not None else None,
                    "n_verts": int(m["n_verts"]), "n_faces": int(m["n_faces"]),
                })
            return md

        components.html(
            build_airway_compare_html(_pe["frames_b64"], _mesh_md(_fr3),
                                      peep_label=f"PEEP {_pe['peep']}", height=480, fps=_cfps),
            height=512, scrolling=False)
        st.caption("Drag the **right** pane to orbit the mesh freely; the left is the fixed VR rotation. "
                   "The blue cast is the reconstructed **trachea** — note where it narrows / collapses with pressure.")
        st.stop()

    # ---------- Reconstructed 3D airway: pick a PEEP case (3 cases) ----------
    if _src == "Airway 3D (CMH PEEP)":
        _p = os.path.join(BASE_DIR, "mmkg_cache_4d", "cmh3d_airway", "series.json")
        if not os.path.exists(_p):
            st.info("Run `python -m airway3d.build cmh3d` to reconstruct the CMH airway from the axial cine.")
            st.stop()
        with open(_p) as _f:
            _s = json.load(_f)
        _frs = _s["frames"]
        _lc = _s.get("label_config", {})
        _lmap = {lid: {"name": c.get("name", lid), "rgb": c.get("rgb", [200, 120, 60]), "show": True}
                 for lid, c in _lc.items()}
        _opac = {lid: (0.97 if int(lid) == 1 else 0.22) for lid in _lc}
        st.caption(
            "**Reconstructed 3D trachea — 3 pressure cases (PEEP 5 / 7 / 8).** The **trachea / central "
            "airway** tracked from each PEEP's de-identified axial cine and meshed by `airway3d` as a "
            "smooth tube. ⓘ This 8-bit lung-windowed cine resolves the **trachea only** — the mainstem "
            "bronchi below the carina aren't recoverable from it, so this is a trachea *cast*, not a full "
            "tree. (The branching airway trees are the *4D Airway (segmented)* 4D-Lung cases.) Pick a case "
            "to orbit, or play across pressure to watch it narrow. Geometry only — no HU/scale; measured "
            "calibers are in *Dynamic airway (PEEP)*.")
        _labels = [fr["label"] for fr in _frs]                  # PEEP 5 / PEEP 7 / PEEP 8
        _c1, _c2, _c3 = st.columns([2, 2, 1])
        with _c1:
            _selL = st.radio("Case (applied pressure)", _labels, horizontal=True, key="c3_case")
        with _c2:
            _playall = st.checkbox("▶ Play across PEEP", value=False, key="c3_playall",
                                   help="Scrub all three pressures in one loop instead of a single case.")
        with _c3:
            _ifps = st.slider("FPS", 1, 10, 2, key="c3_fps")

        def _orient_cmh3d(a):
            o = a.copy(); o[:, 0] = a[:, 2]; o[:, 1] = -a[:, 0]; o[:, 2] = -a[:, 1]
            return o

        def _dec3(m):
            _nb = m.get("normals_b64")
            return {"verts": _orient_cmh3d(np.frombuffer(base64.b64decode(m["verts_b64"]), np.float32).reshape(-1, 3)),
                    "faces": np.frombuffer(base64.b64decode(m["faces_b64"]), np.int32).reshape(-1, 3),
                    "normals": _orient_cmh3d(np.frombuffer(base64.b64decode(_nb), np.float32).reshape(-1, 3)) if _nb else None,
                    "n_verts": m["n_verts"], "n_faces": m["n_faces"]}

        _anat_views = [
            {"name": "Anterior", "dir": [0, 0, 1], "up": [0, 1, 0]},
            {"name": "Posterior", "dir": [0, 0, -1], "up": [0, 1, 0]},
            {"name": "Left", "dir": [1, 0, 0], "up": [0, 1, 0]},
            {"name": "Right", "dir": [-1, 0, 0], "up": [0, 1, 0]},
            {"name": "Superior", "dir": [0, 1, 0], "up": [0, 0, 1]},
            {"name": "Inferior", "dir": [0, -1, 0], "up": [0, 0, -1]},
        ]
        if _playall:
            _f3 = [{lid: _dec3(m) for lid, m in fr["meshes"].items()} for fr in _frs]
            _flabels = _labels
        else:
            _fr = _frs[_labels.index(_selL)]
            _f3 = [{lid: _dec3(m) for lid, m in _fr["meshes"].items()}]
            _flabels = [_selL]
        components.html(
            build_4d_viewer_html({}, _f3, _lmap, _opac, frame_labels=_flabels,
                                 height=560, fps=_ifps, views=_anat_views),
            height=585, scrolling=False)
        st.caption("Views **A/P/L/R/Superior/Inferior** (top-left); drag to orbit. The blue cast is the "
                   "**trachea / central airway** lumen reconstructed from the cine.")
        st.stop()

    # ---------- Dynamic airway CT at graded PEEP (de-identified) ----------
    # A different flavour of "4D": the time/anchor axis is APPLIED AIRWAY PRESSURE
    # (PEEP 5/7/8), and each frame is a pre-rendered 3D airway VR rotation (not a
    # mesh). Source images carried burned-in PHI; only the sanitized, centre-cropped
    # cache (mmkg_cache_4d/cmh_airway, built by ingest_cmh_airway.py) is read here.
    if _src == "Dynamic airway (PEEP)":
        _cmh_p = os.path.join(BASE_DIR, "mmkg_cache_4d", "cmh_airway", "meta.json")
        if not os.path.exists(_cmh_p):
            st.info("No de-identified airway cache yet — run `python ingest_cmh_airway.py` "
                    "to crop the PHI and build `mmkg_cache_4d/cmh_airway/`.")
            st.stop()
        with open(_cmh_p) as _f:
            _cmh = json.load(_f)
        st.caption(
            "**Dynamic 4D airway CT — de-identified.** Pediatric low-dose dynamic chest CT "
            "(evaluation for tracheo-/bronchomalacia). The dynamic axis here is **applied "
            "airway pressure (PEEP 5/7/8 cm H₂O)**, not breathing phase. Each frame is a "
            "rotation of the segmented 3D airway tree; all patient identifiers were removed "
            "by centre-cropping (only R/L orientation markers remain)."
        )
        _peeps = _cmh["peeps"]
        _pe_labels = [f"PEEP {p['peep']} cm H₂O" for p in _peeps]
        _ca, _cb = st.columns([3, 1])
        with _ca:
            _sel = st.radio("Applied airway pressure", _pe_labels, horizontal=True, key="cmh_peep")
        with _cb:
            _cfps = st.slider("Play FPS", 1, 12, 6, key="cmh_fps")
        _pe = _peeps[_pe_labels.index(_sel)]

        _lcol, _rcol = st.columns([3, 2])
        with _lcol:
            components.html(build_airway_scrub_html(_pe["frames_b64"], height=430, fps=_cfps),
                            height=520, scrolling=False)
            st.caption("Scrub or press **Play** to rotate the segmented 3D airway. "
                       "**R / L** = radiological orientation (right/left).")
        with _rcol:
            st.markdown(f"**Airway caliber at {_sel}**")
            _seg_order = ["Trachea", "Right mainstem", "Left mainstem"]
            _ms = _pe["measurements"]
            _rows = ""
            for _seg in _seg_order:
                _d = _ms.get(_seg, {})
                _hl = "background:#3f1d1d;" if _seg == "Left mainstem" else ""
                _rows += (
                    f"<tr style='{_hl}'><td style='padding:4px 8px;'>{_seg}</td>"
                    f"<td style='padding:4px 8px;text-align:right;'>{_d.get('max')}</td>"
                    f"<td style='padding:4px 8px;text-align:right;'>{_d.get('min')}</td>"
                    f"<td style='padding:4px 8px;text-align:right;font-weight:700;'>{_d.get('change_pct')}%</td></tr>"
                )
            st.markdown(
                "<table style='border-collapse:collapse;font-size:13px;color:#e5e7eb;width:100%;'>"
                "<tr style='color:#9ca3af;border-bottom:1px solid #374151;'>"
                "<th style='padding:4px 8px;text-align:left;'>Segment</th>"
                "<th style='padding:4px 8px;text-align:right;'>Max</th>"
                "<th style='padding:4px 8px;text-align:right;'>Min</th>"
                "<th style='padding:4px 8px;text-align:right;'>Change</th></tr>"
                f"{_rows}</table>"
                "<div style='color:#9ca3af;font-size:11px;margin-top:6px;'>"
                "Cross-sectional area (sq.cm). Change = (max−min)/max — higher = more "
                "dynamic collapse. The <b>left mainstem</b> (highlighted) is the most collapsible.</div>",
                unsafe_allow_html=True,
            )

        # Collapsibility across the full pressure series — the "4D" story in one view.
        st.markdown("**Collapsibility across PEEP** — caliber change % at each pressure")
        _segs = ["Trachea", "Right mainstem", "Left mainstem"]
        _hdr = "".join(f"<th style='padding:4px 10px;text-align:right;'>PEEP {p['peep']}</th>" for p in _peeps)
        _body = ""
        for _seg in _segs:
            _cells = "".join(
                f"<td style='padding:4px 10px;text-align:right;'>{p['measurements'].get(_seg,{}).get('change_pct')}%</td>"
                for p in _peeps)
            _body += (f"<tr><td style='padding:4px 10px;text-align:left;'>{_seg}</td>{_cells}</tr>")
        st.markdown(
            "<table style='border-collapse:collapse;font-size:13px;color:#e5e7eb;'>"
            f"<tr style='color:#9ca3af;border-bottom:1px solid #374151;'>"
            f"<th style='padding:4px 10px;text-align:left;'>Segment</th>{_hdr}</tr>"
            f"{_body}</table>",
            unsafe_allow_html=True,
        )
        st.stop()

    if _src in ("Ingested 4D series", "4D-Lung (respiratory CT)", "4D Airway (segmented)",
                "Airway 3D (CMH PEEP)"):
        _is_lung = _src == "4D-Lung (respiratory CT)"
        _is_airway = _src == "4D Airway (segmented)"
        _is_cmh3d = _src == "Airway 3D (CMH PEEP)"

        def _f4_dec(m):
            return {
                "verts": np.frombuffer(base64.b64decode(m["verts_b64"]), dtype=np.float32).reshape(-1, 3),
                "faces": np.frombuffer(base64.b64decode(m["faces_b64"]), dtype=np.int32).reshape(-1, 3),
                "normals": np.frombuffer(base64.b64decode(m["normals_b64"]), dtype=np.float32).reshape(-1, 3),
                "n_verts": m["n_verts"], "n_faces": m["n_faces"],
            }

        def _render_4d_series(_sel, _ifps):
            with open(os.path.join(BASE_DIR, "mmkg_cache_4d", _sel, "series.json")) as _f:
                _series = json.load(_f)
            _lc = _series.get("label_config", {})
            _lmap = {lid: {"name": cfg.get("name", lid), "rgb": cfg.get("rgb", [200, 120, 60]), "show": True}
                     for lid, cfg in _lc.items()}
            # Lungs render SOLID: translucent double-sided surfaces show their own
            # triangulation through themselves and re-sort on every orbit, which looks
            # like a shimmering/inconsistent grid. Opaque (>=0.95) turns on depthWrite
            # and kills that. Organ/tumor pairs keep the organ faint to see the tumor.
            _dsk = _series.get("dataset")
            if _dsk == "lung":
                _opac = {lid: 1.0 for lid in _lc}
            elif _dsk in ("airway", "cmh3d"):
                _opac = {lid: (0.97 if int(lid) == 1 else 0.22) for lid in _lc}  # lumen solid, wall see-through
            else:
                _opac = {lid: (0.3 if int(lid) == 1 else 0.9) for lid in _lc}
            _fr = _series["frames"]
            st.caption(f"**{_sel}** · {_series.get('dataset')} · {len(_fr)} timepoints"
                       + (" · with CT" if _series.get("has_ct") else " · labels only"))
            # Render only the selected view. st.tabs renders BOTH bodies every rerun,
            # which would ship the meshes (~4MB) AND the slice volumes (~13MB) over the
            # tunnel each time; a radio ships only the chosen view (3D default = light).
            _has_slices = _series.get("has_ct") and all("volume" in fr for fr in _fr)
            _views = ["3D over time"] + (["Slices over time"] if _has_slices else [])
            _view = st.radio("View", _views, horizontal=True, key="f4_view",
                             help="Rendered on demand — the slice view ships a larger payload, "
                                  "so it loads only while selected.")
            if _view == "3D over time":
                _is_lungds = _series.get("dataset") == "lung"
                _is_airwayds = _series.get("dataset") == "airway"
                _is_cmh3dds = _series.get("dataset") == "cmh3d"

                def _orient(a):
                    # lung mesh coords are (Superior, Posterior, Left); rotate into world
                    # X=Left, Y=Superior(up), Z=Anterior so the anatomical view presets and
                    # an upright, side-by-side coronal default are correct.
                    out = a.copy(); out[:, 0] = a[:, 2]; out[:, 1] = a[:, 0]; out[:, 2] = -a[:, 1]
                    return out

                def _orient_airway(a):
                    # airway meshes are canonical RAS (x=Right, y=Anterior, z=Superior); map into
                    # the SAME world frame as lungs: X=Left=-R, Y=Superior=S, Z=Anterior=A — so the
                    # trachea points up and the anatomical view presets line up.
                    out = a.copy(); out[:, 0] = -a[:, 0]; out[:, 1] = a[:, 2]; out[:, 2] = a[:, 1]
                    return out

                def _orient_cmh3d(a):
                    # cine-stacked axial volume: array axes (axis0=z apex->base, axis1=y ant->post,
                    # axis2=x R->L); extract_meshes coords = (axis0,axis1,axis2). Map into the world
                    # frame X=Left, Y=Superior, Z=Anterior:  X=Left=+x=a2, Y=Superior=-z=-a0,
                    # Z=Anterior=-y=-a1 — so the trachea stands upright and the view presets line up.
                    out = a.copy(); out[:, 0] = a[:, 2]; out[:, 1] = -a[:, 0]; out[:, 2] = -a[:, 1]
                    return out

                _tf = (_orient if _is_lungds else _orient_airway if _is_airwayds
                       else _orient_cmh3d if _is_cmh3dds else None)
                _frames3d = []
                for fr in _fr:
                    _fm = {}
                    for lid, m in fr["meshes"].items():
                        d = _f4_dec(m)
                        if _tf is not None:
                            d["verts"] = _tf(d["verts"]); d["normals"] = _tf(d["normals"])
                        _fm[lid] = d
                    _frames3d.append(_fm)
                _anat_views = [
                    {"name": "Anterior", "dir": [0, 0, 1], "up": [0, 1, 0]},
                    {"name": "Posterior", "dir": [0, 0, -1], "up": [0, 1, 0]},
                    {"name": "Left", "dir": [1, 0, 0], "up": [0, 1, 0]},
                    {"name": "Right", "dir": [-1, 0, 0], "up": [0, 1, 0]},
                    {"name": "Superior", "dir": [0, 1, 0], "up": [0, 0, 1]},
                    {"name": "Inferior", "dir": [0, -1, 0], "up": [0, 0, -1]},
                ] if (_is_lungds or _is_airwayds or _is_cmh3dds) else None
                components.html(
                    build_4d_viewer_html({}, _frames3d, _lmap, _opac,
                                         frame_labels=[fr.get("label", f"t={fr['t']}") for fr in _fr],
                                         height=560, fps=_ifps, views=_anat_views),
                    height=585, scrolling=False)
                if _is_lungds:
                    st.caption("Views: **Anterior/Posterior/Left/Right/Superior/Inferior** (top-left). "
                               "Right lung (blue) on your left = radiological convention. Drag to orbit freely.")
                elif _is_airwayds:
                    st.caption("Views: **A/P/L/R/Superior/Inferior** (top-left). **Lumen** (blue, solid) = the "
                               "air passage; **wall** (tan, translucent) wraps it — click *Airway wall* in the "
                               "legend to hide it and see inside. Scrub/play to watch the airway across the breathing cycle.")
                elif _is_cmh3dds:
                    st.caption("Views: **A/P/L/R/Superior/Inferior** (top-left). Reconstructed from the "
                               "de-identified axial **cine** (no DICOM); the dynamic axis is **applied pressure "
                               "(PEEP 5→8)**. **Lumen** (blue) = central airway (trachea + mainstem); **wall** "
                               "(tan, translucent) is a derived shell. Scrub PEEP to watch caliber change. "
                               "Geometry only — 8-bit video has no HU/scale, so true calibers stay the report values "
                               "(see *Dynamic airway (PEEP)*).")
            else:
                components.html(
                    build_4d_slice_viewer_html([fr["volume"] for fr in _fr], _lmap,
                                               height=430, fps=_ifps),
                    height=455, scrolling=False)

        if not os.path.exists(_4d_index):
            _hint = ("`python ingest_4d_lung.py --patients 5` (segments lungs per breathing phase)."
                     if _is_lung else
                     "`python ingest_4d.py --seg <dir> --ct <dir> --name <id> --dataset pancreas` "
                     "(see ingest_4d.py). Demo: run `python make_sample_4d.py` then that command.")
            st.info("No ingested 4D series yet. Build one with " + _hint)
        else:
            _all = json.load(open(_4d_index)).get("series", [])
            if _is_lung:
                _slist = [s for s in _all if s.get("dataset") == "lung"]
            elif _is_airway:
                _slist = [s for s in _all if s.get("dataset") == "airway"]
            elif _is_cmh3d:
                _slist = [s for s in _all if s.get("dataset") == "cmh3d"]
            else:
                _slist = [s for s in _all if s.get("dataset") not in ("lung", "airway", "cmh3d")]
            if not _slist:
                st.info("Run `python -m airway3d.build cmh3d` to reconstruct the CMH airway from the axial cine."
                        if _is_cmh3d else
                        "Run `python ingest_4d_airway.py --patient 100` to build the airway object."
                        if _is_airway else
                        "Run `python ingest_4d_lung.py --patients 5` to build the cases."
                        if _is_lung else "index.json has no non-lung/airway series yet — run ingest_4d.py.")
            else:
                if _is_lung:
                    st.caption(
                        "**TCIA 4D-Lung** — respiratory-gated 4D-CT. The time axis is the **breathing "
                        "phase** (0–90% of the cycle); the lungs are auto-segmented per phase by HU "
                        "thresholding (no masks ship with this dataset). Scrub/play to watch the lungs "
                        "inflate and deflate. Right lung (blue) / Left lung (green)."
                    )
                elif _is_airway:
                    st.caption(
                        "**4D Airway object** — airway **lumen + wall** segmented per breathing phase by "
                        "**TotalSegmentator** (deep-learning nnU-Net; leak-free, unlike HU region-grow), meshed "
                        "and assembled over the cycle. Time axis = breathing phase; scrub/play to watch the "
                        "trachea + bronchi move. Large airways at the 4D-Lung 3 mm resolution — thin-slice CT "
                        "(e.g. the 0.6 mm CMH study) yields the full distal tree with no code change."
                    )
                elif _is_cmh3d:
                    st.caption(
                        "**Reconstructed 3D airway across PEEP** — the central airway (trachea + main bronchi) "
                        "tracked from each PEEP's de-identified axial **cine** (the CMH study ships no DICOM) and "
                        "meshed by `airway3d`. Dynamic axis = **applied pressure (PEEP 5→8)**. This is a real 3D "
                        "mesh, vs. the pre-rendered VR scrub in *Dynamic airway (PEEP)*. The video is 8-bit with "
                        "no DICOM geometry, so the shape is recoverable but absolute caliber is **not** — measured "
                        "cross-sectional areas live in the *Dynamic airway (PEEP)* tab."
                    )
                _lbl = {s["name"]: (f"{s.get('patient', s['name'])} · {s['n_frames']} phases"
                                    if (_is_lung or _is_airway) else
                                    f"{s.get('patient', 'CMH')} · {s['n_frames']} PEEP levels"
                                    if _is_cmh3d else s["name"]) for s in _slist}
                _cc1, _cc2 = st.columns([3, 1])
                with _cc1:
                    _sel = st.selectbox(
                        "Airway case" if _is_airway else "4D-Lung case" if _is_lung
                        else "CMH airway (PEEP)" if _is_cmh3d else "4D series",
                        [s["name"] for s in _slist],
                        format_func=lambda n: _lbl.get(n, n), key="f4_series")
                with _cc2:
                    _ifps = st.slider("Play FPS", 1, 10, 4, key="f4_ifps")
                _render_4d_series(_sel, _ifps)
        st.stop()

    # ---------- Synthetic placeholder (mesh scaling) ----------
    st.info(
        "**Placeholder data:** real 4D series (CINE / longitudinal scans) aren't here yet, so this "
        "synthesizes a temporal sequence from a **ground-truth** case — the organ is held fixed and the "
        "tumor is evolved over time. It demonstrates the 4D mechanism end-to-end; when you provide a real "
        "3D-over-time stack, it replaces the synthetic frames with no UI change.",
        icon="🧪",
    )

    import glob as _glob
    _gt_dirs = sorted(_glob.glob(os.path.join(BASE_DIR, "mmkg_cache", "pancreas_*"))) \
             + sorted(_glob.glob(os.path.join(BASE_DIR, "mmkg_cache", "LiTs-*")))
    _gt_ids = [os.path.basename(d) for d in _gt_dirs]

    if not _gt_ids:
        st.warning("No ground-truth caches found to use as placeholder frames.")
    else:
        c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
        with c1:
            _f4_ds = st.radio("Dataset", ["Pancreas", "LiTS"], horizontal=True, key="f4_ds")
            _prefix = "pancreas_" if _f4_ds == "Pancreas" else "LiTs-"
            _pool = [c for c in _gt_ids if c.startswith(_prefix)]
            _f4_case = st.selectbox("Base case (ground truth)", _pool, key="f4_case") if _pool else None
        with c2:
            _f4_T = st.slider("Time frames", 4, 16, 8, key="f4_T")
        with c3:
            _f4_mode = st.selectbox("Evolution", ["grow", "grow → shrink", "shrink"], key="f4_mode")
        with c4:
            _f4_fps = st.slider("Play FPS", 1, 10, 4, key="f4_fps")

        if _f4_case:
            _cdir = os.path.join(BASE_DIR, "mmkg_cache", _f4_case)
            _mp = os.path.join(_cdir, "metadata.json"); _xp = os.path.join(_cdir, "meshes.json")
            if not (os.path.exists(_mp) and os.path.exists(_xp)):
                st.error(f"Cache missing for {_f4_case}.")
            else:
                with open(_mp) as _f: _meta = json.load(_f)
                with open(_xp) as _f: _mraw = json.load(_f)
                _lc = _meta.get("label_config", {})
                _lmap = {lid: {"name": cfg.get("name", lid), "rgb": cfg.get("rgb", [200, 120, 60])}
                         for lid, cfg in _lc.items()}
                _opac = {"1": 0.3, "2": 0.95}

                def _f4_dec(m):
                    return {
                        "verts": np.frombuffer(base64.b64decode(m["verts_b64"]), dtype=np.float32).reshape(-1, 3),
                        "faces": np.frombuffer(base64.b64decode(m["faces_b64"]), dtype=np.int32).reshape(-1, 3),
                        "normals": np.frombuffer(base64.b64decode(m["normals_b64"]), dtype=np.float32).reshape(-1, 3),
                        "n_verts": m["n_verts"], "n_faces": m["n_faces"],
                    }

                if "2" not in _mraw:
                    st.warning(f"{_f4_case} has no tumor mesh to evolve — pick another case.")
                else:
                    _static = {"1": _f4_dec(_mraw["1"])} if "1" in _mraw else {}
                    _tumor = _f4_dec(_mraw["2"])
                    _ccent = _tumor["verts"].mean(axis=0)

                    def _scale_at(t):
                        u = t / (_f4_T - 1) if _f4_T > 1 else 0.0
                        if _f4_mode == "grow":
                            return 0.5 + 1.0 * u                 # 0.5x -> 1.5x
                        if _f4_mode == "shrink":
                            return 1.5 - 1.0 * u                 # 1.5x -> 0.5x
                        return 0.6 + 0.7 * float(np.sin(np.pi * u))  # grow -> shrink

                    _frames, _labels = [], []
                    for t in range(_f4_T):
                        s = _scale_at(t)
                        v = (_ccent + (_tumor["verts"] - _ccent) * s).astype(np.float32)
                        _frames.append({"2": {**_tumor, "verts": v}})
                        _labels.append(f"t={t}  (×{s:.2f})")

                    _gt_tvol = _meta.get("stats", {}).get("2", {}).get("volume_cm3", 0)
                    st.caption(
                        f"Base tumor {_gt_tvol} cm³ · {_f4_T} frames · synthetic scale "
                        f"{_scale_at(0):.2f}→{_scale_at(_f4_T-1):.2f} of the GT tumor "
                        f"({_f4_ds}, organ held static). Drag the slider or press Play."
                    )
                    components.html(
                        build_4d_viewer_html(_static, _frames, _lmap, _opac,
                                             frame_labels=_labels, height=560, fps=_f4_fps),
                        height=585, scrolling=False,
                    )
                    st.caption(
                        "▶ This is the 4D mechanism: each slider position swaps in a complete 3D frame. "
                        "Real input = an ordered list of 3D segmentation volumes (one per timepoint); we mesh "
                        "each and pass them as `frames` — identical viewer, real motion."
                    )


# ============================================================================
# FOOTER
# ============================================================================
st.markdown("""
<div class="disclaimer">
    <b>Disclaimer:</b> Research purposes only. Clinical decisions require validation by qualified professionals.
    PDAC notes from de-identified UCSF oncology records. CT data from Medical Segmentation Decathlon Task07.<br>
    <b>Platform:</b> PDAC Multi-Modal KG v1.0 | MICCAI Research | Streamlit + Plotly + vis.js + PyVista/VTK
</div>""", unsafe_allow_html=True)
