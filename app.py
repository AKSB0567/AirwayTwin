"""
Pancreas CT - Clinical 3D Visualization Platform
VTK mesh extraction + Three.js rendering with camera-following headlight.
"""
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import numpy as np
import nibabel as nib
import pyvista as pv
import tempfile
import os
import json
import base64

st.set_page_config(
    page_title="Pancreas CT - Clinical 3D Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# LABEL DEFINITIONS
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
    },
}

# ============================================================================
# CLEAN PROFESSIONAL CSS (light theme, not black)
# ============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="st-"] { font-family: 'Inter', sans-serif; }

/* Hide Streamlit chrome */
#MainMenu, footer, .stDeployButton { display: none !important; }

/* Header */
.platform-header {
    background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
    color: white; padding: 18px 28px; border-radius: 10px;
    margin-bottom: 16px; display: flex; align-items: center; justify-content: space-between;
}
.platform-header h1 { color: white !important; font-size: 1.35em; margin: 0; font-weight: 600; }
.platform-header p { color: #b0c4de; margin: 3px 0 0 0; font-size: 0.8em; }
.platform-badge {
    background: rgba(255,255,255,0.15); color: white; border: 1px solid rgba(255,255,255,0.3);
    padding: 4px 12px; border-radius: 20px; font-size: 0.72em; font-weight: 600;
    letter-spacing: 0.05em; text-transform: uppercase;
}

/* Case info bar */
.case-bar {
    background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 8px;
    padding: 10px 20px; margin-bottom: 14px; display: flex; gap: 28px; font-size: 0.83em;
}
.case-bar .cb-label { color: #64748b; font-weight: 500; }
.case-bar .cb-value { color: #1e293b; font-weight: 600; font-family: 'SF Mono', 'Fira Code', monospace; font-size: 0.95em; }

/* Legend panel */
.legend-panel {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 14px; margin: 6px 0;
}
.legend-row {
    display: flex; align-items: flex-start; gap: 10px; padding: 8px 0;
    border-bottom: 1px solid #f1f5f9;
}
.legend-row:last-child { border-bottom: none; }
.legend-dot { width: 14px; height: 14px; border-radius: 3px; flex-shrink: 0; margin-top: 2px; }
.legend-name { color: #1e293b; font-weight: 600; font-size: 0.88em; }
.legend-desc { color: #64748b; font-size: 0.76em; line-height: 1.4; margin-top: 2px; }
.tumor-badge {
    display: inline-block; background: #fee2e2; color: #dc2626;
    border: 1px solid #fca5a5; padding: 1px 8px; border-radius: 10px;
    font-size: 0.68em; font-weight: 700; margin-left: 6px; vertical-align: middle;
}

/* Stat cards */
.stat-row { display: flex; gap: 10px; margin: 10px 0; flex-wrap: wrap; }
.stat-card {
    background: white; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 14px; flex: 1; text-align: center; min-width: 120px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.stat-card .number {
    color: #1e40af; font-size: 1.6em; font-weight: 700;
    font-family: 'SF Mono', 'Fira Code', monospace; line-height: 1.2;
}
.stat-card .unit { color: #64748b; font-size: 0.75em; margin-top: 3px; }

/* Clinical alert */
.clinical-alert {
    background: #fef2f2; border: 1px solid #fecaca; border-left: 3px solid #dc2626;
    border-radius: 8px; padding: 16px 20px; margin: 14px 0;
}
.clinical-alert h4 { color: #dc2626 !important; margin: 0 0 8px 0; font-size: 0.92em; }
.clinical-alert p { color: #1e293b; font-size: 0.84em; line-height: 1.5; margin: 0; }
.clinical-alert .disclaimer {
    color: #94a3b8; font-size: 0.76em; margin-top: 10px;
    padding-top: 10px; border-top: 1px solid #fecaca;
}

/* Info box */
.info-box {
    background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 10px;
    padding: 18px; margin: 10px 0;
}
.info-box h4 { color: #0369a1 !important; margin: 0 0 8px 0; }
.info-box p { color: #1e293b; font-size: 0.86em; line-height: 1.5; margin: 0; }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# CORE FUNCTIONS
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


def build_threejs_viewer(meshes, label_map, opacity_map, bg_color="1a2332", height=650):
    """Three.js viewer with camera-following headlight (like 3D Slicer)."""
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
        <button onclick="sv('A')">Anterior</button>
        <button onclick="sv('P')">Posterior</button>
        <button onclick="sv('L')">Left</button>
        <button onclick="sv('R')">Right</button>
        <button onclick="sv('S')">Superior</button>
        <button onclick="sv('I')">Inferior</button>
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


def prepare_volume_data(ct_data, label_data):
    """Downsample and window CT + labels for client-side slice rendering.
    Returns base64-encoded uint8 arrays + dimensions.
    """
    from scipy.ndimage import zoom as scipy_zoom
    # Downsample to max 256 in XY for manageable size
    max_xy = max(ct_data.shape[0], ct_data.shape[1])
    if max_xy > 256:
        factor = 256 / max_xy
        ct_ds = scipy_zoom(ct_data, (factor, factor, 1.0), order=1)
        lb_ds = scipy_zoom(label_data.astype(np.float32), (factor, factor, 1.0), order=0).astype(np.int16)
    else:
        ct_ds = ct_data
        lb_ds = label_data

    # Window CT to abdomen (W:400, L:50)
    ct_win = np.clip((ct_ds - (-150)) / 400 * 255, 0, 255).astype(np.uint8)
    lb_uint8 = lb_ds.astype(np.uint8)

    # Encode as base64
    ct_b64 = base64.b64encode(ct_win.tobytes(order='C')).decode('ascii')
    lb_b64 = base64.b64encode(lb_uint8.tobytes(order='C')).decode('ascii')

    return {
        "ct_b64": ct_b64, "lb_b64": lb_b64,
        "sx": ct_win.shape[0], "sy": ct_win.shape[1], "sz": ct_win.shape[2],
    }


def build_slice_viewer_html(vol_data, label_map, height=420):
    """Fully client-side slice viewer like 3D Slicer.
    3 equal panels with slider bars, mouse wheel, segmentation overlay.
    """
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

    // C-order: shape (SX, SY, SZ) => index = x*SY*SZ + y*SZ + z
    // last axis (z) changes fastest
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

    // Axial: fix z, show XY plane (rows=Y, cols=X)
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

    // Coronal: fix y, show XZ plane (rows=Z flipped, cols=X)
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

    // Sagittal: fix x, show YZ plane (rows=Z flipped, cols=Y)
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

    // Initial render
    rA(Math.floor(SZ/2));
    rC(Math.floor(SY/2));
    rS(Math.floor(SX/2));

    // Slider input events
    sl[0].addEventListener('input', e => rA(+e.target.value));
    sl[1].addEventListener('input', e => rC(+e.target.value));
    sl[2].addEventListener('input', e => rS(+e.target.value));

    // Mouse wheel on each panel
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
# HEADER
# ============================================================================
st.markdown("""
<div class="platform-header">
    <div class="title-section">
        <h1>Pancreas CT - Clinical 3D Visualization</h1>
        <p>Segmentation analysis &middot; Volumetric measurements &middot; 3D surface reconstruction</p>
    </div>
    <div class="platform-badge">Research Platform</div>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("#### Data Source")
    dataset_path = st.text_input("Dataset path",
        value=os.path.join(os.path.dirname(os.path.abspath(__file__)), "Task07_Pancreas"))
    images_dir = os.path.join(dataset_path, "imagesTr")
    labels_dir = os.path.join(dataset_path, "labelsTr")

    can_load = os.path.isdir(images_dir) and os.path.isdir(labels_dir)
    if can_load:
        image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(".nii.gz")])
        selected_case = st.selectbox("Case", image_files,
            format_func=lambda x: x.replace(".nii.gz","").replace("pancreas_","Case "))
        load_ct = st.checkbox("Load CT volume (for slices)", value=True)
        if st.button("Load Case", type="primary"):
            lbl_path = os.path.join(labels_dir, selected_case)
            if os.path.exists(lbl_path):
                with open(lbl_path, "rb") as f:
                    st.session_state["lbl_bytes"] = f.read()
                if load_ct:
                    with open(os.path.join(images_dir, selected_case), "rb") as f:
                        st.session_state["ct_bytes"] = f.read()
                else:
                    st.session_state.pop("ct_bytes", None)
                st.session_state["case_name"] = selected_case
                # Clear cached tab data so everything recomputes
                for k in ["meshes", "stats", "slice_figs", "plotly_3d", "threejs_html"]:
                    st.session_state.pop(k, None)
                st.rerun()

    st.markdown("---")
    st.markdown("#### Or Upload Files")
    ct_up = st.file_uploader("CT Scan (.nii.gz)", type=["nii","gz"])
    lbl_up = st.file_uploader("Labels (.nii.gz)", type=["nii","gz"])
    if lbl_up:
        st.session_state["lbl_bytes"] = lbl_up.getvalue()
        st.session_state["case_name"] = lbl_up.name
        for k in ["meshes","stats","slice_figs","plotly_3d","threejs_html"]:
            st.session_state.pop(k, None)
    if ct_up:
        st.session_state["ct_bytes"] = ct_up.getvalue()

    st.markdown("---")
    st.markdown("#### Rendering")
    label_preset = st.selectbox("Label mapping", ["Auto-detect", "Task07 Pancreas", "FLARE Multi-organ"])
    smooth_iter = st.slider("Smoothing iterations", 0, 100, 50, 10)
    decimate_pct = st.slider("Mesh reduction %", 0, 90, 60, 10)


# ============================================================================
# CHECK DATA LOADED
# ============================================================================
if "lbl_bytes" not in st.session_state:
    st.markdown("""
    <div class="info-box">
        <h4>Getting Started</h4>
        <p>Select a case from the sidebar and click <b>Load Case</b>.<br><br>
        The platform generates: interactive 3D surface models, multi-planar slice views,
        volumetric measurements, and T-stage assessment.</p>
    </div>
    """, unsafe_allow_html=True)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cols = st.columns(3)
    for i, cd in enumerate(["Case-2","Case-5","Case-8"]):
        cp = os.path.join(base_dir, cd)
        if os.path.isdir(cp):
            imgs = sorted([f for f in os.listdir(cp) if f.endswith(".png")])
            if imgs:
                with cols[i]:
                    with open(os.path.join(cp, imgs[0]), "rb") as f:
                        st.image(f.read(), caption=cd, use_column_width=True)
    st.stop()

# ============================================================================
# LOAD & PRECOMPUTE EVERYTHING (all tabs data at once)
# ============================================================================
case_name = st.session_state.get("case_name", "unknown")

# Load NIfTI (cached)
lbl_data, lbl_voxel = load_nifti(st.session_state["lbl_bytes"], case_name)
lbl_data = np.round(lbl_data).astype(np.int16)
ct_data = None
if "ct_bytes" in st.session_state:
    ct_data, _ = load_nifti(st.session_state["ct_bytes"], case_name)

# Resolve label map
unique_labels = sorted(np.unique(lbl_data).astype(int).tolist())
max_label = max(unique_labels) if unique_labels else 0
if label_preset == "Auto-detect":
    active_map = LABEL_CONFIG["task07"] if max_label <= 2 else LABEL_CONFIG["flare"]
elif "Task07" in label_preset:
    active_map = LABEL_CONFIG["task07"]
else:
    active_map = LABEL_CONFIG["flare"]

generic_colors = [[233,30,99],[156,39,176],[103,58,183],[63,81,181],
    [33,150,243],[0,188,212],[0,150,136],[76,175,80],[139,195,74],[255,152,0]]
for lid in unique_labels:
    if lid not in active_map and lid != 0:
        ci = (lid-1) % len(generic_colors)
        rgb = generic_colors[ci]
        active_map[lid] = {"name": f"Structure {lid}", "rgb": rgb,
            "hex": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}", "description": ""}

# Sidebar structure toggles
with st.sidebar:
    st.markdown("---")
    st.markdown("#### Structures")
    selected_labels = []
    opacity_map = {}
    for lid in unique_labels:
        if lid == 0:
            continue
        cfg = active_map.get(lid)
        if cfg is None:
            continue
        c1, c2 = st.columns([3, 2])
        with c1:
            if st.checkbox(cfg["name"], value=True, key=f"v_{lid}"):
                selected_labels.append(lid)
        with c2:
            opacity_map[lid] = st.slider("", 0.1, 1.0, 0.85, 0.05, key=f"o_{lid}",
                                          label_visibility="collapsed")

# ── PRECOMPUTE ALL TAB DATA ──
with st.spinner("Computing 3D surfaces and measurements..."):
    # Stats
    stats = compute_label_stats(lbl_data, lbl_voxel, active_map)

    # Meshes
    meshes = extract_meshes_vtk(lbl_data, lbl_voxel, active_map, selected_labels,
                                smooth_iter=smooth_iter, decimate_ratio=decimate_pct/100.0)

    # Three.js HTML
    threejs_html = build_threejs_viewer(meshes, active_map, opacity_map) if meshes else None

    # Plotly 3D (grid view)
    plotly_3d_fig = build_plotly_3d(meshes, active_map, opacity_map) if meshes else None

    # Client-side slice viewer (all data pre-loaded, instant scrolling)
    slice_viewer_html = None
    if ct_data is not None:
        vol_data = prepare_volume_data(ct_data, lbl_data)
        slice_viewer_html = build_slice_viewer_html(vol_data, active_map, height=420)


# ============================================================================
# CASE INFO BAR
# ============================================================================
phys = [round(lbl_data.shape[i]*lbl_voxel[i], 1) for i in range(3)]
st.markdown(f"""
<div class="case-bar">
    <span><span class="cb-label">Case </span><span class="cb-value">{case_name.replace('.nii.gz','')}</span></span>
    <span><span class="cb-label">Matrix </span><span class="cb-value">{lbl_data.shape[0]}&times;{lbl_data.shape[1]}&times;{lbl_data.shape[2]}</span></span>
    <span><span class="cb-label">Voxel </span><span class="cb-value">{lbl_voxel[0]:.2f}&times;{lbl_voxel[1]:.2f}&times;{lbl_voxel[2]:.2f} mm</span></span>
    <span><span class="cb-label">FOV </span><span class="cb-value">{phys[0]}&times;{phys[1]}&times;{phys[2]} mm</span></span>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# TABS (all data already precomputed - no loading on tab switch)
# ============================================================================
tab_main, tab_3d, tab_grid, tab_report, tab_export = st.tabs([
    "3D Slicer View", "3D Model Only", "3D Grid View", "Clinical Report", "Export",
])

# ── TAB 1: 3D SLICER VIEW (3D + slices like the video) ───────────────────────
with tab_main:
    # 3D model on top
    if threejs_html:
        components.html(threejs_html, height=550, scrolling=False)
    else:
        st.warning("No meshes could be generated.")

    # Slice views below (all pre-loaded, scroll with mouse wheel)
    if slice_viewer_html:
        components.html(slice_viewer_html, height=440, scrolling=False)
    elif ct_data is None:
        st.info("Enable 'Load CT volume' in sidebar and reload to see slice views below the 3D model.")

    # Compact legend + measurements
    cols = st.columns(min(len(selected_labels), 2) or 1)
    for i, lid in enumerate(selected_labels):
        cfg = active_map.get(lid, {})
        rgb = cfg.get("rgb", [128,128,128])
        is_tumor = any(t in cfg.get("name","").lower() for t in ["tumor","cancer","lesion"])
        with cols[i % len(cols)]:
            st.markdown(f"""
            <div class="legend-panel">
                <div class="legend-row">
                    <div class="legend-dot" style="background:rgb({rgb[0]},{rgb[1]},{rgb[2]})"></div>
                    <div>
                        <div class="legend-name">{cfg.get('name','')}
                            {'<span class="tumor-badge">TUMOR</span>' if is_tumor else ''}</div>
                        <div class="legend-desc">{cfg.get('description','')}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    if stats:
        card_html = '<div class="stat-row">'
        for lid, s in stats.items():
            card_html += f'<div class="stat-card"><div class="number">{s["volume_cm3"]}</div><div class="unit">{s["name"]} Vol (cm3)</div></div>'
            card_html += f'<div class="stat-card"><div class="number">{s["max_diameter_mm"]}</div><div class="unit">{s["name"]} Max Dim (mm)</div></div>'
        card_html += '</div>'
        st.markdown(card_html, unsafe_allow_html=True)


# ── TAB 2: 3D MODEL ONLY ─────────────────────────────────────────────────────
with tab_3d:
    if threejs_html:
        components.html(threejs_html, height=700, scrolling=False)
    else:
        st.warning("No meshes could be generated.")


# ── TAB 3: PLOTLY 3D GRID ────────────────────────────────────────────────────
with tab_grid:
    if plotly_3d_fig:
        st.plotly_chart(plotly_3d_fig, use_container_width=True)
    else:
        st.warning("No meshes to display.")


# ── TAB 4: CLINICAL REPORT ───────────────────────────────────────────────────
with tab_report:
    # Build the entire clinical report as one HTML block and render via components.html
    # This bypasses Streamlit's markdown parser which was breaking the HTML
    report_html = ""
    for lid, s in stats.items():
        cfg = active_map.get(lid, {})
        rgb = cfg.get("rgb", [128,128,128])
        is_tumor = any(t in cfg.get("name","").lower() for t in ["tumor","cancer","lesion"])
        desc = cfg.get("description", "")
        voxels_fmt = f"{s['voxels']:,}"
        report_html += f"""
        <div class="rp-card" style="border-left:3px solid rgb({rgb[0]},{rgb[1]},{rgb[2]});">
            <div class="rp-header">
                <span class="rp-dot" style="background:rgb({rgb[0]},{rgb[1]},{rgb[2]})"></span>
                <span class="rp-name">{cfg.get('name','')}</span>
                {'<span class="rp-tumor">TUMOR</span>' if is_tumor else ''}
            </div>
            <div class="rp-desc">{desc}</div>
            <div class="rp-stats">
                <div class="rp-stat"><div class="rp-num">{s['volume_cm3']}</div><div class="rp-unit">Volume (cm&sup3;/mL)</div></div>
                <div class="rp-stat"><div class="rp-num">{s['max_diameter_mm']}</div><div class="rp-unit">Max Diameter (mm)</div></div>
                <div class="rp-stat"><div class="rp-num">{s['extent_mm'][0]} &times; {s['extent_mm'][1]} &times; {s['extent_mm'][2]}</div><div class="rp-unit">Extent LR&times;AP&times;SI (mm)</div></div>
                <div class="rp-stat"><div class="rp-num">{voxels_fmt}</div><div class="rp-unit">Voxel Count</div></div>
            </div>
        </div>"""

    # T-staging
    staging_html = ""
    if max_label <= 2 and 2 in stats and 1 in stats:
        ts, ps = stats[2], stats[1]
        ratio = ts["volume_cm3"] / ps["volume_cm3"] * 100 if ps["volume_cm3"] > 0 else 0
        max_d = ts["max_diameter_mm"]
        if max_d <= 20:
            t_stage = "T1"
            t_desc = "Limited to pancreas, &le;2 cm"
            t_sub = "T1a" if max_d <= 5 else ("T1b" if max_d <= 10 else "T1c")
        elif max_d <= 40:
            t_stage, t_desc, t_sub = "T2", "Limited to pancreas, 2-4 cm", ""
        elif max_d <= 60:
            t_stage, t_desc, t_sub = "T3", "Extends beyond pancreas", ""
        else:
            t_stage, t_desc, t_sub = "T4", "Involves celiac axis or SMA", ""
        dist_mm = np.linalg.norm(np.array(ts["centroid_mm"]) - np.array(ps["centroid_mm"]))
        t_sub_str = f" ({t_sub})" if t_sub else ""

        staging_html = f"""
        <div class="rp-alert">
            <h4>Automated Staging Assessment (AJCC 8th Edition)</h4>
            <p>
                <b>Tumor Volume:</b> {ts['volume_cm3']} cm&sup3;<br>
                <b>Max Tumor Dimension:</b> {max_d} mm<br>
                <b>Tumor/Pancreas Volume Ratio:</b> {ratio:.1f}%<br>
                <b>Centroid Distance:</b> {dist_mm:.1f} mm<br>
                <b>Size-Based T-Stage:</b> <span style="color:#dc2626;font-weight:700;font-size:1.15em;">{t_stage}</span>{t_sub_str} &mdash; {t_desc}
            </p>
            <div class="rp-disclaimer">
                Automated size-based approximation only (AJCC 8th Ed). Definitive staging requires vascular
                involvement assessment, lymph node status (N), metastasis (M), and clinical/pathological correlation.
            </div>
        </div>"""

    full_report = f"""<!DOCTYPE html><html><head><style>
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
        <p><b>Case:</b> {case_name} &nbsp;|&nbsp;
        <b>Matrix:</b> {lbl_data.shape[0]}&times;{lbl_data.shape[1]}&times;{lbl_data.shape[2]} &nbsp;|&nbsp;
        <b>Voxel:</b> {lbl_voxel[0]:.3f}&times;{lbl_voxel[1]:.3f}&times;{lbl_voxel[2]:.3f} mm &nbsp;|&nbsp;
        <b>FOV:</b> {phys[0]}&times;{phys[1]}&times;{phys[2]} mm</p>
    </div>
    {report_html}
    {staging_html}
    </body></html>"""

    # Calculate height based on content
    n_structs = len(stats)
    report_height = 200 + n_structs * 200 + (300 if staging_html else 0)
    components.html(full_report, height=report_height, scrolling=True)


# ── TAB 5: EXPORT ─────────────────────────────────────────────────────────────
with tab_export:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="info-box"><h4>Interactive HTML</h4>
        <p>Self-contained 3D viewer. Opens in any browser.</p></div>""", unsafe_allow_html=True)
        if st.button("Generate HTML", type="primary"):
            with st.spinner("Generating..."):
                exp_html = build_threejs_viewer(meshes, active_map, opacity_map, height=800)
                full = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{case_name} 3D</title></head><body style='margin:0;background:#1a2332'>{exp_html}</body></html>"
            st.download_button("Download HTML", data=full.encode("utf-8"),
                file_name=f"{case_name.replace('.nii.gz','')}_3D.html", mime="text/html")
    with c2:
        st.markdown("""<div class="info-box"><h4>STL Mesh (3D Print)</h4>
        <p>Export organ surfaces as STL files.</p></div>""", unsafe_allow_html=True)
        for lid in selected_labels:
            cfg = active_map.get(lid, {})
            if lid in meshes:
                m = meshes[lid]
                if st.button(f"Export {cfg.get('name','')} STL", key=f"stl_{lid}"):
                    verts, faces = m["verts"], m["faces"]
                    lines = ["solid organ"]
                    for face in faces:
                        v0,v1,v2 = verts[face[0]], verts[face[1]], verts[face[2]]
                        n = np.cross(v1-v0, v2-v0)
                        nl = np.linalg.norm(n)
                        if nl > 0: n = n/nl
                        lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
                        lines.append("    outer loop")
                        for v in [v0,v1,v2]:
                            lines.append(f"      vertex {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
                        lines.append("    endloop")
                        lines.append("  endfacet")
                    lines.append("endsolid organ")
                    st.download_button(f"Download {cfg.get('name','')}", data="\n".join(lines).encode("utf-8"),
                        file_name=f"{cfg.get('name','organ').replace(' ','_')}.stl", mime="application/sla", key=f"dl_{lid}")
