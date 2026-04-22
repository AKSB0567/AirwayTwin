"""
MICCAI PPT v3: 20 slides, image-heavy, oncologist-focused.
No tech stack. 5 detailed query case studies with clinical explanations.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(BASE, "screenshots")
C = os.path.join(S, "crops")

# Colors
BG = RGBColor(0x0d, 0x1b, 0x2a)
BLUE = RGBColor(0x3b, 0x82, 0xf6)
CYAN = RGBColor(0x06, 0xb6, 0xd4)
GREEN = RGBColor(0x22, 0xc5, 0x5e)
AMBER = RGBColor(0xd9, 0x77, 0x06)
RED = RGBColor(0xdc, 0x26, 0x26)
PURPLE = RGBColor(0x8b, 0x5c, 0xf6)
INDIGO = RGBColor(0x63, 0x66, 0xf1)
W = RGBColor(0xf1, 0xf5, 0xf9)
G = RGBColor(0x94, 0xa3, 0xb8)
L = RGBColor(0xe2, 0xe8, 0xf0)

SW, SH = 13.333, 7.5

def _bg(s):
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG

def _t(s, text, x, y, w, h, sz=18, c=W, b=False, a=PP_ALIGN.LEFT, n="Calibri"):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]
    p.text = text; p.font.size = Pt(sz); p.font.color.rgb = c; p.font.bold = b; p.font.name = n; p.alignment = a

def _bd(s, text, x, y, w, h, bgc=BLUE, tc=W, sz=10):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = bgc; sh.line.fill.background()
    tf = sh.text_frame; tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    r = tf.paragraphs[0].add_run(); r.text = text; r.font.size = Pt(sz); r.font.color.rgb = tc; r.font.bold = True

def _i(s, path, x, y, w=None, h=None):
    if not os.path.exists(path): return
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    s.shapes.add_picture(path, Inches(x), Inches(y), **kw)

def _bl(s, items, x, y, w, h, sz=13):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (text, col) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(3); p.space_after = Pt(3)
        r = p.add_run(); r.text = text; r.font.size = Pt(sz); r.font.color.rgb = col or L; r.font.name = "Calibri"


def main():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)

    # ═══════ SLIDE 1: Title ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "PDAC Multi-Modal Knowledge Graph Platform", 0.8, 1.0, 11.7, 1, sz=36, b=True, a=PP_ALIGN.CENTER)
    _t(s, "Phenotype-Driven Fusion of CT Imaging & Clinical Text\nfor Pancreatic Cancer Decision Support", 0.8, 2.3, 11.7, 1, sz=18, c=G, a=PP_ALIGN.CENTER)
    for i, (l, c) in enumerate([("VKG", BLUE), ("TKG", GREEN), ("MMKG", AMBER)]):
        _bd(s, l, 4.5 + i * 1.6, 3.8, 1.2, 0.45, bgc=c)
    _t(s, "281 Task07  +  131 LiTs  +  11 FLARE23  +  20 CORAL Patients", 0.8, 4.8, 11.7, 0.4, sz=14, c=CYAN, a=PP_ALIGN.CENTER)
    _t(s, "MICCAI 2026", 0.8, 5.8, 11.7, 0.4, sz=14, c=G, a=PP_ALIGN.CENTER)

    # ═══════ SLIDE 2: Clinical Problem ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "The Clinical Challenge", 0.6, 0.3, 12, 0.6, sz=28, c=W, b=True)
    _bl(s, [
        ("Pancreatic Ductal Adenocarcinoma (PDAC) — the deadliest solid tumor", RED),
        ("", None),
        ("5-year survival: 12%  |  80% present at unresectable stage", L),
        ("Treatment decisions depend on fusing imaging + clinical data:", L),
        ("", None),
        ("  CT Imaging: tumor size, vascular encasement, organ involvement", BLUE),
        ("  Clinical Notes: pathology, treatment history, molecular profiling", GREEN),
        ("  Knowledge Graphs: systematic relationships across patients", AMBER),
        ("", None),
        ("Problem: These modalities are siloed — no unified query system", RED),
        ("Our Solution: MMKG — a phenotype bridge connecting imaging to clinical text", CYAN),
        ("across 423 CT volumes and 20 annotated patient records", CYAN),
    ], 0.8, 1.2, 11.7, 5.5, sz=15)

    # ═══════ SLIDE 3: Platform Overview ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "Three-Module Architecture", 0.6, 0.2, 12, 0.6, sz=28, c=W, b=True)
    for i, (name, desc, color, items) in enumerate([
        ("VKG", "Visual Knowledge Graph", BLUE, ["3D CT reconstruction (Three.js)", "Multi-planar slicer (Ax/Cor/Sag)", "3 datasets: Task07 / LiTs / FLARE23", "Per-organ opacity controls", "Volumetric measurements + AJCC staging"]),
        ("TKG", "Textual Knowledge Graph", GREEN, ["20 PDAC clinical notes (UCSF CORAL)", "NLP entity extraction", "RDF/OWL ontology + queries", "Patient explorer with KG subgraph", "Cohort analytics"]),
        ("MMKG", "Multi-Modal Knowledge Graph", AMBER, ["40 structured cross-modal queries", "Phenotype bridge: CT <-> clinical text", "3-layer evidence per patient", "Tumor-only slice viewer", "Cross-cancer comparison"]),
    ]):
        x = 0.4 + i * 4.3
        _bd(s, name, x, 0.9, 0.8, 0.4, bgc=color, sz=14)
        _t(s, desc, x + 1.0, 0.9, 3, 0.4, sz=14, c=color, b=True)
        for j, item in enumerate(items):
            _t(s, f"  {item}", x, 1.5 + j * 0.4, 4, 0.35, sz=11, c=L)

    # Dataset summary bar
    _t(s, "Task07 Pancreas: 281 cases  |  LiTs Liver: 131 cases  |  FLARE23: 11 multi-organ  |  CORAL: 20 patients  |  KG: 300+ nodes", 0.5, 6.5, 12.3, 0.5, sz=12, c=CYAN, a=PP_ALIGN.CENTER)

    # ═══════ SLIDE 4: VKG - Dataset Switcher ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "VKG: Three-Dataset CT Visualization", 0.6, 0.15, 8, 0.5, sz=26, c=BLUE, b=True)
    _i(s, os.path.join(C, "vkg_controls.png"), 0.3, 0.7, w=12.7)
    _i(s, os.path.join(C, "vkg_ct_previews.png"), 0.3, 3.0, w=12.7)
    _t(s, "Task07: Pancreas + Tumor  |  LiTs: Liver + Liver Tumor  |  FLARE23: 14-Organ Anatomy", 0.5, 6.7, 12.3, 0.4, sz=13, c=G, a=PP_ALIGN.CENTER)

    # ═══════ SLIDE 5: VKG - LiTs + FLARE23 Images ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "VKG: Multi-Cohort CT Imaging", 0.6, 0.15, 8, 0.5, sz=26, c=BLUE, b=True)
    # LiTs images
    for i, view in enumerate(["snap_ax.png", "snap_cor.png", "snap_sag.png"]):
        _i(s, os.path.join(BASE, "LiTs", "cases", "LiTs-1", view), 0.4 + i * 2.3, 0.8, w=2.1)
    _t(s, "LiTs-1: Liver (pink) + Liver Tumor (red)  —  Axial / Coronal / Sagittal", 0.4, 3.5, 7, 0.4, sz=12, c=RED)
    # Task07 images
    for i, (cid, fname) in enumerate([("Case-2", "pancreas_006.png"), ("Case-5", "pancreas_035.png"), ("Case-8", "pancreas_070.png")]):
        _i(s, os.path.join(BASE, cid, fname), 0.4 + i * 2.3, 4.0, w=2.1)
    _t(s, "Task07: Pancreatic Head / Tail / Body — 3D Reconstructions", 0.4, 6.7, 7, 0.4, sz=12, c=BLUE)
    # Side text
    _bl(s, [
        ("FLARE23 Cases:", INDIGO),
        ("11 patient CT volumes", L),
        ("Up to 14 organs:", L),
        ("Liver, R/L Kidney, Spleen,", L),
        ("Pancreas, Aorta, IVC,", L),
        ("Adrenals, Gallbladder,", L),
        ("Esophagus, Stomach,", L),
        ("Duodenum, Tumor", L),
        ("", None),
        ("5 cases with tumor", RED),
        ("7 with pancreas labels", AMBER),
    ], 7.5, 0.8, 5, 6, sz=12)

    # ═══════ SLIDE 6: TKG Overview ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "TKG: CORAL Clinical Notes & Knowledge Graph", 0.6, 0.15, 10, 0.5, sz=26, c=GREEN, b=True)
    _i(s, os.path.join(C, "tkg_patient_card.png"), 0.2, 0.7, w=7)
    _i(s, os.path.join(C, "tkg_full_kg.png"), 7.0, 0.7, w=6)
    _t(s, "Patient Explorer: demographics, staging, treatment, labs", 0.5, 5.8, 6, 0.4, sz=11, c=GREEN, a=PP_ALIGN.CENTER)
    _t(s, "Full Knowledge Graph: 300+ nodes, patient-tumor-treatment edges", 7.5, 5.8, 5.5, 0.4, sz=11, c=GREEN, a=PP_ALIGN.CENTER)

    # ═══════ SLIDE 7: TKG Clinical Queries ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "TKG: Clinical Queries with Evidence Trails", 0.6, 0.15, 10, 0.5, sz=26, c=GREEN, b=True)
    _i(s, os.path.join(C, "tkg_query_results.png"), 0.2, 0.7, w=12.9)
    _t(s, "13 structured queries  |  KG subgraph visualization  |  CORAL evidence highlighting  |  Free-text search", 0.5, 6.7, 12.3, 0.4, sz=12, c=G, a=PP_ALIGN.CENTER)

    # ═══════ SLIDE 8: MMKG Phenotype Bridge ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "MMKG: The Phenotype Bridge", 0.6, 0.2, 10, 0.6, sz=28, c=AMBER, b=True)
    _bl(s, [
        ("How does MMKG connect imaging to clinical decisions?", W),
        ("", None),
        ("1. Extract IMAGING PHENOTYPES from CT volumes:", BLUE),
        ("   Tumor location (Head/Body/Tail), size, vascular contact, organ involvement", L),
        ("", None),
        ("2. Extract CLINICAL PHENOTYPES from CORAL notes:", GREEN),
        ("   Treatment history, staging, molecular profiling, outcomes", L),
        ("", None),
        ("3. Build PHENOTYPE BRIDGE via Knowledge Graph:", AMBER),
        ("   Patient -> locatedIn -> PancreaticHead -> hasMetastasis -> Liver", L),
        ("   Patient -> receivedTreatment -> FOLFIRINOX -> outcome -> Recurrence", L),
        ("", None),
        ("4. Query across modalities with 40 structured queries:", CYAN),
        ("   Cohort (10) | Imaging-to-Clinical (10) | Clinical-to-Imaging (10) | Cross-Cancer (10)", L),
        ("", None),
        ("Each result shows 3 imaging layers + KG subgraph + CORAL text evidence", AMBER),
    ], 0.8, 1.0, 11.7, 6, sz=14)

    # ═══════ SLIDE 9: MMKG Full View ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "MMKG: Query Engine — Full View", 0.6, 0.1, 10, 0.4, sz=22, c=AMBER, b=True)
    _i(s, os.path.join(S, "03_mmkg_default.png"), 0.1, 0.5, w=13.1)

    # ═══════ SLIDE 10: Query 1 — Liver Mets (Overview) ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _bd(s, "QUERY 1", 0.5, 0.2, 1.3, 0.4, bgc=BLUE, sz=12)
    _t(s, "Metastatic Disease with Liver Involvement", 2.0, 0.2, 9, 0.5, sz=24, c=W, b=True)
    _t(s, "Cohort Query  |  Matches PDAC patients with liver metastasis in KG", 2.0, 0.7, 9, 0.3, sz=12, c=G)
    _i(s, os.path.join(C, "mmkg_patient_3d_row.png"), 0.2, 1.1, w=8)
    _bl(s, [
        ("Clinical Relevance:", W),
        ("Liver is the #1 metastatic", RED),
        ("site for PDAC (>50%)", RED),
        ("", None),
        ("Three evidence layers:", AMBER),
        ("", None),
        ("Task07: 3D pancreas +", BLUE),
        ("tumor reconstruction", BLUE),
        ("", None),
        ("LiTs: 3D liver + liver", RED),
        ("tumor model", RED),
        ("", None),
        ("FLARE23: Multi-organ", INDIGO),
        ("anatomical context", INDIGO),
    ], 8.4, 1.1, 4.5, 5.5, sz=12)

    # ═══════ SLIDE 11: Query 1 — Evidence Detail ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _bd(s, "QUERY 1", 0.5, 0.2, 1.3, 0.4, bgc=BLUE, sz=12)
    _t(s, "Liver Mets — CORAL Evidence + Cross-Dataset Imaging", 2.0, 0.2, 9, 0.5, sz=22, c=W, b=True)
    _i(s, os.path.join(C, "mmkg_coral_row.png"), 0.2, 0.8, w=8)
    _i(s, os.path.join(C, "mmkg_lits_panel.png"), 0.2, 3.5, w=8)
    _bl(s, [
        ("CORAL highlights (red):", W),
        ("'liver metastasis'", RED),
        ("'hepatic lesion'", RED),
        ("'biliary obstruction'", RED),
        ("", None),
        ("Phenotype Bridge:", AMBER),
        ("Tumor -> PancreaticHead", L),
        ("-> hasMetastasis -> Liver", L),
        ("", None),
        ("Oncologist value:", GREEN),
        ("See BOTH the pancreatic", L),
        ("primary AND the liver", L),
        ("metastasis imaging in", L),
        ("one unified view", L),
    ], 8.4, 0.8, 4.5, 6, sz=12)

    # ═══════ SLIDE 12: Query 2 — Vascular -> Resectability ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _bd(s, "QUERY 2", 0.5, 0.2, 1.3, 0.4, bgc=GREEN, sz=12)
    _t(s, "Vascular Encasement -> Resectability Assessment", 2.0, 0.2, 9, 0.5, sz=24, c=W, b=True)
    _t(s, "I2C Query  |  CT imaging phenotype determines surgical candidacy", 2.0, 0.7, 9, 0.3, sz=12, c=G)
    _i(s, os.path.join(S, "05_mmkg_i2c_vascular.png"), 0.2, 1.1, w=8)
    _bl(s, [
        ("Imaging -> Clinical", GREEN),
        ("", None),
        ("CT Findings:", BLUE),
        ("SMA encasement", L),
        ("SMV involvement", L),
        ("Celiac axis contact", L),
        ("Portal vein invasion", L),
        ("", None),
        ("Clinical Decision:", AMBER),
        ("Resectable", GREEN),
        ("Borderline Resectable", AMBER),
        ("Locally Advanced", RED),
        ("", None),
        ("NCCN criteria:", G),
        ("<180 deg = borderline", L),
        (">180 deg = unresectable", L),
    ], 8.4, 1.1, 4.5, 6, sz=11)

    # ═══════ SLIDE 13: Query 3 — FOLFIRINOX -> CT ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _bd(s, "QUERY 3", 0.5, 0.2, 1.3, 0.4, bgc=AMBER, sz=12)
    _t(s, "FOLFIRINOX Response -> CT Phenotype Changes", 2.0, 0.2, 9, 0.5, sz=24, c=W, b=True)
    _t(s, "C2I Query  |  What imaging changes follow FOLFIRINOX treatment?", 2.0, 0.7, 9, 0.3, sz=12, c=G)
    _i(s, os.path.join(C, "mmkg_patient_3d_row.png"), 0.2, 1.1, w=8)
    _bl(s, [
        ("Clinical -> Imaging", AMBER),
        ("", None),
        ("The REVERSE direction:", CYAN),
        ("Given treatment, what", L),
        ("does the CT show?", L),
        ("", None),
        ("FOLFIRINOX (standard", GREEN),
        ("1st-line PDAC chemo):", GREEN),
        ("5-FU + Leucovorin +", L),
        ("Irinotecan + Oxaliplatin", L),
        ("", None),
        ("Expected imaging:", BLUE),
        ("Tumor size reduction", L),
        ("Decreased vascular", L),
        ("contact if responding", L),
        ("", None),
        ("Bridges CORAL text back", AMBER),
        ("to volumetric imaging", AMBER),
    ], 8.4, 1.1, 4.5, 6, sz=11)

    # ═══════ SLIDE 14: Query 4 — Cross-Cancer ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _bd(s, "QUERY 4", 0.5, 0.2, 1.3, 0.4, bgc=PURPLE, sz=12)
    _t(s, "Metastasis Patterns Across Cancer Types", 2.0, 0.2, 9, 0.5, sz=24, c=W, b=True)
    _t(s, "Cross-Cancer Query  |  Compare pancreatic vs hepatic malignancy patterns", 2.0, 0.7, 9, 0.3, sz=12, c=G)
    _i(s, os.path.join(S, "06_mmkg_cross_cancer.png"), 0.2, 1.1, w=8)
    _bl(s, [
        ("Cross-Cancer Fusion:", PURPLE),
        ("", None),
        ("Why it matters:", W),
        ("PDAC -> liver met >50%", RED),
        ("Hepatic primary + PDAC", L),
        ("share metastatic patterns", L),
        ("", None),
        ("Multi-cohort evidence:", AMBER),
        ("Task07: pancreas primary", BLUE),
        ("LiTs: liver-tumor imaging", RED),
        ("FLARE23: full organ map", INDIGO),
        ("", None),
        ("Enables systematic", CYAN),
        ("cross-organ comparison", CYAN),
        ("in one unified platform", CYAN),
    ], 8.4, 1.1, 4.5, 6, sz=11)

    # ═══════ SLIDE 15: Query 5 — Aggressive Phenotype ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _bd(s, "QUERY 5", 0.5, 0.2, 1.3, 0.4, bgc=RED, sz=12)
    _t(s, "Aggressive Phenotype: Infiltrative + Multi-Vessel", 2.0, 0.2, 9, 0.5, sz=24, c=W, b=True)
    _t(s, "Cohort Query  |  The hardest PDAC cases — complex multi-factor phenotyping", 2.0, 0.7, 9, 0.3, sz=12, c=G)
    _i(s, os.path.join(C, "mmkg_flare_panel.png"), 0.2, 1.2, w=8)
    _bl(s, [
        ("Complex phenotype:", RED),
        ("", None),
        ("Poorly differentiated", L),
        ("Infiltrative histology", L),
        ("Multi-vessel involvement:", L),
        ("  SMA + SMV + celiac", RED),
        ("  or portal vein", RED),
        ("Tumor burden >3.5 cm", L),
        ("", None),
        ("Shows densest KG", AMBER),
        ("subgraphs with many", AMBER),
        ("edges per patient", AMBER),
        ("", None),
        ("Rich CORAL text with", GREEN),
        ("extensive highlighted", GREEN),
        ("clinical terms", GREEN),
    ], 8.4, 1.2, 4.5, 5.5, sz=11)

    # ═══════ SLIDE 16: MMKG Cohort Analytics ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "MMKG: Cohort Analytics & Evidence Fusion", 0.6, 0.1, 10, 0.5, sz=24, c=AMBER, b=True)
    _i(s, os.path.join(S, "07_mmkg_cohort_analytics.png"), 0.1, 0.6, w=13.1)

    # ═══════ SLIDE 17: MMKG Metrics Detail ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "Cross-Dataset Integration Metrics", 0.6, 0.2, 10, 0.5, sz=26, c=AMBER, b=True)
    _i(s, os.path.join(C, "mmkg_metrics_row.png"), 0.2, 0.8, w=12.9)
    _i(s, os.path.join(C, "mmkg_charts.png"), 0.2, 3.0, w=12.9)
    _t(s, "NLP vs KG concordance  |  Treatment distribution  |  Resectability stratification  |  Outcome tracking", 0.5, 6.8, 12.3, 0.4, sz=12, c=G, a=PP_ALIGN.CENTER)

    # ═══════ SLIDE 18: Clinical Value ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "Clinical Value for Oncologists", 0.6, 0.3, 12, 0.6, sz=28, c=W, b=True)
    _bl(s, [
        ("Multidisciplinary Tumor Board Support", CYAN),
        ("  See 3D pancreas anatomy + liver metastasis + full organ context in one view", L),
        ("  CORAL clinical evidence highlighted alongside volumetric measurements", L),
        ("", None),
        ("Treatment Decision Support", GREEN),
        ("  I2C queries: 'This CT shows SMA encasement — what does that mean clinically?'", L),
        ("  C2I queries: 'Patient is on FOLFIRINOX — what should the CT show?'", L),
        ("", None),
        ("Resectability Assessment", AMBER),
        ("  Vascular involvement phenotype -> Borderline / Locally Advanced / Metastatic", L),
        ("  Automated from combined CT imaging + clinical notes analysis", L),
        ("", None),
        ("Cross-Cancer Intelligence", PURPLE),
        ("  Compare PDAC metastasis patterns with liver primary tumors", L),
        ("  Identify shared treatment regimens and outcome correlations", L),
        ("", None),
        ("Cohort-Level Insights", BLUE),
        ("  Treatment distribution, NLP vs KG concordance, outcome stratification", L),
        ("  NCCN guideline alignment verification", L),
    ], 0.8, 1.2, 11.7, 6, sz=13)

    # ═══════ SLIDE 19: Validation ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "Validation & Concordance", 0.6, 0.2, 10, 0.5, sz=28, c=W, b=True)
    _bl(s, [
        ("NLP vs KG Concordance (TKG Tab 2):", GREEN),
        ("  Location concordance: NLP-extracted tumor location vs KG curated location", L),
        ("  Metastasis concordance: NLP-extracted met sites vs KG edges", L),
        ("  Validates that automated extraction matches expert curation", L),
        ("", None),
        ("Cross-Modal Alignment (MMKG Tab 2):", AMBER),
        ("  20 CORAL patients matched to 20 unique Task07 CT cases by tumor characteristics", L),
        ("  Location-based matching: PancreaticHead/Body/Tail alignment", L),
        ("  Size-based matching: CORAL tumor size -> closest CT tumor diameter", L),
        ("", None),
        ("Multi-Dataset Coverage:", CYAN),
        ("  281 Task07 (pancreas)  +  131 LiTs (liver)  +  11 FLARE23 (multi-organ)", L),
        ("  Every PDAC patient sees all 3 imaging layers in MMKG result cards", L),
        ("  40 queries × 4 types ensure comprehensive cross-modal coverage", L),
    ], 0.8, 1.0, 11.7, 5.5, sz=14)

    # ═══════ SLIDE 20: Thank You / Demo ═══════
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, "Live Demo & Questions", 0.8, 1.0, 11.7, 0.8, sz=36, b=True, a=PP_ALIGN.CENTER)
    _t(s, "http://localhost:8503", 0.8, 2.2, 11.7, 0.6, sz=28, c=CYAN, a=PP_ALIGN.CENTER)
    _bl(s, [
        ("Demo: 5 queries that demonstrate the phenotype bridge", AMBER),
        ("", None),
        ("1. Liver Metastasis — all 3 imaging datasets fire together", BLUE),
        ("2. Vascular -> Resectability — imaging drives surgical decisions", GREEN),
        ("3. FOLFIRINOX -> CT — treatment history maps to imaging phenotype", AMBER),
        ("4. Cross-Cancer Metastasis — multi-cohort organ comparison", PURPLE),
        ("5. Aggressive Phenotype — complex multi-factor case analysis", RED),
    ], 2.0, 3.2, 9.5, 4, sz=16)
    _t(s, "PDAC Multi-Modal KG Platform  |  MICCAI 2026", 0.8, 6.8, 11.7, 0.4, sz=12, c=G, a=PP_ALIGN.CENTER)

    out = os.path.join(BASE, "PDAC_MMKG_Platform_MICCAI_v3.pptx")
    prs.save(out)
    print(f"Saved: {out} ({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
