"""
Create MICCAI PPT with actual app screenshots — image-heavy, no tech stack.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(BASE, "screenshots")

DARK_BG = RGBColor(0x0d, 0x1b, 0x2a)
BLUE = RGBColor(0x3b, 0x82, 0xf6)
CYAN = RGBColor(0x06, 0xb6, 0xd4)
GREEN = RGBColor(0x22, 0xc5, 0x5e)
AMBER = RGBColor(0xd9, 0x77, 0x06)
RED = RGBColor(0xdc, 0x26, 0x26)
PURPLE = RGBColor(0x8b, 0x5c, 0xf6)
INDIGO = RGBColor(0x63, 0x66, 0xf1)
WHITE = RGBColor(0xf1, 0xf5, 0xf9)
GRAY = RGBColor(0x94, 0xa3, 0xb8)
LIGHT = RGBColor(0xe2, 0xe8, 0xf0)


def bg(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = DARK_BG


def txt(slide, text, left, top, width, height, size=18, color=WHITE, bold=False, align=PP_ALIGN.LEFT, name="Calibri"):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = name
    p.alignment = align
    return tb


def badge(slide, text, left, top, w, h, bgc=BLUE, tc=WHITE, size=10):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = bgc; s.line.fill.background()
    tf = s.text_frame; tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    r = tf.paragraphs[0].add_run(); r.text = text; r.font.size = Pt(size); r.font.color.rgb = tc; r.font.bold = True; r.font.name = "Calibri"


def img(slide, name, left, top, width=None, height=None):
    p = os.path.join(SHOTS, name) if not os.path.isabs(name) else name
    if not os.path.exists(p):
        return
    kw = {}
    if width: kw["width"] = Inches(width)
    if height: kw["height"] = Inches(height)
    slide.shapes.add_picture(p, Inches(left), Inches(top), **kw)


def bullets(slide, items, left, top, width, height, size=13):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (text, color) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(3); p.space_after = Pt(3)
        r = p.add_run(); r.text = text; r.font.size = Pt(size); r.font.color.rgb = color or LIGHT; r.font.name = "Calibri"


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ═══════════════════════════════════════════════════════
    # SLIDE 1: Title
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "PDAC Multi-Modal Knowledge Graph Platform", 0.8, 1.2, 11.7, 1, size=36, bold=True, align=PP_ALIGN.CENTER)
    txt(s, "Phenotype-Driven Fusion of CT Imaging & Clinical Text\nfor Pancreatic Cancer Decision Support", 0.8, 2.5, 11.7, 1, size=18, color=GRAY, align=PP_ALIGN.CENTER)
    for i, (l, c) in enumerate([("VKG", BLUE), ("TKG", GREEN), ("MMKG", AMBER)]):
        badge(s, l, 4.5 + i * 1.6, 4.0, 1.2, 0.45, bgc=c)
    txt(s, "281 Task07 Pancreas  +  131 LiTs Liver  +  11 FLARE23 Multi-Organ  +  20 CORAL Patients", 0.8, 5.0, 11.7, 0.5, size=14, color=CYAN, align=PP_ALIGN.CENTER)
    txt(s, "MICCAI 2026 Research Presentation", 0.8, 5.8, 11.7, 0.5, size=13, color=GRAY, align=PP_ALIGN.CENTER)

    # ═══════════════════════════════════════════════════════
    # SLIDE 2: VKG Overview (with screenshot)
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "VKG: CT Scan 3D Visualization", 0.6, 0.2, 6, 0.6, size=26, color=BLUE, bold=True)
    txt(s, "3 datasets  |  Interactive 3D  |  Multi-planar slicer  |  Per-organ opacity", 0.6, 0.75, 6, 0.4, size=12, color=GRAY)
    img(s, "11_vkg_previews.png", 0.3, 1.3, width=12.7)

    # ═══════════════════════════════════════════════════════
    # SLIDE 3: VKG - CT Images (Case-2/5/8 + LiTs)
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "VKG: Multi-Dataset CT Preview", 0.6, 0.2, 6, 0.6, size=26, color=BLUE, bold=True)
    # Task07 pancreas images
    for i, f in enumerate(["pancreas_006.png", "pancreas_046.png", "pancreas_048.png"]):
        p = os.path.join(BASE, "Case-2", f)
        if os.path.exists(p):
            img(s, p, 0.4 + i * 2.2, 1.0, width=2.0)
    txt(s, "Task07: Pancreatic Head (Case-2) - 3D Reconstructions", 0.4, 3.8, 6.5, 0.4, size=11, color=BLUE)
    # LiTs snapshots
    for i, view in enumerate(["snap_ax.png", "snap_cor.png", "snap_sag.png"]):
        p = os.path.join(BASE, "LiTs", "cases", "LiTs-1", view)
        if os.path.exists(p):
            img(s, p, 7.0 + i * 2.2, 1.0, width=2.0)
    txt(s, "LiTs: Liver + Tumor (Axial / Coronal / Sagittal)", 7.0, 3.8, 6, 0.4, size=11, color=RED)
    # FLARE23 preview (use existing screenshots or describe)
    for i, f in enumerate(["pancreas_006.png"]):
        p = os.path.join(BASE, "Case-5", "pancreas_035.png")
        if os.path.exists(p):
            img(s, p, 0.4, 4.3, width=2.5)
    for i, f in enumerate(["pancreas_070.png"]):
        p = os.path.join(BASE, "Case-8", f)
        if os.path.exists(p):
            img(s, p, 3.2, 4.3, width=2.5)
    txt(s, "Task07: Pancreatic Tail (Case-5) & Body (Case-8)", 0.4, 6.8, 6, 0.3, size=11, color=BLUE)
    bullets(s, [
        ("FLARE23: 11 patient-level NIfTI volumes with up to 14-organ segmentations", INDIGO),
        ("Liver, Kidneys, Spleen, Pancreas, Aorta, IVC, Adrenals, Gallbladder, Esophagus, Stomach, Duodenum, Tumor", LIGHT),
    ], 6.5, 4.3, 6.5, 1.5, size=12)

    # ═══════════════════════════════════════════════════════
    # SLIDE 4: MMKG Overview (full screenshot)
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "MMKG: Multi-Modal Query Engine", 0.6, 0.15, 8, 0.55, size=26, color=AMBER, bold=True)
    txt(s, "40 queries  |  3-layer evidence  |  Phenotype bridge  |  Cross-dataset fusion", 7, 0.2, 6, 0.4, size=12, color=GRAY)
    img(s, "03_mmkg_default.png", 0.15, 0.7, width=13)

    # ═══════════════════════════════════════════════════════
    # SLIDE 5: MMKG - Query Case 1: Liver Mets
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    badge(s, "Cohort", 0.5, 0.2, 0.9, 0.35, bgc=BLUE)
    txt(s, "Metastatic Disease with Liver Involvement", 1.6, 0.2, 8, 0.5, size=22, color=WHITE, bold=True)
    txt(s, "Query ID 6  —  triggers all 3 imaging datasets simultaneously", 1.6, 0.65, 8, 0.3, size=12, color=GRAY)
    img(s, "04_mmkg_liver_mets.png", 0.15, 1.0, width=9)
    bullets(s, [
        ("Task07: 3D pancreas + tumor mesh", BLUE),
        ("LiTs: 3D liver + liver-tumor model", RED),
        ("FLARE23: multi-organ anatomy reference", INDIGO),
        ("Tumor-only slice viewers per dataset", CYAN),
        ("CORAL clinical text with highlighted terms", GREEN),
        ("KG subgraph: phenotype bridge path", AMBER),
    ], 9.3, 1.0, 3.8, 5, size=13)

    # ═══════════════════════════════════════════════════════
    # SLIDE 6: MMKG - Query Case 2: Vascular -> Resectability
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    badge(s, "I2C", 0.5, 0.2, 0.7, 0.35, bgc=GREEN)
    txt(s, "Vascular Encasement -> Resectability", 1.4, 0.2, 8, 0.5, size=22, color=WHITE, bold=True)
    txt(s, "Query ID 21  —  CT imaging phenotype determines surgical candidacy", 1.4, 0.65, 8, 0.3, size=12, color=GRAY)
    img(s, "05_mmkg_i2c_vascular.png", 0.15, 1.0, width=9)
    bullets(s, [
        ("Imaging -> Clinical direction", GREEN),
        ("SMA, SMV, celiac, portal vein", LIGHT),
        ("encasement visible on CT", LIGHT),
        ("", None),
        ("Phenotype bridge:", AMBER),
        ("Vascular involvement ->", LIGHT),
        ("Resectability classification ->", LIGHT),
        ("Treatment decision", LIGHT),
        ("", None),
        ("Borderline / Locally Advanced /", RED),
        ("Metastatic stratification", RED),
    ], 9.3, 1.0, 3.8, 5, size=12)

    # ═══════════════════════════════════════════════════════
    # SLIDE 7: MMKG - Query Case 3: Cross-Cancer
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    badge(s, "Cross", 0.5, 0.2, 0.9, 0.35, bgc=PURPLE)
    txt(s, "Metastasis Patterns Across Cancers", 1.6, 0.2, 8, 0.5, size=22, color=WHITE, bold=True)
    txt(s, "Query ID 16  —  cross-cancer comparison using multi-cohort imaging", 1.6, 0.65, 8, 0.3, size=12, color=GRAY)
    img(s, "06_mmkg_cross_cancer.png", 0.15, 1.0, width=9)
    bullets(s, [
        ("Compares pancreatic & hepatic", PURPLE),
        ("metastasis phenotypes", PURPLE),
        ("", None),
        ("Task07 (pancreas) + LiTs (liver)", LIGHT),
        ("shown side by side per patient", LIGHT),
        ("", None),
        ("Why it matters:", AMBER),
        (">50% PDAC metastasizes to liver", RED),
        ("LiTs fills the imaging gap", RED),
        ("FLARE23 adds organ context", INDIGO),
    ], 9.3, 1.0, 3.8, 5, size=12)

    # ═══════════════════════════════════════════════════════
    # SLIDE 8: MMKG Tab 2 - Cohort Analytics
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "MMKG: Cohort Analytics & Evidence Fusion", 0.6, 0.15, 10, 0.55, size=26, color=AMBER, bold=True)
    img(s, "07_mmkg_cohort_analytics.png", 0.15, 0.7, width=13)

    # ═══════════════════════════════════════════════════════
    # SLIDE 9: TKG - Patient Explorer + KG
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "TKG: CORAL Clinical Notes & Knowledge Graph", 0.6, 0.15, 10, 0.55, size=26, color=GREEN, bold=True)
    img(s, "08_tkg_patient.png", 0.15, 0.7, width=6.4)
    img(s, "09_tkg_kg.png", 6.7, 0.7, width=6.4)
    txt(s, "Patient Explorer (20 PDAC cases)", 0.5, 6.8, 6, 0.4, size=12, color=GREEN, align=PP_ALIGN.CENTER)
    txt(s, "Full Knowledge Graph Visualization", 7.0, 6.8, 6, 0.4, size=12, color=GREEN, align=PP_ALIGN.CENTER)

    # ═══════════════════════════════════════════════════════
    # SLIDE 10: TKG - Clinical Queries
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "TKG: Clinical Queries with Evidence Trails", 0.6, 0.15, 10, 0.55, size=26, color=GREEN, bold=True)
    img(s, "10_tkg_queries.png", 0.15, 0.7, width=13)

    # ═══════════════════════════════════════════════════════
    # SLIDE 11: Thank You / Demo
    # ═══════════════════════════════════════════════════════
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
    txt(s, "Live Demo", 0.8, 1.5, 11.7, 1, size=36, bold=True, align=PP_ALIGN.CENTER)
    txt(s, "http://localhost:8503", 0.8, 2.8, 11.7, 0.7, size=24, color=CYAN, align=PP_ALIGN.CENTER)
    bullets(s, [
        ("1. Cohort: Liver Metastasis  —  all 3 datasets fire together", BLUE),
        ("2. I2C: Vascular -> Resectability  —  imaging drives clinical decisions", GREEN),
        ("3. C2I: FOLFIRINOX -> CT phenotype  —  clinical drives imaging lookup", AMBER),
        ("4. Cross: Metastasis patterns  —  multi-cohort cancer comparison", PURPLE),
        ("5. VKG: Load FLARE23 Case 0491  —  14-organ 3D anatomy with tumor", INDIGO),
    ], 2.5, 3.8, 8.5, 3.5, size=15)

    out = os.path.join(BASE, "PDAC_MMKG_Platform_MICCAI_v2.pptx")
    prs.save(out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
