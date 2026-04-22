"""
Clean PPT: Full-width screenshots, one per slide, nothing cut off.
"""
import os
from PIL import Image as PILImage
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE = os.path.dirname(os.path.abspath(__file__))
SL = os.path.join(BASE, "screenshots", "slides")
S1 = os.path.join(BASE, "screenshots")

BG=RGBColor(0x0d,0x1b,0x2a); BLUE=RGBColor(0x3b,0x82,0xf6); CYAN=RGBColor(0x06,0xb6,0xd4)
GREEN=RGBColor(0x22,0xc5,0x5e); AMBER=RGBColor(0xd9,0x77,0x06); RED=RGBColor(0xdc,0x26,0x26)
PURPLE=RGBColor(0x8b,0x5c,0xf6); INDIGO=RGBColor(0x63,0x66,0xf1)
W=RGBColor(0xf1,0xf5,0xf9); G=RGBColor(0x94,0xa3,0xb8); L=RGBColor(0xe2,0xe8,0xf0)
SW,SH=13.333,7.5

def _bg(s): s.background.fill.solid(); s.background.fill.fore_color.rgb=BG
def _t(s,text,x,y,w,h,sz=18,c=W,b=False,a=PP_ALIGN.LEFT):
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.word_wrap=True
    p=tf.paragraphs[0]; p.text=text; p.font.size=Pt(sz); p.font.color.rgb=c; p.font.bold=b; p.font.name="Calibri"; p.alignment=a
def _bd(s,text,x,y,w,h,bgc=BLUE,tc=W,sz=11):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=bgc; sh.line.fill.background()
    tf=sh.text_frame; tf.paragraphs[0].alignment=PP_ALIGN.CENTER
    r=tf.paragraphs[0].add_run(); r.text=text; r.font.size=Pt(sz); r.font.color.rgb=tc; r.font.bold=True
def _mt(s,lines,x,y,w,h,sz=13):
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.word_wrap=True
    for i,(text,col) in enumerate(lines):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.space_before=Pt(2); p.space_after=Pt(2)
        r=p.add_run(); r.text=text; r.font.size=Pt(sz); r.font.color.rgb=col or L; r.font.name="Calibri"

def add_full_screenshot(prs, title, img_path, subtitle=None, title_color=W):
    """Add a slide with title + full-width screenshot that fits perfectly."""
    s = prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s, title, 0.3, 0.08, 12.7, 0.5, sz=20, c=title_color, b=True)
    if subtitle:
        _t(s, subtitle, 0.3, 0.45, 12.7, 0.3, sz=11, c=G)

    if not os.path.exists(img_path):
        _t(s, f"[Image not found: {os.path.basename(img_path)}]", 2, 3, 9, 1, sz=14, c=RED, a=PP_ALIGN.CENTER)
        return s

    im = PILImage.open(img_path)
    iw, ih = im.size

    # Available area: full width, below title
    avail_w = SW - 0.4  # 0.2 margin each side
    avail_h = SH - 0.85  # below title
    img_top = 0.75

    # Scale to fit
    scale_w = avail_w / (iw / 143.0)  # 143 dpi
    scale_h = avail_h / (ih / 143.0)
    scale = min(scale_w, scale_h, 1.0)

    final_w = (iw / 143.0) * scale
    final_h = (ih / 143.0) * scale

    # Center horizontally
    img_left = (SW - final_w) / 2

    s.shapes.add_picture(img_path, Inches(img_left), Inches(img_top),
                         Inches(final_w), Inches(final_h))
    return s


def main():
    prs = Presentation(); prs.slide_width = Inches(SW); prs.slide_height = Inches(SH)

    # ═══ 1: TITLE ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"PDAC Multi-Modal Knowledge Graph",0.5,1.0,12.3,0.8,sz=38,b=True,a=PP_ALIGN.CENTER)
    _t(s,"Integrated Clinical Decision Support for Pancreatic Cancer",0.5,2.0,12.3,0.5,sz=20,c=CYAN,a=PP_ALIGN.CENTER)
    for i,(l,c) in enumerate([("VKG",BLUE),("TKG",GREEN),("MMKG",AMBER)]):
        _bd(s,l,4.2+i*1.8,3.3,1.3,0.45,bgc=c,sz=14)
    _t(s,"281 Pancreas  +  131 Liver  +  11 Multi-Organ  +  20 PDAC Patients",0.5,4.5,12.3,0.4,sz=14,c=G,a=PP_ALIGN.CENTER)
    _t(s,"MICCAI 2026",0.5,5.5,12.3,0.4,sz=14,c=G,a=PP_ALIGN.CENTER)

    # ═══ 2: VKG Landing ═══
    add_full_screenshot(prs, "VKG: CT Scan 3D Visualization",
        os.path.join(SL, "01_vkg_landing.png"),
        "Task07 Pancreas | LiTs Liver Tumor | FLARE23 Multi-Organ — switchable datasets", BLUE)

    # ═══ 3: VKG Previews (top) ═══
    add_full_screenshot(prs, "VKG: CT Case Previews & LiTs Liver Cohort",
        os.path.join(SL, "vkg_previews_p1.png"),
        "Task07 Case-2 (Head), Case-5 (Tail), Case-8 (Body) — 3D reconstructions", BLUE)

    # ═══ 4: VKG Previews (bottom - LiTs) ═══
    add_full_screenshot(prs, "VKG: LiTs Liver Tumor Segmentation Cohort",
        os.path.join(SL, "vkg_previews_p2.png"),
        "131 abdominal CT volumes with liver + liver-tumor segmentations", RED)

    # ═══ 5: VKG CT Images ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"VKG: Multi-Cohort CT Imaging Evidence",0.3,0.1,10,0.5,sz=22,c=BLUE,b=True)
    for i,(cid,fn) in enumerate([("Case-2","pancreas_006.png"),("Case-5","pancreas_035.png"),("Case-8","pancreas_070.png")]):
        p=os.path.join(BASE,cid,fn)
        if os.path.exists(p): s.shapes.add_picture(p,Inches(0.3+i*4.3),Inches(0.6),Inches(4.0))
    _t(s,"Task07: Pancreatic Head / Tail / Body — 3D Reconstructions",0.3,4.0,12.7,0.3,sz=12,c=BLUE,a=PP_ALIGN.CENTER)
    for i,v in enumerate(["snap_ax.png","snap_cor.png","snap_sag.png"]):
        p=os.path.join(BASE,"LiTs","cases","LiTs-1",v)
        if os.path.exists(p): s.shapes.add_picture(p,Inches(0.3+i*4.3),Inches(4.4),Inches(4.0))
    _t(s,"LiTs-1: Liver (pink) + Liver Tumor (red) — Axial / Coronal / Sagittal",0.3,7.0,12.7,0.3,sz=12,c=RED,a=PP_ALIGN.CENTER)

    # ═══ 6: TKG Patient Explorer (top) ═══
    add_full_screenshot(prs, "TKG: Patient Explorer — Demographics, Staging, Treatment",
        os.path.join(SL, "tkg_patient_p1.png"),
        "20 PDAC patients from UCSF CORAL de-identified oncology notes", GREEN)

    # ═══ 7: TKG Patient Explorer (bottom) ═══
    add_full_screenshot(prs, "TKG: Clinical Summary & KG Subgraph",
        os.path.join(SL, "tkg_patient_p2.png"),
        "Per-patient knowledge graph subgraph + clinical detail tabs", GREEN)

    # ═══ 8: TKG Knowledge Graph ═══
    add_full_screenshot(prs, "TKG: Full Knowledge Graph — 300+ Nodes",
        os.path.join(SL, "tkg_kg.png"),
        "Patients, tumors, treatments, metastasis sites, vascular involvement — all connected", GREEN)

    # ═══ 9: TKG Clinical Queries (top) ═══
    add_full_screenshot(prs, "TKG: Clinical Queries with Evidence Trails",
        os.path.join(SL, "tkg_queries_p1.png"),
        "13 structured queries — liver mets, FOLFIRINOX, vascular involvement, free-text search", GREEN)

    # ═══ 10: MMKG Query Engine (header + 3D) ═══
    add_full_screenshot(prs, "MMKG: Query Engine — 3D Reconstruction + Tumor Slices + KG",
        os.path.join(SL, "mmkg_default_p1.png"),
        "Cohort query: Borderline resectable with vascular involvement  |  3-layer evidence per patient", AMBER)

    # ═══ 11: MMKG (CORAL + LiTs) ═══
    add_full_screenshot(prs, "MMKG: CORAL Clinical Evidence + LiTs Liver Imaging",
        os.path.join(SL, "mmkg_default_p2.png"),
        "Highlighted clinical terms (red) + Phenotype Bridge + LiTs 3D liver + tumor slices", AMBER)

    # ═══ 12: MMKG (FLARE23 + bottom) ═══
    add_full_screenshot(prs, "MMKG: FLARE23 Multi-Organ + Integrated KG",
        os.path.join(SL, "mmkg_default_p3.png"),
        "FLARE23 multi-organ anatomy layer + cohort treatment distribution + outcome tracking", AMBER)

    # ═══ 13: MMKG Cohort Analytics (metrics) ═══
    add_full_screenshot(prs, "MMKG: Cohort Analytics — Multi-Dataset Metrics",
        os.path.join(SL, "mmkg_cohort_p1.png"),
        "CORAL Patients | Task07 281 | LiTs 131 | FLARE23 11 | KG Nodes | NLP vs KG Concordance", AMBER)

    # ═══ 14: MMKG Cohort Analytics (charts) ═══
    add_full_screenshot(prs, "MMKG: Treatment Distribution & Resectability",
        os.path.join(SL, "mmkg_cohort_p2.png"),
        "Treatment pie chart + Resectability stratification + Outcome tracking", AMBER)

    # ═══ 15: MMKG Cohort Analytics (KG + guidelines) ═══
    add_full_screenshot(prs, "MMKG: Full Integrated Knowledge Graph + NCCN Guidelines",
        os.path.join(SL, "mmkg_cohort_p3.png"),
        "Complete KG visualization + NCCN 2026 treatment guideline concordance", AMBER)

    # ═══ 16: 5 Best Queries ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"5 Recommended Demo Queries",0.5,0.2,12,0.6,sz=28,c=W,b=True)
    _t(s,"Type these in the Custom Query box — each shows unique patients with no duplicates",0.5,0.75,12,0.3,sz=13,c=G)
    queries = [
        ("1","Whipple surgery lymph node recurrence","13 patients match | ALL post-Whipple patients RECURRED",RED),
        ("2","locally advanced portal vein invasion","4 patients | 67% achieved STABLE disease despite vessel invasion",AMBER),
        ("3","borderline resectable SMA surgical decision","9 patients | 5.2cm tumor STABLE on chemo — surgery vs chemo dilemma",PURPLE),
        ("4","liver metastasis FOLFIRINOX chemotherapy","13 patients | 0% FOLFIRINOX response in liver-met subgroup",BLUE),
        ("5","multi-vessel vascular encasement aggressive","Worst anatomy yet STABLE — liver mets, NOT vessels, predict failure",INDIGO),
    ]
    for i,(num,query,result,col) in enumerate(queries):
        y = 1.3 + i * 1.15
        _bd(s,f"Q{num}",0.4,y,0.5,0.4,bgc=col,sz=12)
        _t(s,query,1.1,y,6,0.4,sz=15,c=W,b=True)
        _t(s,result,1.1,y+0.38,11,0.35,sz=12,c=G)

    _t(s,"Key Insight: Liver metastasis (0% response), NOT vascular involvement (67% stable),\nis the strongest predictor of treatment failure in PDAC",
       0.5,6.3,12.3,0.8,sz=15,c=CYAN,b=True,a=PP_ALIGN.CENTER)

    # ═══ 17: Live Demo ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"Live Demo & Discussion",0.5,1.5,12.3,0.8,sz=36,b=True,a=PP_ALIGN.CENTER)
    _t(s,"http://localhost:8503",0.5,2.5,12.3,0.6,sz=28,c=CYAN,a=PP_ALIGN.CENTER)
    _t(s,"PDAC Multi-Modal KG Platform  |  MICCAI 2026",0.5,6.2,12.3,0.4,sz=14,c=G,a=PP_ALIGN.CENTER)

    out = os.path.join(BASE, "PDAC_MMKG_Demo_v4.pptx")
    prs.save(out)
    print(f"Saved: {out} ({os.path.getsize(out)/1e6:.1f} MB)")
    print(f"Total slides: {len(prs.slides)}")


if __name__ == "__main__":
    main()
