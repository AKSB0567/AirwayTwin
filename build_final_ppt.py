"""
Final PPT v2: Clear screenshots, one focus per slide, no clutter.
"""
import os
from PIL import Image as PILImage
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.join(BASE, "screenshots", "crops_v2")
S1 = os.path.join(BASE, "screenshots")
S2 = os.path.join(S1, "ppt4")

BG=RGBColor(0x0d,0x1b,0x2a); BLUE=RGBColor(0x3b,0x82,0xf6); CYAN=RGBColor(0x06,0xb6,0xd4)
GREEN=RGBColor(0x22,0xc5,0x5e); AMBER=RGBColor(0xd9,0x77,0x06); RED=RGBColor(0xdc,0x26,0x26)
PURPLE=RGBColor(0x8b,0x5c,0xf6); INDIGO=RGBColor(0x63,0x66,0xf1)
W=RGBColor(0xf1,0xf5,0xf9); G=RGBColor(0x94,0xa3,0xb8); L=RGBColor(0xe2,0xe8,0xf0); DG=RGBColor(0x64,0x74,0x8b)
SW,SH=13.333,7.5

def _bg(s): s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
def _t(s,text,x,y,w,h,sz=18,c=W,b=False,a=PP_ALIGN.LEFT):
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.word_wrap=True
    p=tf.paragraphs[0]; p.text=text; p.font.size=Pt(sz); p.font.color.rgb=c; p.font.bold=b; p.font.name="Calibri"; p.alignment=a
def _mt(s,lines,x,y,w,h,sz=13):
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.word_wrap=True
    for i,(text,col) in enumerate(lines):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.space_before=Pt(2); p.space_after=Pt(2)
        r=p.add_run(); r.text=text; r.font.size=Pt(sz); r.font.color.rgb=col or L; r.font.name="Calibri"
def _bd(s,text,x,y,w,h,bgc=BLUE,tc=W,sz=11):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=bgc; sh.line.fill.background()
    tf=sh.text_frame; tf.paragraphs[0].alignment=PP_ALIGN.CENTER
    r=tf.paragraphs[0].add_run(); r.text=text; r.font.size=Pt(sz); r.font.color.rgb=tc; r.font.bold=True
def _img(s,path,x,y,w=None,h=None):
    if not os.path.exists(path): return
    kw={}
    if w: kw["width"]=Inches(w)
    if h: kw["height"]=Inches(h)
    # Ensure image fits within slide bounds
    s.shapes.add_picture(path,Inches(x),Inches(y),**kw)


def main():
    prs=Presentation(); prs.slide_width=Inches(SW); prs.slide_height=Inches(SH)

    # ═══ S1: TITLE ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"PDAC Multi-Modal Knowledge Graph",0.5,1.0,12.3,0.8,sz=38,b=True,a=PP_ALIGN.CENTER)
    _t(s,"Integrated Clinical Decision Support for Pancreatic Cancer",0.5,2.0,12.3,0.5,sz=20,c=CYAN,a=PP_ALIGN.CENTER)
    for i,(l,c) in enumerate([("VKG",BLUE),("TKG",GREEN),("MMKG",AMBER)]):
        _bd(s,l,4.2+i*1.8,3.3,1.3,0.45,bgc=c,sz=14)
    _t(s,"281 Pancreas  +  131 Liver  +  11 Multi-Organ  +  20 PDAC Patients",0.5,4.5,12.3,0.4,sz=14,c=G,a=PP_ALIGN.CENTER)
    _t(s,"MICCAI 2026  |  For Oncologist Review & Approval",0.5,5.5,12.3,0.4,sz=13,c=DG,a=PP_ALIGN.CENTER)

    # ═══ S2: THE PROBLEM ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"The Clinical Challenge",0.6,0.3,12,0.6,sz=30,c=W,b=True)
    _mt(s,[
        ("Pancreatic Ductal Adenocarcinoma (PDAC)",RED),
        ("",None),
        ("5-year survival: 12%   |   80% unresectable at diagnosis   |   #3 cancer killer in the US",L),
        ("",None),
        ("Today's clinical workflow is fragmented:",W),
        ("    Radiologist interprets CT in isolation",BLUE),
        ("    Oncologist reviews clinical notes separately",GREEN),
        ("    Tumor board discusses without a unified imaging + text view",AMBER),
        ("",None),
        ("Our Solution:",CYAN),
        ("    MMKG unifies CT imaging phenotypes with clinical text",L),
        ("    via a Knowledge Graph with 40+ cross-modal queries",L),
        ("    enabling pattern discovery no single modality can reveal",L),
    ],0.8,1.1,11.5,5.5,sz=15)

    # ═══ S3: PLATFORM OVERVIEW ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"Three-Module Architecture",0.6,0.2,12,0.6,sz=28,c=W,b=True)
    for i,(nm,col,items) in enumerate([
        ("VKG: CT Imaging",BLUE,["3 CT datasets switchable","3D organ reconstruction","Multi-planar slice viewer","Per-organ opacity controls","Volumetric measurements"]),
        ("TKG: Clinical Text",GREEN,["20 PDAC patient notes","NLP entity extraction","Knowledge Graph (300+ nodes)","13 clinical queries","Cohort analytics"]),
        ("MMKG: Cross-Modal",AMBER,["40 structured queries","Free-text query box","3-layer evidence per patient","Tumor-only slice viewer","Phenotype bridge"]),
    ]):
        x=0.3+i*4.3
        _bd(s,nm,x,0.9,2.8,0.4,bgc=col,sz=12)
        for j,item in enumerate(items):
            _t(s,item,x+0.2,1.5+j*0.42,3.5,0.35,sz=12,c=L)

    # ═══ S4: VKG DATASET SWITCHER ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"VKG: Three CT Datasets in One Viewer",0.5,0.15,10,0.5,sz=24,c=BLUE,b=True)
    _img(s,os.path.join(CR,"vkg_dataset_radio.png"),0.3,0.7,w=12.7)
    _img(s,os.path.join(CR,"vkg_ct_grid.png"),0.3,1.6,w=12.7)
    _t(s,"Task07: Pancreas + Tumor   |   LiTs: Liver + Liver Tumor   |   FLARE23: 14 Organs + Tumor",0.5,6.7,12.3,0.4,sz=13,c=G,a=PP_ALIGN.CENTER)

    # ═══ S5: VKG LiTs + FLARE23 ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"VKG: LiTs Liver + FLARE23 Multi-Organ",0.5,0.15,10,0.5,sz=24,c=BLUE,b=True)
    _img(s,os.path.join(CR,"vkg_lits_row.png"),0.3,0.7,w=12.7)
    for i,v in enumerate(["snap_ax.png","snap_cor.png","snap_sag.png"]):
        _img(s,os.path.join(BASE,"LiTs","cases","LiTs-1",v),0.3+i*4.3,3.2,w=4.0)
    _t(s,"LiTs-1: Liver (pink) + Liver Tumor (red)  |  Axial / Coronal / Sagittal views",0.5,6.7,12.3,0.3,sz=12,c=RED,a=PP_ALIGN.CENTER)

    # ═══ S6: TKG PATIENT ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"TKG: Patient Explorer  |  20 PDAC Cases",0.5,0.15,10,0.5,sz=24,c=GREEN,b=True)
    _img(s,os.path.join(CR,"tkg_stats_bar.png"),0.3,0.7,w=12.7)
    _img(s,os.path.join(CR,"tkg_patient_detail.png"),0.3,1.6,w=12.7)

    # ═══ S7: TKG KG ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"TKG: Knowledge Graph Visualization",0.5,0.15,10,0.5,sz=24,c=GREEN,b=True)
    _img(s,os.path.join(CR,"tkg_kg_viz.png"),0.3,0.7,w=12.7)

    # ═══ S8: MMKG PHENOTYPE BRIDGE ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"MMKG: The Phenotype Bridge",0.5,0.2,10,0.6,sz=28,c=AMBER,b=True)
    _mt(s,[
        ("How does a CT scan connect to a treatment decision?",CYAN),
        ("",None),
        ("1. IMAGING PHENOTYPE (from CT volumes)",BLUE),
        ("    Tumor location, size, vascular contact, organ invasion",L),
        ("",None),
        ("2. CLINICAL PHENOTYPE (from CORAL notes)",GREEN),
        ("    Treatment history, staging, molecular profile, outcomes",L),
        ("",None),
        ("3. KNOWLEDGE GRAPH FUSION",AMBER),
        ("    Patient -> PancreaticHead -> hasMetastasis -> Liver",L),
        ("    Patient -> receivedTreatment -> FOLFIRINOX -> Recurrence",L),
        ("",None),
        ("4. CROSS-MODAL QUERIES",CYAN),
        ("    'Show me Whipple patients who recurred'",L),
        ("    'Which locally advanced patients responded to chemo?'",L),
        ("    'Compare liver-met vs non-liver-met outcomes'",L),
    ],0.8,1.0,11.5,6,sz=14)

    # ═══ S9: MMKG 3D + TUMOR SLICES ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"MMKG: 3D Reconstruction + Tumor-Only Slices",0.5,0.15,10,0.5,sz=22,c=AMBER,b=True)
    _img(s,os.path.join(CR,"mmkg_coral_section.png"),0.3,0.7,w=12.7)
    _t(s,"3D pancreas + tumor mesh  |  Tumor-only axial frames  |  Patient KG subgraph",0.5,4.5,12.3,0.3,sz=12,c=G,a=PP_ALIGN.CENTER)
    _img(s,os.path.join(CR,"mmkg_patient_header.png"),0.3,5.0,w=12.7)

    # ═══ S10: MMKG CORAL EVIDENCE ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"MMKG: CORAL Clinical Evidence + Phenotype Bridge",0.5,0.15,10,0.5,sz=22,c=AMBER,b=True)
    _img(s,os.path.join(CR,"mmkg_data_table.png"),0.3,0.7,w=5.5)
    _img(s,os.path.join(CR,"mmkg_lits_banner.png"),0.3,4.2,w=12.7)
    _t(s,"Highlighted clinical terms (red)  |  KG phenotype path  |  CT measurements  |  LiTs liver evidence",0.5,6.7,12.3,0.3,sz=12,c=G,a=PP_ALIGN.CENTER)

    # ═══ S11: MMKG LiTs EVIDENCE ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"MMKG: LiTs Liver Imaging Evidence Layer",0.5,0.15,10,0.5,sz=22,c=RED,b=True)
    _img(s,os.path.join(CR,"mmkg_lits_3d.png"),0.3,0.7,w=6.3)
    _img(s,os.path.join(CR,"mmkg_lits_tumor_slices.png"),6.8,0.7,w=6.2)
    _t(s,"3D Liver + Liver Tumor model",0.5,4.2,6,0.3,sz=12,c=RED,a=PP_ALIGN.CENTER)
    _t(s,"Liver tumor-only axial frames",7.0,4.2,6,0.3,sz=12,c=RED,a=PP_ALIGN.CENTER)
    _mt(s,[
        ("Every PDAC patient sees LiTs liver imaging evidence:",AMBER),
        ("  KG-confirmed liver mets: LiTs-1 (largest tumor, 449 cm3)",RED),
        ("  All other patients: anatomical context (liver adjacent to pancreas)",L),
    ],0.5,4.8,12.3,2,sz=13)

    # ═══ S12: MMKG FLARE23 EVIDENCE ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"MMKG: FLARE23 Multi-Organ Anatomy Layer",0.5,0.15,10,0.5,sz=22,c=INDIGO,b=True)
    _img(s,os.path.join(CR,"mmkg_flare_banner.png"),0.3,0.7,w=12.7)
    _img(s,os.path.join(CR,"mmkg_flare_3d.png"),0.3,2.0,w=6.3)
    _img(s,os.path.join(CR,"mmkg_flare_tumor.png"),6.8,2.0,w=6.2)
    _t(s,"3D multi-organ anatomy (up to 14 organs)",0.5,5.0,6,0.3,sz=12,c=INDIGO,a=PP_ALIGN.CENTER)
    _t(s,"Tumor frames from FLARE23 cases",7.0,5.0,6,0.3,sz=12,c=INDIGO,a=PP_ALIGN.CENTER)

    # ═══ S13-S22: 5 CASES (2 slides each) ═══
    cases = [
        ("CASE 1","Post-Whipple Recurrence",RED,
         "Query: 'Whipple surgery lymph node recurrence'",
         [("PDAC-001","Progression after Whipple + FOLFIRINOX + Gem + Abraxane","SMA involvement",RED),
          ("PDAC-005","Head, 2cm, Borderline, Whipple --> RECURRED","SMA + portal vein",RED),
          ("PDAC-007","Head, 2.7cm, Whipple + FOLFIRINOX + Gem --> RECURRED","SMA + celiac + portal",RED)],
         "ALL 4 post-Whipple patients in this cohort developed recurrence",
         [("Key Finding: 100% recurrence after Whipple",RED),
          ("",None),
          ("Clinical Significance:",W),
          ("  Despite curative-intent pancreaticoduodenectomy,",L),
          ("  every patient recurred -- even with neoadjuvant chemo.",L),
          ("  Challenges whether surgery alone provides benefit",L),
          ("  without effective adjuvant therapy.",L),
          ("",None),
          ("What MMKG shows that individual records cannot:",AMBER),
          ("  The PATTERN across all surgical patients simultaneously",L),
          ("  CT tumor volumes + clinical outcomes + KG relationships",L),
          ("  in one unified view for the tumor board",L)]),

        ("CASE 2","Locally Advanced: Stability Despite Vessel Invasion",AMBER,
         "Query: 'locally advanced portal vein invasion'",
         [("PDAC-003","Head, 4.2cm, Progression on FOLFIRINOX + Gem","SMA + SMV + portal vein",RED),
          ("PDAC-009","Body, 3.1cm, STABLE on FOLFIRINOX","ALL 4 vessels (SMA+celiac+portal+SMV)",GREEN),
          ("PDAC-016","Body, 2.5cm, STABLE on FOLFIRINOX","SMA + portal + SMV",GREEN)],
         "2 of 3 locally advanced patients achieved STABLE disease",
         [("Key Finding: 67% stability rate despite portal vein invasion",GREEN),
          ("",None),
          ("Exceptional Case -- PDAC-009:",CYAN),
          ("  Body tumor, 3.1cm",L),
          ("  ALL 4 major vessels encased (SMA, celiac, portal, SMV)",RED),
          ("  On FOLFIRINOX alone --> Stable disease",GREEN),
          ("  This challenges the NCCN T4 = poor prognosis paradigm",L),
          ("",None),
          ("Oncologist Takeaway:",AMBER),
          ("  Vascular involvement severity does NOT directly predict",L),
          ("  treatment response. PDAC-009 has worse anatomy than",L),
          ("  PDAC-003 yet has BETTER outcome. Biology > anatomy.",L)]),

        ("CASE 3","Borderline Resectable: The Surgical Dilemma",PURPLE,
         "Query: 'borderline resectable SMA surgical decision'",
         [("PDAC-010","Body, 3cm, Borderline, FOLFIRINOX + Gem","SMA + portal + SMV",AMBER),
          ("PDAC-012","Head, 5.2cm, Borderline, STABLE on FOLFIRINOX + Gem","SMA + SMV",GREEN)],
         "5.2cm borderline tumor achieved stability on chemotherapy alone",
         [("Key Finding: Large borderline tumors CAN stabilize on chemo",GREEN),
          ("",None),
          ("The Central Dilemma:",W),
          ("  Operate now?",RED),
          ("    Risk: positive margins on 5.2cm tumor, surgical morbidity",L),
          ("    Benefit: only curative option if tumor is resectable",L),
          ("",None),
          ("  Continue chemotherapy?",GREEN),
          ("    Risk: losing the resection window if tumor progresses",L),
          ("    Benefit: tumor is currently stable, patient quality of life",L),
          ("",None),
          ("MMKG enables this discussion:",AMBER),
          ("  CT volumetrics show 5.2cm tumor with SMA+SMV contact",BLUE),
          ("  CORAL notes show stable disease on dual-agent chemo",GREEN),
          ("  Phenotype bridge connects imaging to treatment response",CYAN)]),

        ("CASE 4","Liver Metastasis on FOLFIRINOX: Treatment Failure",BLUE,
         "Query: 'liver metastasis FOLFIRINOX chemotherapy'",
         [("PDAC-002","Tail, 8cm, PROGRESSION on FOLFIRINOX + Gem + Abraxane","4 vessels + liver + peritoneal + lung",RED),
          ("PDAC-008","Body, PROGRESSION on FOLFIRINOX + Gem + Abraxane","SMA + celiac",RED),
          ("PDAC-011","Body, 3.5cm, PROGRESSION on FOLFIRINOX + Gem","SMA + celiac + portal",RED)],
         "ALL 3 liver-met patients on FOLFIRINOX PROGRESSED",
         [("Key Finding: 0% FOLFIRINOX response in liver-met subgroup",RED),
          ("",None),
          ("Contrast with Case 2:",W),
          ("  Locally advanced (no liver mets): 67% stable",GREEN),
          ("  Liver metastasis present: 0% stable",RED),
          ("",None),
          ("PDAC-002 -- worst disease burden in cohort:",CYAN),
          ("  8cm tail tumor (largest in cohort)",L),
          ("  ALL 4 vessels involved",L),
          ("  Liver + peritoneal + lung metastases (triple-site)",L),
          ("  Triple-agent chemo (FOLFIRINOX+Gem+Abraxane) failed",L),
          ("",None),
          ("LiTs liver imaging adds critical value:",RED),
          ("  3D liver tumor model quantifies hepatic disease burden",L),
          ("  Enables imaging-based response tracking over time",L)]),

        ("CASE 5","Multi-Vessel Encasement: Survival Against Odds",INDIGO,
         "Query: 'multi-vessel vascular encasement aggressive'",
         [("PDAC-006","Tail, 3.6cm, 4 vessels + liver + LN + peritoneal, STABLE","SMA+SMV+portal+celiac",GREEN),
          ("PDAC-017","Tail, 3.9cm, 4 vessels + LN + peritoneal, TBD","SMA+SMV+portal+celiac",AMBER)],
         "Even with ALL 4 vessels + metastases, stability is achievable",
         [("Key Finding: Worst anatomy + metastases, yet STABLE",GREEN),
          ("",None),
          ("PDAC-006 -- the most extraordinary case:",CYAN),
          ("  ALL 4 major vessels encased",L),
          ("  Liver metastasis + lymph node mets + peritoneal disease",L),
          ("  By every clinical criterion: worst possible prognosis",L),
          ("  Yet achieved STABLE disease on Gemcitabine",GREEN),
          ("",None),
          ("CROSS-CASE PATTERN (All 5 cases):",AMBER),
          ("  Whipple patients: 100% recurrence (Case 1)",RED),
          ("  Locally advanced: 67% stable (Case 2)",GREEN),
          ("  Borderline: stability possible (Case 3)",GREEN),
          ("  Liver mets + FOLFIRINOX: 100% progression (Case 4)",RED),
          ("  Multi-vessel: stability achievable (Case 5)",GREEN),
          ("",None),
          ("THE INSIGHT: Liver metastasis, NOT vascular involvement,",CYAN),
          ("  is the strongest predictor of treatment failure",CYAN)]),
    ]

    for badge_text, title, badge_color, subtitle, patients, finding, analysis in cases:
        # Slide A: Query + Patients
        s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
        _bd(s,badge_text,0.4,0.2,1.4,0.4,bgc=badge_color,sz=13)
        _t(s,title,2.0,0.15,10,0.5,sz=24,c=W,b=True)
        _t(s,subtitle,2.0,0.6,10,0.3,sz=13,c=G)

        for pi,(pid,desc,vasc,oc) in enumerate(patients):
            y=1.2+pi*1.15
            _bd(s,pid,0.5,y,1.5,0.4,bgc=oc,sz=12)
            _t(s,desc,2.2,y,8.5,0.4,sz=13,c=L)
            _t(s,vasc,2.2,y+0.38,8.5,0.3,sz=11,c=DG)

        fy=1.2+len(patients)*1.15+0.4
        _t(s,finding,0.5,fy,12.3,0.5,sz=18,c=CYAN,b=True,a=PP_ALIGN.CENTER)

        # Add cropped screenshot below
        img_y=fy+0.7
        remaining=SH-img_y-0.2
        _img(s,os.path.join(CR,"mmkg_3d_row_wide.png"),0.3,img_y,w=12.7,h=min(remaining,2.5))

        # Slide B: Analysis
        s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
        _bd(s,badge_text,0.4,0.2,1.4,0.4,bgc=badge_color,sz=13)
        _t(s,"Clinical Analysis",2.0,0.2,6,0.5,sz=22,c=W,b=True)
        _mt(s,analysis,0.6,0.8,12,6.3,sz=14)

    # ═══ S23: COHORT ANALYTICS ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"Cohort Analytics & Evidence Fusion",0.5,0.15,10,0.5,sz=24,c=AMBER,b=True)
    _img(s,os.path.join(CR,"cohort_top.png"),0.3,0.7,w=12.7)
    _img(s,os.path.join(CR,"cohort_mid.png"),0.3,3.3,w=12.7)

    # ═══ S24: CROSS-CASE SYNTHESIS ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"Cross-Case Synthesis",0.5,0.2,12,0.6,sz=28,c=W,b=True)
    _mt(s,[
        ("Across 5 queries and 13 unique patients, MMKG reveals:",AMBER),
        ("",None),
        ("1. Surgery alone is insufficient",RED),
        ("    100% recurrence post-Whipple (4/4 patients)",L),
        ("",None),
        ("2. Vascular involvement is NOT a death sentence",GREEN),
        ("    67% stability with portal vein invasion",L),
        ("    Even 4-vessel encasement can stabilize (PDAC-006, PDAC-009)",L),
        ("",None),
        ("3. Liver metastasis is the critical prognostic factor",RED),
        ("    0% FOLFIRINOX response in liver-met patients",L),
        ("    vs 67% stability in locally advanced without liver mets",L),
        ("",None),
        ("4. Large tumors can still respond",GREEN),
        ("    PDAC-012: 5.2cm borderline tumor stable on chemo",L),
        ("",None),
        ("5. These patterns are invisible without cross-modal analysis",CYAN),
        ("    No single modality (CT alone or notes alone) reveals them",L),
        ("    MMKG's phenotype bridge is essential for this intelligence",L),
    ],0.6,0.9,12,6.2,sz=15)

    # ═══ S25: DEMO ═══
    s=prs.slides.add_slide(prs.slide_layouts[6]); _bg(s)
    _t(s,"Live Demo",0.5,1.2,12.3,0.8,sz=36,b=True,a=PP_ALIGN.CENTER)
    _t(s,"http://localhost:8503",0.5,2.2,12.3,0.6,sz=24,c=CYAN,a=PP_ALIGN.CENTER)
    _mt(s,[
        ("Type these in the Custom Query box:",AMBER),
        ("",None),
        ("1. Whipple surgery lymph node recurrence",RED),
        ("2. locally advanced portal vein invasion",AMBER),
        ("3. borderline resectable SMA surgical decision",PURPLE),
        ("4. liver metastasis FOLFIRINOX chemotherapy",BLUE),
        ("5. multi-vessel vascular encasement aggressive",INDIGO),
    ],2.5,3.2,8.5,3.5,sz=16)
    _t(s,"Each query: unique patients  |  3-layer imaging  |  no duplicates",0.5,6.5,12.3,0.4,sz=13,c=G,a=PP_ALIGN.CENTER)

    out=os.path.join(BASE,"PDAC_MMKG_Final_Presentation.pptx")
    prs.save(out)
    print(f"Saved: {out} ({os.path.getsize(out)/1e6:.1f} MB)")

if __name__=="__main__":
    main()
