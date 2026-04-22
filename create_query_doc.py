from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

doc = Document()

# -- Style defaults --
style = doc.styles['Normal']
font = style.font
font.name = 'Calibri'
font.size = Pt(11)
font.color.rgb = RGBColor(0x33, 0x33, 0x33)

style_h1 = doc.styles['Heading 1']
style_h1.font.size = Pt(18)
style_h1.font.color.rgb = RGBColor(0x0D, 0x1B, 0x2A)

style_h2 = doc.styles['Heading 2']
style_h2.font.size = Pt(14)
style_h2.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)

style_h3 = doc.styles['Heading 3']
style_h3.font.size = Pt(12)
style_h3.font.color.rgb = RGBColor(0x2C, 0x5F, 0x8A)


def add_placeholder(doc, label, width=Inches(5.5), height=Inches(3.0)):
    """Add a bordered placeholder box for a screenshot."""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    # Set cell dimensions
    cell.width = width
    # Border the cell
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    borders = tcPr.makeelement(qn('w:tcBorders'), {})
    for edge in ('top', 'left', 'bottom', 'right'):
        element = borders.makeelement(qn(f'w:{edge}'), {
            qn('w:val'): 'single',
            qn('w:sz'): '8',
            qn('w:color'): '94A3B8',
            qn('w:space'): '0',
        })
        borders.append(element)
    tcPr.append(borders)
    # Shading
    shading = tcPr.makeelement(qn('w:shd'), {
        qn('w:fill'): 'F1F5F9',
        qn('w:val'): 'clear',
    })
    tcPr.append(shading)
    # Inner text
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # Add spacing to create height
    pf = p.paragraph_format
    pf.space_before = Pt(50)
    pf.space_after = Pt(50)
    run = p.add_run(f"[{label}]")
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    run.font.italic = True
    run.font.bold = True
    doc.add_paragraph()  # spacer


def add_bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style='List Bullet')
    if bold_prefix:
        run_b = p.add_run(bold_prefix)
        run_b.bold = True
        p.add_run(text)
    else:
        p.add_run(text)
    return p


# ================================================================
# TITLE PAGE
# ================================================================
doc.add_paragraph()
doc.add_paragraph()
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("MMKG Query Case Studies")
run.font.size = Pt(26)
run.bold = True
run.font.color.rgb = RGBColor(0x0D, 0x1B, 0x2A)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("Three Representative Queries for MICCAI Paper Figures")
run.font.size = Pt(14)
run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

doc.add_paragraph()
desc = doc.add_paragraph()
desc.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = desc.add_run(
    "Multi-Modal Knowledge Graph (MMKG) for Pancreatic Ductal Adenocarcinoma\n"
    "Integrating 3D CT Imaging (VKG), Clinical Notes (TKG), and Phenotype-Driven Fusion"
)
run.font.size = Pt(11)
run.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

doc.add_paragraph()
doc.add_paragraph()

# Overview table
overview = doc.add_table(rows=4, cols=4)
overview.style = 'Light Grid Accent 1'
overview.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["Case", "Query ID", "Type", "Clinical Focus"]
for i, h in enumerate(headers):
    cell = overview.cell(0, i)
    cell.text = h
    cell.paragraphs[0].runs[0].bold = True
rows_data = [
    ["Case 1", "Query 21", "Imaging-to-Clinical (I2C)", "Resectability Assessment"],
    ["Case 2", "Query 14", "Clinical-to-Imaging (C2I)", "Treatment Response Monitoring"],
    ["Case 3", "Query 19", "Imaging-to-Clinical (I2C)", "Complication Prediction"],
]
for r, row_data in enumerate(rows_data):
    for c, val in enumerate(row_data):
        overview.cell(r + 1, c).text = val

doc.add_page_break()

# ================================================================
# CASE 1: QUERY 21
# ================================================================
doc.add_heading("Case 1: Vascular Encasement and Resectability Assessment", level=1)

doc.add_heading("Query Information", level=2)
# Query card
qt = doc.add_table(rows=4, cols=2)
qt.style = 'Light List Accent 1'
qt.alignment = WD_TABLE_ALIGNMENT.CENTER
labels = ["Query ID:", "Type:", "Title:", "Full Query:"]
values = [
    "21",
    "Imaging-to-Clinical (I2C)",
    "Vascular Encasement \u2192 Resectability",
    "How does vascular encasement on CT determine resectability classification?"
]
for i in range(4):
    qt.cell(i, 0).text = labels[i]
    qt.cell(i, 0).paragraphs[0].runs[0].bold = True
    qt.cell(i, 0).width = Inches(1.5)
    qt.cell(i, 1).text = values[i]
    qt.cell(i, 1).width = Inches(4.5)

doc.add_paragraph()

# --- Clinical Background ---
doc.add_heading("Clinical Background", level=2)
p = doc.add_paragraph()
p.add_run(
    "Vascular encasement is one of the most critical imaging findings in pancreatic ductal "
    "adenocarcinoma (PDAC) staging. According to NCCN guidelines, the degree of tumor contact "
    "with major peripancreatic vessels\u2014including the superior mesenteric artery (SMA), celiac "
    "axis (CA), superior mesenteric vein (SMV), and portal vein (PV)\u2014directly determines "
    "resectability classification:"
)

add_bullet(doc, " (<180\u00b0 contact with SMA/CA, no vein deformity): Resectable", "Resectable")
add_bullet(doc, " (>180\u00b0 abutment of SMA/CA, or short-segment vein occlusion): Borderline Resectable", "Borderline Resectable")
add_bullet(doc, " (>180\u00b0 encasement of SMA/CA, or unreconstructable vein involvement): Locally Advanced / Unresectable", "Locally Advanced")

p = doc.add_paragraph()
p.add_run(
    "This query demonstrates the MMKG's ability to bridge what the radiologist sees on CT "
    "(the imaging phenotype of vascular encasement) to the clinical decision it drives "
    "(resectability classification and treatment pathway selection). This is the most "
    "established imaging-to-clinical correlation in PDAC and represents the gold standard "
    "use case for phenotype-driven decision support."
)

# --- What the MMKG Does ---
doc.add_heading("What the MMKG Does for This Query", level=2)

doc.add_heading("Step 1: Visual Knowledge Graph (VKG) \u2014 3D CT Analysis", level=3)
p = doc.add_paragraph()
p.add_run(
    "The system identifies patients whose CT volumes show tumors with vascular contact. "
    "The 3D reconstruction renders the pancreas (gold) and tumor (red), allowing spatial "
    "assessment of the tumor-vessel relationship. The interactive viewer enables rotation "
    "and zoom to evaluate encasement extent from multiple angles."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: 3D Reconstruction showing tumor (red) with vascular encasement \u2014 rotate to show vessel contact")
add_placeholder(doc, "SCREENSHOT: Axial CT slice with tumor overlay showing vessel abutment/encasement")

doc.add_heading("Step 2: Textual Knowledge Graph (TKG) \u2014 Clinical Note Evidence", level=3)
p = doc.add_paragraph()
p.add_run(
    "The TKG module extracts relevant clinical text from CORAL notes. For matched patients, "
    "the system highlights mentions of vascular involvement, resectability status, and "
    "treatment decisions that were influenced by the vascular findings. This provides "
    "the clinical context that explains why certain patients were classified as borderline "
    "resectable vs. locally advanced."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: CORAL clinical note with highlighted vascular involvement and resectability mentions")

doc.add_heading("Step 3: MMKG Phenotype Bridge \u2014 Integrated Results", level=3)
p = doc.add_paragraph()
p.add_run(
    "The phenotype bridge aligns the imaging phenotype (vascular encasement visible on 3D CT) "
    "with the clinical phenotype (resectability classification from clinical notes). The "
    "integrated knowledge graph shows the connected path: CT Scan \u2192 Vascular Involvement "
    "\u2192 Resectability Status \u2192 Treatment Selection. The result cards display matched patients "
    "with their 3D reconstruction, clinical data, and KG subgraph side by side."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: Full MMKG query result \u2014 patient card with 3D view + KG subgraph + phenotype bridge")
add_placeholder(doc, "SCREENSHOT: Knowledge graph visualization showing vascular encasement \u2192 resectability nodes/edges")

# --- Why This Case Is Strong ---
doc.add_heading("Why This Case Is Strong for the Paper", level=2)
add_bullet(doc, "Vascular encasement \u2192 resectability is NCCN guideline-backed \u2014 no reviewer can challenge the clinical validity", "Established ground truth: ")
add_bullet(doc, "The 3D reconstruction adds genuine clinical value (not just visualization) because vascular relationships are inherently spatial \u2014 this justifies the VKG module", "3D adds real value: ")
add_bullet(doc, "Imaging \u2192 Clinical direction is the core MICCAI territory and the most natural use case for the system", "Core MICCAI relevance: ")
add_bullet(doc, "Covers the most common clinical question in PDAC staging \u2014 reviewers will immediately recognize its importance", "Universal clinical significance: ")

doc.add_page_break()

# ================================================================
# CASE 2: QUERY 14
# ================================================================
doc.add_heading("Case 2: FOLFIRINOX Response and CT Phenotype Changes", level=1)

doc.add_heading("Query Information", level=2)
qt = doc.add_table(rows=4, cols=2)
qt.style = 'Light List Accent 1'
qt.alignment = WD_TABLE_ALIGNMENT.CENTER
labels = ["Query ID:", "Type:", "Title:", "Full Query:"]
values = [
    "14",
    "Clinical-to-Imaging (C2I)",
    "FOLFIRINOX Response \u2192 CT Phenotype Changes",
    "What imaging changes are observed in patients responding to FOLFIRINOX?"
]
for i in range(4):
    qt.cell(i, 0).text = labels[i]
    qt.cell(i, 0).paragraphs[0].runs[0].bold = True
    qt.cell(i, 0).width = Inches(1.5)
    qt.cell(i, 1).text = values[i]
    qt.cell(i, 1).width = Inches(4.5)

doc.add_paragraph()

# --- Clinical Background ---
doc.add_heading("Clinical Background", level=2)
p = doc.add_paragraph()
p.add_run(
    "FOLFIRINOX (5-fluorouracil, leucovorin, irinotecan, oxaliplatin) is the standard-of-care "
    "first-line chemotherapy for fit patients with metastatic or locally advanced PDAC. It is "
    "one of the most studied regimens in pancreatic oncology, with the landmark PRODIGE 4/ACCORD 11 "
    "trial establishing its superiority over gemcitabine monotherapy."
)

doc.add_paragraph()
p = doc.add_paragraph()
p.add_run(
    "Treatment response monitoring relies heavily on CT imaging, typically assessed using "
    "RECIST criteria. However, PDAC response to chemotherapy is notoriously difficult to assess "
    "on CT because:"
)

add_bullet(doc, "PDAC tumors are often hypodense and poorly marginated, making size measurement challenging", "Tumor boundaries are unclear: ")
add_bullet(doc, "Effective chemotherapy may cause desmoplastic reaction (fibrosis) that does not reduce measurable tumor size", "Desmoplastic response: ")
add_bullet(doc, "Standard RECIST may underestimate true treatment response in PDAC", "RECIST limitations: ")

p = doc.add_paragraph()
p.add_run(
    "This query demonstrates the MMKG's reverse-direction capability: starting from a clinical "
    "event (FOLFIRINOX treatment and response) and mapping back to the imaging phenotype patterns "
    "associated with that response. This bidirectionality is a key novelty of the MMKG framework."
)

# --- What the MMKG Does ---
doc.add_heading("What the MMKG Does for This Query", level=2)

doc.add_heading("Step 1: Textual Knowledge Graph (TKG) \u2014 Treatment & Response Extraction", level=3)
p = doc.add_paragraph()
p.add_run(
    "The TKG module first identifies patients from the CORAL clinical notes who received "
    "FOLFIRINOX and extracts their documented treatment response (stable disease, partial "
    "response, progression). The system highlights the relevant treatment mentions, cycle "
    "counts, and outcome assessments in the clinical text."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: CORAL clinical note with highlighted FOLFIRINOX treatment mentions and response assessment")

doc.add_heading("Step 2: Visual Knowledge Graph (VKG) \u2014 Imaging Phenotype Retrieval", level=3)
p = doc.add_paragraph()
p.add_run(
    "For the matched patients, the VKG module retrieves their CT volumes and generates 3D "
    "reconstructions. The system displays the imaging phenotype characteristics of FOLFIRINOX "
    "responders: tumor volume, maximum diameter, anatomical location, and morphological features. "
    "The 3D view and axial slices allow visual comparison of phenotype patterns across responders."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: 3D Reconstruction of a FOLFIRINOX-treated patient showing tumor morphology")
add_placeholder(doc, "SCREENSHOT: Axial CT slice showing tumor with measurement overlay (volume, max diameter)")

doc.add_heading("Step 3: MMKG Phenotype Bridge \u2014 Treatment-to-Imaging Mapping", level=3)
p = doc.add_paragraph()
p.add_run(
    "The phenotype bridge connects the clinical phenotype (FOLFIRINOX response) to the imaging "
    "phenotype (CT features of responders). The integrated KG visualization shows the path: "
    "FOLFIRINOX Treatment \u2192 Response Status \u2192 Patient \u2192 CT Scan \u2192 Imaging Phenotype. "
    "This reverse traversal demonstrates the system's ability to answer clinical questions "
    "using imaging evidence."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: Full MMKG query result \u2014 patient card showing treatment \u2192 imaging phenotype bridge")
add_placeholder(doc, "SCREENSHOT: Knowledge graph visualization showing FOLFIRINOX \u2192 response \u2192 CT phenotype path")

# --- Why This Case Is Strong ---
doc.add_heading("Why This Case Is Strong for the Paper", level=2)
add_bullet(doc, "Demonstrates the reverse direction (Clinical \u2192 Imaging) \u2014 proves the MMKG is bidirectional, not just a one-way lookup", "Proves bidirectionality: ")
add_bullet(doc, "FOLFIRINOX is universally recognized standard-of-care \u2014 no reviewer will question the treatment choice", "Universally accepted therapy: ")
add_bullet(doc, "Treatment response monitoring is an active research area where better tools are genuinely needed", "Active research need: ")
add_bullet(doc, "The query makes associative observations, not causal claims \u2014 defensible against statistical criticism", "Defensible framing: ")

doc.add_page_break()

# ================================================================
# CASE 3: QUERY 19
# ================================================================
doc.add_heading("Case 3: Pancreatic Head Location and Biliary Complications", level=1)

doc.add_heading("Query Information", level=2)
qt = doc.add_table(rows=4, cols=2)
qt.style = 'Light List Accent 1'
qt.alignment = WD_TABLE_ALIGNMENT.CENTER
labels = ["Query ID:", "Type:", "Title:", "Full Query:"]
values = [
    "19",
    "Imaging-to-Clinical (I2C)",
    "Head Location \u2192 Biliary Complications",
    "Which pancreatic head tumors are associated with biliary obstruction or stenting?"
]
for i in range(4):
    qt.cell(i, 0).text = labels[i]
    qt.cell(i, 0).paragraphs[0].runs[0].bold = True
    qt.cell(i, 0).width = Inches(1.5)
    qt.cell(i, 1).text = values[i]
    qt.cell(i, 1).width = Inches(4.5)

doc.add_paragraph()

# --- Clinical Background ---
doc.add_heading("Clinical Background", level=2)
p = doc.add_paragraph()
p.add_run(
    "Approximately 60\u201370% of pancreatic cancers arise in the head of the pancreas, and biliary "
    "obstruction is one of the most common presenting symptoms. The anatomical proximity of the "
    "pancreatic head to the common bile duct (CBD) means that even relatively small tumors in this "
    "location can cause clinically significant obstructive jaundice."
)

doc.add_paragraph()
p = doc.add_paragraph()
p.add_run("Key clinical considerations include:")

add_bullet(doc, "Biliary obstruction often requires urgent intervention (ERCP with stenting) before definitive treatment can begin", "Urgent intervention: ")
add_bullet(doc, "Preoperative biliary drainage is debated \u2014 some evidence suggests it increases surgical complications", "Preoperative drainage controversy: ")
add_bullet(doc, "The presence and severity of biliary obstruction affects treatment sequencing (surgery-first vs. neoadjuvant)", "Treatment sequencing impact: ")
add_bullet(doc, "Imaging can predict obstruction risk based on tumor location, size, and relationship to the CBD", "Imaging prediction value: ")

p = doc.add_paragraph()
p.add_run(
    "This query showcases the MMKG's ability to connect anatomical imaging features (tumor in "
    "pancreatic head on 3D CT) to clinical complications (biliary obstruction) and interventions "
    "(stenting). It represents a different clinical angle from Cases 1 and 2, demonstrating "
    "the system's utility for complication prediction rather than just staging or treatment monitoring."
)

# --- What the MMKG Does ---
doc.add_heading("What the MMKG Does for This Query", level=2)

doc.add_heading("Step 1: Visual Knowledge Graph (VKG) \u2014 Anatomical Localization", level=3)
p = doc.add_paragraph()
p.add_run(
    "The VKG module identifies patients with tumors localized to the pancreatic head region. "
    "The 3D reconstruction shows the spatial relationship between the tumor and surrounding "
    "anatomy. The system extracts tumor measurements (volume, maximum diameter) and centroid "
    "coordinates to confirm head localization. The axial slice viewer allows scrolling through "
    "the volume to assess the tumor's relationship to the bile duct."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: 3D Reconstruction showing pancreatic head tumor (red) within pancreas (gold)")
add_placeholder(doc, "SCREENSHOT: Axial CT slice showing head tumor with relationship to surrounding structures")

doc.add_heading("Step 2: Textual Knowledge Graph (TKG) \u2014 Biliary Complication Evidence", level=3)
p = doc.add_paragraph()
p.add_run(
    "The TKG module retrieves clinical notes for matched patients and highlights mentions of "
    "biliary obstruction, jaundice, elevated bilirubin, ERCP, stent placement, and related "
    "interventions. This provides the clinical evidence that the anatomical finding (head tumor) "
    "led to the predicted complication (biliary obstruction)."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: CORAL clinical note with highlighted biliary obstruction, jaundice, and stenting mentions")

doc.add_heading("Step 3: MMKG Phenotype Bridge \u2014 Anatomy-to-Complication Mapping", level=3)
p = doc.add_paragraph()
p.add_run(
    "The phenotype bridge connects the imaging phenotype (pancreatic head tumor on 3D CT) to "
    "the clinical phenotype (biliary complication requiring intervention). The integrated KG "
    "shows: CT Scan \u2192 Head Location \u2192 Patient \u2192 Biliary Obstruction \u2192 Stent Placement. "
    "The result cards present patients with their 3D anatomy, clinical complication history, "
    "and the KG path linking imaging to outcome."
)
doc.add_paragraph()
add_placeholder(doc, "SCREENSHOT: Full MMKG query result \u2014 patient card with 3D head tumor + biliary complication data")
add_placeholder(doc, "SCREENSHOT: Knowledge graph visualization showing head location \u2192 biliary obstruction \u2192 intervention path")

# --- Why This Case Is Strong ---
doc.add_heading("Why This Case Is Strong for the Paper", level=2)
add_bullet(doc, "Head tumors causing biliary obstruction is one of the most fundamental facts in pancreatic pathology \u2014 irrefutable clinical grounding", "Textbook anatomy: ")
add_bullet(doc, "Shows complication prediction (different from staging in Case 1 and treatment monitoring in Case 2) \u2014 demonstrates system breadth", "Different clinical angle: ")
add_bullet(doc, "The 3D view genuinely helps \u2014 spatial relationship between tumor and bile duct is a 3D problem", "3D justification: ")
add_bullet(doc, "Relevant to real clinical workflow \u2014 predicting which patients need ERCP before treatment is a daily clinical decision", "Practical clinical utility: ")

doc.add_page_break()

# ================================================================
# SUMMARY TABLE
# ================================================================
doc.add_heading("Summary: Three Cases as a Complementary Set", level=1)

p = doc.add_paragraph()
p.add_run(
    "The three selected cases were chosen to demonstrate the full breadth of the MMKG system "
    "while remaining on clinically safe ground. Together, they cover:"
)

doc.add_paragraph()
summary_table = doc.add_table(rows=4, cols=5)
summary_table.style = 'Light Grid Accent 1'
summary_table.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["", "Query Direction", "Clinical Question", "3D Value", "Reviewer Safety"]
for i, h in enumerate(headers):
    summary_table.cell(0, i).text = h
    summary_table.cell(0, i).paragraphs[0].runs[0].bold = True

data = [
    ["Case 1 (Q21)", "Imaging \u2192 Clinical", "Resectability assessment", "Tumor-vessel spatial relationship", "NCCN guideline-backed"],
    ["Case 2 (Q14)", "Clinical \u2192 Imaging", "Treatment response monitoring", "Phenotype visualization", "Standard-of-care therapy"],
    ["Case 3 (Q19)", "Imaging \u2192 Clinical", "Complication prediction", "Head-biliary anatomy", "Textbook pathology"],
]
for r, row in enumerate(data):
    for c, val in enumerate(row):
        summary_table.cell(r + 1, c).text = val

doc.add_paragraph()

doc.add_heading("Key Strengths of This Selection", level=2)
add_bullet(doc, "Cases 1 & 3 show Imaging \u2192 Clinical; Case 2 shows Clinical \u2192 Imaging \u2014 proves bidirectional querying", "Bidirectionality: ")
add_bullet(doc, "Resectability (surgical), Treatment response (oncological), Complication prediction (interventional) \u2014 three different clinical specialties benefit", "Three clinical domains: ")
add_bullet(doc, "All three cases involve well-established, guideline-backed clinical knowledge \u2014 no speculative claims", "Zero controversy: ")
add_bullet(doc, "Each case has a clear reason why 3D visualization adds value (not just decoration)", "3D justified: ")
add_bullet(doc, "All use PDAC-specific data without cross-cancer comparisons \u2014 avoids thin statistical ground", "No cross-cancer risk: ")

doc.add_paragraph()
doc.add_heading("Note on Cross-Cancer Queries", level=2)
p = doc.add_paragraph()
p.add_run(
    "Cross-cancer queries (IDs 15\u201316, 32\u201339) represent the system's most novel capability but "
    "are excluded from the showcase figures because: (1) comparing across cancer types with 20 "
    "CORAL notes is statistically thin and reviewers may challenge validity; (2) cross-cancer "
    "phenotype comparisons require stronger evidence than a system demo can provide. These "
    "queries should be mentioned as a capability in the paper text but not used as primary "
    "demonstration figures."
)

# Save
out_path = r"D:\PhD\MICCAI\pancreas - 3d\presentation - 3d CT Scan\MMKG_Query_Case_Studies.docx"
doc.save(out_path)
print(f"Saved to: {out_path}")
