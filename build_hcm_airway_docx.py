"""
build_hcm_airway_docx.py
========================
Render a FULLY DE-IDENTIFIED Word summary of the dynamic 4D airway CT study
(the folder labelled "HCM data" — actually a pediatric dynamic airway-collapse
4D-CT, not cardiomyopathy).

NO PHI: this script does NOT read the source PDF or the burned-in JPGs at
runtime.  Every value below was manually transcribed from the radiology report
with all 18 HIPAA identifiers stripped — no name, MRN, DOB, dates, accession,
order/procedure IDs, phone, facility, or provider names.  No source image is
embedded (the JPG/AVI headers contain burned-in identifiers).

Output: analysis_out/AIRWAY_4DCT_DEID.docx
"""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis_out")
os.makedirs(OUT, exist_ok=True)

# --- De-identified clinical content (transcribed; no identifiers) -------------
# Airway cross-sectional area (sq.cm), max / min, measured distal to ETT tip.
MEAS = {
    "PEEP 5 cm H2O": {"Trachea": (0.27, 0.16), "Right mainstem bronchus": (0.25, 0.21),
                      "Left mainstem bronchus": (0.07, 0.04)},
    "PEEP 7 cm H2O": {"Trachea": (0.37, 0.22), "Right mainstem bronchus": (0.31, 0.19),
                      "Left mainstem bronchus": (0.12, 0.05)},
    "PEEP 8 cm H2O": {"Trachea": (0.28, 0.21), "Right mainstem bronchus": (0.32, 0.21),
                      "Left mainstem bronchus": (0.12, 0.08)},
}

# De-identified inventory of the delivered data package (per PEEP level).
INVENTORY = [
    ("Axial cine videos (full + clips)", "5 per PEEP level (15 total)"),
    ("3D airway reconstruction frames (rotation)", "15 per PEEP level (45 total)"),
    ("Airway reconstruction movie", "1 per PEEP level (3 total)"),
    ("Axial CT key-images", "3 (overview)"),
    ("Radiology report", "1 (source; excluded — contains identifiers)"),
]

GREY = RGBColor(0x66, 0x66, 0x66)


def add_table(doc, headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = str(h)
        for run in c.paragraphs[0].runs:
            run.font.bold = True
            run.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = "—" if v is None else str(v)
            for run in cells[i].paragraphs[0].runs:
                run.font.size = Pt(9)
    return t


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def note(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = GREY


doc = Document()
doc.add_heading("Dynamic 4D Airway CT — De-identified Study Summary", level=0)
sub = doc.add_paragraph()
sub.add_run("Low-dose dynamic 4D CT of the chest at graded PEEP — evaluation for "
            "tracheomalacia / bronchomalacia").italic = True
note(doc, "De-identified per HIPAA Safe Harbor. All direct identifiers removed: "
          "name, medical record number, dates, study / order / procedure identifiers, "
          "telephone, facility, and provider names. No source image is embedded "
          "(the original JPG/AVI frames carry burned-in identifiers).")

# ---- Study overview ----
doc.add_heading("Study overview", level=1)
bullets(doc, [
    "Subject: infant, male (under 1 year of age).",
    "Modality / technique: low-dose dynamic 4D CT of the chest, without intravenous contrast.",
    "Dynamic axis: imaging repeated at three ventilation pressures — PEEP 5, 7 and 8 cm H2O "
    "(the \"4D\" dimension here is applied airway pressure, not respiratory phase).",
    "Reconstructions: dynamic coronal, sagittal and 3D airway reconstructions on an "
    "independent workstation.",
    "Radiation dose: CTDIvol 3.2 mGy; DLP 37 mGy-cm (dose-reduction techniques employed).",
    "Indication: evaluate for tracheomalacia / bronchomalacia (dynamic airway collapse).",
])

# ---- Measurements ----
doc.add_heading("Airway cross-sectional measurements by PEEP", level=1)
doc.add_paragraph(
    "Cross-sectional area (sq.cm) of the trachea and mainstem bronchi at each PEEP "
    "setting, measured distal to the endotracheal tube tip. The right-hand column gives "
    "the dynamic caliber change, (max - min) / max, as a collapsibility index."
)
rows = []
for peep, segs in MEAS.items():
    for seg, (mx, mn) in segs.items():
        change = round((mx - mn) / mx * 100) if mx else None
        rows.append([peep, seg, f"{mx:.2f}", f"{mn:.2f}", f"{change}%"])
add_table(doc, ["PEEP", "Airway segment", "Max area", "Min area", "Caliber change"], rows)
note(doc, "Higher caliber change = more dynamic collapse. The left mainstem bronchus shows "
          "the greatest variability (up to ~43% at PEEP 5), consistent with the impression below.")

# ---- Findings ----
doc.add_heading("Findings (de-identified)", level=1)
bullets(doc, [
    "Airway: measurements above. Note that an endotracheal tube likely stents the trachea, "
    "so the trachea was measured distal to the tube tip.",
    "On the dynamic images, the left mainstem bronchus shows the greatest variability in "
    "overall caliber across the PEEP settings.",
    "No endobronchial polypoid change or mass within the field of view.",
    "Lungs: fairly extensive upper-lobe coarse parenchymal opacity, with parenchymal banding "
    "and multifocal bilateral cystic lung change.",
    "Mediastinum grossly unremarkable (low-dose, non-contrast technique). A feeding tube is "
    "partially visualized within the esophagus. No mediastinal gas. No pneumothorax in the "
    "field of view. No acute bony abnormality.",
])

# ---- Impression ----
doc.add_heading("Impression", level=1)
bullets(doc, [
    "Dynamic airway CT performed; cross-sectional measurements provided above.",
    "By CT, the left mainstem bronchus demonstrated the most dynamic / variable airway "
    "caliber and degree of collapse.",
    "Extensive bilateral upper-lobe parenchymal changes as described.",
])

# ---- Data package inventory ----
doc.add_heading("Delivered data package (de-identified inventory)", level=1)
doc.add_paragraph(
    "The study folder contains processed exports (cine videos and pre-rendered 3D airway "
    "views) rather than raw DICOM volumes. Counts are summarized below; original frames are "
    "excluded from this document because they contain burned-in identifiers."
)
add_table(doc, ["Asset", "Quantity"], [[k, v] for k, v in INVENTORY])

out = os.path.join(OUT, "AIRWAY_4DCT_DEID.docx")
doc.save(out)
print("Wrote", out)
