"""
build_report_docx.py
=====================
Render the SEMIR segmentation-quality analysis (analysis_out/) into a Word
document with the figures embedded.  Output: analysis_out/SEMIR_ANALYSIS.docx
"""
import os, csv, json
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis_out")
A = json.load(open(os.path.join(OUT, "semir_analysis.json")))
ROWS = list(csv.DictReader(open(os.path.join(OUT, "semir_percase.csv"))))
ORDER = ["very small", "small", "medium", "large", "very large"]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(ds, key):
    v = [f(r[key]) for r in ROWS if r["dataset"] == ds and f(r.get(key)) is not None]
    return round(float(np.mean(v)), 3) if v else None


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


def add_fig(doc, name, caption):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        doc.add_picture(p, width=Inches(4.2))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cap.runs:
            run.font.size = Pt(8); run.font.italic = True; run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


doc = Document()
doc.add_heading("SEMIR Segmentation-Quality Analysis", level=0)
sub = doc.add_paragraph()
r = sub.add_run("Ground truth vs SEMIR prediction (graph-minor / GNN) — MSD Task07 pancreas + LiTS liver")
r.italic = True
doc.add_paragraph(
    f"Cases analyzed: 412 (281 pancreas, 131 LiTS). Connectivity 26; noise threshold "
    f"{A.get('min_cc_threshold', 20)} voxels."
)

# ---- Executive summary ----
doc.add_heading("Executive summary", level=1)
doc.add_paragraph(
    "Across both datasets recall is much lower than precision and predicted tumor volume is "
    "well below ground truth — the model finds the right location but under-fills the tumor. "
    "The dominant cause of the low Dice is missing voxels (under-segmentation), not false "
    "positives or mislocalization. Fragmentation is real and worsens with tumor size, but it is "
    "secondary. Connected-component post-processing does not help (and largest-CC hurts, "
    "especially on multifocal liver)."
)
add_table(doc, ["Dataset", "Tumor Dice", "Recall", "Precision", "Pred/GT vol", "# components", "Frag. ratio"],
          [["Pancreas (281)", mean("pancreas", "tumor_dice"), mean("pancreas", "tumor_recall"),
            mean("pancreas", "tumor_precision"), mean("pancreas", "tumor_vol_ratio"),
            mean("pancreas", "tumor_pred_ncc"), mean("pancreas", "tumor_pred_fragratio")],
           ["LiTS (131)", mean("lits", "tumor_dice"), mean("lits", "tumor_recall"),
            mean("lits", "tumor_precision"), mean("lits", "tumor_vol_ratio"),
            mean("lits", "tumor_pred_ncc"), mean("lits", "tumor_pred_fragratio")]])

# ---- Per dataset ----
DS_TITLE = {"pancreas": "Pancreas (MSD Task07)", "lits": "LiTS (liver)"}
for ds in ("pancreas", "lits"):
    doc.add_heading(DS_TITLE[ds], level=1)
    bullets(doc, [
        f"Mean tumor Dice {mean(ds,'tumor_dice')}, recall {mean(ds,'tumor_recall')}, precision {mean(ds,'tumor_precision')}.",
        f"Mean tumor volume ratio (pred/GT) {mean(ds,'tumor_vol_ratio')} → under-segmentation.",
        f"Mean predicted-tumor connected components {mean(ds,'tumor_pred_ncc')}, fragmented-voxel ratio {mean(ds,'tumor_pred_fragratio')}.",
    ])

    coh = A["cohorts"].get(ds, {}).get("tumor_size", {})
    if coh:
        doc.add_heading("Cohorts by GT tumor size", level=2)
        doc.add_paragraph(f"Quintile edges (cm³): {coh['edges_cm3']}").runs[0].italic = True
        rows = []
        for b in ORDER:
            if b in coh["bins"]:
                d = coh["bins"][b]
                rows.append([b, d["n"], d["tumor_dice"], d["tumor_recall"], d["tumor_precision"],
                             d["tumor_vol_ratio"], d["tumor_pred_ncc"], d["tumor_frag_ratio"]])
        add_table(doc, ["Cohort", "n", "Dice", "Recall", "Precision", "Vol ratio", "# CC", "Frag ratio"], rows)
        add_fig(doc, f"fig_{ds}_cohort.png", f"{DS_TITLE[ds]}: tumor Dice & recall by GT size cohort")
        add_fig(doc, f"fig_{ds}_volscatter.png", f"{DS_TITLE[ds]}: predicted vs ground-truth tumor volume")

    pp = A["postproc"].get(ds, {})
    if pp:
        doc.add_heading("Connected-component post-processing (tumor)", level=2)
        add_table(doc, ["Metric", "Before", "Largest-CC", "Min-size"],
                  [["Dice", pp["dice_before"], pp["dice_after_largest"], pp["dice_after_minsize"]],
                   ["Recall", pp["recall_before"], pp["recall_after_largest"], pp["recall_after_minsize"]],
                   ["Precision", pp["precision_before"], pp["precision_after_largest"], pp["precision_after_minsize"]]])
        add_fig(doc, f"fig_{ds}_postproc.png", f"{DS_TITLE[ds]}: tumor Dice before / after post-processing")

    mt = A["multitumor"].get(ds, {})
    if mt:
        doc.add_heading("Multi-tumor cases", level=2)
        bullets(doc, [
            f"Multi-tumor cases: {mt['n_multitumor_cases']}; mean GT lesions/case {mt['mean_gt_lesions']}, "
            f"detected {mt['mean_lesions_detected']}, lost by largest-CC filtering {mt['mean_lesions_lost_by_largest_cc']}.",
            f"True small lesions (<{A.get('min_cc_threshold',20)} vox) at risk from min-size filter: "
            f"{mt['total_true_small_cc_at_risk_from_minsize']} (vs ~{mt['total_noise_cc_removed_by_minsize_est']} "
            f"isolated-noise components) → small predicted components are overwhelmingly TRUE, not noise.",
        ])

    ex = A["examples"].get(ds, {})
    if ex.get("fragmented_good_localization"):
        doc.add_heading("Representative cases — good localization but fragmented", level=2)
        bullets(doc, [f"{e['case']}: recall {e['recall']}, {e['n_cc']} components, frag {e['frag_ratio']}, Dice {e['dice']}"
                      for e in ex["fragmented_good_localization"][:5]])
    if ex.get("undersegmented_good_localization"):
        doc.add_heading("Representative cases — good localization but under-segmented", level=2)
        bullets(doc, [f"{e['case']}: recall {e['recall']}, precision {e['precision']}, vol ratio {e['vol_ratio']}, Dice {e['dice']}"
                      for e in ex["undersegmented_good_localization"][:5]])

# ---- Diagnosis + recommendations ----
doc.add_heading("Diagnosis", level=1)
bullets(doc, [
    "recall ≪ precision in both datasets → the model misses tumor voxels (under-segmentation), not false positives.",
    "Predictions capture ~40% (pancreas) / ~54% (LiTS) of true tumor volume.",
    "Fragmentation grows with tumor size (very-large LiTS tumors → ~92 components) but is secondary to missing voxels.",
    "Post-processing does not recover Dice: largest-CC hurts (deletes true lesions), min-size is ~neutral because there is almost no isolated noise to remove.",
    "LiTS is heavily multifocal (80/131 cases, ~10 lesions each); largest-CC drops ~6 true lesions/case.",
])

doc.add_heading("Recommendations for model improvement", level=1)
bullets(doc, [
    "Rebalance the loss toward recall — Tversky / focal-Tversky (β > 0.5) or boundary loss; the model is precision-biased and leaves tumor interior/edges unfilled.",
    "Add a connectivity / topology-aware loss (e.g. clDice) to stop large tumors fragmenting.",
    "Improve large-tumor handling — larger receptive field / patch size or multi-scale context; big lesions currently break into many components.",
    "Do NOT add largest-CC post-processing. If any cleanup is used, prefer morphological closing / hole-filling and keep ALL components for multifocal liver.",
    "Multifocal-safe cleanup only — drop components by GT-plausibility / lack of support, never by raw size, to avoid deleting true small lesions.",
])

out = os.path.join(OUT, "SEMIR_ANALYSIS.docx")
doc.save(out)
print("Wrote", out)
