# SSL Segmentation Hand-off — What we need from you

**Purpose:** Your SSL model's predictions will be plugged into our PDAC multi-modal KG demo platform. We render **ground-truth segmentations and your SSL predictions side-by-side** for every case, so reviewers can compare.

This document is the complete spec. If you can produce what's below, we can ingest with zero back-and-forth.

---

> **Splits clarification:** The 2-train / 1-val / 0-test splits shown in `ssl_handoff_*_SAMPLE.json` are **illustrative only** — they exist solely to show the JSON shape with real values. **You pick the actual splits** based on your SSL methodology (stratified k-fold, official MSD split, 70/15/15 random, whatever fits the paper). The validator only enforces that splits are internally consistent (no duplicates, no missing case_ids); it does not enforce split sizes.

## 1. Deliverables (one ZIP)

```
ssl_handoff_v1.zip
├── ssl_handoff_pancreas.json          # filled template for MSD Task07
├── ssl_handoff_lits.json              # filled template for LiTS17
├── ssl_predictions/
│   ├── pancreas/                      # one NIfTI per case
│   │   ├── pancreas_001.nii.gz
│   │   ├── pancreas_002.nii.gz
│   │   └── ...
│   ├── lits/
│   │   ├── LiTs-000.nii.gz
│   │   ├── LiTs-001.nii.gz
│   │   └── ...
│   ├── pancreas_conf/                 # OPTIONAL — softmax confidence per voxel (float16)
│   └── lits_conf/                     # OPTIONAL — same
└── ssl_models/
    ├── <arch>_pancreas_v1.pt          # checkpoint
    ├── <arch>_pancreas_v1.sha1
    ├── <arch>_lits_v1.pt
    └── <arch>_lits_v1.sha1
```

### Files we send you to start

The bundle you received contains:

| File | Purpose |
|---|---|
| `SSL_HANDOFF_REQUEST.md` | This document — read first |
| `ssl_handoff_template.json` | Empty schema. Copy and fill twice (pancreas + lits) |
| `ssl_handoff_pancreas_SAMPLE.json` | Real GT values + `<FILL>` placeholders for the SSL side. Use as worked example |
| `ssl_handoff_lits_SAMPLE.json` | Same, for LiTS |
| `validate_ssl_handoff.py` | Standalone validator. Run before sending back (see §5) |

---

## 2. The flow (5 steps)

1. Pretrain SSL model on unlabeled CT pool of your choosing → fine-tune on Task07 / LiTS split of your choosing.
2. Run inference on **every case** in train + val + test splits (we want predictions for all, not just test).
3. Compute per-case stats: voxel counts, volume cm³, max diameter mm, centroid mm — per label, on both prediction and GT.
4. Fill template twice (once per dataset). One case = one entry under `cases`.
5. ZIP + send.

---

## 3. Non-negotiables (these break our ingestion if wrong)

| Rule | Why |
|---|---|
| **case_id matches source dataset exactly.** `pancreas_001` (Task07), `LiTs-NNN` zero-padded 3-digit (LiTS, where `NNN` = `lits_index`). Not `lits_1`, not `LiTS_001`. | Our patient↔case matching joins on this key. |
| **Prediction NIfTI = single multi-label volume**, integer labels matching the `labels` block. Not per-class binary masks. | Our preprocessing reads one file, applies marching cubes per label. |
| **Prediction NIfTI has the SAME affine + shape as the source CT.** No resampling drift. | If affines differ, meshes come out mirrored or offset. |
| **Label IDs match `LABEL_CONFIG`** in `preprocess_all_cases.py` / `preprocess_lits.py`: `0=bg, 1=Pancreas/Liver, 2=Tumor`. | Renderer picks colors from label ID. |
| **`anatomic_location` strings are exact**: `PancreaticHead`, `PancreaticBody`, `PancreaticTail`, or `Unknown`. | 5 of our KG queries (Q3/Q12/Q19/Q28/Q29) filter on these strings. |
| **Provide `ground_truth` whenever it exists in the source dataset** — including test cases. We want side-by-side. | Our UI toggles GT ↔ prediction; missing GT = no comparison view. |
| **Field names in JSON: do not rename.** If you need a field we didn't define, add it under `_custom: { ... }`. | Direct ingestion into `unified_mmkg.json` ImagingCase nodes. |
| **One file per dataset.** Pancreas and LiTS in separate JSON files, even if produced by the same model. | Keeps `short_id` clean. |

---

## 4. Per-case stats — how to compute them

Use the source dataset's voxel spacing from the NIfTI header. For each label `L`:

```python
mask = (seg == L)
voxels = int(mask.sum())
voxel_volume_mm3 = float(np.prod(voxel_spacing_mm))
volume_cm3 = round(voxels * voxel_volume_mm3 / 1000.0, 2)

coords_mm = np.argwhere(mask) * voxel_spacing_mm
extent_mm = (coords_mm.max(axis=0) - coords_mm.min(axis=0)).tolist()
centroid_mm = coords_mm.mean(axis=0).tolist()
max_diameter_mm = float(max(extent_mm))
```

This matches `preprocess_all_cases.scan_all_labels()` exactly — same numbers we already use.

For `anatomic_location` (pancreas only): compute centroid X-offset of tumor relative to pancreas centroid, normalized by pancreas extent X. Positive = Head, negative = Tail, near-zero = Body. (See `preprocess_all_cases.py:69-81`.) If your SSL gives a more reliable inference, use it — just stick to the 4 canonical strings.

---

## 5. Validation before sending — run `validate_ssl_handoff.py`

A standalone validator script is included in this hand-off: **`validate_ssl_handoff.py`**.

### Run it

```bash
# Full validation (requires nibabel + numpy for NIfTI shape checks)
python validate_ssl_handoff.py ssl_handoff_pancreas.json
python validate_ssl_handoff.py ssl_handoff_lits.json

# Early schema-only check (skip NIfTI file checks — useful before predictions are all generated)
python validate_ssl_handoff.py ssl_handoff_pancreas.json --skip-files
```

### What it checks (10 categories)

| # | Category | What it looks for |
|---|---|---|
| 1 | Schema version | `schema_version == "1.1"` |
| 2 | Top-level structure | All 6 required blocks present (`dataset`, `labels`, `model`, `splits`, `overall_metrics`, `cases`) |
| 3 | Dataset identity | `dataset.short_id` is `'pancreas'` or `'lits'` |
| 4 | Label canonical names | `labels[1/2].name` match `LABEL_CONFIG` exactly |
| 5 | Placeholder cleanup | No `<FILL...>` sentinel strings left anywhere |
| 6 | Splits | All 3 splits present, no case in multiple splits, no missing case_ids |
| 7 | Case naming | `pancreas_NNN` or `LiTs-NNN` zero-padded |
| 8 | Per-case fields | Every case has `prediction`; every `has_ground_truth=true` case has all 3 GT blocks |
| 9 | `anatomic_location` (pancreas only) | Values are in `{PancreaticHead, PancreaticBody, PancreaticTail, Unknown}` |
| 10 | NIfTI files | Every declared `prediction` / `ground_truth` file exists and shape matches `shape_xyz` |

### Output legend

- `[PASS]` — check passed, no action needed
- `[WARN]` — advisory; won't block ingestion (e.g. cases not assigned to any split)
- `[FAIL]` — will break ingestion on the website side; **must fix before sending**

### Exit codes

- `0` = all checks pass (or only warnings) → safe to ship
- `1` = at least one `[FAIL]` → fix and re-run
- `2` = file not found or JSON parse error

### Example output (on a clean filled file)

```
SUMMARY: 32 pass | 0 warn | 0 fail
  READY TO SHIP. Zip predictions + JSON and send.
```

The validator is the same one we'll run on our side when we receive the ZIP. Passing it locally guarantees ingestion will not block on schema issues.

---

## 6. Coverage matrix — every website feature → which template fields satisfy it

This is our 100% sufficiency check. Every feature on the live demo is covered.

| # | Website feature | Template fields it consumes |
|---|---|---|
| 1 | VKG 3D mesh viewer (Three.js) | `prediction.relative_path` → marching cubes → `meshes.json`. Uses `labels` for colors. |
| 2 | VKG slice viewer (axial/coronal/sagittal canvas) | `ct.relative_path` + `prediction.relative_path` → windowed `volume.json`. |
| 3 | VKG clinical report w/ AJCC T-staging | `per_label_stats_pred.2.max_diameter_mm` (tumor) → T1a/b/c/T2/T3/T4 bucketing. |
| 4 | VKG STL + HTML export | Same as #1. |
| 5 | MMKG result card: 3D mesh (pancreas + tumor) | `prediction` / `ground_truth` NIfTI, `labels` block. |
| 6 | MMKG result card: tumor slice slider | Auto-derived from `volume.json` by `preprocess_tumor_frames.py` — no extra fields needed. |
| 7 | MMKG result card: CT measurements table | `per_label_stats_pred` (volume_cm³, max_diameter_mm, extent, centroid). |
| 8 | MMKG result card: KG data table | Comes from CORAL notes — independent. |
| 9 | MMKG result card: LiTS liver block | `derived_phenotype_lits.has_liver/has_tumor/liver_volume_cm3/tumor_volume_cm3`. |
| 10 | MMKG result card: patient KG subgraph | `unified_mmkg.json` ImagingCase nodes built from `derived_phenotype_*` + `dataset.short_id`. |
| 11 | MMKG canned queries Q3/Q12/Q19/Q28/Q29 (head/body/tail) | `derived_phenotype_pancreas.anatomic_location`. |
| 12 | MMKG canned queries Q4/Q11/Q18/Q22/Q24/Q25/Q30 (tumor size) | `derived_phenotype_pancreas.tumor_diameter_mm` / `tumor_volume_cm3`. |
| 13 | MMKG canned queries Q6 (liver met) | `derived_phenotype_lits.has_tumor` + patient KG (independent). |
| 14 | MMKG canned queries Q2/Q17 (multi-segment) | `derived_phenotype_pancreas.anatomic_location` per case (we aggregate across patient's matched cases). |
| 15 | MMKG dynamic free-text query (size constraints) | `derived_phenotype_pancreas.tumor_diameter_mm`. |
| 16 | Cohort analytics: Tumor Location chart | `derived_phenotype_pancreas.anatomic_location`. |
| 17 | Cohort analytics: Liver Cohort (LiTs) chart | `derived_phenotype_lits.liver_volume_cm3 / tumor_volume_cm3 / has_tumor`. |
| 18 | Patient ↔ Task07 case matching | `derived_phenotype_pancreas.anatomic_location` + `tumor_diameter_mm` + `has_tumor`. |
| 19 | Patient ↔ LiTS case matching (3-tier) | `derived_phenotype_lits.tumor_volume_cm3` + `has_tumor`. |
| 20 | Tumor-size-similar cross-modal KG edges | `derived_phenotype_pancreas.tumor_diameter_mm`. |
| 21 | Cohort indices (`case_index.json`, `lits_index.json`) | `derived_phenotype_*` (every field). |
| 22 | "Predicted by SSL" badge in UI | `model.architecture`, `model.ssl_pretrain_method`, `prediction.generated_at_iso`. |
| 23 | GT-vs-Prediction Dice display | `per_case_metrics.label_*.dice`. |
| 24 | Side-by-side GT ↔ prediction toggle | Both `prediction` and `ground_truth` blocks populated. |
| 25 | Confidence overlay (future) | `prediction.softmax_confidence_relative_path` + `uncertainty.*`. |

**Not affected by SSL** (no fields needed from you):
- TKG CORAL clinical evidence
- OWL schema browser (AMIA Case 1 tab)
- Treatment / Metastasis / CA19-9 / Demographics charts
- Patient KG subgraph relations from CORAL TTL
- Full KG visualization (vis.js)

---

## 7. How we ingest on our side (FYI — you don't have to read this)

1. Unzip into the repo root.
2. For every case in `cases`:
   - Run `preprocess_all_cases.full_process_case()` (pancreas) or `preprocess_lits.process_case()` (LiTS) **twice**: once with `prediction.relative_path` → writes to `mmkg_cache_ssl/<case>/`, once with `ground_truth.relative_path` → writes to `mmkg_cache/<case>/` (or skip if already present).
   - Drop `per_label_stats_*` + `derived_phenotype_*` directly into the case's `metadata.json` (skip recomputation).
3. Rebuild cohort indices from `derived_phenotype_*`.
4. Run `build_patient_lits_matching.py` + `preprocess_all_cases.match_patients_to_cases` if SSL phenotypes shift the matching.
5. Run `build_unified_mmkg.py` to add new ImagingCase nodes with `source_of_segmentation = "SSL: <arch>/<ssl_pretrain_method>"`.
6. Add a UI toggle: **GT | SSL | Side-by-side | Diff overlay**.

---

## 8. Questions to answer in `model.notes`

These come up during paper writing — easier to capture now than chase later.

- What input voxel spacing did SSL train on? (native NIfTI / 1mm isotropic / something else)
- Was inference run at training spacing then resampled back, or directly on native spacing?
- What HU window/level did you use for normalization?
- Any postprocessing applied (largest connected component, hole filling, morphological)?
- Known failure modes (cases that consistently score low)?
- Approx inference time per case?

---

## 9. Contact + iteration

- Send v1 by: **<FILL>**
- We'll run validation script (§5) within 24h of receipt and reply with any blockers.
- Expect 1-2 iteration rounds — small naming mismatches are common, hence the validation script.
- For new model versions (`v2`, `v3`), bump filename and overwrite. We keep all versions in `mmkg_cache_ssl_<v>`.
