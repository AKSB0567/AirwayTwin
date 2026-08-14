# MMKG — Pancreatic Adenocarcinoma Multi-Modal Knowledge Graph Platform

A three-module clinical platform for pancreatic ductal adenocarcinoma (PDAC) research built for MICCAI:

- **VKG** — Visual Knowledge Graph (`app.py`): 3D CT scan viewer with mesh extraction (PyVista/VTK) and Three.js rendering
- **TKG** — Textual Knowledge Graph (`integrated_app.py` Module 2): CORAL clinical notes + OWL/TTL KG for 20 UCSF PDAC patients
- **MMKG** — Multi-Modal Knowledge Graph (`integrated_app.py` Module 3): cross-modal decision support combining VKG and TKG with ontology alignment (RadLex ↔ SNOMED/ICD)
- **GI-OncoTwinBench (MMKG App)** — imaging-centric MMKG visualization & query application over four datasets (`integrated_app.py` tab `gioncotwin`, implemented in `gio_oncotwin_module.py`): LiTS, MSD Pancreas, FLARE22 (anatomy, tumor UNOBSERVED) and the 11-subject FLARE23 tumor cohort, with strict subject-level provenance

## Quick start

```bash
pip install -r requirements.txt

# VKG (3D CT viewer)
streamlit run app.py --server.port 8502

# Integrated platform — TKG + MMKG + GI-OncoTwinBench (open the
# "GI-OncoTwinBench (MMKG App)" tab)
streamlit run integrated_app.py --server.port 8503
```

### GI-OncoTwinBench (MMKG App) tab

One integrated query + visualization + MMKG interface over **LiTS (131)**, **MSD
Pancreas (281)**, **FLARE22 (100, anatomy only)** and **FLARE23 (11-subject tumor
cohort)**. Six sections:

- **① Datasets & Status** — per-dataset processing table, the FLARE23 11-subject
  mapping/validation table, the explicit ABSENT-vs-UNOBSERVED distinction and the
  minimum-acceptance checklist.
- **② Explorer** — the three-panel query interface. Left: query catalog, dataset
  filter and the natural-language box. Right: matching subjects with the
  explanation. Centre: the selected subject's 3D surfaces and axial/coronal/
  sagittal CT with segmentation overlay, its focused MMKG subgraph and the
  provenance / why-matched panel. **Focus a structure** highlights an organ or
  tumor in the MMKG *and* isolates it in the 3D view.
- **③ KG Explorer** — coworker UD's delivered ontology-grounded KG on its own
  terms. A **dataset radio** (Both 412 / MSD Pancreas 281 / LiTS 131) and a
  Ground-truth/Predicted toggle scope everything below them, and the section splits
  into two modes:
  - **🌐 Global graph** — the KG as a whole, at three levels of resolution.
    **Schema (T-Box)** draws the delivered ontology with each class's real instance
    count (10 classes, 8 relations, read from the graph's own census — not a
    hand-drawn diagram). **Cohort graph** collapses every patient to class level with
    counts on the nodes and edge thickness tracking them — all 412 patients are
    represented, none dropped, in ~24 nodes. **Instance graph** plots real patient
    nodes with a cap slider (10 → all 412); observation and sub-site nodes are shared
    rather than duplicated per patient, and whatever the cap drops is stated under
    the graph. Rendered by a dedicated `improvedLayout:false` vis.js view — the
    shared `build_kg_visualization` is quadratic and never settles past ~200 nodes.
  - **🔎 Query & patients** — phenotype distributions for the current scope, a
    17-query KG catalog (phenotype / anatomic site / model agreement / size), the
    matched-patient table of KG values, the per-patient delivered subgraph, and the
    ontology-grounding table. Queries defined for one dataset only (pancreatic
    sub-sites, organ Dice) are shown **disabled with the reason** rather than hidden
    or silently returning nothing.

  Every catalog query is a `QueryIR` executed by the same engine the Explorer uses,
  so there is exactly one query executor in the app and these cannot drift from it.
- **④ Compare** — side-by-side FLARE22 (anatomy, tumor UNOBSERVED) vs a
  tumor-annotated subject (FLARE23 / LiTS / MSD), stating what is comparable and
  what is unobserved.
- **⑤ Demo set** — the verified demonstration cases (≥2 per dataset), each
  re-checked at load for meshes, CT volume and a non-empty tumor label.
- **⑥ Validation** — the machine-checked §9 report: subject-level FLARE23
  organisation, CT↔mask alignment for all 11 subjects, label mappings,
  subject→KG mappings, query-result counts, FLARE22/FLARE23 identity separation
  and the ABSENT/UNOBSERVED rule.

**Query catalog (56).** 26 execute over the imaging cohorts — 7 FLARE23-specific
(the advisor's list), 11 cross-dataset, and 8 re-executed from coworker UD's OAKG
set using UD's own partial-match semantics. The 30 existing clinical CORAL queries
are catalogued in the Explorer and execute in the *MMKG: Combined Application*
module (no CORAL patient is a subject in the four imaging datasets).

#### Ontology-grounded KG for LiTS + MSD Pancreas (coworker UD)

The synthetic LiTS/Pancreas subgraph the module used to fabricate from cohort
scalars is **replaced** by UD's delivered ontology-grounded imaging KG (412
patients: 281 MSD Pancreas + 131 LiTS). Ingest it with:

```bash
.venv/Scripts/python.exe ingest_ud_kg.py     # -> mmkg_cache/ud_imaging_kg.json
```

The ingest is also the validation: it cross-checks the combined graph against the
two per-dataset graphs, aligns every patient id with the app's cohorts, asserts
UD's own provenance rules, and recomputes the Dice means from the graph
(0.9185 pancreas tumor / 0.7589 LiTS tumor / 0.9229 pancreas organ — matching
UD's README to 3 decimals). It also re-derives all 811 paired organ/tumor volumes
against the app's independently computed values: **811/811 agree**.

- **Ground truth vs predicted.** Every organ and lesion carries a parallel
  `gt_*` / `pred_*` metric pair plus `dice_score`. A **Metric view** toggle in the
  Explorer picks the half; the two are never mixed and never averaged.
- **`pred_` absent means NOT PREDICTED, never 0.** The LiTS liver organ is
  delivered ground-truth-only, so its predicted volume renders as "not predicted".
- **Observations stay ground-truth-derived.** Tumor burden, lesion multiplicity,
  organ containment and pancreatic sub-site are GT-derived in *both* views and
  are labelled as reference context when the Predicted view is active.
- **Grounding.** Organs, lesions and sub-sites carry SNOMED CT / NCIt codes,
  rendered as `alignsTo` edges in the subgraph.
- The three featured LiTS cases are addressed in the app as `LiTs-1/2/3` but are
  really LiTS indices 129/100/130; the ingest resolves that alias from
  `lits_index.json` so they are not the only cases left without a KG.
- `lits_multifocal` now reads multiplicity from UD's KG (native mask) instead of
  the app's connected-component count on the *downsampled* cache volume. The two
  disagree on 6 sub-1 cm³ LiTS lesions that downsampling splits into speckles; the
  native-mask call wins and the disagreement is reported in the result explanation.

#### Natural-language queries — compiled, not routed (`gio_query_engine.py`)

The old `parse_nl` was a keyword ladder that ROUTED a question to one of ~16 canned
queries. It ignored numbers entirely ("over 50 cm³" and "over 500 cm³" returned
identical rows), each canned query hard-coded its own dataset list, and an
unrecognised question fell through to `f23_tumors` — so a wrong answer was
indistinguishable from a right one.

Questions are now **compiled into a typed query IR and executed against all four
cohorts in a single pass**:

```
text ──compile_nl()──> QueryIR ──run_ir()──> (subjects, reasons, explanation, diag)
```

- Thresholds, units (cm³/cc/mL, mm/cm, %), ranges ("between 60 and 120"),
  phenotypes, sub-sites, Dice bands ("where did the model do badly" → Dice < 0.70),
  sort and limit are all read off the sentence and executed as written.
- **Three-valued matching.** Per predicate a subject is `ok`, `UNOBSERVED` (the
  dataset does not annotate that field at all) or `unknown` (annotatable but not
  derivable here). Only `ok`+pass enters the result; the other two are counted and
  reported, so "0 matched" is never confused with "0 exist".
- **It refuses.** With no filter, no dataset scope and no aggregate extracted, the
  engine returns nothing and says so rather than handing back all 523 subjects.
- Every token that fired is shown, and every word that did *not* become a filter is
  listed next to the answer.

`python gio_query_engine.py` runs the compiler self-test (14 cases).

**Provenance rule enforced throughout:** FLARE22 and FLARE23 are never merged into
one subject identity. FLARE22 carries no tumor class (labels 1–13), so its tumor
status is reported as **UNOBSERVED** — never ABSENT. FLARE23 adds label 14 = Tumor
(5 of 11 subjects: `FLARE23_0491` with organs+tumor, plus `0583/1047/1391/1517`
tumor-only). Tumor labels: FLARE 14, LiTS 2, MSD Pancreas 2. Label ids are not
comparable across datasets — MSD's label 1 is the pancreas while FLARE's label 1
is the liver — so organ names are always resolved through the owning dataset.

#### Rebuilding the derived data and the delivery package

The tab reads four generated JSONs. Regenerate them in this order after any
re-ingest (each is idempotent, and none touches the raw data):

```bash
.venv/Scripts/python.exe ingest_ud_kg.py                  # UD's ontology-grounded KG
.venv/Scripts/python.exe build_gio_features.py            # per-subject feature vectors
.venv/Scripts/python.exe export_clinical_query_catalog.py # the 30 clinical queries
.venv/Scripts/python.exe validate_gioncotwin.py           # the §9 validation report
.venv/Scripts/python.exe build_gio_delivery.py            # deliverables/*.md
```

Then, with the app running on 8503:

```bash
.venv/Scripts/python.exe capture_gio_screenshots.py       # deliverables/screenshots/
.venv/Scripts/python.exe record_gio_demo.py --speed 0.7   # the demonstration video
```

`deliverables/` holds the submittable documents — status tables, query catalog,
known-limitations and failed-case report, the demo-video shot list, the
screenshot pack and `GI-OncoTwinBench_demo.mp4` itself. Every number in them is
read from the same JSON the app reads, so they cannot drift from what the
application shows.

`record_gio_demo.py` drives the running app through the shot list and burns each
scene's narration in as an on-screen caption, so the video needs no voice-over.
Roughly three of its minutes are unavoidable Streamlit rerun and 3D/CT load time,
so every caption is raised *before* the interaction it describes — `--speed`
scales only the explicit holds, which is the knob for keeping the result inside
the required 3–5 minutes on a slower machine.

**Data gotcha worth knowing:** the four FLARE23 tumor-only label volumes are
float-typed and store the tumor class as `14.000000115484`, so an exact `== 14`
comparison silently yields an empty mask (a 151 cm³ tumor reads as *zero
lesions*). Round before comparing — see `build_gio_features.py::_label_eq`.
Six FLARE23 label files also ship a zeroed world-space origin while their image
carries the real one; voxel-space overlay is unaffected, but patient-space
coordinates must come from the image, never the mask.

## Data — download separately

The raw imaging data is **not** committed to this repo (too large and license-bound). Download archives:

| Archive | Contents | Approx size |
|---|---|---|
| `mmkg_pancreas_data.zip` | MSD Task07 Pancreas — 420 NIfTI volumes (`imagesTr/`, `imagesTs/`, `labelsTr/`) | ~22 GB |
| `mmkg_lits_data.zip` | LiTS17 — `ct.zip`, `seg.zip`, `cases/` (131 CT + 131 seg) | ~6 GB |
| `mmkg_cache.zip` | Pre-processed per-case metadata, meshes, tumor frames (Case-*, LiTs-*, FLARE23_*) | ~500 MB |

Extract each in the repo root so relative paths resolve:

```
<repo>/
  LiTs/
  Panceras 281/Task07_Pancreas/Task07_Pancreas/...
  mmkg_cache/Case-2/... LiTs-1/... FLARE23_0217/...
```

> **Licenses** — MSD Task07 Pancreas is CC-BY-SA 4.0 (Memorial Sloan Kettering). LiTS17 data comes from the LiTS Challenge (Bilic et al., MedIA 2023) — see the original challenge terms before redistribution.

## Metadata JSONs (tracked in repo)

- `pancreas_ct_metadata.json` — 429 cases, full NIfTI header + computed phenotype stats
- `lits_ct_metadata.json` — 131 cases, .npy stats + representative-case extension
- `mmkg_cache/case_index.json`, `lits_index.json`, `flare23_index.json` — cohort indices

Regenerate with:

```bash
python export_pancreas_ct_metadata.py
python export_lits_ct_metadata.py
```

## Repo layout

```
app.py                      # VKG — standalone 3D viewer (DO NOT MODIFY)
integrated_app.py           # TKG + MMKG — integrated platform
export_pancreas_ct_metadata.py
export_lits_ct_metadata.py
preprocess_*.py             # dataset preprocessing
build_*.py, create_*.py     # PPTX generation utilities
capture_*.py, record_*.py   # demo screen-capture utilities
requirements.txt
CORAL/                      # UCSF PDAC clinical notes (20 patients) + OWL schema + TTL KG
Case-2/, Case-5/, Case-8/   # sample CT slice thumbnails
*.json                      # indices & metadata
*.docx                      # case studies, query reference
```

## Citations

- **MSD Task07 Pancreas**: Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications 2022
- **LiTS17**: Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, Medical Image Analysis 2023
- **CORAL notes**: UCSF de-identified oncology records (research use only)
