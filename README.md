# MMKG — Pancreatic Adenocarcinoma Multi-Modal Knowledge Graph Platform

A three-module clinical platform for pancreatic ductal adenocarcinoma (PDAC) research built for MICCAI:

- **VKG** — Visual Knowledge Graph (`app.py`): 3D CT scan viewer with mesh extraction (PyVista/VTK) and Three.js rendering
- **TKG** — Textual Knowledge Graph (`integrated_app.py` Module 2): CORAL clinical notes + OWL/TTL KG for 20 UCSF PDAC patients
- **MMKG** — Multi-Modal Knowledge Graph (`integrated_app.py` Module 3): cross-modal decision support combining VKG and TKG with ontology alignment (RadLex ↔ SNOMED/ICD)

## Quick start

```bash
pip install -r requirements.txt

# VKG (3D CT viewer)
streamlit run app.py --server.port 8502

# Integrated TKG + MMKG
streamlit run integrated_app.py --server.port 8503
```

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
