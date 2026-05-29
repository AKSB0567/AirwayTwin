# MMKG Demo Platform — Report

**URL:** https://mmkg-demo.ngrok.app (reserved on your ngrok Hobbyist plan)
**Local:** http://localhost:8503
**Generated:** 2026-04-24

---

## 1. Tunnel stability

The ngrok tunnel itself is reliable — Hobbyist plan has no 2-hour session cap,
and ngrok's edge network reconnects automatically on brief network blips.

**What actually breaks the demo is the local machine**, not ngrok:

| Risk | Effect | Mitigation |
|---|---|---|
| Windows sleep / lock-screen power save | Streamlit + ngrok both die; URL returns 502 until relaunch | **Power Options → Never sleep** for the demo window |
| Windows auto-reboot | Everything dies | **Pause updates** before demo (Settings → Windows Update → Pause 1 week) |
| Machine logout | Background processes killed | Stay logged in |
| WiFi drop | ngrok auto-reconnects within ~5 s | OK |
| 5 GB/month Hobbyist cap | Tunnel stops serving when exceeded | Monitor at http://localhost:4040; current cuts give ~25–30 full demo sessions |

**Re-launch after a crash:**

```powershell
# 1. Streamlit
D:\PhD\MMKG\.venv\Scripts\python.exe -m streamlit run D:\PhD\MMKG\integrated_app.py --server.port 8503 --server.address localhost --server.headless true

# 2. ngrok (domain stays reserved — same URL every time)
ngrok http 8503 --domain=mmkg-demo.ngrok.app
```

---

## 2. Data inventory

| Source | Records | Used for |
|---|---|---|
| CORAL PDAC notes | 20 de-identified UCSF oncology records | Text → NLP phenotype extraction, evidence display |
| MSD Task07 Pancreas | 281 training CT volumes + 281 labels | Per-patient 3D pancreas + tumor mesh, tumor slice slider |
| LiTS17 | 131 abdominal CT + liver/liver-tumor seg | Liver-metastasis imaging context when patient has liver mets |
| OWL schema (unified) | 485 classes / 69 object props / 59 data props | RadLex ↔ SNOMED ↔ ICD-10 ↔ MeSH ↔ FMA crosswalk |
| Unified MMKG | 1,052 nodes / 1,073 edges | Runtime graph, query engine, visualization |

**Not included** (per your request): FLARE23 multi-organ cohort.

---

## 3. Two kinds of queries

The app supports **two complementary retrieval paths** sharing the same result-card renderer.

### 3.1 Ready-made (canned) queries — 30 total

Dropdown at the top of the MMKG tab. Three categories:

- **Cohort** (10) — structured clinical filters over phenotype/KG fields.
- **I2C** (10) — *Imaging-to-Clinical*: imaging phenotypes that bridge to clinical decisions (e.g., vascular encasement → resectability, tumor size → treatment selection).
- **C2I** (10) — *Clinical-to-Imaging*: clinical facts mapped to imaging phenotypes (e.g., FOLFIRINOX response → CT phenotype, recurrence → imaging pattern).

**Audited match counts per query (of 20 CORAL patients):**

| Type | High-yield (>8 matches) | Medium (3–8) | Sparse (1–2) | Zero |
|---|---|---|---|---|
| Cohort | 3/4/7 (9, 9, 11) | 1, 2, 5, 8, 9 (6, 4, 3, 7, 5) | 0 (2), 6 (2) | — |
| I2C | 11, 12, 19, 21, 28 (9–16) | 10, 17, 18, 20, 22, 23 | — | — |
| C2I | 14, 27, 28, 29 (8–15) | 13, 24, 25, 26, 30, 31 | — | — |

**All 30 queries return at least 1 match** — no dead ends.

**Top 10 for live demo (highest match counts, reliable for variety):**

| ID | Type | Title | Matches |
|---|---|---|---|
| 11 | I2C | Tumor size → treatment selection | 16/20 |
| 12 | I2C | Anatomical location (head vs tail) → clinical decisions | 16/20 |
| 21 | I2C | Vascular encasement → resectability | 16/20 |
| 28 | C2I | Node-positive → anatomical distribution | 15/20 |
| 7 | Cohort | Vascular involvement + Gemcitabine | 11/20 |
| 14 | C2I | FOLFIRINOX response → CT phenotype | 10/20 |
| 3 | Cohort | Biliary obstruction (head mass) | 9/20 |
| 4 | Cohort | Aggressive local tumor phenotype | 9/20 |
| 19 | I2C | Head → biliary complications | 9/20 |
| 29 | C2I | Biliary → head imaging | 9/20 |

**Avoid in live demo** (sparse): Cohort 0 (Borderline + vascular, 2/20), Cohort 6 (Metastatic + liver, 2/20) — produce thin result views.

### 3.2 Dynamic semantic queries — free-text (NEW)

Text box labeled *"Dynamic Query (free text — parsed against the KG)"*. Type any clinical phrasing; the parser extracts structured filters and matches patients with **strict AND** semantics.

**How it works:**

1. User types free text.
2. Parser scans the text against a **clinical vocabulary** covering 8 KG dimensions.
3. A **transparency panel** shows exactly which filters were extracted as blue chips — no hidden logic.
4. Every matching patient gets the **same full MMKG result card** as canned queries:
   - 3D Pancreas + Tumor mesh (Task07 matched case)
   - Tumor-bearing slice slider
   - Patient-scoped KG subgraph
   - Highlighted CORAL clinical evidence with query-matched terms colorized
   - CT measurements + KG data table
   - LiTS liver-tumor evidence block (when the query or patient involves liver metastasis)

**Vocabulary the parser understands:**

| Dimension | Input keywords (examples) | Canonical value(s) |
|---|---|---|
| **Location** | `pancreatic head`, `head of the pancreas`, `head mass`, `body`, `tail`, `distal pancreas` | `PancreaticHead`, `PancreaticBody`, `PancreaticTail` |
| **Metastasis** | `liver met`, `hepatic metastasis`, `lung`, `pulmonary`, `lymph node`, `LN`, `nodal`, `node-positive` | `Liver`, `Lung`, `LymphNode` |
| **Treatment** | `FOLFIRINOX`, `FOLFOX`, `Gemcitabine`/`Gem`/`Gemzar`, `Abraxane`/`nab-paclitaxel`, `Oxaliplatin`, `Irinotecan`/`Onivyde`, `5-FU`/`fluorouracil` | `FOLFIRINOX`, `Gemcitabine`, `Abraxane`, `Oxaliplatin`, `Irinotecan`, `Fluorouracil` |
| **Vessel** | `SMA`, `superior mesenteric artery`, `SMV`, `superior mesenteric vein`, `celiac axis`, `portal vein`, `hepatic artery`, `CHA` | `SMA`, `SMV`, `Celiac Axis`, `Portal Vein`, `Hepatic Artery` |
| **Vessel (any)** | `vascular`, `vessel`, `encasement`, `abutment`, `invasion` — when no specific vessel named | Matches any vessel involvement |
| **Resectability** | `borderline`, `locally advanced`, `metastatic`, `stage IV`, `resectable`, `unresectable` | `Borderline Resectable`, `Locally Advanced`, `Metastatic`, `Resectable`, `Unresectable` |
| **Outcome** | `recurrence`, `recurred`, `progression`, `progressed`, `stable disease`, `partial response`/`partial remission` | `Recurrence`, `Progression`, `Stable Disease`, `Partial Response` |
| **Phenotype flags** | `aggressive`, `infiltrative`, `poorly differentiated`, `biliary`, `jaundice`, `stent`, `cholangitis`, `neoadjuvant`, `Whipple`/`pancreaticoduodenectomy`/`distal pancreatectomy`/`surgery` | `aggressive`, `biliary`, `neoadjuvant`, `surgery` |
| **Tumor size** | `>N cm`, `<N cm`, `large tumor` (≥4 cm), `small tumor` (≤2 cm) | Numeric min/max constraint |

**Smart context rule:** if the query mentions `metastatic` / `metastasis` / `mets`, bare words `liver` or `lung` are automatically inferred as metastasis sites (handles "metastatic disease to liver" naturally).

**Example dynamic queries (tested, with match counts):**

| Query | Parsed filters | Matches |
|---|---|---|
| `head mass biliary stent` | `PancreaticHead` + `biliary` | **9/20** |
| `pancreatic head tumor with biliary obstruction on Gemcitabine` | `PancreaticHead` + `Gemcitabine` + `biliary` | **7/20** |
| `liver metastasis FOLFIRINOX` | `Liver` + `FOLFIRINOX` | **4/20** |
| `vascular involvement Gemcitabine` | vessel-any + `Gemcitabine` | **11/20** |
| `pancreatic tail tumor Oxaliplatin` | `PancreaticTail` + `Oxaliplatin` | **3/20** |
| `neoadjuvant therapy before Whipple` | `neoadjuvant` + `surgery` | **4/20** |
| `aggressive tumor > 3 cm with progression` | `aggressive` + size ≥ 3 cm + `Progression` | **2/20** |
| `metastatic disease liver lymph node Gemcitabine Abraxane` | `Metastatic` + `Liver` + `LymphNode` + `Gemcitabine` + `Abraxane` | **1/20** |
| `stable disease on FOLFIRINOX` | `Stable Disease` + `FOLFIRINOX` | **2/20** |
| `patients with large tumor and lymph node metastasis` | `LymphNode` + size ≥ 4 cm | **3/20** |
| `recurrence after Whipple` | `Recurrence` + `surgery` | **3/20** |
| `locally advanced celiac axis` | `Locally Advanced` + `Celiac Axis` | **1/20** |

**Semantics:**

- **Within a field** = **AND**. `"FOLFIRINOX Gemcitabine"` = patients who got both.
- **Across fields** = **AND**. `"liver metastasis FOLFIRINOX"` = liver met *and* FOLFIRINOX.
- **No recognized keywords** = warning banner, no cards; user can rephrase.

---

## 4. What gets retrieved per matched patient

Every result card renders the same bundle — applies to both ready-made and dynamic queries:

| Pane | Source | Contents |
|---|---|---|
| **3D Reconstruction** | `mmkg_cache/<Case-N>/meshes.json` (Task07 Pancreas) | Marching-cubes mesh of pancreas + tumor with interactive Three.js viewer, per-organ opacity sliders, anatomic view buttons (A/P/L/R/S/I) |
| **Tumor Slices** | `mmkg_cache/<Case-N>/tumor_frames.json` | Pre-rendered PNGs of slices where tumor is present, with slider + scroll navigation. Tumor-only to keep bandwidth low. |
| **Patient Knowledge Graph** | Unified MMKG (`mmkg_cache/unified_mmkg.json`) | Patient-scoped subgraph — only this patient's Tumor, Metastases, Treatments, Outcome, Organ, MatchedCTCases. No other patients bleed in. |
| **CORAL Clinical Evidence** | `CORAL/<N>.txt` | Assessment/Plan/Impression snippet with query-matched terms highlighted red; secondary terms (tumor, pancreas, mass) in yellow |
| **Phenotype Bridge** | Query engine | The phenotype path (e.g. *"CT: Vascular encasement → Text: Resectability"*) and the specific match reasons |
| **CT Measurements & KG Data** | `mmkg_cache/<Case-N>/metadata.json` + KG | Tumor volume cm³, max diameter mm, pancreas volume, KG Location / Treatment / Metastasis / Vascular / Resectability / Outcome |
| **LiTS Liver Imaging** (conditional) | `mmkg_cache/LiTs-N/` | 3D liver + tumor mesh, liver tumor-slice slider, volume stats — **only shown when patient has `Liver` in `kg_metastasis` or the query mentions liver mets** |

---

## 5. What's possible vs. not possible

### ✅ Possible — reliable for demo

- Cohort filtering on any combination of location, metastasis, treatment, vessel, resectability, outcome, phenotype flag, tumor size.
- Retrieval with full multi-modal evidence per patient: **CT 3D + tumor slices + CORAL note + KG subgraph + LiTS liver context**.
- Ontology alignment display (RadLex ↔ SNOMED ↔ ICD-10) via the unified OWL schema — visible in the **AMIA Case 1 tab** and on Tumor/Metastasis nodes in the KG viz.
- Per-patient scoped KG (no other patients leak in) + integrated cohort KG (only matched patients + their hubs).
- Deterministic dynamic queries — parser is rule-based, no LLM hallucination risk.
- Transparent parsing: user sees exactly which filters were extracted before any results render.

### ⚠️ Known limitations — call these out if asked

- **No SPARQL endpoint.** The TTL + OWL files exist but aren't queried at runtime; queries run on the denormalized `unified_mmkg.json`. Adding a true SPARQL layer is a follow-up.
- **Dynamic parser is rule-based, not LLM-based.** It handles the clinical vocabulary above; it does NOT understand arbitrary natural-language paraphrases outside that vocab. Query `"show me everyone who did well on chemo"` won't match anything — say `"partial response on FOLFIRINOX"` instead.
- **No direct imaging-case queries.** You can't ask *"show all Task07 pancreas cases with tumor > 3 cm"* without going through a linked PDAC patient. The 429 Pancreas + 131 LiTS imaging cases are nodes in the KG but the query engine is patient-rooted.
- **Some tumor sizes in CORAL notes are NLP garbage** (picked up patient height, etc.). The 0.5–15 cm sanity guard filters the obvious ones, but 2–3 patients still have `None` for size — they won't match size-based queries.
- **Outcomes are extracted from free text**; ~6/20 patients end up as `Unknown`. Don't promise outcomes data for every patient.
- **FLARE23 is disabled** per your request. Do not promise multi-organ anatomy.
- **No real-time segmentation.** All meshes pre-computed in `mmkg_cache/`. New cases need `preprocess_all_cases.py` + `preprocess_tumor_frames.py`.

---

## 6. Recommended demo script (10 minutes)

1. **Open the app** → MMKG tab
2. **Ready query showcase:** run **Query 21** (Vascular encasement → resectability, 16 matches). Show one result card top-to-bottom: 3D mesh, tumor slider, patient KG, highlighted CORAL note, CT stats.
3. **Anatomical axis:** run **Query 12** (Head vs Tail → clinical decisions, 16 matches). Scroll through cards, note different tumor locations visible in the 3D viewer.
4. **Cross-modal bridge:** run **Query 6** (Metastatic + Liver, 2 matches) — this triggers the **LiTS liver-tumor evidence block** at the bottom of the card. Point out: "this patient has a liver met in CORAL; here's a matched LiTS case showing what such a liver tumor looks like in imaging."
5. **Dynamic query demo (the new feature):**
   - Type: `pancreatic head tumor with biliary obstruction on Gemcitabine`
   - Show the **parsed filter chips** appearing in real-time (head + Gemcitabine + biliary).
   - 7 patient cards render, each with full multi-modal bundle.
6. **Another dynamic:** `liver metastasis FOLFIRINOX` → 4 cards, all show LiTS liver block.
7. **AMIA Case 1 tab** (ontology alignment) — closes the story: the unified OWL schema bridges RadLex (imaging) ↔ SNOMED (clinical) ↔ ICD-10 (billing) for a single patient.

**Backup queries if the first one has an issue:**
- `head mass biliary stent` (9 matches, very reliable)
- `vascular involvement Gemcitabine` (11 matches)

---

## 7. Troubleshooting quick reference

| Symptom | Cause | Fix |
|---|---|---|
| URL 502 / not loading | Local Streamlit or ngrok died | Relaunch both (commands in §1) |
| Cards don't render after query | Too restrictive filters | Remove one constraint; try again |
| Dynamic query → "No structured filters extracted" | Query used unrecognized phrasing | Use vocabulary keywords from §3.2 table |
| 3D viewer shows blank | Browser blocked CDN for Three.js | Hard refresh (Ctrl+F5); check browser console |
| LiTS block missing | Patient has no Liver metastasis in KG; query doesn't mention liver | Expected behavior — LiTS is conditional |
| ngrok shows bandwidth warning | Approaching 5 GB monthly cap | Check http://localhost:4040; consider Pay-as-you-go |

---

## 8. Maintenance scripts (repo root)

| Script | Purpose |
|---|---|
| `_query_audit.py` | Count matches for all 30 ready queries against current data |
| `_parser_test.py` | Exercise dynamic parser on 15 sample queries, show parsed filters + counts |
| `build_unified_mmkg.py` | Regenerate `mmkg_cache/unified_mmkg.json` from CORAL TTL + metadata JSONs |
| `preprocess_all_cases.py` | Preprocess new Task07 cases (meshes + tumor frames) |
| `preprocess_tumor_frames.py` | Regenerate tumor-slice PNG caches |

Run `_query_audit.py` or `_parser_test.py` any time before a demo to confirm match counts haven't drifted.

---

*Platform: PDAC Multi-Modal KG | Streamlit + Plotly + vis.js + PyVista/VTK | MICCAI research context.*
