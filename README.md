# AirwayTwin — Airway Digital Twin

The **Airway** application domain: paediatric dynamic airway CT, HD airway
endoscopy, and a reference bronchial atlas, brought together into measurable 3D
and 4D airway models.

Split out from [MMKG](https://github.com/AKSB0567/MMKG), which is now dedicated
to the abdomen. The two repositories are the two application domains; each
carries one or more applications.

> Research prototype. Not for clinical decision-making. Source imaging is
> patient data and is never committed here.

---

## Applications

| Branch | Application | Research problem |
|---|---|---|
| [`digital-twin`](https://github.com/AKSB0567/AirwayTwin/tree/digital-twin) | Clinical GENESIS console | Can a clinician be given a recognition → segmentation → planning workflow over a dynamic airway study, in a form usable at the bedside? |
| [`endoscopy-3d`](https://github.com/AKSB0567/AirwayTwin/tree/endoscopy-3d) | Endoscopy 3D reconstruction | Can HD airway endoscopy be reconstructed into faithful, metrically scaled 3D — and how do we know it is measuring rather than inventing? |
| [`reference-4d`](https://github.com/AKSB0567/AirwayTwin/tree/reference-4d) | Reference atlas and 4D | A reference bronchial tree and per-phase airway models from the cine, for comparison against a patient. |
| [`platform/app-shell`](https://github.com/AKSB0567/AirwayTwin/tree/platform/app-shell) | Shared shell | The Streamlit shell the modules plug into: lazy navigation, caching, local serving. |

---

## The measure / experience distinction

The work divides along one line, and it is worth stating before any number is
quoted:

- **Measure** — reconstructions that are faithful to the patient. Structure
  from motion over real endoscopy, CT-derived airway casts, cross-sections.
  These may be measured against.
- **Experience** — generative or interpolated views built for navigation and
  explanation. These may be looked at, and must never be measured against.

A validated result carries which layer it came from. The endoscopy
reconstruction work in particular was validated against ground-truth trajectories
rather than assumed correct, and one avenue — diffusion as a front end for
structure from motion — was measured, found to destroy keypoints, and abandoned.

---

## Quick start

```bash
pip install -r requirements.txt

python serve_local.py          # every app on 127.0.0.1, no tunnel
python serve_local.py --list
```

Everything binds `127.0.0.1`. Streamlit's default binds every interface, which
on a shared network exposes the app the moment it starts.

```bash
git clone -b endoscopy-3d https://github.com/AKSB0567/AirwayTwin.git
```

---

## Inherited state — read before working here

These branches were split out of the MMKG repository whole, so each still
carries the shared application monolith `integrated_app.py`, in which every
module of both domains lives inline. The airway modules are branches inside that
file rather than separate importable modules.

That means:

- The abdominal modules' code is still present in these branches, unused.
- Carving the airway modules out into standalone files is a **refactor that has
  not been done**, not an oversight of the split.
- Until it is, treat `integrated_app.py` as shared surface and prefer adding
  airway code in dedicated modules (`airway3d/`, `endoscopy_*.py`,
  `airway_twin_module.py`) that the monolith calls into.

Datasets and model checkpoints are never committed. Patient imaging carries
burned-in identifiers in places and must be de-identified before it leaves a
machine.

---

## Data

| Source | What | Note |
|---|---|---|
| Paediatric dynamic airway CT | 4D collapse study across PEEP levels | mislabelled on arrival; **not** cardiomyopathy data |
| HD airway endoscopy | ~15 subjects, two visits, per-scope calibration video | different subjects from the CT cohort — a matching visit label is not a shared patient |
| Reference atlas | bronchial tree and lumen casts | external, redistributable per its own terms |
| TCIA 4D-Lung | respiratory 4D-CT, ten phases | 3 mm slices — too coarse to segment airways reliably |

The three modalities are **different subjects**. Any cross-modality claim needs
an explicit matching argument, not a shared identifier.
