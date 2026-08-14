# Phase 4 — Endoscopy 3D tab: design plan

*Design only. No app edits until approved. Branch `cmh-airway`, keep OFF `main` until you sign off (same convention as FLARE24 / prior airway work).*

## 1. Goal & v1 scope

Add a **10th top-level tab** to `integrated_app.py` that presents the new airway-endoscopy cohort as its own module: pick a patient → see the **clip → its calibration → the faithful 3D airway-lumen reconstruction** in the existing 3D viewer. Honest labels throughout (up-to-scale, dense MVS, no metric, no hallucination, *different subject from the CT airway*).

**v1 ships what we actually have now**, no over-promising:
- **All 15 scopes**: calibration is done → show it for every patient.
- **16-V1**: full dense reconstruction (the pilot) → show the 3D object.
- Other patients: marked **"reconstruction pending"** until we run the pilot across the cohort (a later batch job, not app work).

## 2. Placement & app conventions it reuses

- **Tab:** extend the `st.tabs([...])` list at `integrated_app.py:2308` with `"Airway Endoscopy 3D"` → new `mod_endo` module block (mirrors how `mod_cmh4d` / `mod_difflab` were added).
- **3D viewer:** reuse `build_threejs_viewer(meshes, label_map, opacity_map)` (`:469`). It already takes `{label_id: {"verts": float32[N,3], "faces": int32[M,3], "normals": float32[N,3], "n_verts", "n_faces"}}` and a `label_map` of `{id: {"rgb", "name", ...}}`. Our Open3D dense mesh converts to exactly this — **no new viewer code**.
- **Selectors / layout:** `st.radio(..., horizontal=True)` patient picker + `st.columns`, same as the PEEP/airway tabs.
- **Data loading:** a JSON cache loaded once (same pattern as `mmkg_cache_diffusion/diffusion_4d.json`). The app never runs COLMAP — it only reads the cache.

## 3. Data pipeline & cache (decouples heavy compute from the app)

New script **`endoscopy_ingest.py`** packages per-patient results into **`mmkg_cache_endoscopy/endoscopy_3d.json`**, which the tab reads. Schema:

```
{ "model": "COLMAP 4.0.4 SfM+MVS (CUDA)", "up_to_scale": true,
  "label_config": { "1": {"name":"airway wall","rgb":[214,169,140],"hex":"#d6a98c","show":true} },
  "cases": [ {
     "scope": "16-V1", "patient": 16, "visit": "V1",
     "calib": { "fx","fy","cx","cy", "dist":[...], "rms_px", "board":[14,13], "metric": false },
     "clip":  { "duration_s", "fps", "frame_wh":[1920,1080],
                "sample_jpg_b64": [...3-4 endoluminal frames...],
                "undistort_before_b64", "undistort_after_b64" },
     "recon": { "status":"done",             # or "pending"
                "segment":[2,16,4], "n_frames_reg":68, "reproj_px":1.31,
                "n_pts_sparse":6361, "n_pts_dense":24793,
                "mesh": {"1": {"verts_b64","faces_b64","normals_b64","n_verts","n_faces"}},
                "camera_path": [[x,y,z]...],   # scope trajectory
                "extent": [8.3,5.8,8.8] },
     "labels": ["faithful","dense MVS","up-to-scale","not clinical"] } ] }
```

- Reconstruction meshes come from `analysis_out/endoscopy/pilot/<scope>/dense/mesh_clean.ply` + `poses.json` (already produced for 16-V1).
- Calibration from `analysis_out/endoscopy/calib/<scope>.json` (all 15 done).
- Sample/undistort frames rendered once at ingest (small JPEGs, b64) so the app stays light.

## 4. Tab layout

```
[ Airway Endoscopy 3D ]
 Patient: ( 2-V1 ) (2-V2) (5-V1) ... (16-V1●recon) ... (33-V1)      # radio, ● = has 3D
 ───────────────────────────────────────────────────────────────
 col A — Endoscopy clip            col B — Scope calibration
   • 3-4 endoluminal still frames    • fx,fy,cx,cy · RMS x.xx px
   • before/after undistort pair     • 14×13 board · rational dist
   • duration / fps / HD             • "up-to-scale — square size
                                        pending; not metric"
 ───────────────────────────────────────────────────────────────
 col C — 3D airway lumen  (full width)
   • build_threejs_viewer: dense mucosa-tan surface (rotate/zoom)
   • caption: registered 68/68 frames · 24.8k dense pts · reproj 1.31px
   • honest banner (below)
   • [reconstruction pending] placeholder for not-yet-run patients
```

## 5. Honest labeling & guardrails (non-negotiable, mirrors existing airway tabs)

A fixed caption under the viewer:
> **Faithful dense multi-view-stereo** from calibrated endoscopy — geometry from real image correspondences, **no generative infill**. **Up-to-scale** (no absolute mm until a known in-frame dimension is available). Research/demo, **not clinical**. This is a **different subject** from the CT airway (PEEP) tabs — the shared "16-V1" label is coincidental, not the same patient.

Guardrails: no metric numbers shown; no cross-link to the CT airway object; "pending" patients never render an empty/garbage mesh.

## 6. Build steps (ordered) — when approved

1. `endoscopy_ingest.py` → build `mmkg_cache_endoscopy/endoscopy_3d.json` (16-V1 done-case + 14 calib-only cases). *(no app change yet; verify JSON)*
2. Add `"Airway Endoscopy 3D"` to the tab list; add the `mod_endo` block: patient radio + cols A/B + viewer in col C.
3. Mesh adapter: `mesh_clean.ply` → `{verts,faces,normals}` numpy → `build_threejs_viewer`. (Trajectory as a thin tube mesh, optional.)
4. Wire the honest caption + "pending" placeholder.
5. `/run` the app, screenshot the tab, verify 16-V1 renders + a pending case is graceful.

## 7. Roadmap (not v1)

- **Cohort reconstruction:** batch `endoscopy_pilot.py --run --gpu` across the good clips (probe-select a segment each) → flip patients from "pending" to "done".
- **Phase-gated pseudo-4D:** reconstruct one surface per breathing/phonation phase, play in sequence (the report's honest 4D). Needs a phase signal from the hospital.
- **Metric scale:** if a known in-frame object (scope OD / ETT) or the checkerboard square size arrives, add real-mm readouts.
- **Better coverage:** larynx clips (e.g. 2-V1) are more "Barbour-like" (lateral views) → likely fuller tubes than forward-advance segments.

## 8. Effort / risk

- **Low-to-moderate, low-risk to the app:** all heavy compute is offline; the tab is read-only over a JSON cache; the 3D viewer already exists. Main work is the ingest script + one tab block (~an afternoon).
- **Isolated:** new tab + new cache dir; touches nothing in the CT/MMKG paths. Stays on `cmh-airway`, off `main`, until approved.
