# CMH 4D Airway — research, what we built, and the full option map

*Reconstructing a dynamic 3D airway from the pediatric dynamic-airway-CT (PEEP 5/7/8) study.*

---

## 1. What the data actually is (inventory)

No raw DICOM, no Hounsfield units, no 3D-model/mesh file. Per pressure (PEEP 5, 7, 8):

| Asset | What it is | Use |
|---|---|---|
| `Axial PEEP N.avi` (960 frames) | **15 temporal phases × 64-slice axial sweep** — verified real 4D | dynamic motion |
| `Axial.avi`, `Axial_1/2/3.avi` (105–240 fr) | higher-res spatial **z-sweeps** | clean 3D volume per pressure |
| 15 VR rotation JPGs + `Reconstruction.avi` | workstation's segmented airway **tree** (trachea+carina+mainstems+lobar), tan-on-black | renders only, no mesh |

**Key discovery:** the `Axial PEEP N.avi` cines are structured **15 × 64** (autocorrelation period exactly 64; 960 = 15×64). That is genuine 4D — ~15 timepoints, not 3 static states. **Confirmed coherent:** the trachea lumen area rises and falls smoothly across the 15 phases (lag-1 autocorrelation ≈ **0.80** for PEEP 7 and 8 — random noise would be ~0). PEEP 5 is noisier (it's the odd wider 1190×421 cine).

Hard limits that never change: 8-bit, lung-windowed, JPEG-compressed video → **no true HU, no slice spacing**; the segmented tree exists **only as 2D renders**; single GTX 1080 Ti (11 GB).

---

## 2. What we built — "CMH 4D Airway" tab (8th tab)

A real dynamic airway, data-faithful in its **motion**:
1. Reconstruct **one clean trachea centerline** from the high-res z-sweep.
2. **Measure** the per-phase lumen signal from the 960-frame cine (the real motion).
3. Render the trachea as a tube whose **radius pulses with that measured signal** across the 15 phases.

→ The airway visibly **expands and contracts with the actual dynamic** (PEEP 7/8 show a clean expand-then-contract cycle). **Shape = the reconstruction; motion timing/pattern = the data** (amplitude magnified ~2.6× so an ~8% caliber change is visible). Labeled non-clinical. *(Per-phase independent segmentation of the coarse 64-slice volumes was tried first and abandoned — it jittered/came out mostly empty.)*

This sits alongside the earlier airway work: the **trachea cast across PEEP** (3D PEEP tab), the **VR-vs-3D compare**, the **PEEP scrub + caliber tables**, and the 4D-Lung segmented trees.

---

## 3. The research (deep web review — 104 agents, 22 primary sources, 25/25 claims verified)

The literature splits into two camps with very different feasibility on *our* data:

**Camp A — diffusion-prior CT reconstruction** (DiffusionMBIR, Song et al. score-based, GMSD, DPER, DiffusionBlend, SWORD). Rebuilds 3D CT from as few as 2–8 projection views / 90° limited angle. **But every method consumes raw sinogram/projection data + a known CT forward operator + an in-HU prior** (verified 3-0). → **Not usable on 8-bit video with no HU/projections.** *Compute is not the gate — SWORD literally ran on a GTX 1080 Ti — the data modality is.* Becomes the data-faithful high-res path **only if raw DICOM/projections are recovered**.

**Camp B — generative few-view 3D + temporal interpolation** (runnable on our assets):
- **GaussianObject** (SIGGRAPH Asia 2024, [chensjtu/GaussianObject](https://github.com/chensjtu/GaussianObject)) — 3D from ≥4 views (we have 15), object-centric, maskable; **best candidate to rebuild the branching tree from the VR renders.** Use CF-GaussianObject (DUSt3R) for poses (fixes why naive space-carving failed: non-uniform rotation).
- **FB-Diff** (ICCV 2025, [arXiv 2507.04547](https://arxiv.org/abs/2507.04547)) — start/end latent-diffusion temporal interpolation, validated on 4D-Lung; for *smoothing/synthesizing* in-between motion. Needs a 4D training corpus + assumes periodic motion → adaptation, not drop-in.
- **Avoid SV3D / InstantMesh as primaries** — both take a *single* image (can't use the 15 real views); InstantMesh's FlexiCubes is self-admittedly weak on thin tubular branches.
- **Unavoidable caveat:** every Camp-B model has a diffusion "repair" stage trained on natural objects (Objaverse/SD-1.5) that **invents unseen geometry** — demo-only, clinically invalid, must be labeled synthetic.

**Under-covered / gaps:** no 2025–26 "world-model"/SVD-specific method survived verification; **no airway/tubular-aware generative method exists** (all use natural-object priors → thin-branch hallucination risk).

---

## 4. The full option map — had, taken, could have

| Option | Status | Verdict |
|---|---|---|
| 3 static PEEP states only | superseded | undercount — the cines hide 15 phases |
| **Real 4D from cine (pulsing cast)** | **DONE** ✓ | data-faithful motion; trachea-level; what we shipped |
| Per-phase independent segmentation | tried, dropped | 64-slice volumes too coarse → empty/jitter |
| Space-carving the 15 VR renders → tree | tried, failed | rotation non-uniform (IoU 0.51) → blob |
| **GaussianObject on the 15 renders → tree** | **recommended next** | best shot at the branching tree; hallucination-labeled |
| FB-Diff temporal smoothing of the phases | optional | nice-to-have; needs training; our motion is already real |
| TotalSegmentator on pseudo-HU video | tried, crashed | needs real HU |
| **Camp-A diffusion-CT (DiffusionMBIR/DPER/…)** | **reserved** | the faithful high-res path — *only if raw DICOM/projections obtained* |
| SV3D / InstantMesh | rejected | single-image mismatch + thin-branch weakness |

---

## 5. What to do next (ranked)

1. **Ship #2** (done) — real 4D motion tab. Faithful, fast, in the demo.
2. **GaussianObject for the branching tree** — the one generative step worth the hallucination caveat; gives the carina/mainstems/lobar branches our 8-bit segmentation can't. Label synthetic. Fits 11 GB.
3. **Chase the raw data** — ask the source for **HU-calibrated DICOM / projections**. This is the single highest-leverage move: it unlocks the entire Camp-A faithful-3D stack (runs on your 1080 Ti) and makes a true high-res 4D airway possible.
4. *(Optional)* temporal smoothing between the 15 real phases (cheap optical-flow first; FB-Diff only if you want frequency-aware motion).

**Bottom line:** the motion is real and now in the demo; the *branching tree* and *true HU 3D* are the two things still gated — one on a generative model (demo-only), the other on getting the raw scan data (faithful).
