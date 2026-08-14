# Feasibility Review: 3D/4D Airway‑Lumen Reconstruction from Monocular Pediatric Airway Endoscopy

*Research/demo feasibility study. Single GTX 1080 Ti (11 GB) hard ceiling. Monocular color endoluminal video, ~15 patients (V1/V2), 1920×1080 @ ~29.97 fps. Checkerboard calibration available; physical square size not yet provided → up‑to‑scale. No CT correspondence (the 4D‑CT is a different subject). Prepared 2026‑07‑06. All load‑bearing VRAM / 4D / code claims were checked against primary sources; unverifiable items are marked **UNVERIFIED**.*

---

## 1. Bottom line

A **faithful, up‑to‑scale, single‑phase 3D surface** of the pediatric airway lumen from this monocular video is feasible on the 1080 Ti today, and it is **directly precedented on real pediatric airway data**: Barbour et al. (2025) reconstructed the pediatric larynx/subglottis from routine rigid‑endoscopy video with **stock COLMAP** and validated it at **2–4 % (0.1–0.375 mm RMSE) against same‑day CT** [1]. That is the pilot to replicate. Two hard truths bound the ambition. (a) **Metric scale is not recoverable from this dataset as described.** Knowing the checkerboard square size is *necessary but not sufficient* when the board is a separate session from the anatomy — camera intrinsics are provably invariant to the square’s physical units, so the anatomy reconstruction stays up‑to‑scale regardless [99, 105]. Every method that reports "metric" airway numbers gets scale from an external anchor you lack: same‑patient CT, or a known‑size object imaged in the same shot [1, 86, 100]. (b) **True continuous 4D (a lumen that deforms over the breathing/phonation cycle while the scope advances) is an open research problem with no usable off‑the‑shelf solution.** The one airway‑specific 4D method requires the patient’s own paired inhale/exhale CT and is validated only in simulation [89]; the general‑purpose monocular‑4D endoscopy methods that fit the problem shape (Local‑EndoGS, NRGS‑SLAM, ColonSplat) **have no released code** [34, 35, 49]. The honest 4D path here is **phase‑gated pseudo‑4D**: reconstruct one faithful static surface per respiratory/phonation phase and play them in sequence. Anything that "fills in" lumen the scope never saw (video‑diffusion novel‑view synthesis, generative 3D inpainting) **hallucinates geometry by construction, is unvalidated on any endoscopy, and mostly exceeds 11 GB** — demo‑only, and not recommended even as demo without a hallucination label [69–80].

---

## 2. Data reality check — what this data can and cannot support

| Property of the data | Consequence for reconstruction |
|---|---|
| **Monocular, single moving scope + co‑located light** | Classic monocular scale ambiguity: relative pose from the essential matrix is scale‑invariant, so structure + trajectory share one unknown global scale [105]. Co‑located near‑field light violates the distant/static‑lighting assumption most SfM/SLAM front‑ends bake in — a named failure driver [13]. |
| **Checkerboard calibration, square size unknown (separate session)** | Fixes **intrinsics + distortion** (shape), **not** the anatomy reconstruction’s scale [99, 105]. Up‑to‑scale is the ceiling until an in‑shot known length appears. Your 16‑V1 calibration (OpenCV `findChessboardCorners`, 14×13 inner corners, 41 views, **RMS 0.63 px**, rational model) is already an excellent intrinsic solve — better than published endoscope calibration RMS of 2.8–3.6 px [97] — and is a ready pilot input. |
| **No CT correspondence (different subject)** | Removes the single most reliable scale/deformation anchor used in the bronchoscopy literature [1‑as‑checker, 86, 89, 91, 104]. CT‑registration fallbacks are **unavailable** here. |
| **Textureless wet mucosa + specular highlights + secretions + motion blur** | The dominant failure regime for feature matching, SfM tracking, and monocular depth priors — floaters, tracking loss, fragmented/disconnected models [1, 7, 13]. Secretions/mucus can be reconstructed as if they were airway wall and **mimic stenosis** even in a perfectly faithful geometric reconstruction [7‑adj, caveats §6]. |
| **Circular FOV on black background** | The black annulus is static in pixel space and produces false "trackable" features that violate scene parallax → biases pose/RANSAC. Requires a per‑scope circular mask before any feature/photometric step [93, 99]. |
| **Clips 46–299 s @ ~29.97 fps (~1,400–9,000 frames)** | Too long for whole‑clip processing by transformer pointmap models on 11 GB (VGGT hits 11.4 GB at ~50 frames [21]); requires frame selection + windowing. Good for classical SfM, which is frame‑count‑tolerant. |
| **Freely advancing scope (larynx→carina), deforming tissue** | Ego‑motion vs tissue‑deformation are coupled and time‑varying → non‑rigid monocular reconstruction is ill‑posed in the Hadamard sense; a single monocular pass cannot always tell "the tube moved" from "the camera moved" [caveats §6]. |

**Net:** the data comfortably supports **up‑to‑scale, single‑phase, geometry‑faithful 3D**; supports **phase‑gated pseudo‑4D**; supports **metric 3D only if** an in‑frame known dimension can be found; and does **not** support trustworthy continuous 4D or any metric claim from color video alone.

---

## 3. Method landscape

VRAM figures are the values actually reported in the source (GPU noted); "**✓ verified**" means I confirmed it against the paper/repo, "UNVERIFIED" means no primary number exists. "Airway?" = demonstrated on real airway/bronchoscopy video (vs phantom / colon / da Vinci surgical / synthetic).

### 3a. SfM / SLAM / pointmap models

| Method | Approach | 4D? | ≤11 GB? | Code / License | Airway? | Verdict for this data |
|---|---|---|---|---|---|---|
| **COLMAP** [4] | Incremental SfM + MVS (SIFT) | No (static) | **✓ Yes** (sparse ~MBs; MVS tunable) | github.com/colmap/colmap · **BSD** | **✓ Yes — real pediatric larynx** [1] | **Primary.** Only method with a real‑pediatric‑airway precedent + permissive license + fits 11 GB. |
| **GLOMAP** [5] | Global SfM | No | Likely (UNVERIFIED for endo) | BSD · repo marked deprecated | No | Less robust to endoscopy’s outlier‑heavy matches than incremental; not first choice. |
| **OneSLAM** [8] | TAP (CoTracker) + windowed BA | Soft only | **✓ ~5 GB verified** (Quadro RTX 6000) | github.com/arcadelab/OneSLAM · **no LICENSE file — confirm before use** | **✓ sinus** (closest analog); generalizes across scopes | Best‑verified low‑VRAM pose front‑end; outputs poses (TUM), not a dense mesh. |
| **ORB‑SLAM3** [6] | Indirect ORB SLAM | No | ✓ (CPU‑centric) | GPL‑3.0 | colon (~25 % localization — poor) | Fails on specular/low‑texture lumen. Not standalone. |
| **CudaSIFT‑SLAM** [7] | GPU‑SIFT multi‑map V‑SLAM, quasi‑rigid | Partial | TITAN Xp 12 GB (UNVERIFIED @ 11 GB) | **not released** | **✓ real human colon** (38–45 % coverage) | Sets realistic expectation: fragmented coverage even at SOTA. No code. |
| **DefSLAM / SD‑DefSLAM** [10,11] | Deformable monocular SLAM (SfT + NRSfM) | **Yes** | **✓ CPU‑only** (no VRAM concern) | GPL‑3.0 | laparoscopy (no airway) | Genuine deformation, coarse (3–24 mm RMSE). Zero‑VRAM‑risk 4D fallback. |
| **NR‑SLAM** [12] | Deformable SLAM, visco‑elastic graph; **fisheye + pinhole** | **Yes** | **✓ CPU‑only** | AGPL‑3.0 (commercial on request) | laparoscopy + colon | Fisheye support fits circular‑FOV optics; strong deformation‑aware fallback. |
| **NFL‑BA** [13] | Near‑field co‑located‑light bundle‑adjustment loss | n/a (component) | base MonoGS 13–15 GB (likely **>11**) | no repo found | C3VD phantom | Most on‑point *idea* for your light rig (+37 % MonoGS tracking) — reimplement, not run. |
| **AF‑SfMLearner** [15] | Self‑sup depth+pose, appearance‑flow | No | ✓ (ResNet‑class) | github.com · **MIT** | porcine GI (no airway) | Cheap per‑patient relative‑depth prior; scale‑ambiguous. |
| **DUSt3R / MASt3R** [19,20] | Feed‑forward pointmaps; MASt3R has metric ckpt | No | marginal / UNVERIFIED (24 GB tested; struggles >~30 imgs) | **CC BY‑NC‑SA 4.0** | No | Background architecture; endoscopy‑adapted as Endo3R below. |
| **VGGT** [21] | Feed‑forward camera+depth+pointmap+tracks | No ("fails on substantial non‑rigid") | **✓ verified NO at clip scale**: 1.9 GB@1f, **11.4 GB@50f**, 21 GB@100f, 41 GB@200f (H100) | Meta research license | No | Great quality, but 11 GB caps you at ~40 frames → forces windowing/stitching. |
| **Endo3R** [23] | DUSt3R‑style, **online, monocular, dynamic**; outputs scale‑consistent depth + poses + intrinsics | **Yes** | UNVERIFIED (no number; family runs heavy) | github.com/wrld/Endo3R · **MIT** | surgical (SCARED/Hamlyn/C3VD/EndoMapper) — **no airway** | **Best learned front‑end lead**: public MIT code, real‑endoscopy‑trained, dynamic, ~19 fps. Scale‑consistent ≠ metric. Bench VRAM first. |

### 3b. NeRF / 3D Gaussian Splatting for endoscopy (incl. deformable/4D)

| Method | Approach | 4D? | ≤11 GB? | Code / License | Airway? | Verdict |
|---|---|---|---|---|---|---|
| **EndoNeRF** [24] | Dynamic NeRF, stereo‑depth‑supervised | Yes (implicit) | **✗ 15 GB** (RTX 3090) ✓verified [28] | github · license unclear | da Vinci **stereo** | Out of budget; needs stereo you lack. |
| **EndoSurf** [25] | Neural SDF + deformation, RGBD | Yes | **✗ 17 GB** ✓verified [28] | github · **MIT** | da Vinci stereo | Out of budget. |
| **LerPlane / ForPlane** [26] | Explicit space‑time planes | Yes | **✗ 20 GB** ✓verified [28] | github · — | da Vinci stereo | Out of budget. |
| **EndoGaussian** [27] | Deformable 3DGS, mono or stereo (depth‑init) | Yes | **✓ ~2 GB** (verified 3rd‑party [28]) | github.com/CUHK‑AIM‑Group/EndoGaussian · **MIT** | surgical, near‑static camera | Fits easily; camera‑motion robustness on a traversing scope UNVERIFIED. |
| **SurgicalGaussian** [28] | Deformable 3DGS | Yes | **✓ 4 GB** (RTX 3090) ✓verified | github · — | surgical | Confirms GS lineage ≪ 11 GB. |
| **Endo‑4DGS** [31] | 3DGS + **Depth‑Anything mono‑depth** init + deform MLP | Yes | UNVERIFIED (GS‑class, likely ≤11) | github.com/lastbasket/Endo‑4DGS · License.md | surgical (mono) | Clearest true‑monocular GS recipe; **needs precomputed poses** (LLFF `poses_bounds`). Pair with Endo3R/COLMAP poses. |
| **EndoGSLAM** [32] | Streamlined 3DGS SLAM | Partial | **✓ repo tests RTX 2080 Ti (11 GB)** | github.com/Loping151/EndoGSLAM | surgical | One GS‑SLAM with an 11 GB‑class card in its own tests. |
| **Local‑EndoGS** [34] | Windowed deformable GS, **arbitrary camera motion, mono‑depth, no stereo/SfM** | Yes | UNVERIFIED | **repo 404 — not released** | surgical (no airway) | Best conceptual match; unreproducible today. |
| **NRGS‑SLAM** [35] | Non‑rigid monocular GS‑SLAM, disentangles ego‑motion vs deformation | Yes | UNVERIFIED (MonoGS‑class 13–15 GB risk) | **"upon acceptance" — not public** | surgical | Directly targets your coupling problem; no code. |
| **Gaussian Pancakes** [48] | RNNSLAM poses + geometry‑regularized 3DGS | **No (static)** | README says 24 GB/CC 7.0+ — **root‑caused to viewer‑only gate; core patchable to Pascal sm_61** (UNVERIFIED training run on 1080 Ti) | github.com/smbonilla/GaussianPancakes · **Inria non‑commercial** | sim + **real colon** + phantom | Best‑documented tubular‑lumen 3DGS; static; must bench‑test on your card. |
| **ColonSplat** [49] | **Deformation‑field 4D 3DGS** for peristalsis | **Yes** | UNVERIFIED | **no repo located** | C3VDv2 phantom + synthetic | Closest 4D‑tube analog to airway motion; paper‑only. |
| **PR‑ENDO / ColIAGS** [41,52] | Relightable / **co‑located‑moving‑light** 3DGS | mostly no | UNVERIFIED (RTX 4090) | PR‑ENDO public (CC‑BY‑4.0*, check submodule); ColIAGS **not released** | colon phantom | Right illumination physics for your rig; borrow the model. |
| **Feature‑EndoGaussian** [42] | Feature‑distilled 4D‑GS | Yes | **✗ needs 48 GB/32 GB** (author‑stated) | — | surgical | Textbook ">24 GB only" case; excluded. |

### 3c. Diffusion depth priors & fusion

| Method | Metric/Relative | 4D‑consistent? | ≤11 GB? | Code / License | Airway? |
|---|---|---|---|---|---|
| **Video Depth Anything‑Small** [62] | Relative (+ metric ckpt on outdoor domains) | **Yes** (temporal) | **✓ ~6.8 GB FP16 verified** (A100; 1080 Ti transfer UNVERIFIED) | github · **Apache‑2.0** | No |
| **DepthCrafter** [61] | **Relative** (affine‑invariant, confirmed) | **Yes** | ~9 GB @512×256 / 26 GB @1024×576 ✓verified (A100) | github.com/Tencent/DepthCrafter · **non‑commercial** | No |
| **Marigold** [56] | Relative | No | UNVERIFIED (RTX 3090) | github · Apache‑2.0 (RAIL++ weights) | No |
| **Depth‑Anything‑V2** [58] | Relative (+ metric ckpts) | No | UNVERIFIED (feed‑forward, cheap) | **Small Apache‑2.0; Base/Large CC‑BY‑NC** | No; weak on reflective/thin/close‑range |
| **Metric3Dv2 / Depth Pro** [59,60] | "Metric" **but requires/guesses focal length** | No | ~5 GB (Depth Pro, unofficial) | BSD‑2 / Apple proprietary | No; self‑flag translucent surfaces |
| **EndoOmni** [64] | Relative (metric only after tuning) | No | UNVERIFIED | github · **no LICENSE** | **✓ real bronchoscopy in training** — but data **private** |
| **ColonCrafter** [68] | **Relative** (LoRA on DepthCrafter) | Yes | UNVERIFIED | CC‑BY‑NC | colon (C3VD) |
| **Open3D TSDF** [67] | Posed‑RGBD → mesh fusion | n/a | **✓ CPU** | **MIT** | n/a (pose must come from SfM/SLAM) |

### 3d. Airway/bronchoscopy‑specific (the "airway vs borrowed" answer)

| Work | What it does | Real airway? | Needs CT? | Code |
|---|---|---|---|---|
| **Barbour et al. 2025 / 2024 pilot; Meisner 2013** [1,2,3] | **COLMAP SfM of pediatric larynx**; scale from scope dimension; CT only as accuracy check | **✓ real pediatric patients** | **No** (CT for validation only) | uses stock COLMAP |
| **EndoOmni** [64] | Foundation depth incl. real bronchoscopy | ✓ (private) | depth labels via CT‑rendered views | weights only, no license |
| **BREA‑Depth** [85] | CycleGAN depth + airway‑structure loss | ex‑vivo human lung | CT priors in training | inference code only |
| **Adversarial Diffusion Depth (MICCAI’24)** [86] | Diffusion domain‑adaptation, MAE 4.1 mm | ✓ 142 clinical frames | **Yes** (CT‑rendered target) | **none** |
| **Visentini‑Scarzanella 2017; Luo 2020** [87,88] | CNN depth / SLAM bronchoscope tracking | phantom / real video for **CT‑nav** | **Yes** | none |
| **"Stop Holding Your Breath" 2026** [89] | **CT‑informed 4D GS**, breathing‑phase from RGB | **synthetic only** | **Yes (paired inhale/exhale CT)** | none |
| **DD‑VNB; Foundation‑model 6‑DOF loc. 2025** [90,91] | Depth‑based CT‑video navigation | real video | **Yes** | none |
| **Bronchial SLAM, respiratory‑gated (EMBC’25)** [92] | Phase‑matched "pseudo‑static" lumen recon | real bronchoscopy | No | none found |

**GAP (a key finding, not an oversight):** across all seven search angles, **no method has been demonstrated to reconstruct a 3D — let alone 4D — airway lumen from monocular color video alone, CT‑free, on real patients, other than the classical COLMAP/SfM pediatric‑larynx lineage** [1,2,3]. Every learned airway method routes scale/deformation through CT. Every deformable‑4D method that fits the problem shape is either CT‑dependent [89], code‑less [34,35,49], or validated only on colon/surgical data. Pediatric dynamic **airway‑collapse/malacia**‑specific monocular 3D reconstruction is essentially **unaddressed in the literature** — an open niche, and a reason to label any 4D output demo‑grade.

---

## 4. Where diffusion fits (verified)

Three distinct roles; only the first two are defensible for this project.

**(A) Diffusion as 2D restoration — FAITHFUL, recommended, optional.** Deblurring motion‑blurred frames and inpainting small specular‑glare regions *before* geometric reconstruction operates only on genuinely‑captured pixels and invents no geometry. Precedent: a 2025 nasal‑endoscopy pipeline used HI‑Diff to deblur selected frames, then ran SfM→3DGS on the cleaned frames [82]. Caveat: verify the restoration does not alter measured lumen dimensions. This is the one place diffusion clearly earns its place here.

**(B) Diffusion as a relative‑depth prior — GRAY ZONE, qualitative only.** Marigold [56], DepthCrafter [61], ColonCrafter [68] produce temporally (DepthCrafter) or per‑frame (Marigold) **affine‑invariant** depth — explicitly **not metric** (confirmed from the papers). They do not resolve your scale problem, and their behavior on specular/low‑texture/thin‑fold airway pixels is **unvalidated** — treat any such depth as an unverified guess, not a measurement, and only as a visualization aid or a soft prior to a geometry‑checked pipeline.

**(C) Diffusion generative view‑synthesis / 3D inpainting — HALLUCINATION, not recommended.** ViewCrafter [69], ReconX [70], CAT3D/CAT4D [71,72], SV3D [73], ZeroNVS [74], GeometryCrafter [75], Sora3R [76], Difix3D+ [77], RI3D [78], GSFix3D [79], ArtifactWorld [80] all **generate plausible content for regions never imaged** — that is their stated contribution, not a side effect. Verified specifics: RI3D’s own README literally names its unseen‑region model **"Hallucinations"** and is the *only* one that fits 11 GB (tested on a 2080 Ti) [78]; ArtifactWorld documents that ungated diffusion "triggers hallucinations and erroneous restorations" [80]; most others exceed 11 GB (ViewCrafter 13.8–23.5 GB [69], GSFix3D 24 GB [79], DimensionX 30 GB, ArtifactWorld 46 GB [80]). **None have been validated on endoscopy of any kind.** Applied to an airway, they would synthesize mucosa behind folds, beyond scope reach, and behind secretions that is **pixel‑indistinguishable in the render from real tissue** — precisely the clinical‑validity failure to avoid. **Diffusion for airway 3D reconstruction directly: none found** (multiple query phrasings) — a load‑bearing negative result.

The strongest peer‑reviewed articulation of the risk (CT/MRI domain, logic transfers): generative reconstructions "introduce a new type of error called hallucinations that may not be obvious to a radiologist but could cause diagnostic errors" [81].

---

## 5. Calibration + metric scale

**Camera model.** Your existing solve (pinhole + **rational** distortion, 14×13 corners, 41 views, RMS 0.63 px) is already excellent — better than published endoscope calibration RMS (2.8–3.6 px / 0.3–0.4 mm) [97] — and 41 well‑distributed views is ample [93]. The rational model is the right first choice for a moderate‑FOV scope. **Validation to run once:** undistort a checkerboard/anatomy frame and check that straight lines are straight to the circular‑FOV edge; if residual barrel curvature remains at the periphery, escalate to the **fisheye / Kannala–Brandt** model (`cv2.fisheye`, radius ∝ θ, no tan‑singularity) [93,95,96] — and only to the omnidirectional Mei–Rives model (`cv2.omnidir`) if measured FOV approaches ~170–180° [94]. Note pediatric flexible bronchoscopes show up to **30 % distortion at 3 mm working distance**, dropping to ~5 % at 40–100 mm (optimal 10–40 mm) — so near‑mucosa frames carry much larger residual error than mid‑range frames [98].

**Circular‑FOV mask (do this).** Compute one binary circular mask per scope (largest centered circle, then erode a few px to drop the vignette ring) and apply it before feature detection / photometric steps; the static black annulus otherwise injects false parallax‑violating "features" [93,99]. Mask conservatively for the anatomy video; keep the periphery for the calibration video (it constrains high‑order distortion).

**Rolling shutter.** Treat as present unless the specific camera head is confirmed global‑shutter (many CMOS chip‑on‑tip scopes are rolling; some scopes use monochrome CCD + field‑sequential RGB ≈ pseudo‑global). At mm working distances even modest tip velocity produces non‑negligible row skew, and — critically for a 4D collapse study — RS skew during camera motion can be **conflated with true wall motion**. Mitigate cheaply by motion‑gated frame selection (which also fights blur); use RS‑aware BA only if needed [Agent‑6 synthesis].

**Metric scale — the precise situation (important correction).** For a **separate‑session** checkerboard, obtaining the physical square size is **necessary but not sufficient** to make the anatomy reconstruction metric. Mathematically: scaling the checkerboard object points by any factor S leaves the intrinsic matrix K and distortion coefficients **numerically identical** — only that calibration’s own extrinsic translations scale with S [99,105]. So the square size fixes/validates *shape and undistortion*, but the airway SfM/SLAM reconstruction’s scale comes from a different, scale‑invariant place (relative pose from the essential matrix) and remains **up‑to‑scale** [105]. This is exactly why the real pediatric‑larynx precedent recovered scale **from the laryngoscope’s known dimension visible in the shot — not from the checkerboard** [1].

**What unlocks metric scale — ranked for THIS project:**
1. **A known‑size object imaged in the same footage** — scope outer diameter, endotracheal‑tube OD, working‑channel diameter, or an instrument/forceps of documented OEM size (classical precedent: McFawn/Forkert/Fisher 2001 used known‑size plugs as in‑frame scale bars [101]; Barbour used the scope shaft [1]). **Best available route.** Reliability good but degrades if the reference sits at the extreme periphery/near‑field (≤30 % distortion) [98].
2. **Near‑light photometric scale (EndoMetric, MICCAI 2025)** — exploits the scope’s own offset LED + inverse‑square falloff; no hardware change, retroactively applicable in principle (~1 % error @3–8 mm in sim, ~13 % mean on real polyps). Needs per‑scope vignetting/gamma/LED‑baseline characterization [100]. Promising second option.
3. **Checkerboard square size + a documented fixed working‑distance / co‑visibility convention** — necessary for shape regardless; becomes a scale anchor only if the board was imaged at a known distance tied to the in‑vivo optics [99]. **Still worth requesting.**
4. **Population‑normative pediatric airway dimensions** [102] — sanity bound only; **inappropriate as calibration** because this cohort is selected *for* abnormal (collapsing) caliber (circular).
5. ~~Register to same‑patient CT~~ — the standard bronchoscopy anchor [104], but **unavailable here** (CT is a different subject). *This route, recommended by generic calibration references, does not apply to this project.*

**Bottom line:** proceed **up‑to‑scale**; pursue route 1 (find a known in‑frame dimension in the clips) to unlock metric, with route 2 as a research add‑on.

---

## 6. Honest caveats / hallucination — faithful vs demo‑only

**FAITHFUL (geometry grounded in observed pixels/correspondences):**
- **Classical SfM/MVS/visual‑SLAM point clouds + meshes** (COLMAP, OneSLAM front‑end) — bounded by real multi‑view correspondences; **precedented on real pediatric airway at 2–4 % vs CT** [1]. Can still fail *silently* (floaters, texture‑poor collapse, tracking loss) rather than obviously.
- **Diffusion/other depth used only as 2D restoration** on captured pixels (deblur, small specular inpainting) before geometry [82].
- **Deformation restricted to observed configurations** — phase‑gated per‑phase static reconstructions; or CT‑grounded deformation (not available here) [89].

**DEMO‑ONLY / HALLUCINATION‑RISK (invents unobserved geometry):**
- **All generative NVS / 3D‑inpainting** [69–80] — invent unseen lumen by design; unvalidated on endoscopy; mostly >11 GB. Do **not** enable in a clinical‑adjacent demo without an explicit "synthesized, not observed" label.
- **Learned monocular depth in specular/low‑texture/thin‑fold zones** [56,58,61,68] — up‑to‑scale and unvalidated on airway; a plausible‑looking guess, not a measurement.
- **Any single‑pass continuous 4D of a deforming lumen** — ill‑posed (ego‑motion vs deformation coupling; one observation per surface point under deformation). Report phase‑gated pseudo‑4D instead.

**Failure modes to expect and instrument for (all sourced):** (1) **scale drift** over a sequence without loop closure [7,105]; (2) **floaters** in textureless/specular regions [caveats]; (3) **tracking loss** in feature‑poor frames — even the best matcher (LoFTR) errs under rapid motion/occlusion on textureless lumen [Agent‑7]; (4) **lighting jumps → two disconnected models**, and **mucus/secretions degrade fidelity** — both explicitly reported on real pediatric airway [1]; (5) **mucus mimicking stenosis** — a faithful reconstruction can still misrepresent pathology if a secretion plug is reconstructed as wall [Agent‑7]; (6) **rolling‑shutter skew conflated with wall motion** in the 4D setting [§5]. Mitigations: circular mask, motion/blur‑gated frame selection, per‑segment reconstruction on lighting breaks, phase gating, and an in‑frame scale reference.

---

## 7. Recommended pilot pipeline (one clip, end‑to‑end)

### PRIMARY — "Barbour‑style" static COLMAP SfM, phase‑gated for pseudo‑4D · **FAITHFUL**

**Rationale:** the only stack that is simultaneously (i) precedented on real pediatric airway at 2–4 % vs CT [1], (ii) permissively licensed (BSD/MIT), (iii) comfortably ≤11 GB, and (iv) non‑hallucinating.

1. **Input & calibration** — one 16‑V1 clip; undistort with your existing rational‑model intrinsics (RMS 0.63 px); build & apply the per‑scope circular‑FOV mask [93,99].
2. **Frame selection** — sample sharp frames (drop motion‑blur/secretion frames); for the first pass, **gate to a single respiratory/phonation phase** (a near‑static hold) so the rigid assumption holds.
3. **COLMAP** [4] — masked feature extraction + matching → incremental SfM (poses) → MVS depth → fused dense cloud → screened‑Poisson mesh (MeshLab/Open3D [67]). Optionally upgrade matching to **LightGlue** [16] (Apache‑2.0) if SIFT under‑matches on mucosa.
4. **Scale** — up‑to‑scale by default; if a known‑diameter object (scope OD / ETT / instrument) is visible, scale to it [1,101]; else report up‑to‑scale.
5. **Pseudo‑4D** — repeat steps 2–4 per phase bin; play the per‑phase surfaces in sequence. **Label: phase‑gated 3D sequence, not continuous 4D.**

**1080 Ti feasibility:** sparse SfM uses hundreds of MB of VRAM; MVS is batchable well under 11 GB [4]. **Wall‑clock:** minutes (sparse) to ~0.5–2 h/clip (dense MVS) depending on frame count. **Honest label:** FAITHFUL, STATIC per phase, UP‑TO‑SCALE. **Expected failure:** fragmentation on lighting jumps/secretions → reconstruct per‑segment [1].

### FALLBACK — learned monocular front‑end for freely‑moving fly‑through segments · **DEMO/EXPLORATORY**

Use when COLMAP cannot register enough frames on long advancing segments (likely).

- **Poses + scale‑consistent depth:** **Endo3R** [23] (MIT, monocular, online, feed‑forward) — the strongest learned lead; **bench VRAM on the 1080 Ti first** (UNVERIFIED; window the sequence — DUSt3R‑family memory grows with length, cf. VGGT 11.4 GB @50f [21]). Lighter alternative: **OneSLAM** [8] (~5 GB verified, sinus‑validated; poses only; confirm license).
- **Temporally‑consistent relative depth (reduce per‑frame scale flicker before fusion):** **Video‑Depth‑Anything‑Small** [62] (~6.8 GB, Apache‑2.0).
- **Surface:** feed poses+depth to **Open3D TSDF** [67] (MIT, CPU) with a pre‑fusion per‑frame scale/shift alignment step; **or** a lightweight deformable‑3DGS backend, **Endo‑4DGS** [31] (Depth‑Anything‑initialized; needs the poses from the front‑end). GS training fits 11 GB (EndoGaussian ~2 GB, SurgicalGaussian 4 GB, verified [28]); if a repo hard‑codes a "CC 7.0+/24 GB" gate, it is a viewer/room‑scale artifact — patch CUDA arch to sm_61 and bench‑test [40,48].
- **Deformation‑aware, zero‑VRAM‑risk:** **NR‑SLAM** / **DefSLAM** [12,10] (CPU‑only; fisheye‑capable) — coarse (mm‑cm) but genuinely non‑rigid.

**1080 Ti feasibility:** OneSLAM ✓5 GB; VDA‑S ✓~6.8 GB; Open3D/NR‑SLAM ✓CPU; Endo3R/Endo‑4DGS UNVERIFIED → verify empirically. **Honest label:** DEMO/EXPLORATORY — learned depth is up‑to‑scale and airway‑unvalidated; expect floaters in textureless/specular regions; **keep every generative NVS/inpainting module OFF** (they hallucinate lumen) [69–80].

**Not recommended:** EndoNeRF/EndoSurf/LerPlane (15–20 GB, stereo) [24‑26,28]; Feature‑EndoGaussian (48 GB) [42]; any video‑diffusion NVS/inpainting for geometry [69–80]; CT‑dependent methods (no CT correspondence) [86,89,91].

---

## 8. Open questions / what to request from the hospital

1. **Checkerboard physical square size (mm)** — cheap; validates undistortion and, if the board was imaged at a documented working distance, may aid scale [99]. (Necessary but not sufficient on its own — see §5.)
2. **Scope make/model + outer diameter + working‑channel diameter** — enables an in‑frame scale reference (the single most important item to unlock metric) [1,101].
3. **Does any known‑size object (ETT, forceps, brush, stent) appear in any clip?** — the practical path to metric scale [101].
4. **Camera head: global vs rolling shutter?** — decides whether RS‑aware handling is needed for the 4D pass [§5].
5. **Measured FOV of the scope** — confirms rational vs fisheye vs omnidirectional model choice [93,94].
6. **Per‑frame respiratory/phonation phase signal or annotation** (or a synchronized airway‑pressure/PEEP trace) — required to bin frames for phase‑gated pseudo‑4D.
7. **Confirm no same‑patient CT/MR exists** — if one ever does for any patient, it unlocks true metric + CT‑grounded 4D [89,104].
8. **Redistribution/commercial constraints** — several key repos are non‑commercial (DUSt3R/MASt3R, DepthCrafter, Inria‑3DGS) or unlicensed (OneSLAM, EndoOmni); confirm the demo’s license envelope.

---

## 9. Sources

1. Barbour et al., "Structure From Motion Reconstruction of the Pediatric Larynx: A Clinical Case Series," *Otolaryngology–Head and Neck Surgery* (2025). https://pmc.ncbi.nlm.nih.gov/articles/PMC12213225/ — *verified directly (COLMAP; real pediatric; scale from laryngoscope; 2–4% vs CT; static).*
2. Barbour et al., pediatric‑larynx SfM pilot (2024). https://pubmed.ncbi.nlm.nih.gov/38168480/
3. Meisner et al., "Anatomical reconstructions of pediatric airways from endoscopic images: a pilot study of the accuracy of quantitative endoscopy" (2013). https://pubmed.ncbi.nlm.nih.gov/23666770/
4. COLMAP (Schönberger & Frahm, CVPR 2016). https://github.com/colmap/colmap
5. GLOMAP (Pan et al., ECCV 2024), arXiv:2407.20219. https://github.com/colmap/glomap
6. ORB‑SLAM3. https://github.com/UZ-SLAMLab/ORB_SLAM3
7. CudaSIFT‑SLAM (2024), arXiv:2405.16932. https://arxiv.org/abs/2405.16932
8. OneSLAM (IPCAI/IJCARS 2024). https://link.springer.com/article/10.1007/s11548-024-03171-6 · https://github.com/arcadelab/OneSLAM — *verified: ~5 GB, sinus, no LICENSE file.*
9. ColonSLAM (MICCAI 2024), arXiv:2409.16806. https://github.com/endomapper/ColonSLAM
10. DefSLAM (IEEE T‑RO 2020), arXiv:1908.08918. https://github.com/UZ-SLAMLab/DefSLAM
11. SD‑DefSLAM (ICRA 2021), arXiv:2010.09409. https://github.com/UZ-SLAMLab/SD-DefSLAM
12. NR‑SLAM (IEEE T‑RO 2024), arXiv:2308.04036. https://github.com/endomapper/NR-SLAM
13. NFL‑BA: Near‑Field Light Bundle Adjustment (2024/25), arXiv:2412.13176. https://arxiv.org/abs/2412.13176
14. EndoSLAM / Endo‑SfMLearner (MedIA 2021). https://github.com/CapsuleEndoscope/EndoSLAM
15. AF‑SfMLearner (MedIA 2022). https://github.com/ShuweiShao/AF-SfMLearner
16. LightGlue (ICCV 2023), arXiv:2306.13643. https://github.com/cvg/LightGlue
17. GlueStick (ICCV 2023). https://github.com/cvg/GlueStick
18. RoMa (CVPR 2024), arXiv:2305.15404. https://github.com/Parskatt/RoMa
19. DUSt3R (CVPR 2024), arXiv:2312.14132. https://github.com/naver/dust3r
20. MASt3R (ECCV 2024). https://github.com/naver/mast3r
21. VGGT (CVPR 2025), arXiv:2503.11651 — *Table 9 memory curve verified (11.4 GB @50 frames).* https://github.com/facebookresearch/vggt
22. MonST3R (2024), arXiv:2410.03825.
23. Endo3R (MICCAI 2025 Oral), arXiv:2504.03198 — *verified: MIT, monocular, feed‑forward, scale‑consistent (not metric).* https://github.com/wrld/Endo3R
24. EndoNeRF (MICCAI 2022). https://med-air.github.io/EndoNeRF/ · https://github.com/med-air/EndoNeRF
25. EndoSurf (MICCAI 2023), arXiv:2307.11307. https://github.com/Ruyi-Zha/endosurf
26. LerPlane/ForPlane (MICCAI 2023), arXiv:2305.19906 · arXiv:2312.15253. https://github.com/Loping151/ForPlane
27. EndoGaussian (2024/TMI 2025), arXiv:2401.12561. https://github.com/CUHK-AIM-Group/EndoGaussian
28. SurgicalGaussian (MICCAI 2024), arXiv:2407.05023 — *VRAM table verified directly (EndoNeRF 15 / EndoSurf 17 / LerPlane 20 / EndoGaussian 2 / SurgicalGaussian 4 GB, RTX 3090).* https://arxiv.org/abs/2407.05023
29. Deform3DGS (MICCAI 2024), arXiv:2405.17835. https://github.com/jinlab-imvr/Deform3DGS
30. EndoGS (2024), arXiv:2401.11535. https://github.com/HKU-MedAI/EndoGS
31. Endo‑4DGS (MICCAI 2024), arXiv:2401.16416 — *verified: monocular + Depth‑Anything init; needs LLFF poses.* https://github.com/lastbasket/Endo-4DGS
32. EndoGSLAM (MICCAI 2024), arXiv:2403.15124. https://github.com/Loping151/EndoGSLAM
33. LGS (MICCAI 2024), arXiv:2406.16073. https://lgs-endo.github.io/
34. Local‑EndoGS (2026), arXiv:2602.17473 — *repo 404, not released.* https://github.com/IRMVLab/Local-EndoGS
35. NRGS‑SLAM (2026), arXiv:2602.17182 — *code "upon acceptance."*
36. Free‑DyGS (2024), arXiv:2409.01003.
37. Deformable‑3DGS (CVPR 2024), arXiv:2309.13101. https://github.com/ingra14m/Deformable-3D-Gaussians
38. 4D‑GS (CVPR 2024). https://github.com/hustvl/4DGaussians
39. SC‑GS (CVPR 2024), arXiv:2312.14937. https://github.com/CVMI-Lab/SC-GS
40. 3D Gaussian Splatting (Inria, SIGGRAPH 2023) + license + compute‑capability issue #175. https://github.com/graphdeco-inria/gaussian-splatting
41. PR‑ENDO (MICCAI 2025), arXiv:2411.12510. https://github.com/SanoScience/PR-ENDO
42. Feature‑EndoGaussian (2025), arXiv:2503.06161 — *needs 48 GB/32 GB.*
43. C3VD (MedIA 2023), PMC10591895. https://durrlab.github.io/C3VD/ · https://github.com/DurrLab/C3VD
44. C3VDv2 (2025/26), arXiv:2506.24074.
45. C3VD‑DEFCOL (2026), arXiv:2606.07891. https://github.com/DurrLab/C3VDv3
46. EndoMapper (Sci Data 2023). https://www.nature.com/articles/s41597-023-02564-7
47. RNNSLAM (MedIA 2021), PMC8316389 — *GTX 1070 (8 GB); no public code.*
48. Gaussian Pancakes (MICCAI 2024), arXiv:2404.06128 — *README 24 GB/CC7.0+ root‑caused to viewer‑only gate; Inria non‑commercial license.* https://github.com/smbonilla/GaussianPancakes
49. ColonSplat (2026), arXiv:2603.06860 — *4D peristalsis; no code located.* https://wmito.github.io/ColonSplat
50. ColonNeRF (2023), arXiv:2312.02015. https://showlab.github.io/ColonNeRF/
51. REIM‑NeRF (2023) — *MIT.* https://github.com/surgical-vision/REIM-NeRF
52. ColIAGS moving‑light colonoscopy 3DGS (2025), arXiv:2510.18739 — *code not yet released.*
53. ColDE (2021), arXiv:2111.10371.
54. SHADeS non‑Lambertian depth (2025), arXiv:2502.12994.
55. CoGE sim‑to‑real colon depth (2026), arXiv:2605.13038.
56. Marigold (CVPR 2024), arXiv:2312.02145. https://github.com/prs-eth/Marigold
57. GeoWizard (ECCV 2024), arXiv:2403.12013. https://github.com/fuxiao0719/GeoWizard
58. Depth‑Anything‑V2 (2024), arXiv:2406.09414 — *Small Apache‑2.0; Base/Large CC‑BY‑NC.* https://github.com/DepthAnything/Depth-Anything-V2
59. Metric3D / v2, arXiv:2307.10984 · arXiv:2404.15506 — *needs focal length.* https://github.com/YvanYin/Metric3D
60. Depth Pro (Apple, 2024), arXiv:2410.02073. https://github.com/apple/ml-depth-pro
61. DepthCrafter (2024), arXiv:2409.02095 — *relative; ~9 GB@512×256 / 26 GB@1024×576 verified; non‑commercial.* https://github.com/Tencent/DepthCrafter
62. Video Depth Anything (2025), arXiv:2501.12375 — *Small ~6.8 GB FP16 verified, Apache‑2.0; temporal.* https://github.com/DepthAnything/Video-Depth-Anything
63. EndoDAC (2024), arXiv:2405.08672. https://github.com/BeileiCui/EndoDAC
64. EndoOmni (2024), arXiv:2409.05442 — *real bronchoscopy training (private); no license; relative.* https://github.com/TianCuteQY/EndoOmni
65. Surgical‑DINO (2024), arXiv:2401.06013. https://github.com/BeileiCui/SurgicalDINO
66. PPSNet (ECCV 2024), arXiv:2403.17915. https://github.com/yahskapar/PPSNet
67. Open3D TSDF integration — *MIT, CPU.* https://www.open3d.org/docs/latest/tutorial/pipelines/rgbd_integration.html
68. ColonCrafter (PSB 2026), arXiv:2509.13525 — *relative depth (LoRA on DepthCrafter).*
69. ViewCrafter (2024), arXiv:2409.02048 — *hallucinates; 13.8–23.5 GB.* https://github.com/Drexubery/ViewCrafter
70. ReconX (ICLR 2025), arXiv:2408.16767. https://github.com/liuff19/ReconX
71. CAT3D (NeurIPS 2024), arXiv:2405.10314 — *no code.* https://cat3d.github.io/
72. CAT4D (2024), arXiv:2411.18613 — *no code.* https://cat-4d.github.io/
73. SV3D (ECCV 2024) — *object‑centric; wrong geometry for endolumen.* https://sv3d.github.io/
74. ZeroNVS (2023), arXiv:2310.17994.
75. GeometryCrafter (2025), arXiv:2504.01016 — *22–40 GB; Tencent research‑only.* https://github.com/TencentARC/GeometryCrafter
76. "Can Video Diffusion Model Reconstruct 4D Geometry?" / Sora3R (2025), arXiv:2503.21082 — *no endoscopy validation.*
77. Difix3D+ (NVIDIA, CVPR 2025), arXiv:2503.01774.
78. RI3D (ICCV 2025), arXiv:2503.10860 — *self‑labels unseen‑region model "Hallucinations"; runs on 2080 Ti (11 GB).* https://github.com/avinashpaliwal/ri3d
79. GSFix3D / GSFixer (2025), arXiv:2508.14717 — *24 GB.*
80. ArtifactWorld (2026), arXiv:2604.12251 — *admits ungated diffusion hallucinates; 46 GB.*
81. Hallucination Index (MICCAI 2024), arXiv:2407.12780.
82. Nasal‑endoscopy diffusion‑deblur + 3DGS (Front. Neurorobotics 2025). https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2025.1630728/full
83. SimuScope diffusion synthetic surgical data (2024), arXiv:2412.02332.
84. LightNeuS tubular‑lumen SDF (MICCAI 2023), arXiv:2309.02777.
85. BREA‑Depth bronchoscopy depth (MICCAI 2025), arXiv:2509.11885. https://github.com/SIRGLab/BREA-Depth
86. Adversarial Diffusion Model for Domain‑Adaptive Depth in Bronchoscopy (MICCAI 2024) — *MAE 4.1 mm via CT; no code.* https://papers.miccai.org/miccai-2024/055-Paper1749.html
87. Visentini‑Scarzanella et al., deep monocular 3D for bronchoscopy navigation (IJCARS 2017), PubMed 28508345 — *phantom; needs CT.*
88. Luo et al., visual‑SLAM bronchoscope tracking (IJCARS 2020), PubMed 32770324 — *CT‑registration nav.*
89. "Stop Holding Your Breath: CT‑Informed Gaussian Splatting for Dynamic Bronchoscopy" (2026), arXiv:2604.28179 — *needs paired CT; synthetic‑only.*
90. DD‑VNB depth‑based bronchoscopy navigation (2024), arXiv:2403.01683.
91. Harnessing Foundation Models for 6‑DOF Bronchoscopy Localization (2025), arXiv:2505.24249 — *scale via CT.*
92. Respiratory‑gated ("pseudo‑static") bronchial SLAM (EMBC 2025). https://hal.science/hal-05302619v1 — *venue details UNVERIFIED.*
93. OpenCV fisheye (Kannala–Brandt) calibration docs. https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html
94. OpenCV omnidirectional (Mei–Rives) calibration docs. https://docs.opencv.org/4.x/dd/d12/tutorial_omnidir_calib_main.html
95. Kannala & Brandt, generic camera model (IEEE TPAMI 2006). https://oulu3dvision.github.io/calibgeneric/Kannala_Brandt_calibration.pdf
96. Melo, Barreto & Falcão, endoscopy camera calibration/distortion correction (IEEE TBME 2012). https://ieeexplore.ieee.org/abstract/document/4193501
97. Improved camera model for oblique‑viewing laparoscopes — reprojection benchmarks 2.8–3.6 px / 0.3–0.4 mm (2023), PubMed 37582390.
98. Quantification of magnification/distortion of a pediatric flexible video‑bronchoscope (Respiratory Research 2005), PMC549513. https://pmc.ncbi.nlm.nih.gov/articles/PMC549513/
99. A Novel Evaluation Method for SLAM‑Based 3D Reconstruction of Lumen Panoramas (Sensors 2023), PMC10459170 — *intrinsic‑calibration vs in‑scene scale‑anchor distinction.* https://pmc.ncbi.nlm.nih.gov/articles/PMC10459170/
100. EndoMetric: Near‑Light Monocular Metric Scale Estimation in Endoscopy (MICCAI 2025), arXiv:2410.15065. https://arxiv.org/abs/2410.15065
101. McFawn, Forkert & Fisher, quantitative measurement of bronchoscopic images (Eur Respir J 2001). https://erj.ersjournals.com/content/18/5/817
102. Wani et al., pediatric upper‑airway CT dimensions (Pediatric Pulmonology 2016). https://onlinelibrary.wiley.com/doi/10.1002/ppul.23232
103. Usenko, Demmel & Cremers, The Double Sphere Camera Model (3DV 2018), arXiv:1807.08957.
104. Interactive CT‑Video Registration for Bronchoscopy Guidance, PMC3911781.
105. Hartley & Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed. (2003) — monocular scale ambiguity.

*Method notes verified firsthand this session: Barbour COLMAP pediatric‑airway facts [1]; SurgicalGaussian VRAM table [28]; Endo‑4DGS input/pose requirement [31]; Endo3R license/scale [23]; OneSLAM VRAM/license [8]; VGGT memory curve [21]; DepthCrafter & Video‑Depth‑Anything VRAM [61,62]. Explicitly UNVERIFIED: exact 1080 Ti VRAM for Endo3R, Endo‑4DGS, most 2024–26 GS papers; A100→Pascal transfer of depth‑model VRAM; code availability for Local‑EndoGS/NRGS‑SLAM/ColonSplat (none currently public).*
