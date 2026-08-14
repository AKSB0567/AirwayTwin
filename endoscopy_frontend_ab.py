"""
endoscopy_frontend_ab.py
========================
Track B, measured cheaply and COMPLETELY: does a diffusion / enhancement FRONT-END
give Structure-from-Motion MORE reliable correspondences on a low-texture airway
clip? We measure the exact quantity SfM registration depends on — geometrically
verified SIFT inlier matches across frame pairs — for three fronts on the SAME
preprocessed frames:

  RAW  : frames as-is (baseline; what the cohort SfM actually consumed)
  SDT  : SD-Turbo img2img restoration (GENERATIVE diffusion, strength 0.3)
  ENH  : feature-preserving enhancement (specular suppress + CLAHE + unsharp) —
         classical, invents nothing, only amplifies real mucosal texture

More verified inliers -> more/longer tracks -> more images register. This IS the
mechanism of SfM robustness, distilled, so it runs in ~1 min instead of a 60-min
dense A/B and isolates the front-end from dense-MVS noise.

HONEST: SDT is generative. If it "wins" it may be by inventing repeatable texture
(matches between fabricated frames), so we also save a 3-way strip to eyeball
whether detail is RECOVERED or INVENTED. SD-Turbo also runs at 512 then upsamples,
which itself softens — that softening is part of the pipeline as-run. Numbers are
diagnostic, not clinical; same-subject caveats as the cohort apply.

Run:  .venv\Scripts\python.exe endoscopy_frontend_ab.py --scope 25-V1
"""
import os, json, argparse
import numpy as np, cv2

BASE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(BASE, "analysis_out", "endoscopy", "PILOT")
OUT = os.path.join(BASE, "analysis_out", "endoscopy")


def load_frames(d):
    names = sorted(n for n in os.listdir(d) if n.endswith(".png"))
    return names, [cv2.imread(os.path.join(d, n)) for n in names]


def enhance(bgr):
    """Feature-preserving front-end: suppress speculars, boost LOCAL contrast of real
    mucosal texture (CLAHE), sharpen — strictly inside the valid (non-black) region."""
    valid = bgr.sum(2) > 12                                   # preprocess made the surround pure black
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    spec = (L > 230) & valid                                  # specular highlights break correspondence
    if spec.any():
        med = cv2.medianBlur(L, 21)
        L[spec] = med[spec]
    L = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(L)
    lab[..., 0] = L
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out = cv2.addWeighted(out, 1.5, cv2.GaussianBlur(out, (0, 0), 1.2), -0.5, 0)   # unsharp
    out[~valid] = 0
    return out


def sift_stats(frames, pairs):
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02, edgeThreshold=20)
    kp, des = [], []
    for f in frames:
        k, d = sift.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
        kp.append(k); des.append(d)
    nkeys = [len(k) for k in kp]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_m, inl_m, inl_ratio, ok_pairs = [], [], [], 0
    for (i, j) in pairs:
        di, dj = des[i], des[j]
        if di is None or dj is None or len(di) < 8 or len(dj) < 8:
            raw_m.append(0); inl_m.append(0); continue
        good = [m for m, n in bf.knnMatch(di, dj, k=2) if m.distance < 0.8 * n.distance]
        raw_m.append(len(good))
        if len(good) < 8:
            inl_m.append(0); continue
        pi = np.float32([kp[i][m.queryIdx].pt for m in good])
        pj = np.float32([kp[j][m.trainIdx].pt for m in good])
        _, mask = cv2.findFundamentalMat(pi, pj, cv2.FM_RANSAC, 3.0, 0.99)
        ninl = int(mask.sum()) if mask is not None else 0
        inl_m.append(ninl)
        if ninl >= 15:
            ok_pairs += 1
            inl_ratio.append(ninl / max(1, len(good)))
    return {
        "mean_keypoints": round(float(np.mean(nkeys)), 1),
        "mean_raw_matches": round(float(np.mean(raw_m)), 1),
        "mean_inlier_matches": round(float(np.mean(inl_m)), 1),
        "median_inlier_matches": float(np.median(inl_m)),
        "pairs_ge15_inliers": ok_pairs,
        "n_pairs": len(pairs),
        "mean_inlier_ratio": round(float(np.mean(inl_ratio)), 3) if inl_ratio else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="25-V1")
    a = ap.parse_args()
    names, raw = load_frames(os.path.join(PILOT, a.scope + "__raw", "images"))
    _, sdt = load_frames(os.path.join(PILOT, a.scope + "__diff", "images"))
    enh = [enhance(f) for f in raw]
    n = len(raw)
    pairs = [(i, i + s) for s in (1, 2, 4) for i in range(n - s)]     # gaps 1/2/4 = short..wider baseline
    print(f"### front-end A/B  {a.scope}  ({n} frames, {len(pairs)} pairs: gaps 1/2/4)", flush=True)

    arms = {"RAW": raw, "SDT(diffusion)": sdt, "ENH(classical)": enh}
    res = {}
    for name, fr in arms.items():
        res[name] = r = sift_stats(fr, pairs)
        print(f"  {name:16} keys {r['mean_keypoints']:8}  raw_m {r['mean_raw_matches']:7}  "
              f"inl_m {r['mean_inlier_matches']:7}  ratio {r['mean_inlier_ratio']:6}  "
              f"pairs>=15inl {r['pairs_ge15_inliers']}/{r['n_pairs']}", flush=True)

    idx = n // 2
    tri = np.hstack([cv2.resize(x[idx], (320, 320)) for x in (raw, sdt, enh)])
    for t, x in (("RAW", 8), ("SDT diffusion", 330), ("ENH classical", 652)):
        cv2.putText(tri, t, (x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(OUT, f"frontend_strip_{a.scope}.png"), tri)
    json.dump({"scope": a.scope, "n_frames": n, "n_pairs": len(pairs), "arms": res},
              open(os.path.join(OUT, f"frontend_ab_{a.scope}.json"), "w"), indent=2)

    base = res["RAW"]["mean_inlier_matches"]
    print("\n" + "=" * 64)
    print(f"VERDICT  {a.scope}  (mean geometrically-verified inlier matches / pair)")
    for name in arms:
        v = res[name]["mean_inlier_matches"]; d = v - base
        tag = "baseline" if name == "RAW" else f"{d:+.1f}  ({100*d/base:+.0f}% vs RAW)" if base else "n/a"
        print(f"  {name:16}: {v:7}   {tag}")
    print("=" * 64)


if __name__ == "__main__":
    main()
