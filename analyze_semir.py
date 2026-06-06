"""
analyze_semir.py
================
Segmentation-quality analysis of the SEMIR predictions vs ground truth, to
diagnose WHY Dice is low (localization? missing voxels? fragmentation? tumor
size? post-processing?) and to test connected-component refinement.

For every case (281 pancreas + 131 LiTS) it loads the GT + predicted masks and,
for organ (label 1) and tumor (label 2), computes:
  * Dice, recall (sensitivity), precision
  * GT vs predicted volume + difference + ratio
  * connected components (26-conn): n_components, largest-CC size,
    largest-CC fraction, fragmented-voxel ratio (= 1 - largest/total)
  * GT n_components (multi-lesion detection)

Then:
  (A) bins cases into 5 size cohorts (very small..very large) by GT volume and
      aggregates the metrics per cohort
  (B) applies two post-processing refinements to the predicted TUMOR and
      recomputes Dice/recall/precision before vs after:
        - largest-CC-only  (keep only the biggest blob)
        - min-size filter  (drop blobs < MIN_CC voxels = noise)
  (C) for multi-tumor GT cases, measures how many TRUE lesions largest-CC
      filtering drops, and separates noise components from true small lesions
  (D) flags representative cases: good localization but discontinuous / under-seg

Outputs (in analysis_out/):
  semir_percase.csv        one row per case/label, every metric, pre/post PP
  semir_analysis.json      cohort aggregates + PP comparison + multitumor + examples
  SEMIR_ANALYSIS.md        written report
  fig_*.png                charts (if matplotlib available)

Run:  python analyze_semir.py [--limit N]
"""
import os, sys, json, io, time, csv, zipfile, argparse
import numpy as np
import nibabel as nib
from scipy import ndimage

BASE = os.path.dirname(os.path.abspath(__file__))
COWORKER = os.path.join(BASE, "Coworker outputs")
PANC_ZIP = os.path.join(COWORKER, "semir_pancreas.zip")
LITS_ZIP = os.path.join(COWORKER, "semir_lits.zip")
TASK07_GT = os.path.join(BASE, "Task07_Pancreas", "labelsTr")
LITS_SEG_ZIP = os.path.join(BASE, "LiTs", "seg.zip")
OUT = os.path.join(BASE, "analysis_out")
TMP = os.path.join(COWORKER, "_work")

MIN_CC = 20                      # min-size noise threshold (voxels)
CONN = ndimage.generate_binary_structure(3, 3)   # 26-connectivity
LABELNAME = {1: "organ", 2: "tumor"}


def _tmp(zf, member):
    os.makedirs(TMP, exist_ok=True)
    p = os.path.join(TMP, os.path.basename(member))
    with zf.open(member) as f, open(p, "wb") as o:
        o.write(f.read())
    return p


def cc_stats(mask):
    """Connected-component stats of a binary mask (26-conn)."""
    lab, n = ndimage.label(mask, structure=CONN)
    if n == 0:
        return {"n": 0, "largest": 0, "largest_frac": 0.0, "frag_ratio": 0.0, "lab": lab, "n_lab": 0}
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)).astype(int)
    tot = int(sizes.sum()); largest = int(sizes.max())
    return {"n": int(n), "largest": largest, "largest_frac": round(largest / tot, 4),
            "frag_ratio": round(1 - largest / tot, 4), "lab": lab, "n_lab": n, "sizes": sizes}


def seg_metrics(gt, pred, lid):
    A = (gt == lid); B = (pred == lid)
    inter = int((A & B).sum()); ga = int(A.sum()); pa = int(B.sum())
    dice = round(2 * inter / (ga + pa), 4) if (ga + pa) else None
    recall = round(inter / ga, 4) if ga else None
    prec = round(inter / pa, 4) if pa else None
    return {"gt_vox": ga, "pred_vox": pa, "inter": inter,
            "dice": dice, "recall": recall, "precision": prec}


def postproc_largest(predmask):
    cc = cc_stats(predmask)
    if cc["n"] <= 1:
        return predmask.copy()
    keep = int(np.argmax(cc["sizes"])) + 1
    return (cc["lab"] == keep)


def postproc_minsize(predmask, min_cc=MIN_CC):
    cc = cc_stats(predmask)
    if cc["n"] == 0:
        return predmask.copy()
    keep = np.where(cc["sizes"] >= min_cc)[0] + 1
    return np.isin(cc["lab"], keep)


def dice_of(gtmask, predmask):
    inter = int((gtmask & predmask).sum()); s = int(gtmask.sum()) + int(predmask.sum())
    return round(2 * inter / s, 4) if s else None


def load_case(case_id, dataset, pz, lz):
    if dataset == "pancreas":
        pa = nib.load(_tmp(pz, f"semir_pancreas/predictions/{case_id}.nii.gz"))
        pred = np.asanyarray(pa.dataobj).astype(np.int16)
        vox = [float(z) for z in pa.header.get_zooms()[:3]]
        gtp = os.path.join(TASK07_GT, f"{case_id}.nii.gz")
        gt = np.asanyarray(nib.load(gtp).dataobj).astype(np.int16) if os.path.exists(gtp) else None
    else:
        idx = int(case_id.split("-")[1])
        pa = nib.load(_tmp(lz, f"semir_lits/predictions/{case_id}.nii.gz"))
        pred = np.asanyarray(pa.dataobj).astype(np.int16)
        vox = [float(z) for z in pa.header.get_zooms()[:3]]
        with zipfile.ZipFile(LITS_SEG_ZIP) as z:
            seg = np.load(io.BytesIO(z.read(f"seg/segmentation-{idx}.npy"))).astype(np.int16)
        if seg.shape != pred.shape:
            f = tuple(t / s for t, s in zip(pred.shape, seg.shape))
            seg = ndimage.zoom(seg.astype(np.float32), f, order=0).astype(np.int16)
        gt = seg
    return gt, pred, vox


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    with zipfile.ZipFile(PANC_ZIP) as z:
        panc = sorted(os.path.basename(n).replace(".nii.gz", "")
                      for n in z.namelist() if "/predictions/" in n and n.endswith(".nii.gz"))
    with zipfile.ZipFile(LITS_ZIP) as z:
        lits = sorted((os.path.basename(n).replace(".nii.gz", "") for n in z.namelist()
                       if "/predictions/" in n and n.endswith(".nii.gz")),
                      key=lambda c: int(c.split("-")[1]))
    if args.limit:
        panc, lits = panc[:args.limit], lits[:args.limit]

    rows = []
    t0 = time.time()
    pz = zipfile.ZipFile(PANC_ZIP); lz = zipfile.ZipFile(LITS_ZIP)
    targets = [("pancreas", c) for c in panc] + [("lits", c) for c in lits]
    print(f"Analyzing {len(targets)} cases...")
    for i, (ds, cid) in enumerate(targets, 1):
        try:
            gt, pred, vox = load_case(cid, ds, pz, lz)
            if gt is None:
                continue
            vv = float(np.prod(vox)) / 1000.0  # cm3 per voxel
            row = {"case_id": cid, "dataset": ds}
            for lid in (1, 2):
                m = seg_metrics(gt, pred, lid)
                predm = (pred == lid); gtm = (gt == lid)
                ccp = cc_stats(predm); ccg = cc_stats(gtm)
                tag = LABELNAME[lid]
                row.update({
                    f"{tag}_gt_cm3": round(m["gt_vox"] * vv, 3),
                    f"{tag}_pred_cm3": round(m["pred_vox"] * vv, 3),
                    f"{tag}_vol_diff_cm3": round((m["pred_vox"] - m["gt_vox"]) * vv, 3),
                    f"{tag}_vol_ratio": round(m["pred_vox"] / m["gt_vox"], 4) if m["gt_vox"] else None,
                    f"{tag}_dice": m["dice"], f"{tag}_recall": m["recall"], f"{tag}_precision": m["precision"],
                    f"{tag}_pred_ncc": ccp["n"], f"{tag}_pred_largestcc": ccp["largest"],
                    f"{tag}_pred_largestfrac": ccp["largest_frac"], f"{tag}_pred_fragratio": ccp["frag_ratio"],
                    f"{tag}_gt_ncc": ccg["n"],
                })
                # ---- post-processing on TUMOR only ----
                if lid == 2 and m["pred_vox"] > 0:
                    pl = postproc_largest(predm)
                    pm = postproc_minsize(predm, MIN_CC)
                    row["tumor_dice_pp_largest"] = dice_of(gtm, pl)
                    row["tumor_dice_pp_minsize"] = dice_of(gtm, pm)
                    row["tumor_recall_pp_largest"] = round(int((gtm & pl).sum()) / int(gtm.sum()), 4) if gtm.sum() else None
                    row["tumor_recall_pp_minsize"] = round(int((gtm & pm).sum()) / int(gtm.sum()), 4) if gtm.sum() else None
                    row["tumor_prec_pp_largest"] = round(int((gtm & pl).sum()) / int(pl.sum()), 4) if pl.sum() else None
                    row["tumor_prec_pp_minsize"] = round(int((gtm & pm).sum()) / int(pm.sum()), 4) if pm.sum() else None
                    # multi-tumor: how many GT lesions does each pred CC touch; how many true lesions does largest-CC drop
                    gtlab, gtn = ccg["lab"], ccg["n"]
                    row["tumor_gt_lesions"] = gtn
                    # classify pred CCs as true (overlap any GT tumor) vs noise
                    plab, pn = ccp["lab"], ccp["n"]
                    true_cc = noise_cc = 0
                    true_cc_sizes_small = 0
                    if pn > 0:
                        for k in range(1, pn + 1):
                            comp = (plab == k)
                            if (comp & gtm).any():
                                true_cc += 1
                                if comp.sum() < MIN_CC:
                                    true_cc_sizes_small += 1
                            else:
                                noise_cc += 1
                    row["tumor_pred_true_cc"] = true_cc
                    row["tumor_pred_noise_cc"] = noise_cc
                    row["tumor_true_small_cc_lost_by_minsize"] = true_cc_sizes_small
                    # GT lesions detected (any pred overlap) before vs largest-CC after
                    det_before = sum(1 for g in range(1, gtn + 1) if ((gtlab == g) & predm).any()) if gtn else 0
                    det_after = sum(1 for g in range(1, gtn + 1) if ((gtlab == g) & pl).any()) if gtn else 0
                    row["tumor_gt_lesions_detected"] = det_before
                    row["tumor_gt_lesions_after_largest"] = det_after
                    row["tumor_lesions_lost_by_largest"] = det_before - det_after
            rows.append(row)
            if i % 25 == 0 or i == len(targets):
                print(f"  {i}/{len(targets)}  ({time.time()-t0:.0f}s)")
        except Exception as e:
            print(f"  {cid} FAILED: {e}")
    pz.close(); lz.close()

    # ---- write per-case CSV ----
    keys = sorted({k for r in rows for k in r})
    keys = ["case_id", "dataset"] + [k for k in keys if k not in ("case_id", "dataset")]
    with open(os.path.join(OUT, "semir_percase.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow(r)

    analysis = build_aggregates(rows)
    with open(os.path.join(OUT, "semir_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2)
    write_report(rows, analysis)
    try:
        make_figures(rows, analysis)
    except Exception as e:
        print(f"(figures skipped: {e})")
    print(f"\nDone: {len(rows)} cases in {time.time()-t0:.0f}s -> analysis_out/")


def _bin5(vals):
    """Return quintile edges + labels for a list of positive values."""
    v = np.array([x for x in vals if x is not None and x > 0])
    if len(v) < 5:
        return None
    qs = np.quantile(v, [0.2, 0.4, 0.6, 0.8])
    return qs


def _binlabel(x, qs):
    names = ["very small", "small", "medium", "large", "very large"]
    if x is None or x <= 0:
        return None
    i = int(np.searchsorted(qs, x, side="right"))
    return names[min(i, 4)]


def _agg(rows, keyf):
    """Aggregate a metric list -> mean (ignoring None)."""
    v = [keyf(r) for r in rows]
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def build_aggregates(rows):
    out = {"min_cc_threshold": MIN_CC, "connectivity": "26", "cohorts": {}, "postproc": {}, "multitumor": {}, "examples": {}}
    for ds in ("pancreas", "lits"):
        dr = [r for r in rows if r["dataset"] == ds]
        if not dr:
            continue
        # cohorts by GT TUMOR size and by GT ORGAN size
        for sizekey, volf in (("tumor_size", lambda r: r.get("tumor_gt_cm3")),
                              ("organ_size", lambda r: r.get("organ_gt_cm3"))):
            qs = _bin5([volf(r) for r in dr])
            if qs is None:
                continue
            cohorts = {}
            for r in dr:
                b = _binlabel(volf(r), qs)
                if b is None:
                    continue
                cohorts.setdefault(b, []).append(r)
            order = ["very small", "small", "medium", "large", "very large"]
            out["cohorts"].setdefault(ds, {})[sizekey] = {
                "edges_cm3": [round(float(x), 2) for x in qs],
                "bins": {b: {
                    "n": len(cohorts[b]),
                    "tumor_dice": _agg(cohorts[b], lambda r: r.get("tumor_dice")),
                    "tumor_recall": _agg(cohorts[b], lambda r: r.get("tumor_recall")),
                    "tumor_precision": _agg(cohorts[b], lambda r: r.get("tumor_precision")),
                    "organ_dice": _agg(cohorts[b], lambda r: r.get("organ_dice")),
                    "tumor_vol_diff_cm3": _agg(cohorts[b], lambda r: r.get("tumor_vol_diff_cm3")),
                    "tumor_vol_ratio": _agg(cohorts[b], lambda r: r.get("tumor_vol_ratio")),
                    "tumor_pred_ncc": _agg(cohorts[b], lambda r: r.get("tumor_pred_ncc")),
                    "tumor_pred_largestcc": _agg(cohorts[b], lambda r: r.get("tumor_pred_largestcc")),
                    "tumor_frag_ratio": _agg(cohorts[b], lambda r: r.get("tumor_pred_fragratio")),
                } for b in order if b in cohorts},
            }
        # postproc before/after (tumor)
        ppr = [r for r in dr if r.get("tumor_dice") is not None and r.get("tumor_pred_cm3", 0) > 0]
        out["postproc"][ds] = {
            "n": len(ppr),
            "dice_before": _agg(ppr, lambda r: r.get("tumor_dice")),
            "dice_after_largest": _agg(ppr, lambda r: r.get("tumor_dice_pp_largest")),
            "dice_after_minsize": _agg(ppr, lambda r: r.get("tumor_dice_pp_minsize")),
            "recall_before": _agg(ppr, lambda r: r.get("tumor_recall")),
            "recall_after_largest": _agg(ppr, lambda r: r.get("tumor_recall_pp_largest")),
            "recall_after_minsize": _agg(ppr, lambda r: r.get("tumor_recall_pp_minsize")),
            "precision_before": _agg(ppr, lambda r: r.get("tumor_precision")),
            "precision_after_largest": _agg(ppr, lambda r: r.get("tumor_prec_pp_largest")),
            "precision_after_minsize": _agg(ppr, lambda r: r.get("tumor_prec_pp_minsize")),
        }
        # multitumor
        mt = [r for r in dr if (r.get("tumor_gt_lesions") or 0) > 1]
        out["multitumor"][ds] = {
            "n_multitumor_cases": len(mt),
            "mean_gt_lesions": _agg(mt, lambda r: r.get("tumor_gt_lesions")),
            "mean_lesions_detected": _agg(mt, lambda r: r.get("tumor_gt_lesions_detected")),
            "mean_lesions_lost_by_largest_cc": _agg(mt, lambda r: r.get("tumor_lesions_lost_by_largest")),
            "total_true_small_cc_at_risk_from_minsize": int(sum((r.get("tumor_true_small_cc_lost_by_minsize") or 0) for r in dr)),
            "total_noise_cc_removed_by_minsize_est": int(sum((r.get("tumor_pred_noise_cc") or 0) for r in dr)),
        }
        # representative examples: good localization but fragmented / under-segmented
        def good_loc(r):
            return (r.get("tumor_recall") or 0) >= 0.15 and (r.get("tumor_pred_cm3") or 0) > 0
        frag = sorted([r for r in dr if good_loc(r) and (r.get("tumor_pred_ncc") or 0) >= 3],
                      key=lambda r: -(r.get("tumor_pred_fragratio") or 0))[:8]
        under = sorted([r for r in dr if good_loc(r) and (r.get("tumor_vol_ratio") or 1) < 0.5],
                       key=lambda r: (r.get("tumor_vol_ratio") or 1))[:8]
        out["examples"][ds] = {
            "fragmented_good_localization": [{"case": r["case_id"], "recall": r.get("tumor_recall"),
                                              "dice": r.get("tumor_dice"), "n_cc": r.get("tumor_pred_ncc"),
                                              "frag_ratio": r.get("tumor_pred_fragratio")} for r in frag],
            "undersegmented_good_localization": [{"case": r["case_id"], "recall": r.get("tumor_recall"),
                                                  "precision": r.get("tumor_precision"), "dice": r.get("tumor_dice"),
                                                  "vol_ratio": r.get("tumor_vol_ratio")} for r in under],
        }
    return out


def write_report(rows, A):
    L = []
    L.append("# SEMIR Segmentation-Quality Analysis (GT vs Prediction)\n")
    L.append(f"Cases analyzed: **{len(rows)}** ({sum(1 for r in rows if r['dataset']=='pancreas')} pancreas, "
             f"{sum(1 for r in rows if r['dataset']=='lits')} LiTS). "
             f"Connectivity 26; noise threshold {MIN_CC} voxels.\n")
    # overall localization vs completeness
    for ds in ("pancreas", "lits"):
        dr = [r for r in rows if r["dataset"] == ds]
        if not dr: continue
        L.append(f"\n## {ds.upper()}\n")
        L.append(f"- Mean tumor Dice **{_agg(dr, lambda r:r.get('tumor_dice'))}**, "
                 f"recall **{_agg(dr, lambda r:r.get('tumor_recall'))}**, "
                 f"precision **{_agg(dr, lambda r:r.get('tumor_precision'))}**\n")
        L.append(f"- Mean tumor volume ratio (pred/GT) **{_agg(dr, lambda r:r.get('tumor_vol_ratio'))}** "
                 f"-> {'under' if (_agg(dr, lambda r:r.get('tumor_vol_ratio')) or 1)<1 else 'over'}-segmentation\n")
        L.append(f"- Mean predicted-tumor connected components **{_agg(dr, lambda r:r.get('tumor_pred_ncc'))}**, "
                 f"fragmented-voxel ratio **{_agg(dr, lambda r:r.get('tumor_pred_fragratio'))}**\n")
        # cohort table (tumor size)
        coh = A["cohorts"].get(ds, {}).get("tumor_size", {})
        if coh:
            L.append(f"\n### Cohorts by GT tumor size (quintile edges cm3: {coh['edges_cm3']})\n")
            L.append("| cohort | n | Dice | recall | precision | vol ratio | n_CC | frag ratio |")
            L.append("|---|---|---|---|---|---|---|---|")
            for b, d in coh["bins"].items():
                L.append(f"| {b} | {d['n']} | {d['tumor_dice']} | {d['tumor_recall']} | {d['tumor_precision']} | "
                         f"{d['tumor_vol_ratio']} | {d['tumor_pred_ncc']} | {d['tumor_frag_ratio']} |")
        # postproc
        pp = A["postproc"].get(ds, {})
        if pp:
            L.append(f"\n### Connected-component post-processing (tumor, n={pp['n']})\n")
            L.append("| metric | before | largest-CC | min-size |")
            L.append("|---|---|---|---|")
            L.append(f"| Dice | {pp['dice_before']} | {pp['dice_after_largest']} | {pp['dice_after_minsize']} |")
            L.append(f"| recall | {pp['recall_before']} | {pp['recall_after_largest']} | {pp['recall_after_minsize']} |")
            L.append(f"| precision | {pp['precision_before']} | {pp['precision_after_largest']} | {pp['precision_after_minsize']} |")
        # multitumor
        mt = A["multitumor"].get(ds, {})
        if mt:
            L.append(f"\n### Multi-tumor cases (n={mt['n_multitumor_cases']})\n")
            L.append(f"- Mean GT lesions/case **{mt['mean_gt_lesions']}**, detected **{mt['mean_lesions_detected']}**, "
                     f"lost by largest-CC filtering **{mt['mean_lesions_lost_by_largest_cc']}**\n")
            L.append(f"- True small lesions (<{MIN_CC} vox) at risk from min-size filter: "
                     f"**{mt['total_true_small_cc_at_risk_from_minsize']}** "
                     f"(vs ~{mt['total_noise_cc_removed_by_minsize_est']} noise components it removes)\n")
        # examples
        ex = A["examples"].get(ds, {})
        if ex.get("fragmented_good_localization"):
            L.append("\n### Representative: good localization but fragmented\n")
            for e in ex["fragmented_good_localization"][:5]:
                L.append(f"- `{e['case']}` recall {e['recall']}, {e['n_cc']} components, frag {e['frag_ratio']}, Dice {e['dice']}")
        if ex.get("undersegmented_good_localization"):
            L.append("\n### Representative: good localization but under-segmented\n")
            for e in ex["undersegmented_good_localization"][:5]:
                L.append(f"- `{e['case']}` recall {e['recall']}, precision {e['precision']}, vol ratio {e['vol_ratio']}, Dice {e['dice']}")
    L.append("\n## Diagnosis\n")
    L.append("Compare per-dataset means: if **recall << precision** -> the model MISSES voxels "
             "(under-segmentation/localization gaps), not false positives. If **frag ratio is high** "
             "and **largest-CC postproc barely changes Dice** -> fragmentation is secondary to missing voxels. "
             "If **min-size postproc raises precision but not recall** -> it only cleans noise. "
             "If **largest-CC drops multi-tumor recall** -> do NOT use largest-CC; use size-filtered multi-CC.\n")
    with open(os.path.join(OUT, "SEMIR_ANALYSIS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def make_figures(rows, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for ds in ("pancreas", "lits"):
        dr = [r for r in rows if r["dataset"] == ds]
        if not dr: continue
        # GT vs pred tumor volume scatter
        gx = [r.get("tumor_gt_cm3") for r in dr]; py = [r.get("tumor_pred_cm3") for r in dr]
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(gx, py, s=14, alpha=0.6)
        mx = max([x for x in gx + py if x] + [1])
        ax.plot([0, mx], [0, mx], "k--", lw=1, label="y=x")
        ax.set_xlabel("GT tumor cm³"); ax.set_ylabel("Pred tumor cm³")
        ax.set_title(f"{ds}: tumor volume GT vs pred"); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_{ds}_volscatter.png"), dpi=110); plt.close(fig)
        # cohort Dice/recall bar
        coh = A["cohorts"].get(ds, {}).get("tumor_size", {}).get("bins", {})
        if coh:
            order = [b for b in ["very small", "small", "medium", "large", "very large"] if b in coh]
            dvals = [coh[b]["tumor_dice"] or 0 for b in order]; rvals = [coh[b]["tumor_recall"] or 0 for b in order]
            x = np.arange(len(order))
            fig, ax = plt.subplots(figsize=(6.5, 4))
            ax.bar(x - 0.2, dvals, 0.4, label="Dice"); ax.bar(x + 0.2, rvals, 0.4, label="recall")
            ax.set_xticks(x); ax.set_xticklabels(order, rotation=20); ax.set_ylim(0, 1)
            ax.set_title(f"{ds}: tumor Dice & recall by GT size cohort"); ax.legend()
            fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_{ds}_cohort.png"), dpi=110); plt.close(fig)
        # postproc dice before/after
        pp = A["postproc"].get(ds, {})
        if pp:
            labels = ["before", "largest-CC", "min-size"]
            vals = [pp["dice_before"] or 0, pp["dice_after_largest"] or 0, pp["dice_after_minsize"] or 0]
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.bar(labels, vals, color=["#64748b", "#2563eb", "#16a34a"])
            ax.set_ylim(0, max(vals + [0.1]) * 1.3); ax.set_title(f"{ds}: tumor Dice before/after post-processing")
            for i, v in enumerate(vals): ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
            fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_{ds}_postproc.png"), dpi=110); plt.close(fig)
    print("  figures written")


if __name__ == "__main__":
    main()
