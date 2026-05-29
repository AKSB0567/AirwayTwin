"""
Validate a filled ssl_handoff_*.json file before sending.

Usage:
    python validate_ssl_handoff.py ssl_handoff_pancreas.json
    python validate_ssl_handoff.py ssl_handoff_lits.json
    python validate_ssl_handoff.py ssl_handoff_lits.json --skip-files

What it does:
    Runs 10 categories of checks on a filled hand-off JSON. Each check prints:
      [PASS] -> good, no action needed
      [WARN] -> advisory; won't block ingestion but worth fixing
      [FAIL] -> will break ingestion on the website side; MUST fix before sending

Exit code:
    0 = all checks pass (or only [WARN]s)
    1 = at least one [FAIL]

Flags:
    --skip-files    Skip the NIfTI file existence + shape checks. Useful for an
                    early schema-only sanity check before all predictions are
                    generated.

Dependencies:
    Standard library only, plus optional `nibabel` for NIfTI shape checks (only
    used by category [10]). Install with: pip install nibabel numpy
"""
import json
import os
import re
import sys
import argparse
from collections import Counter

ALLOWED_LOCATIONS = {"PancreaticHead", "PancreaticBody", "PancreaticTail", "Unknown"}
CANONICAL_LABEL_NAMES = {
    "pancreas": {"1": "Pancreas", "2": "Pancreatic Tumor"},
    "lits":     {"1": "Liver",    "2": "Liver Tumor"},
}
CASE_ID_PATTERNS = {
    "pancreas": re.compile(r"^pancreas_\d{3,4}$"),
    "lits":     re.compile(r"^LiTs-\d{3}$"),
}

n_pass = n_warn = n_fail = 0


def ok(msg):
    global n_pass
    n_pass += 1
    print(f"[PASS]  {msg}")


def warn(msg):
    global n_warn
    n_warn += 1
    print(f"[WARN]  {msg}")


def fail(msg):
    global n_fail
    n_fail += 1
    print(f"[FAIL]  {msg}")


def find_fill_placeholders(obj, path=""):
    """Recursively locate any '<FILL...>' sentinel strings left in the file."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("_"):
                continue
            found.extend(find_fill_placeholders(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(find_fill_placeholders(v, f"{path}[{i}]"))
    elif isinstance(obj, str) and "<FILL" in obj:
        found.append(f"{path} = {obj!r}")
    return found


def main():
    ap = argparse.ArgumentParser(description="Validate a filled ssl_handoff_*.json file.")
    ap.add_argument("json_path")
    ap.add_argument("--skip-files", action="store_true",
                    help="Skip NIfTI/npy file existence + shape checks (schema-only)")
    args = ap.parse_args()

    if not os.path.exists(args.json_path):
        print(f"ERROR: file not found: {args.json_path}")
        sys.exit(2)

    try:
        H = json.load(open(args.json_path, "r", encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"ERROR: JSON parse failed: {e}")
        sys.exit(2)

    print(f"Validating: {args.json_path}")
    print("=" * 70)

    # --- 1. Schema version ---
    print("\n[1] Schema version")
    if H.get("schema_version") == "1.1":
        ok("schema_version = '1.1'")
    else:
        fail(f"schema_version should be '1.1', got: {H.get('schema_version')!r}")

    # --- 2. Required top-level blocks ---
    print("\n[2] Top-level structure")
    required_blocks = ("dataset", "labels", "model", "splits", "overall_metrics", "cases")
    structural_ok = True
    for k in required_blocks:
        if k in H:
            ok(f"Has top-level block: {k}")
        else:
            fail(f"Missing top-level block: {k}")
            structural_ok = False
    if not structural_ok:
        print("\nCannot continue — fix structural failures first.")
        _summarize_and_exit()

    # --- 3. Dataset identity ---
    print("\n[3] Dataset identity")
    sid = H["dataset"].get("short_id")
    if sid in ("pancreas", "lits"):
        ok(f"dataset.short_id = '{sid}'")
    else:
        fail(f"dataset.short_id must be 'pancreas' or 'lits', got: {sid!r}")
        _summarize_and_exit()

    # --- 4. Labels canonical names ---
    print("\n[4] Label canonical names")
    canon = CANONICAL_LABEL_NAMES[sid]
    for lid, expected in canon.items():
        actual = H["labels"].get(lid, {}).get("name")
        if actual == expected:
            ok(f"labels[{lid}].name = '{expected}'")
        else:
            fail(f"labels[{lid}].name should be '{expected}', got: {actual!r}")

    # --- 5. No <FILL> placeholders remain ---
    print("\n[5] Placeholder cleanup")
    leftover = find_fill_placeholders(H)
    if not leftover:
        ok("No <FILL...> placeholders remain")
    else:
        for p in leftover[:10]:
            fail(f"Unfilled placeholder at: {p}")
        if len(leftover) > 10:
            fail(f"... and {len(leftover) - 10} more")

    # --- 6. Splits structure ---
    print("\n[6] Splits")
    splits = H["splits"]
    case_keys = [k for k in H["cases"] if not k.startswith("_")]
    all_split_ids = []
    for sname in ("train", "val", "test"):
        ids = splits.get(sname)
        if ids is None:
            fail(f"splits.{sname} missing entirely (use [] for empty)")
        else:
            all_split_ids.extend(ids)
            ok(f"splits.{sname}: {len(ids)} cases")

    dup = [cid for cid, n in Counter(all_split_ids).items() if n > 1]
    if dup:
        fail(f"Case appears in multiple splits: {dup[:5]}")
    else:
        ok("No case appears in multiple splits")

    missing = [cid for cid in all_split_ids if cid not in case_keys]
    if missing:
        fail(f"Split case_ids missing from 'cases' block: {missing[:5]}")
    else:
        ok("Every split case_id is present in 'cases' block")

    unsplit = [cid for cid in case_keys if cid not in all_split_ids]
    if unsplit:
        warn(f"{len(unsplit)} case(s) in 'cases' not assigned to any split (e.g. {unsplit[:3]})")
    else:
        ok("Every case in 'cases' is assigned to a split")

    # --- 7. Case naming convention ---
    print("\n[7] Case naming convention")
    pat = CASE_ID_PATTERNS[sid]
    bad = [cid for cid in case_keys if not pat.match(cid)]
    if bad:
        fail(f"Case IDs don't match {pat.pattern}: {bad[:5]}")
    else:
        ok(f"All {len(case_keys)} case_ids match pattern {pat.pattern}")

    # --- 8. Per-case required fields ---
    print("\n[8] Per-case required fields")
    missing_pred = []
    missing_gt_block = []
    missing_gt_stats = []
    missing_gt_metrics = []
    missing_phen = []
    phen_key = f"derived_phenotype_{sid}"
    for cid in case_keys:
        c = H["cases"][cid]
        if "prediction" not in c or not c.get("prediction", {}).get("relative_path"):
            missing_pred.append(cid)
        if c.get("has_ground_truth"):
            if "ground_truth" not in c:
                missing_gt_block.append(cid)
            if "per_label_stats_gt" not in c:
                missing_gt_stats.append(cid)
            if "per_case_metrics" not in c:
                missing_gt_metrics.append(cid)
        if phen_key not in c:
            missing_phen.append(cid)

    if missing_pred:
        fail(f"Cases missing prediction.relative_path: {missing_pred[:5]}")
    else:
        ok("Every case has prediction.relative_path")
    if missing_gt_block:
        fail(f"has_ground_truth=true but no 'ground_truth' block: {missing_gt_block[:5]}")
    if missing_gt_stats:
        fail(f"has_ground_truth=true but no 'per_label_stats_gt': {missing_gt_stats[:5]}")
    if missing_gt_metrics:
        fail(f"has_ground_truth=true but no 'per_case_metrics': {missing_gt_metrics[:5]}")
    if not (missing_gt_block or missing_gt_stats or missing_gt_metrics):
        ok("Every has_ground_truth=true case has ground_truth + per_label_stats_gt + per_case_metrics")
    if missing_phen:
        fail(f"Cases missing {phen_key}: {missing_phen[:5]}")
    else:
        ok(f"Every case has {phen_key}")

    # --- 9. Canonical anatomic_location (pancreas only) ---
    if sid == "pancreas":
        print("\n[9] anatomic_location canonical strings (pancreas only)")
        bad_loc = []
        for cid in case_keys:
            loc = H["cases"][cid].get("derived_phenotype_pancreas", {}).get("anatomic_location")
            if loc is not None and loc not in ALLOWED_LOCATIONS:
                bad_loc.append(f"{cid}={loc!r}")
        if bad_loc:
            fail(f"Non-canonical anatomic_location values: {bad_loc[:5]}")
            fail(f"  Allowed strings: {sorted(ALLOWED_LOCATIONS)}")
        else:
            ok(f"All anatomic_location values are in {sorted(ALLOWED_LOCATIONS)}")
    else:
        print("\n[9] anatomic_location check skipped (LiTS dataset)")

    # --- 10. NIfTI/npy file existence + shape ---
    print("\n[10] Prediction/GT file existence + shape (use --skip-files to skip)")
    if args.skip_files:
        warn("Skipped per --skip-files")
    else:
        try:
            import nibabel as nib
            import numpy as np
        except ImportError:
            warn("nibabel + numpy not installed — skipping file checks.  pip install nibabel numpy")
        else:
            base_dir = os.path.dirname(os.path.abspath(args.json_path))
            bad_files = []
            checked = 0
            for cid in case_keys:
                c = H["cases"][cid]
                for which in ("prediction", "ground_truth"):
                    if which not in c:
                        continue
                    rel = c[which].get("relative_path")
                    declared = c[which].get("shape_xyz")
                    if not rel or not declared:
                        continue
                    full = rel if os.path.isabs(rel) else os.path.join(base_dir, rel)
                    if not os.path.exists(full):
                        bad_files.append(f"{cid}.{which}: file missing ({rel})")
                        continue
                    try:
                        if rel.endswith(".npy"):
                            arr = np.load(full, mmap_mode="r")
                            actual = [int(s) for s in arr.shape[::-1]]  # zyx -> xyz
                        else:
                            actual = [int(s) for s in nib.load(full).shape[:3]]
                    except Exception as e:
                        bad_files.append(f"{cid}.{which}: load failed ({e})")
                        continue
                    if actual != declared:
                        bad_files.append(f"{cid}.{which}: shape declared={declared} but actual={actual}")
                    checked += 1
            if bad_files:
                for b in bad_files[:8]:
                    fail(b)
                if len(bad_files) > 8:
                    fail(f"... and {len(bad_files) - 8} more file issues")
            else:
                ok(f"All {checked} declared prediction/GT files exist with matching shapes")

    _summarize_and_exit()


def _summarize_and_exit():
    print("\n" + "=" * 70)
    print(f"SUMMARY: {n_pass} pass | {n_warn} warn | {n_fail} fail")
    if n_fail == 0:
        print("\n  READY TO SHIP. Zip predictions + JSON and send.")
        sys.exit(0)
    else:
        print(f"\n  Fix the {n_fail} [FAIL] item(s) before sending. [WARN]s are advisory.")
        sys.exit(1)


if __name__ == "__main__":
    main()
