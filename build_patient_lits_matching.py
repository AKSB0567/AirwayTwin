"""
Build a persistent patient -> LiTs case matching for the 20 CORAL PDAC patients.

Mirrors the pattern in preprocess_all_cases.match_patients_to_cases (pancreas) so
the MMKG result cards show a *specific* per-patient LiTs case rather than
rotating through 3 representatives.

Matching strategy (clinical, deterministic):
  1. Patients with KG Liver metastasis  -> LiTs case from the HIGH-tumor tier
     (largest 30 tumor cases, clinically matches severe liver involvement).
  2. Patients with LymphNode / Lung mets -> MID-tumor tier
     (moderate liver tumor burden for cross-modal context).
  3. Patients with no KG metastasis      -> LOW-tumor or healthy-liver tier
     (baseline liver reference, supports "no metastasis" screening scenarios).

Within each tier, a deterministic rank-mod assignment guarantees distinct cases
and reproducibility across runs.

Output: mmkg_cache/patient_lits_matching.json  (str(patient_id) -> "LiTs-NNN")
"""
import os, re, json
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
CORAL_DIR = os.path.join(BASE, "CORAL")
CACHE = os.path.join(BASE, "mmkg_cache")
LITS_INDEX = os.path.join(CACHE, "lits_index.json")
OUT = os.path.join(CACHE, "patient_lits_matching.json")

N_PATIENTS = 20

def parse_coral_metastases():
    """Return {patient_id: set(sites)} from CORAL/kgPdacv2.ttl."""
    ttl_path = os.path.join(CORAL_DIR, "kgPdacv2.ttl")
    per_pt = defaultdict(set)
    with open(ttl_path) as f:
        ttl = f.read()
    for site, pid in re.findall(r"ex:Metastasis_(\w+)_pdac_(\d+)\b", ttl):
        per_pt[int(pid)].add(site)
    return per_pt


def load_lits_cohort():
    with open(LITS_INDEX) as f:
        return json.load(f)


def build_matching(met_map, cohort_all):
    # Sort cohort by tumor volume (desc). Cases with tumor_cm3==0 -> healthy liver pool.
    tumor_cases = [c for c in cohort_all if c.get("tumor_cm3", 0) > 0]
    tumor_cases.sort(key=lambda c: -c.get("tumor_cm3", 0))
    healthy = [c for c in cohort_all if c.get("tumor_cm3", 0) == 0]

    n = len(tumor_cases)
    high = tumor_cases[: max(1, n // 3)]                 # biggest third
    mid  = tumor_cases[max(1, n // 3): max(2, 2 * n // 3)]
    low  = tumor_cases[max(2, 2 * n // 3):]
    # Healthy-liver reference pool — fallback to low-tier if none
    base = healthy or low

    print(f"Pools: high={len(high)}  mid={len(mid)}  low={len(low)}  healthy={len(healthy)}")

    def case_id(entry):
        return f"LiTs-{entry['lits_index']:03d}"

    matching = {}
    notes = {}
    for pid in range(N_PATIENTS):
        sites = met_map.get(pid, set())
        if "Liver" in sites:
            pool = high
            tier = "HIGH (liver-met)"
        elif sites & {"LymphNode", "Lung"}:
            pool = mid or high
            tier = "MID (nodal/lung-met)"
        else:
            pool = base or low or tumor_cases
            tier = "BASELINE (no-met / healthy liver)"
        if not pool:
            continue
        entry = pool[pid % len(pool)]
        matching[str(pid)] = case_id(entry)
        notes[f"pdac_{pid:03d}"] = {
            "lits_case": case_id(entry),
            "tier": tier,
            "sites": sorted(sites) if sites else ["none"],
            "lits_tumor_cm3": entry.get("tumor_cm3", 0),
            "lits_liver_cm3": entry.get("liver_cm3", 0),
        }
    return matching, notes


def main():
    print("=" * 60)
    print("Build patient -> LiTs case matching (20 CORAL PDAC patients)")
    print("=" * 60)

    met_map = parse_coral_metastases()
    cohort = load_lits_cohort()
    cohort_all = cohort.get("all", [])
    if not cohort_all:
        raise SystemExit("No 'all' cohort entries in lits_index.json — run preprocess_lits.py first.")
    print(f"Loaded {len(cohort_all)} LiTs cases from lits_index.json")
    print(f"Loaded {sum(len(v) for v in met_map.values())} metastasis edges from TTL "
          f"(covering {len(met_map)} patients)\n")

    matching, notes = build_matching(met_map, cohort_all)
    with open(OUT, "w") as f:
        json.dump(matching, f, indent=2)
    # Human-readable companion file for debugging / paper table
    with open(os.path.join(CACHE, "patient_lits_matching_detail.json"), "w") as f:
        json.dump(notes, f, indent=2)

    print("Per-patient matching:")
    for pid in range(N_PATIENTS):
        k = str(pid)
        if k not in matching:
            print(f"  PDAC-{pid:03d}  (no match)")
            continue
        d = notes[f"pdac_{pid:03d}"]
        print(f"  PDAC-{pid:03d} -> {matching[k]} "
              f"| tier={d['tier']:30s} "
              f"tumor={d['lits_tumor_cm3']:>7.2f} cm3 "
              f"sites={d['sites']}")

    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
