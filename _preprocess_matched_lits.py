"""Preprocess the 20 LiTs cases that patient_lits_matching.json assigns to
CORAL PDAC patients, so each patient gets a distinct LiTs card in the app."""
import os, json, sys, time
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.chdir(BASE)

from preprocess_lits import process_case, case_id_for

match = json.load(open("mmkg_cache/patient_lits_matching.json"))
# Extract numeric index from "LiTs-NNN" values
indices = sorted({int(cid.replace("LiTs-", "")) for cid in match.values()})
print(f"Targets: {len(indices)} unique LiTs indices -> {indices}")

# Skip any already cached
todo = []
for idx in indices:
    cid = case_id_for(idx)
    if os.path.exists(os.path.join("mmkg_cache", cid, "meshes.json")):
        print(f"  {cid} already cached, skip")
    else:
        todo.append(idx)
print(f"{len(todo)} cases to preprocess")

t0 = time.time()
rows = []
for i, idx in enumerate(todo, 1):
    cid = case_id_for(idx)
    try:
        _, row = process_case(idx)
        rows.append(row)
        elapsed = time.time() - t0
        eta = elapsed / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {cid} liver={row['liver_cm3']} cm3 "
              f"tumor={row['tumor_cm3']} cm3  ({elapsed:.0f}s, ETA {eta:.0f}s)")
    except Exception as e:
        print(f"[{i}/{len(todo)}] {cid} FAILED: {e}")

print(f"\nDONE: {len(rows)} cases preprocessed in {time.time()-t0:.0f}s")
