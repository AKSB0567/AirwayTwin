"""
Build the unified Multi-Modal Knowledge Graph (MMKG) JSON.

Fuses every data source into a single graph suitable for both predefined cohort
queries and free-text / dynamic queries:

  - CORAL/kgPdacv2.ttl                       (20 PDAC patients, meta/treat/outcome)
  - CORAL/*.txt                              (free-text clinical notes)
  - pancreas_ct_metadata.json                (429 MSD Task07 pancreas cases)
  - lits_ct_metadata.json                    (131 LiTs liver-tumor cases)
  - mmkg_cache/flare23_index.json            (11 FLARE23 multi-organ cases)
  - mmkg_cache/patient_case_matching.json    (pdac -> pancreas CT)
  - mmkg_cache/patient_lits_matching.json    (pdac -> LiTs CT)

Output: mmkg_cache/unified_mmkg.json

Node types:
  Patient, Tumor, Organ, Metastasis, Treatment, Outcome, ImagingCase,
  ImagingFeature, OntologyTerm
Edge relations:
  hasTumor, locatedIn, hasMetastasis, receivedTreatment, hasOutcome,
  hasCTScan, hasLiverScan, hasMultiOrganScan, containsTumor, alignsTo,
  phenotypeMatches, tumorSizeSimilar

The JSON also carries prebuilt query indices (by metastasis, by organ, by
tumor-volume tier, by resectability, by outcome) so client code can answer
cohort and cross-modal questions in O(1).
"""
import os, re, json, datetime
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
CORAL_DIR = os.path.join(BASE, "CORAL")
CACHE = os.path.join(BASE, "mmkg_cache")
TTL = os.path.join(CORAL_DIR, "kgPdacv2.ttl")

PANCREAS_META = os.path.join(BASE, "pancreas_ct_metadata.json")
LITS_META     = os.path.join(BASE, "lits_ct_metadata.json")
FLARE_INDEX   = os.path.join(CACHE, "flare23_index.json")
PATIENT_PANCREAS_MATCH = os.path.join(CACHE, "patient_case_matching.json")
PATIENT_LITS_MATCH     = os.path.join(CACHE, "patient_lits_matching.json")

OUT = os.path.join(CACHE, "unified_mmkg.json")

# Ontology crosswalk (MICCAI figure — RadLex <-> SNOMED <-> ICD)
ONTOLOGY_ALIGNMENT = {
    "radlex_tumorVolume":       {"system": "RadLex", "code": "RID34798", "label": "tumor volume"},
    "snomed_tumorSize":          {"system": "SNOMED", "code": "272741003", "label": "tumor size"},
    "snomed_pancreasTail":       {"system": "SNOMED", "code": "54239005",  "label": "pancreatic tail"},
    "snomed_pancreasHead":       {"system": "SNOMED", "code": "64163001",  "label": "pancreatic head"},
    "snomed_pancreasBody":       {"system": "SNOMED", "code": "32486001",  "label": "pancreatic body"},
    "snomed_liverMetastasis":    {"system": "SNOMED", "code": "315004001", "label": "metastasis to liver"},
    "snomed_nodeMetastasis":     {"system": "SNOMED", "code": "414123001", "label": "lymph node metastasis"},
    "icd_C25_8":                 {"system": "ICD-10", "code": "C25.8",     "label": "malignant neoplasm, pancreas, overlapping"},
    "icd_C78":                   {"system": "ICD-10", "code": "C78",       "label": "secondary malignant neoplasm (metastasis)"},
    "icd_C78_7":                 {"system": "ICD-10", "code": "C78.7",     "label": "secondary malignant neoplasm of liver"},
    "icd_C77":                   {"system": "ICD-10", "code": "C77",       "label": "secondary malignant neoplasm of lymph nodes"},
}

# ---------- Helpers ----------
def _load(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _safe_str(s):
    return str(s) if s is not None else ""

def nid(*parts):
    return ":".join(str(p) for p in parts)

# ---------- Patient extraction from TTL + notes ----------
def parse_patients():
    """Extract the 20 CORAL PDAC patients with phenotype & KG edges."""
    ttl = open(TTL, "r", encoding="utf-8").read()
    patients = {}

    for i in range(20):
        pid = f"pdac_{i:03d}"
        patients[i] = {
            "id": i,
            "patient_id": pid,
            # TTL uses ex:Metastasis_{Site}_{pid}, ex:Tx_{Drug}_{pid}, ex:Organ_{Organ}_{pid}.
            "kg_metastasis":   sorted(set(re.findall(rf"ex:Metastasis_(\w+)_{pid}\b", ttl))),
            "kg_treatments":   sorted(set(re.findall(rf"ex:Tx_(\w+)_{pid}\b", ttl))),
            "kg_locations":    sorted(set(re.findall(rf"ex:Organ_(PancreaticHead|PancreaticBody|PancreaticTail|Pancreas)_{pid}\b", ttl))),
            "has_ct_scan":     bool(re.search(rf"ex:CTScan_{pid}\b", ttl)),
        }

        # Read clinical note for richer phenotype
        note_path = os.path.join(CORAL_DIR, f"{i}.txt")
        if os.path.exists(note_path):
            note = open(note_path, "r", encoding="utf-8", errors="ignore").read()
            low = note.lower()

            # Demographics
            m_age = re.search(r"(\d{2})[- ]?year[- ]?old", low)
            patients[i]["age"] = int(m_age.group(1)) if m_age else None
            if "gentleman" in low or re.search(r"\bmale\b(?! )", low):
                patients[i]["sex"] = "M"
            elif "woman" in low or re.search(r"\bfemale\b", low):
                patients[i]["sex"] = "F"
            else:
                patients[i]["sex"] = None

            # Tumor size
            m_size = re.search(r"(\d+(?:\.\d+)?)\s*cm(?:\s*mass|\s*tumor|\s*lesion|\s*pancreatic)?", low)
            patients[i]["tumor_size_cm"] = float(m_size.group(1)) if m_size else None

            # Resectability
            res = "Unknown"
            if "borderline" in low: res = "Borderline Resectable"
            elif "locally advanced" in low: res = "Locally Advanced"
            elif "metastatic" in low: res = "Metastatic"
            elif "resectable" in low: res = "Resectable"
            patients[i]["resectability"] = res

            # Outcome
            if "recurrence" in low or "recurred" in low: out = "Recurrence"
            elif "progression" in low or "progressed" in low: out = "Progression"
            elif "stable" in low: out = "Stable Disease"
            elif "partial response" in low: out = "Partial Response"
            else: out = "Unknown"
            patients[i]["outcome"] = out

            # Vessels
            vessels = []
            for v in ("SMA", "SMV", "celiac", "portal", "splenic", "hepatic artery"):
                if v.lower() in low: vessels.append(v)
            patients[i]["vessels_involved"] = vessels

            # Misc phenotype flags
            patients[i]["biliary"] = any(k in low for k in ("biliary", "stent", "jaundice"))
            patients[i]["aggressive"] = any(k in low for k in ("poorly differentiated", "infiltrative", "aggressive", "high-grade"))
            patients[i]["neoadjuvant"] = "neoadjuvant" in low
            patients[i]["surgery"] = any(k in low for k in ("whipple", "pancreaticoduodenectomy", "distal pancreatectomy", "resection"))

            patients[i]["clinical_note_path"] = os.path.relpath(note_path, BASE)
            patients[i]["clinical_note_preview"] = note[:300].strip().replace("\n", " ")

    return patients

# ---------- Graph construction ----------
def build_graph():
    patients = parse_patients()
    pan_meta = _load(PANCREAS_META, {}) or {}
    lits_meta = _load(LITS_META, {}) or {}
    flare_idx = _load(FLARE_INDEX, []) or []
    pan_match = _load(PATIENT_PANCREAS_MATCH, {}) or {}
    lits_match = _load(PATIENT_LITS_MATCH, {}) or {}

    nodes = {}
    edges = []

    # ---- Ontology terms ----
    for key, term in ONTOLOGY_ALIGNMENT.items():
        nodes[nid("onto", key)] = {"type": "OntologyTerm", **term}

    # Cross-modal ontology alignment edges
    edges.append({"source": nid("onto", "radlex_tumorVolume"),
                  "target": nid("onto", "snomed_tumorSize"),
                  "relation": "alignsTo", "equivalence": "equivalentTo"})
    edges.append({"source": nid("onto", "icd_C78_7"),
                  "target": nid("onto", "snomed_liverMetastasis"),
                  "relation": "alignsTo", "equivalence": "sameAs"})
    edges.append({"source": nid("onto", "icd_C77"),
                  "target": nid("onto", "snomed_nodeMetastasis"),
                  "relation": "alignsTo", "equivalence": "sameAs"})

    # ---- Canonical organ / metastasis / treatment / outcome nodes ----
    ORGAN_ONTOS = {"PancreaticHead": "snomed_pancreasHead",
                   "PancreaticBody": "snomed_pancreasBody",
                   "PancreaticTail": "snomed_pancreasTail"}
    for organ in ("PancreaticHead", "PancreaticBody", "PancreaticTail", "Liver", "Pancreas"):
        nid_o = nid("organ", organ)
        nodes[nid_o] = {"type": "Organ", "name": organ}
        if organ in ORGAN_ONTOS:
            edges.append({"source": nid_o, "target": nid("onto", ORGAN_ONTOS[organ]),
                          "relation": "alignsTo"})
    for site in ("Liver", "LymphNode", "Lung"):
        nodes[nid("metsite", site)] = {"type": "MetastasisSite", "name": site}
    for drug in ("Gemcitabine", "Abraxane", "FOLFIRINOX", "Oxaliplatin", "Irinotecan", "Fluorouracil"):
        nodes[nid("drug", drug)] = {"type": "Treatment", "name": drug, "class": "Chemotherapy"}
    for outcome in ("Recurrence", "Progression", "Stable Disease", "Partial Response", "Unknown"):
        nodes[nid("outcome", outcome)] = {"type": "Outcome", "name": outcome}

    # ---- Patient nodes + clinical edges ----
    for i, p in patients.items():
        p_nid = nid("patient", p["patient_id"])
        nodes[p_nid] = {"type": "Patient", **{k: v for k, v in p.items()
                                              if k not in ("kg_metastasis", "kg_treatments", "kg_locations")}}
        # Per-patient tumor entity
        t_nid = nid("tumor", p["patient_id"])
        nodes[t_nid] = {
            "type": "Tumor", "source": "CORAL",
            "patient": p["patient_id"],
            "size_cm": p.get("tumor_size_cm"),
            "resectability": p.get("resectability"),
            "vessels_involved": p.get("vessels_involved", []),
            "aggressive": p.get("aggressive", False),
        }
        edges.append({"source": p_nid, "target": t_nid, "relation": "hasTumor"})
        edges.append({"source": t_nid, "target": nid("onto", "radlex_tumorVolume"),
                      "relation": "alignsTo"})
        edges.append({"source": t_nid, "target": nid("onto", "snomed_tumorSize"),
                      "relation": "alignsTo"})

        # KG tumor locations -> Organ edges
        for loc in p.get("kg_locations", []):
            if loc == "Pancreas": continue
            edges.append({"source": t_nid, "target": nid("organ", loc),
                          "relation": "locatedIn"})

        # Metastases
        for m in p.get("kg_metastasis", []):
            m_nid = nid("metastasis", p["patient_id"], m)
            nodes[m_nid] = {"type": "Metastasis", "patient": p["patient_id"], "site": m}
            edges.append({"source": p_nid, "target": m_nid, "relation": "hasMetastasis"})
            edges.append({"source": m_nid, "target": nid("metsite", m), "relation": "isTypeOf"})
            # Site-specific ontology alignment
            if m == "Liver":
                edges.append({"source": m_nid, "target": nid("onto", "icd_C78_7"),
                              "relation": "alignsTo"})
            elif m == "LymphNode":
                edges.append({"source": m_nid, "target": nid("onto", "icd_C77"),
                              "relation": "alignsTo"})

        # Treatments
        for d in p.get("kg_treatments", []):
            tx_nid = nid("drug", d)
            if tx_nid not in nodes:
                nodes[tx_nid] = {"type": "Treatment", "name": d, "class": "Chemotherapy"}
            edges.append({"source": p_nid, "target": tx_nid, "relation": "receivedTreatment"})

        # Outcome
        o = p.get("outcome") or "Unknown"
        edges.append({"source": p_nid, "target": nid("outcome", o), "relation": "hasOutcome"})

    # ---- Pancreas imaging cases (all 429) ----
    pan_cases = pan_meta.get("cases", {}) if isinstance(pan_meta, dict) else {}
    for cid, c in pan_cases.items():
        cn = nid("imgcase", "pancreas", cid)
        phenotype = c.get("clinical_phenotype") or {}
        nodes[cn] = {
            "type": "ImagingCase", "subtype": "PancreasCT", "dataset": "MSD_Task07",
            "case_id": cid,
            "split": c.get("split"),
            "shape_xyz": c.get("shape_xyz"),
            "voxel_spacing_mm": c.get("voxel_spacing_mm"),
            "voxel_volume_mm3": c.get("voxel_volume_mm3"),
            "file": c.get("image_path_relative_to_msd"),
            "has_tumor": bool(phenotype.get("has_tumor")),
            "tumor_volume_cm3": phenotype.get("tumor_volume_cm3"),
            "tumor_diameter_mm": phenotype.get("tumor_diameter_mm"),
            "pancreas_volume_cm3": phenotype.get("pancreas_volume_cm3"),
            "anatomic_location": phenotype.get("anatomic_location"),
        }
        # ImagingCase -> Organ (locatedIn) if known
        loc = phenotype.get("anatomic_location")
        if loc in ("PancreaticHead", "PancreaticBody", "PancreaticTail"):
            edges.append({"source": cn, "target": nid("organ", loc), "relation": "locatedIn"})
        # ImagingCase has its own tumor entity if segmented
        if phenotype.get("has_tumor"):
            tcn = nid("tumor", "pancreas", cid)
            nodes[tcn] = {"type": "Tumor", "source": "PancreasCT", "case": cid,
                          "volume_cm3": phenotype.get("tumor_volume_cm3"),
                          "max_diameter_mm": phenotype.get("tumor_diameter_mm")}
            edges.append({"source": cn, "target": tcn, "relation": "containsTumor"})

    # Patient -> pancreas case matching (from preprocess_all_cases)
    for pid_str, cid in pan_match.items():
        p_nid = nid("patient", f"pdac_{int(pid_str):03d}")
        cn = nid("imgcase", "pancreas", cid)
        if cn in nodes and p_nid in nodes:
            edges.append({"source": p_nid, "target": cn, "relation": "hasCTScan",
                          "matching_basis": "location+size"})

    # ---- LiTs cases (all 131) ----
    lits_cases = lits_meta.get("cases", {}) if isinstance(lits_meta, dict) else {}
    for cid, c in lits_cases.items():
        cn = nid("imgcase", "lits", cid)
        nodes[cn] = {
            "type": "ImagingCase", "subtype": "LiverCT", "dataset": "LiTS17",
            "case_id": cid, "lits_index": c.get("lits_index"),
            "shape_xyz": c.get("shape_xyz"), "voxel_spacing_mm": c.get("voxel_spacing_mm"),
            "ct_intensity_min_hu": c.get("ct_intensity_min_hu"),
            "ct_intensity_max_hu": c.get("ct_intensity_max_hu"),
            "has_liver": c.get("has_liver"), "has_tumor": c.get("has_tumor"),
            "liver_volume_cm3": c.get("liver_volume_cm3"),
            "tumor_volume_cm3": c.get("tumor_volume_cm3"),
            "file": c.get("ct_path_relative_to_lits"),
        }
        # locatedIn Liver
        if c.get("has_liver"):
            edges.append({"source": cn, "target": nid("organ", "Liver"), "relation": "locatedIn"})
        if c.get("has_tumor"):
            tcn = nid("tumor", "lits", cid)
            nodes[tcn] = {"type": "Tumor", "source": "LiverCT", "case": cid,
                          "volume_cm3": c.get("tumor_volume_cm3")}
            edges.append({"source": cn, "target": tcn, "relation": "containsTumor"})

    # Patient -> LiTs case matching
    for pid_str, cid in lits_match.items():
        p_nid = nid("patient", f"pdac_{int(pid_str):03d}")
        cn = nid("imgcase", "lits", cid)
        if cn in nodes and p_nid in nodes:
            edges.append({"source": p_nid, "target": cn, "relation": "hasLiverScan",
                          "matching_basis": "metastasis-tier"})

    # ---- FLARE23 cases (11) ----
    for c in flare_idx:
        cid = c["case_id"]
        cn = nid("imgcase", "flare23", cid)
        nodes[cn] = {
            "type": "ImagingCase", "subtype": "MultiOrganCT", "dataset": "FLARE23",
            "case_id": cid,
            "labels_present": c.get("labels", []),
            "has_pancreas": c.get("has_pancreas"),
            "has_liver": c.get("has_liver"),
            "has_tumor": c.get("has_tumor"),
            "pancreas_cm3": c.get("pancreas_cm3", 0),
            "liver_cm3": c.get("liver_cm3", 0),
            "tumor_cm3": c.get("tumor_cm3", 0),
        }
        if c.get("has_pancreas"):
            edges.append({"source": cn, "target": nid("organ", "Pancreas"),
                          "relation": "locatedIn"})
        if c.get("has_liver"):
            edges.append({"source": cn, "target": nid("organ", "Liver"),
                          "relation": "locatedIn"})

    # ---- Cross-modal phenotype matches (Tumor <-> Tumor by size) ----
    for i, p in patients.items():
        if not p.get("tumor_size_cm"): continue
        t_nid = nid("tumor", p["patient_id"])
        target_mm = p["tumor_size_cm"] * 10
        best_match = None
        best_diff = float("inf")
        for cid, c in pan_cases.items():
            d = (c.get("clinical_phenotype") or {}).get("tumor_diameter_mm")
            if not d: continue
            diff = abs(d - target_mm)
            if diff < best_diff:
                best_diff, best_match = diff, cid
        if best_match and best_diff < 30:
            edges.append({
                "source": t_nid,
                "target": nid("tumor", "pancreas", best_match),
                "relation": "tumorSizeSimilar",
                "size_diff_mm": round(best_diff, 2),
            })

    return patients, nodes, edges

# ---------- Query indices ----------
def build_indices(patients, nodes, edges):
    idx = {
        "patients_by_metastasis": defaultdict(list),
        "patients_by_outcome": defaultdict(list),
        "patients_by_resectability": defaultdict(list),
        "patients_by_treatment": defaultdict(list),
        "patients_with_vessels": [],
        "pancreas_cases_by_location": defaultdict(list),
        "pancreas_cases_with_tumor": [],
        "lits_cases_by_tumor_tier": {"high": [], "mid": [], "low": [], "healthy": []},
        "flare23_cases_with_pancreas": [],
        "flare23_cases_with_tumor": [],
    }

    for p in patients.values():
        pid = p["patient_id"]
        for m in p.get("kg_metastasis", []): idx["patients_by_metastasis"][m].append(pid)
        idx["patients_by_outcome"][p.get("outcome") or "Unknown"].append(pid)
        idx["patients_by_resectability"][p.get("resectability") or "Unknown"].append(pid)
        for d in p.get("kg_treatments", []): idx["patients_by_treatment"][d].append(pid)
        if p.get("vessels_involved"): idx["patients_with_vessels"].append(pid)

    for nid_key, n in nodes.items():
        if n.get("type") == "ImagingCase":
            if n.get("subtype") == "PancreasCT":
                if n.get("has_tumor"):
                    idx["pancreas_cases_with_tumor"].append(n["case_id"])
                loc = n.get("anatomic_location")
                if loc: idx["pancreas_cases_by_location"][loc].append(n["case_id"])
            elif n.get("subtype") == "LiverCT":
                vol = n.get("tumor_volume_cm3") or 0
                if vol >= 100:
                    tier = "high"
                elif vol >= 10:
                    tier = "mid"
                elif vol > 0:
                    tier = "low"
                else:
                    tier = "healthy"
                idx["lits_cases_by_tumor_tier"][tier].append(n["case_id"])
            elif n.get("subtype") == "MultiOrganCT":
                if n.get("has_pancreas"): idx["flare23_cases_with_pancreas"].append(n["case_id"])
                if n.get("has_tumor"):    idx["flare23_cases_with_tumor"].append(n["case_id"])

    # Dicts → plain dict for JSON serialization
    return {k: (dict(v) if isinstance(v, defaultdict) else v) for k, v in idx.items()}

# ---------- Main ----------
def main():
    print("=" * 70)
    print("Building unified MMKG...")
    print("=" * 70)

    patients, nodes, edges = build_graph()
    indices = build_indices(patients, nodes, edges)

    # Count summary
    types = defaultdict(int)
    for n in nodes.values():
        types[n.get("type", "Unknown")] += 1
    rels = defaultdict(int)
    for e in edges:
        rels[e.get("relation", "unknown")] += 1

    out = {
        "schema": {
            "version": "1.0",
            "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
            "sources": {
                "coral_ttl": os.path.relpath(TTL, BASE),
                "coral_notes": "CORAL/*.txt (20 files)",
                "pancreas_ct_metadata": os.path.relpath(PANCREAS_META, BASE),
                "lits_ct_metadata": os.path.relpath(LITS_META, BASE),
                "flare23_index": os.path.relpath(FLARE_INDEX, BASE),
                "patient_pancreas_matching": os.path.relpath(PATIENT_PANCREAS_MATCH, BASE),
                "patient_lits_matching": os.path.relpath(PATIENT_LITS_MATCH, BASE),
            },
            "node_types": list(types.keys()),
            "relation_types": list(rels.keys()),
        },
        "summary": {
            "nodes_total": len(nodes),
            "nodes_by_type": dict(types),
            "edges_total": len(edges),
            "edges_by_relation": dict(rels),
            "patients": len(patients),
            "pancreas_cases": sum(1 for n in nodes.values() if n.get("subtype") == "PancreasCT"),
            "lits_cases":     sum(1 for n in nodes.values() if n.get("subtype") == "LiverCT"),
            "flare23_cases":  sum(1 for n in nodes.values() if n.get("subtype") == "MultiOrganCT"),
        },
        "nodes": nodes,
        "edges": edges,
        "indices": indices,
        "ontology_alignment": ONTOLOGY_ALIGNMENT,
    }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)

    print(f"\nWrote {OUT}")
    print(f"  Total nodes: {len(nodes)}")
    for t, n in sorted(types.items(), key=lambda x: -x[1]):
        print(f"    {t}: {n}")
    print(f"  Total edges: {len(edges)}")
    for r, n in sorted(rels.items(), key=lambda x: -x[1]):
        print(f"    {r}: {n}")
    print(f"\nFile size: {os.path.getsize(OUT) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
