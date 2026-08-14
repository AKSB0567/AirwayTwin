"""
ingest_atm_kg.py
================
Fold UD's ATM'22 knowledge-graph handoff into the Airway Digital Twin console.

WHAT THIS ADDS THAT THE CONSOLE DID NOT HAVE
  A DEFENSIBLE set of airway numbers. Everything measured off the bronchoscopy
  clips is up to scale and, on most clips, too noisy to report ([[airway-twin-module]]).
  These phenotypes come from ATM'22 GROUND-TRUTH masks in millimetres — lumen
  volume, centreline length, branch count, connected components — and are
  ontology-grounded to NCIt. So the CT airway tree tab can show real quantities
  while the clip-derived tabs stay honestly blank.

  It is still REFERENCE anatomy: ATM'22 is public adult thoracic CT and the clips
  are pediatric bronchoscopy from different children. The console labels it that
  way; these numbers describe the CT case, never the child in the video.

VERIFIED, NOT ASSUMED
  · the graph parses to exactly the 9061 triples the README claims
  · `ATM_001` reports 152,573 airway voxels, which is exactly the count measured
    from that label file during the mesh build — the KG is derived from the same
    masks this console renders, so the two cannot drift apart silently
  · the per-case volume agrees with our cached figure to <0.05% — but that is a
    MASK-IDENTITY check, not an accuracy one: both sides use voxel count x
    spacing, so it proves we read the same file with the same header and says
    nothing about whether the rendered surface is faithful

The ontology grounding is read by executing the handoff's own `07_ontology_grounding.rq`
rather than paraphrasing it. The cohort aggregate is computed from the manifest
instead — see `run_sparql()` for why.

Output: mmkg_cache_airway_twin/atm_kg.json
Run:    python ingest_atm_kg.py
"""
import os
import re
import json
import glob
import statistics as stats

BASE = os.path.dirname(os.path.abspath(__file__))
HANDOFF = os.path.join(BASE, "Airway-Digital Twin",
                       "atm22_kg_handoff-20260810T165432Z-1-001", "atm22_kg_handoff")
TTL = os.path.join(HANDOFF, "imaging_kg_atm22.ttl")
MANIFEST = os.path.join(HANDOFF, "atm22_kg_manifest.json")
QUERIES = os.path.join(HANDOFF, "queries")
ATM_INDEX = os.path.join(BASE, "static", "atw", "atm", "index.json")
OUT = os.path.join(BASE, "mmkg_cache_airway_twin", "atm_kg.json")

# what the console shows, in the order it shows it
PHENO = [
    ("branch_count",    "Branch count",        "",     0),
    ("tree_length_mm",  "Centreline length",   "mm",   0),
    ("volume_cm3",      "Lumen volume",        "cm³",  1),
    ("z_extent_mm",     "Craniocaudal extent", "mm",   0),
]


def run_sparql():
    """Parse the graph and run the queries that are actually cheap in rdflib.

    The graph parse IS the verification worth having: it either yields the 9061
    triples the README claims or it does not.

    `01_cohort_summary` is NOT run here. It joins three co-occurring
    `has_observation` patterns, and rdflib's naive BGP evaluation spent nine CPU
    minutes on it without finishing — a real triplestore answers it instantly,
    but an ingest that hangs on a dev machine is useless. The same aggregate is
    computed from the manifest, which is the same data, and the console labels it
    as manifest-derived rather than pretending SPARQL produced it.
    """
    import rdflib
    g = rdflib.Graph()
    g.parse(TTL, format="turtle")
    out = {}
    run_sparql.graph = g          # reused for per-case subgraph extraction
    for name in ("07_ontology_grounding",):        # LIMIT 5, returns immediately
        p = os.path.join(QUERIES, name + ".rq")
        if not os.path.exists(p):
            continue
        q = open(p, encoding="utf-8").read()
        out[name] = [{str(k): str(v) for k, v in r.asdict().items()} for r in g.query(q)]
    return out, len(g)


def subgraph(g, case_key):
    """The actual triples for one case, two hops out, as nodes + edges.

    Walked out of the delivered TTL rather than rebuilt from the manifest, so the
    graph drawn on screen is the graph they shipped — same node types, same
    predicates, same Observation labels. A hand-made picture of a KG is a diagram;
    this is the KG.
    """
    import rdflib
    MM = rdflib.Namespace("http://example.org/mmkg/schema/")
    RDFS = rdflib.RDFS

    case = None
    for s, _, o in g.triples((None, MM.case_id, None)):
        if str(o) == case_key:
            case = s
            break
    if case is None:
        return None

    def lab(n):
        v = g.value(n, RDFS.label)
        if v:
            return str(v)
        return str(n).rsplit("/", 1)[-1].replace("_", " ")

    def typ(n):
        t = g.value(n, rdflib.RDF.type)
        return str(t).rsplit("/", 1)[-1] if t else "Node"

    nodes, edges, seen = {}, [], set()

    def add(n):
        k = str(n)
        if k not in nodes:
            nodes[k] = {"id": k, "label": lab(n), "type": typ(n)}
        return k

    def walk(n, depth):
        if depth <= 0 or str(n) in seen:
            return
        seen.add(str(n))
        add(n)
        for _, p, o in g.triples((n, None, None)):
            if isinstance(o, rdflib.Literal) or p in (rdflib.RDF.type, RDFS.label):
                continue
            edges.append({"s": str(n), "p": str(p).rsplit("/", 1)[-1], "o": str(o)})
            add(o)
            walk(o, depth - 1)
        # The patient sits UPSTREAM of the case, so follow one inbound hop — but
        # ONLY into the case itself. Doing it from the Dataset node walks
        # `from_dataset` backwards and drags all 146 cases into a 12-node picture.
        if n == case:
            for s2, p2, _ in g.triples((None, None, n)):
                if str(s2) in nodes:
                    continue
                edges.append({"s": str(s2), "p": str(p2).rsplit("/", 1)[-1], "o": str(n)})
                add(s2)

    walk(case, 3)
    # values live on the Observation nodes; carry them so the graph is readable
    for k, nd in nodes.items():
        v = g.value(rdflib.URIRef(k), MM.value)
        u = g.value(rdflib.URIRef(k), MM.unit)
        if v is not None:
            nd["value"] = str(v)
            nd["unit"] = str(u) if u is not None else ""
    return {"nodes": list(nodes.values()), "edges": edges, "root": str(case)}


def percentile_of(value, population):
    """Where this case sits in the 146-case cohort, 0-100."""
    if value is None or not population:
        return None
    n = sum(1 for p in population if p is not None and p <= value)
    return round(100.0 * n / len([p for p in population if p is not None]), 1)


def main():
    man = json.load(open(MANIFEST, encoding="utf-8"))
    cases = {c["case"]: c for c in man["cases"]}
    print(f"manifest: {man['n_cases']} cases, {man['n_triples']} triples "
          f"({man['dataset']})")

    sparql, n_triples = run_sparql()
    print(f"graph parsed: {n_triples} triples "
          f"{'MATCHES' if n_triples == man['n_triples'] else 'MISMATCH vs'} the manifest")
    grounding = (sparql.get("07_ontology_grounding") or [{}])[0]
    print(f"  ontology grounding: {grounding.get('concept_code')} "
          f"{grounding.get('concept_display')}")

    # cohort distributions, for the percentile a case is shown against
    pop = {k: [c.get(k) for c in cases.values()] for k, _, _, _ in PHENO}
    cohort = {k: {"min": min(v), "max": max(v),
                  "mean": round(stats.fmean([x for x in v if x is not None]), 2),
                  "median": round(stats.median([x for x in v if x is not None]), 2)}
              for k, v in pop.items()}

    # the cases the console actually renders
    shown = {}
    try:
        shown = json.load(open(ATM_INDEX, encoding="utf-8")).get("cases", {})
    except Exception:
        pass

    out_cases = {}
    for cid, rec in sorted(shown.items()):
        # our ids carry the nnU-Net channel suffix; the KG uses the bare case id
        key = re.sub(r"_0000$", "", cid)
        c = cases.get(key)
        if not c:
            print(f"  WARNING {cid}: no KG record for {key}")
            continue
        mesh_cm3 = rec.get("airway_volume_cm3")
        out_cases[cid] = {
            "kg_case": key,
            "phenotypes": [
                {"key": k, "label": lbl, "unit": u,
                 "value": c.get(k),
                 "text": ("—" if c.get(k) is None else f"{c[k]:,.{d}f}"),
                 "pct": percentile_of(c.get(k), pop[k])}
                for k, lbl, u, d in PHENO
            ],
            "qc": {
                "n_components": c.get("n_components"),
                "largest_cc_frac": c.get("largest_cc_frac"),
                # >1 component means the GT mask itself is fragmented (their query 05)
                "fragmented": bool((c.get("n_components") or 1) > 1),
            },
            "spacing_mm": c.get("spacing_mm"),
            "voxels": c.get("voxels"),
            # NOT an independent check: our cached volume uses the same voxel-count
            # x spacing formula they do, so agreement proves we are reading the same
            # mask with the same header — worth confirming, but it says nothing about
            # whether the marching-cubes SURFACE is faithful
            "volume_agreement_pct": (round((mesh_cm3 - c["volume_cm3"]) / c["volume_cm3"] * 100, 2)
                                     if mesh_cm3 and c.get("volume_cm3") else None),
            "volume_agreement_note": "same voxel formula both sides — confirms mask identity, not surface accuracy",
            "our_cm3": mesh_cm3,
            "graph": subgraph(run_sparql.graph, key),
        }

    payload = {
        "source": "ATM'22 airway MMKG (UD handoff 2026-08-10)",
        "dataset": man["dataset"],
        "n_cases": man["n_cases"],
        "n_triples": n_triples,
        "note": man.get("note"),
        "cohort": cohort,
        "cohort_source": "manifest (see run_sparql docstring)",
        "ontology": {"code": grounding.get("concept_code"),
                     "display": grounding.get("concept_display")},
        "phenotype_order": [k for k, _, _, _ in PHENO],
        "provenance": ("Phenotypes derived from ATM'22 ground-truth airway masks. "
                       "Reference anatomy — a different subject from the bronchoscopy "
                       "clip shown beside it."),
        "cases": out_cases,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    print(f"\n{len(out_cases)} displayed cases joined to the KG")
    for cid, v in list(out_cases.items())[:5]:
        ph = {p["key"]: p["text"] for p in v["phenotypes"]}
        print(f"   {cid:16} branches {ph['branch_count']:>5}  "
              f"tree {ph['tree_length_mm']:>7} mm  vol {ph['volume_cm3']:>6} cm3  "
              f"mesh vs KG {v["volume_agreement_pct"]}%  "
              f"{'FRAGMENTED' if v['qc']['fragmented'] else 'single CC'}")
    print(f"-> {os.path.relpath(OUT, BASE)}")


if __name__ == "__main__":
    main()
