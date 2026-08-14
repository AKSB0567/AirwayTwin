"""
build_airway_twin_payload.py
============================
Assemble the payload the Airway Digital Twin module renders.

WHAT IS REAL HERE, AND WHAT IS NOT — the distinction the module then surfaces:

  REAL, read from what is on disk:
    · the 15-clip cohort, its reconstruction status and per-clip QC
      (`mmkg_cache_endoscopy/endoscopy_3d.json`, plus MASt3R recoveries in
      `mast3r_recovery.json`)
    · the source video file actually present in `HCM data/First 15 Videos`
    · which evidence modalities exist for that subject

  NOT REAL, and labelled as such in the viewer:
    · the airway tube itself when a case has no exported mesh — the client draws
      a SCHEMATIC and the viewer says so in a banner, because a plausible tube
      shown in a hospital room will otherwise be read as this child's anatomy
    · CSA / diameter numbers are carried only where a measurement exists;
      absent ones stay `null` and render as "—", never as a filled-in zero

  A DELIBERATE ABSENCE: CT / 4D-CT is marked unavailable for every endoscopy
  subject. The CT cohort and the endoscopy cohort are DIFFERENT CHILDREN — the
  id overlap (e.g. 16-V1) is a collision, not a shared key — so pairing them
  would fabricate a multimodal record that does not exist.

Run:  python build_airway_twin_payload.py
      python build_airway_twin_payload.py --out mmkg_cache_airway_twin/payload.json
"""
import os
import json
import glob
import argparse

BASE = os.path.dirname(os.path.abspath(__file__))
ENDO = os.path.join(BASE, "mmkg_cache_endoscopy", "endoscopy_3d.json")
MAST = os.path.join(BASE, "mmkg_cache_endoscopy", "mast3r_recovery.json")
VIDEOS = os.path.join(BASE, "HCM data", "First 15 Videos")
OUT = os.path.join(BASE, "mmkg_cache_airway_twin", "payload.json")
VIDEO_INDEX = os.path.join(BASE, "mmkg_cache_airway_twin", "video_index.json")
ATM_INDEX = os.path.join(BASE, "static", "atw", "atm", "index.json")
STATIC = "/app/static/atw"          # Streamlit's static route, see .streamlit/config.toml

# The clinical deck's own shortlist, kept verbatim so the demo opens where the
# clinicians' discussion already is.
HIGHLIGHT = {
    "2-V2":  "strongest demo",
    "25-V1": "supporting demo",
    "32-V1": "region-sensitive",
    "7-V1":  "failure mode",
}
DISCLAIMER = ("Research decision-support visualisation. Not for clinical diagnosis; "
              "does not recommend a procedure, device or patient-specific treatment.")


def load(p, default):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def video_for(scope):
    """The delivered clip for a scope id, matched loosely — files carry suffixes
    like '(video 1)' and '(less clear)' that are part of the name, not the id."""
    pats = [f"{scope}.MP4", f"{scope} *.MP4", f"{scope}*.MP4"]
    for pat in pats:
        hit = sorted(glob.glob(os.path.join(VIDEOS, pat)))
        if hit:
            return os.path.basename(hit[0])
    return None


def pair_atm(scopes, atm_cases):
    """Attach one ATM'22 CT case to each clip, deterministically.

    THIS IS A REFERENCE PAIRING, NOT A PATIENT MATCH. ATM'22 is public ADULT
    thoracic CT; the clips are pediatric bronchoscopy from CMH. They are
    different people and no clinical correspondence is implied — the CT is there
    so the console can show a real airway tree and real slices beside the
    endoscopic view. The console states this on screen; the flag below is what
    it reads.

    Assignment is by rank: clips in the deck's discussion order get the cases
    with the most complete airway trees, so the cases most likely to be shown
    are the ones that look best. Stable across rebuilds because both lists are
    sorted before zipping.
    """
    out = {}
    if not atm_cases:
        return out
    for i, s in enumerate(scopes):
        out[s] = atm_cases[i % len(atm_cases)]
    return out


def reliability(rec, recovered, has_recon=False):
    """Three categories, because the deck insists every number carries one.

    `done` is NOT promoted to 'accepted': a finished reconstruction is a
    geometry, not a validated measurement, and nothing here has been graded
    against an endoscopic reference yet.
    """
    st = (rec or {}).get("status")
    if st == "done":
        return "review", "reconstruction completed, clinical grading pending"
    if recovered or has_recon:
        return "review", "recovered by the MASt3R front-end, lower confidence"
    return "not_measurable", "reconstruction did not converge on this clip"


def build():
    endo = load(ENDO, {})
    mast = load(MAST, {})
    recovered = set()
    for k in ("cases", "recovered", "clips"):
        v = mast.get(k)
        if isinstance(v, list):
            recovered |= {c.get("scope") or c.get("id") for c in v if isinstance(c, dict)}
        elif isinstance(v, dict):
            recovered |= set(v)
    recovered.discard(None)

    vids = load(VIDEO_INDEX, {}).get("clips", {})
    atm_idx = load(ATM_INDEX, {}).get("cases", {})
    rec_idx = load(os.path.join(BASE, "static", "atw", "recon", "index.json"),
                   {}).get("cases", {})
    ply = load(os.path.join(BASE, "static", "atw", "recon_ply", "index.json"), {})
    ply_cases = ply.get("cases", {})
    kg = load(os.path.join(BASE, "mmkg_cache_airway_twin", "atm_kg.json"), {})
    kg_cases = kg.get("cases", {})
    # keep the ranking order the ATM ingest chose (best trees first)
    rank = load(os.path.join(BASE, "mmkg_cache_airway_twin", "atm_rank.json"), {})
    order = [r["case"] for r in rank.get("ranked", []) if r["case"] in atm_idx]
    atm_cases = order or sorted(atm_idx)

    endo_scopes = [c.get("scope") for c in endo.get("cases", [])]
    ordered = sorted(endo_scopes, key=lambda s: ({k: i for i, k in enumerate(HIGHLIGHT)}
                                                 .get(s, 99), s))
    pairing = pair_atm(ordered, atm_cases)

    cases = []
    for c in endo.get("cases", []):
        scope = c.get("scope")
        rec = c.get("recon") or {}
        clip = c.get("clip") or {}
        calib = c.get("calib") or {}
        rel, rel_note = reliability(rec, scope in recovered, scope in rec_idx)
        has_mesh = rec.get("status") == "done" or scope in rec_idx
        atm_id = pairing.get(scope)
        atm = atm_idx.get(atm_id) or {}
        vid = vids.get(scope) or {}

        rc = rec_idx.get(scope)
        cases.append({
            # measured lumen: mesh + centerline + CSA profile (build_atw_recon.py)
            "recon_url": (f"{STATIC}/recon/{scope}.json" if rc else None),
            "recon_engine": (rc or {}).get("engine"),
            # the delivered PLY drives the Reconstruction VIEW only; the CSA
            # profile beside it still comes from `recon_url`, computed on the
            # earlier geometry, so the numbers keep matching what produced them
            "ply_url": (f"{STATIC}/recon_ply/{scope}.json" if scope in ply_cases else None),
            "ply": ply_cases.get(scope),
            "video": ({"url": f"{STATIC}/video/{vid['file']}",
                       "source": vid.get("source"),
                       "bytes": vid.get("bytes")} if vid else None),
            "atm": ({
                "case": atm_id,
                "url": f"{STATIC}/atm/{atm_id}/case.json",
                "base": f"{STATIC}/atm/{atm_id}",
                "shape": atm.get("shape"),
                "spacing_mm": atm.get("spacing_mm"),
                "airway_volume_cm3": atm.get("airway_volume_cm3"),
                "planes": atm.get("planes"),
                "window": atm.get("window"),
                # ontology-grounded phenotypes from UD's ATM'22 MMKG handoff —
                # the only millimetre-true airway numbers in the console
                "kg": kg_cases.get(atm_id),
                # the console prints this verbatim; see pair_atm()
                "pairing": ("reference CT — ATM'22 is public adult thoracic CT, "
                            "a different subject from this clip"),
            } if atm else None),
            "id": scope,
            "label": scope,
            "note": HIGHLIGHT.get(scope, ""),
            "region": "Subglottis / trachea",
            "reconstruction": ("Clean connected tube" if has_mesh
                               else ("Recovered, partial" if scope in recovered
                                     else "Not reconstructed")),
            "reliability": rel,
            "source_video": video_for(scope) or "—",
            "evidence": {
                "frames": bool(clip.get("duration_s")),
                # a CT is shown, but it is a REFERENCE case, never this child's —
                # see pair_atm(); the console renders this as "reference" not "yes"
                "ct": "reference" if atm else False,
                "mesh": has_mesh or scope in recovered,
                # the CT side now carries a real ontology-grounded graph
                "kg": bool(kg_cases.get(atm_id)),
            },
            "clip": {
                "duration_s": clip.get("duration_s"),
                "fps": clip.get("fps"),
                "frame_wh": clip.get("frame_wh"),
                "calib_rms_px": calib.get("rms_px"),
                "metric_scale": bool(calib.get("metric")),
            },
            # no phases: these are bronchoscopy clips, not respiratory 4D series
            "phases": [],
            "geometry": None,
            "findings": [{
                "title": "No graded finding yet",
                "status": rel,
                "text": (f"{rel_note.capitalize()}. Numbers appear here once a "
                         f"measurement window is accepted and a clinical grade is "
                         f"attached; nothing is inferred from the clip alone."),
            }],
            "phenotype": {
                "csa_reduction_pct": None,
                "eq_diam_reduction_pct": None,
                "dynamic_collapse_pct": None,
                "confidence": "QC",
                "confidence_note": rel_note,
            },
            "rings": [],
            "evidence_chain": [
                {"k": "Source clip", "v": video_for(scope) or "—"},
                {"k": "Frames", "v": (f"{clip.get('duration_s', 0):.0f}s @ "
                                      f"{clip.get('fps', 0):.0f} fps"
                                      if clip.get("duration_s") else "—")},
                {"k": "Calibration", "v": (f"RMS {calib['rms_px']:.2f} px"
                                           if calib.get("rms_px") else "—")},
                {"k": "Scale", "v": "up to scale" if not calib.get("metric") else "metric"},
                {"k": "Reconstruction", "v": rec.get("status", "—")},
                {"k": "Clinical grade", "v": "pending"},
            ],
            "planning": {"options": [
                "Virtual airway dilation", "Stent sizing preview",
                "Resection / reconstruction preview", "Observation / no intervention"]},
        })

    # the shortlist leads, then everything else by id
    order = {k: i for i, k in enumerate(HIGHLIGHT)}
    cases.sort(key=lambda c: (order.get(c["id"], 99), c["id"]))

    return {
        "study": {
            "title": "Airway Digital Twin",
            "subtitle": "Project GENESIS · pediatric airway",
            "cohort": f"{len(cases)} clips",
        },
        "disclaimer": DISCLAIMER,
        "ply_unmatched": ply.get("unmatched", []),
        "kg_meta": ({"n_cases": kg.get("n_cases"), "n_triples": kg.get("n_triples"),
                     "ontology": kg.get("ontology"), "cohort": kg.get("cohort"),
                     "source": kg.get("source"), "provenance": kg.get("provenance")}
                    if kg else None),
        "provenance": {
            "endoscopy_index": os.path.relpath(ENDO, BASE).replace("\\", "/"),
            "videos": os.path.relpath(VIDEOS, BASE).replace("\\", "/"),
            "ct_pairing": ("intentionally absent — the CT and endoscopy cohorts are "
                           "different subjects; the id overlap is a collision"),
        },
        "cases": cases,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    p = build()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(p, f, indent=1)
    n_mesh = sum(1 for c in p["cases"] if c["evidence"]["mesh"])
    n_vid = sum(1 for c in p["cases"] if c["source_video"] != "—")
    print(f"{len(p['cases'])} cases  |  {n_mesh} with geometry  |  {n_vid} with a source clip")
    for c in p["cases"][:6]:
        print(f"   {c['id']:7} {c['reliability']:15} {c['source_video']}")
    print(f"-> {os.path.relpath(a.out, BASE)}")


if __name__ == "__main__":
    main()
