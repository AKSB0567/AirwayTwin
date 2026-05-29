"""Exercise the dynamic parser on realistic queries — mirrors logic in integrated_app.py"""
import json, os, re

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

# Copy vocab + parser from integrated_app.py
_MMKG_VOCAB = {
    "locations": [
        ([r"pancreatic\s*head", r"head\s*of\s*(?:the\s*)?pancreas", r"\bhead\s*(?:mass|tumor|lesion)\b", r"\bhead\b"], "PancreaticHead"),
        ([r"pancreatic\s*body", r"body\s*of\s*(?:the\s*)?pancreas", r"\bbody\s*(?:mass|tumor|lesion)\b"], "PancreaticBody"),
        ([r"pancreatic\s*tail", r"tail\s*of\s*(?:the\s*)?pancreas", r"distal\s*pancreas", r"\btail\s*(?:mass|tumor|lesion)\b"], "PancreaticTail"),
    ],
    "metastasis": [
        ([r"liver\s*met\w*", r"hepatic\s*met\w*", r"\bliver\s*(?:metastas|lesion|involvement|disease)", r"mets\s+to\s+(?:the\s+)?liver", r"\bhepatic\s+lesion"], "Liver"),
        ([r"lung\s*met\w*", r"pulmonary\s*met\w*", r"pulmonary\s*nodul", r"\blung\s*metastas"], "Lung"),
        ([r"lymph\s*node", r"\bnodal\b", r"\bLN\b", r"node[-\s]positive"], "LymphNode"),
    ],
    "treatments": [
        ([r"\bfolfirinox\b", r"\bfolfox\b"], "FOLFIRINOX"),
        ([r"\bgemcitabine\b", r"\bgemzar\b", r"\bgem\b(?!\w)"], "Gemcitabine"),
        ([r"\babraxane\b", r"nab[-\s]?paclitaxel", r"\bnab[-\s]?P\b"], "Abraxane"),
        ([r"\boxaliplatin\b"], "Oxaliplatin"),
    ],
    "vessels": [
        ([r"\bSMA\b", r"superior\s*mesenteric\s*artery"], "SMA"),
        ([r"\bSMV\b", r"superior\s*mesenteric\s*vein"], "SMV"),
        ([r"celiac\s*axis", r"\bceliac\b", r"celiac\s*trunk"], "Celiac Axis"),
        ([r"portal\s*vein", r"\bMPV\b"], "Portal Vein"),
        ([r"hepatic\s*artery", r"\bCHA\b", r"common\s*hepatic"], "Hepatic Artery"),
    ],
    "resectability": [
        ([r"borderline"], "Borderline Resectable"),
        ([r"locally\s*advanced\b(?!.*unresectable)"], "Locally Advanced"),
        ([r"locally\s*advanced.*unresectable"], "Locally Advanced (Unresectable)"),
        ([r"\bmetastatic\b", r"stage\s*IV\b"], "Metastatic"),
        ([r"\bunresectable\b"], "Unresectable"),
        ([r"(?<!un)resectable"], "Resectable"),
    ],
    "outcome": [
        ([r"recurrence", r"recurred", r"recurrent\s*disease"], "Recurrence"),
        ([r"progression", r"progressed", r"progressive\s*disease"], "Progression"),
        ([r"stable\s*disease"], "Stable Disease"),
        ([r"partial\s*response", r"partial\s*remission"], "Partial Response"),
    ],
    "flags": [
        ([r"aggressive", r"infiltrative", r"poorly\s*differentiated", r"undifferentiated", r"high[-\s]*grade"], "aggressive"),
        ([r"biliary", r"jaundice", r"\bstent\b", r"cholangitis", r"bile\s*duct"], "biliary"),
        ([r"neoadjuvant"], "neoadjuvant"),
        ([r"\bwhipple\b", r"pancreaticoduodenectomy", r"distal\s*pancreatectomy", r"surgical\s*resection", r"\bsurgery\b"], "surgery"),
    ],
}
_VESSEL_GENERIC_RE = re.compile(r"\bvascul(?:ar|ature)\b|\bvessels?\b|encas|abutment|invad", re.I)
_SIZE_GT_RE = re.compile(r">\s*(\d+(?:\.\d+)?)\s*cm", re.I)
_SIZE_LT_RE = re.compile(r"<\s*(\d+(?:\.\d+)?)\s*cm", re.I)
_SIZE_LARGE_RE = re.compile(r"\blarge\s+(?:tumor|mass|lesion)", re.I)
_SIZE_SMALL_RE = re.compile(r"\bsmall\s+(?:tumor|mass|lesion)", re.I)


def parse(text):
    out = {"locations": [], "metastasis": [], "treatments": [], "vessels": [],
           "vessel_any": False, "resectability": [], "outcome": [],
           "flags": set(), "size_min_cm": None, "size_max_cm": None,
           "matched_spans": []}
    if not text: return out
    low = text.lower()

    def _scan(field, src, dest, single_value=False):
        for patterns, canonical in src:
            for pat in patterns:
                if re.search(pat, low, re.I):
                    if canonical not in out[dest]:
                        out[dest].append(canonical)
                        out["matched_spans"].append((field, canonical))
                    if single_value:
                        return
                    break
    _scan("location", _MMKG_VOCAB["locations"], "locations")
    _scan("metastasis", _MMKG_VOCAB["metastasis"], "metastasis")
    _scan("treatment", _MMKG_VOCAB["treatments"], "treatments")
    _scan("vessel", _MMKG_VOCAB["vessels"], "vessels")
    _scan("resectability", _MMKG_VOCAB["resectability"], "resectability", single_value=True)
    _scan("outcome", _MMKG_VOCAB["outcome"], "outcome", single_value=True)
    if re.search(r"\bmetasta\w*\b|\bmets\b|stage\s*IV\b", low, re.I):
        if re.search(r"\bliver\b", low, re.I) and "Liver" not in out["metastasis"]:
            out["metastasis"].append("Liver"); out["matched_spans"].append(("metastasis", "Liver (ctx)"))
        if re.search(r"\blung\b", low, re.I) and "Lung" not in out["metastasis"]:
            out["metastasis"].append("Lung"); out["matched_spans"].append(("metastasis", "Lung (ctx)"))

    for patterns, flag in _MMKG_VOCAB["flags"]:
        if any(re.search(p, low, re.I) for p in patterns):
            out["flags"].add(flag)
            out["matched_spans"].append(("flag", flag))

    if not out["vessels"] and _VESSEL_GENERIC_RE.search(low):
        out["vessel_any"] = True
        out["matched_spans"].append(("vessel", "any"))

    m = _SIZE_GT_RE.search(low)
    if m: out["size_min_cm"] = float(m.group(1)); out["matched_spans"].append(("size", f">{m.group(1)} cm"))
    m = _SIZE_LT_RE.search(low)
    if m: out["size_max_cm"] = float(m.group(1)); out["matched_spans"].append(("size", f"<{m.group(1)} cm"))
    if _SIZE_LARGE_RE.search(low) and out["size_min_cm"] is None:
        out["size_min_cm"] = 4.0; out["matched_spans"].append(("size", "large (>=4 cm)"))
    if _SIZE_SMALL_RE.search(low) and out["size_max_cm"] is None:
        out["size_max_cm"] = 2.0; out["matched_spans"].append(("size", "small (<=2 cm)"))
    return out


# Load enh_patients from audit script
import sys
sys.path.insert(0, BASE)
from _query_audit import enh


def apply_filters(F):
    has_any = any([F["locations"], F["metastasis"], F["treatments"], F["vessels"],
                   F["vessel_any"], F["resectability"], F["outcome"], F["flags"],
                   F["size_min_cm"] is not None, F["size_max_cm"] is not None])
    if not has_any: return []
    results = []
    for pid, ep in enh.items():
        if F["locations"] and not set(F["locations"]).issubset(set(ep["kg_locations"])): continue
        if F["metastasis"] and not set(F["metastasis"]).issubset(set(ep["kg_metastasis"])): continue
        if F["treatments"] and not set(F["treatments"]).issubset(set(ep["kg_treatments"])): continue
        if F["vessels"] and not set(F["vessels"]).issubset(set(ep["vessels_involved"])): continue
        elif F["vessel_any"] and not ep["vessels_involved"]: continue
        if F["resectability"] and ep["resectability"] not in F["resectability"]: continue
        if F["outcome"] and ep["outcome"] not in F["outcome"]: continue
        if F["flags"]:
            missing = [f for f in F["flags"] if not ep.get(f)]
            if missing: continue
        if F["size_min_cm"] is not None:
            s = ep.get("tumor_size_cm")
            if s is None or s < F["size_min_cm"]: continue
        if F["size_max_cm"] is not None:
            s = ep.get("tumor_size_cm")
            if s is None or s > F["size_max_cm"]: continue
        results.append(pid)
    return results


SAMPLES = [
    "pancreatic head tumor with biliary obstruction on Gemcitabine",
    "liver metastasis FOLFIRINOX",
    "borderline resectable SMA encasement",
    "aggressive tumor > 3 cm with progression",
    "neoadjuvant therapy before Whipple",
    "metastatic disease liver lymph node Gemcitabine Abraxane",
    "pancreatic tail tumor Oxaliplatin",
    "locally advanced celiac axis",
    "vascular involvement Gemcitabine",
    "stable disease on FOLFIRINOX",
    "recurrence after Whipple",
    "head mass biliary stent",
    "random nonsense sausage zebra",   # edge: no filters extracted
    "",                                 # edge: empty
    "patients with large tumor and lymph node metastasis",
]

print(f"{'matches':>4} | Query  |  parsed filters")
print("-" * 100)
for q in SAMPLES:
    F = parse(q)
    matches = apply_filters(F)
    chips = "  ".join(f"{k}={v}" for k, v in F["matched_spans"])
    qshort = (q[:40] + "…") if len(q) > 40 else q
    print(f"{len(matches):>4}  | {qshort:<42} |  {chips}")
