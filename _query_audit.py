"""Headless audit: count how many of the 20 CORAL PDAC patients match each query."""
import json, os, re

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

kg = json.load(open("mmkg_cache/unified_mmkg.json", encoding="utf-8"))
nodes = {k: v for k, v in kg["nodes"].items()
         if v.get("dataset") != "FLARE23" and v.get("subtype") != "MultiOrganCT"}
dropped = set(kg["nodes"]) - set(nodes)
edges = [e for e in kg["edges"] if e["source"] not in dropped and e["target"] not in dropped]

SKIP = {"alignsTo", "tumorSizeSimilar"}

def node_display(n):
    return (n or {}).get("name") or (n or {}).get("site") or (n or {}).get("type", "")

enh = {}
for pid in range(20):
    pn = f"patient:pdac_{pid:03d}"
    tn = f"tumor:pdac_{pid:03d}"
    nt = f"CORAL/{pid}.txt"
    note = open(nt, encoding="utf-8", errors="ignore").read() if os.path.exists(nt) else ""
    low = note.lower()

    locs, mets, txs = [], [], []
    for e in edges:
        s, t, r = e.get("source"), e.get("target"), e.get("relation")
        if r in SKIP: continue
        nm = node_display(nodes.get(t))
        if s == tn and r == "locatedIn" and nm and nm != "Organ": locs.append(nm)
        elif s == pn and r == "hasMetastasis" and nm and nm != "Metastasis": mets.append(nm)
        elif s == pn and r == "receivedTreatment" and nm: txs.append(nm)

    size = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*cm(?:\s*mass|\s*tumor|\s*lesion|\s*pancreatic)?", low)
    if m:
        v = float(m.group(1))
        if 0.5 <= v <= 15: size = v

    ves = []
    pairs = [
        (r"(sma|superior mesenteric artery)", "SMA"),
        (r"(smv|superior mesenteric vein)", "SMV"),
        (r"(celiac|celiac axis)", "Celiac Axis"),
        (r"(portal vein)", "Portal Vein"),
        (r"(hepatic artery|common hepatic|cha\b)", "Hepatic Artery"),
    ]
    verbs = r"(encas|abut|invad|involv|narrow|compres|thromb)"
    for pat, name in pairs:
        if re.search(pat + r".{0,50}" + verbs, low) or re.search(verbs + r".{0,50}" + pat, low):
            ves.append(name)

    res = "Unknown"
    if re.search(r"borderline[\s-]*resectable", low): res = "Borderline Resectable"
    elif re.search(r"locally\s+advanced", low) and "unresectable" in low: res = "Locally Advanced (Unresectable)"
    elif re.search(r"locally\s+advanced", low): res = "Locally Advanced"
    elif "unresectable" in low: res = "Unresectable"
    elif "metastatic" in low: res = "Metastatic"

    out = "Unknown"
    if re.search(r"partial\s+response|partial\s+remission", low): out = "Partial Response"
    if re.search(r"stable\s+disease", low): out = "Stable Disease"
    if re.search(r"progressive|disease\s+progression|progressed\s+on|worsening|interval\s+increase|new\s+metastatic", low): out = "Progression"
    if re.search(r"recurrence|recurrent\s+disease|cancer\s+recurred", low):
        neg = re.search(r"(no\s+recurrence|r/o\s+recurrence|rule\s+out\s+recurrence|without\s+recurrence)", low)
        pos = re.search(r"(evidence\s+of\s+recurrence|disease\s+recurrence|confirmed\s+recurrence)", low)
        if pos or not neg: out = "Recurrence"

    enh[pid] = dict(
        id=pid, kg_locations=locs, kg_metastasis=mets, kg_treatments=txs,
        vessels_involved=ves, resectability=res, outcome=out,
        biliary=bool(re.search(r"biliary|stent|jaundice|cholangitis", low)),
        aggressive=bool(re.search(r"infiltrative|diffuse|poorly\s+differentiated|undifferentiated|aggressive", low)),
        neoadjuvant="neoadjuvant" in low,
        surgery=bool(re.search(r"whipple|pancreaticoduodenectomy|distal\s+pancreatectomy|surgical\s+resection", low)),
        tumor_size_cm=size,
    )


def match(qid, ep):
    if qid == 0:   return "Borderline" in ep["resectability"] and bool(ep["vessels_involved"])
    if qid == 1:   return "Locally Advanced" in ep["resectability"] and bool(ep["vessels_involved"])
    if qid == 2:   return len(ep["kg_locations"]) >= 2
    if qid == 3:   return "PancreaticHead" in ep["kg_locations"] and ep["biliary"]
    if qid == 4:   return ep["aggressive"] or (ep["tumor_size_cm"] is not None and ep["tumor_size_cm"] >= 4.0)
    if qid == 5:   return "Gemcitabine" in ep["kg_treatments"] and "Abraxane" in ep["kg_treatments"] and "FOLFIRINOX" not in ep["kg_treatments"]
    if qid == 6:   return "Liver" in ep["kg_metastasis"] and "Metastatic" in ep["resectability"]
    if qid == 7:   return bool(ep["vessels_involved"]) and "Gemcitabine" in ep["kg_treatments"]
    if qid == 8:   return "LymphNode" in ep["kg_metastasis"] and len(ep["kg_treatments"]) >= 3
    if qid == 9:   return ep["neoadjuvant"]
    if qid == 10:  return bool(ep["vessels_involved"]) and "Gemcitabine" in ep["kg_treatments"] and ep["outcome"] != "Unknown"
    if qid == 11:  return ep["tumor_size_cm"] is not None and bool(ep["kg_treatments"])
    if qid == 12:
        h, t = "PancreaticHead" in ep["kg_locations"], "PancreaticTail" in ep["kg_locations"]
        return (h or t) and not (h and t)
    if qid == 13:  return ep["outcome"] == "Recurrence"
    if qid == 14:  return "FOLFIRINOX" in ep["kg_treatments"] and ep["outcome"] != "Unknown" and ep["tumor_size_cm"] is not None
    if qid == 17:  return len(ep["kg_locations"]) >= 2 and bool(ep["kg_metastasis"])
    if qid == 18:  return ep["tumor_size_cm"] is not None and ep["tumor_size_cm"] >= 4.0 and ep["outcome"] != "Unknown"
    if qid == 19:  return "PancreaticHead" in ep["kg_locations"] and ep["biliary"]
    if qid == 20:  return ep["aggressive"] and len(ep["kg_treatments"]) >= 2
    if qid == 21:  return bool(ep["vessels_involved"])
    if qid == 22:  return ep["tumor_size_cm"] is not None and ep["surgery"]
    if qid == 23:  return len(ep["vessels_involved"]) >= 2 and ep["outcome"] != "Unknown"
    if qid == 24:  return ep["neoadjuvant"] and ep["tumor_size_cm"] is not None
    if qid == 25:  return "Gemcitabine" in ep["kg_treatments"] and "Abraxane" in ep["kg_treatments"] and ep["tumor_size_cm"] is not None
    if qid == 26:  return ep["outcome"] == "Stable Disease"
    if qid == 27:  return ep["outcome"] == "Progression"
    if qid == 28:  return "LymphNode" in ep["kg_metastasis"] and bool(ep["kg_locations"])
    if qid == 29:  return ep["biliary"] and "PancreaticHead" in ep["kg_locations"]
    if qid == 30:  return len(ep["kg_treatments"]) >= 3 and ep["tumor_size_cm"] is not None
    if qid == 31:  return ep["surgery"] and bool(ep["kg_locations"])
    return False


QUERIES = [
    (0, "Cohort", "Borderline resectable + vascular"),
    (1, "Cohort", "Locally advanced + vascular"),
    (2, "Cohort", "Multifocal pancreatic disease (>=2 locs)"),
    (3, "Cohort", "Biliary obstruction (head mass)"),
    (4, "Cohort", "Aggressive / large tumor phenotype"),
    (5, "Cohort", "First-line Gem+nab-Pac (no FOLFIRINOX)"),
    (6, "Cohort", "Metastatic + liver metastasis"),
    (7, "Cohort", "Vascular + Gemcitabine"),
    (8, "Cohort", "Node-positive + >=3 agents"),
    (9, "Cohort", "Neoadjuvant therapy"),
    (10, "I2C", "Vascular -> treatment response"),
    (11, "I2C", "Tumor size -> treatment selection"),
    (12, "I2C", "Head vs Tail -> clinical decisions"),
    (17, "I2C", "Multi-segment -> metastasis burden"),
    (18, "I2C", "Large tumor (>4cm) -> outcome"),
    (19, "I2C", "Head -> biliary complications"),
    (20, "I2C", "Aggressive -> treatment intensity"),
    (21, "I2C", "Vascular encasement -> resectability"),
    (22, "I2C", "Tumor size -> surgical candidacy"),
    (23, "I2C", "Multi-vessel -> outcome"),
    (13, "C2I", "Recurrence -> imaging phenotype"),
    (14, "C2I", "FOLFIRINOX response -> CT phenotype"),
    (24, "C2I", "Neoadjuvant -> tumor size"),
    (25, "C2I", "Gem+Abraxane -> imaging"),
    (26, "C2I", "Stable disease -> CT features"),
    (27, "C2I", "Progression -> imaging evolution"),
    (28, "C2I", "Node-positive -> anatomical distribution"),
    (29, "C2I", "Biliary -> head imaging"),
    (30, "C2I", "Multi-agent chemo -> tumor response"),
    (31, "C2I", "Surgery -> post-op imaging"),
]

zero, low, mid, high = 0, 0, 0, 0
print(f"{'ID':>3} {'Type':<6} {'Match':>6}  Query")
print("-"*72)
for qid, qt, title in QUERIES:
    n = sum(1 for ep in enh.values() if match(qid, ep))
    print(f"{qid:>3} {qt:<6} {n:>3}/20  {title}")
    if n == 0: zero += 1
    elif n <= 2: low += 1
    elif n <= 8: mid += 1
    else: high += 1

print()
print(f"Summary: {zero} queries with 0 matches, {low} with 1-2, {mid} with 3-8, {high} with >8")
