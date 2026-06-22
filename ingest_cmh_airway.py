"""
ingest_cmh_airway.py
====================
De-identify + ingest the dynamic 4D airway-CT study (folder labelled "HCM data",
actually a pediatric dynamic airway-collapse CT at graded PEEP) into a SANITIZED
cache the app can read.

The raw JPG frames carry burned-in PHI in the far-left corner (name / MRN / DOB)
and far-right corner (institution / date / accession). The airway 3D-reconstruction
is centred, so a horizontal centre-crop removes both PHI blocks while keeping the
airway. Every crop is re-encoded (JPEG) into mmkg_cache_4d/cmh_airway/ — the app
reads ONLY this sanitized cache, never the raw "HCM data/" folder.

Output:
  mmkg_cache_4d/cmh_airway/peep<N>/rot_<i>.jpg   (cropped frames, for inspection)
  mmkg_cache_4d/cmh_airway/meta.json             (base64 frames + de-id measurements)

Run: python ingest_cmh_airway.py
"""
import os, re, glob, json, base64, io
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "HCM data", "16-V1 4D-CT Chest", "16-V1 4D-CT Chest")
OUT = os.path.join(BASE, "mmkg_cache_4d", "cmh_airway")

# Centre-crop box (normalized x0, y0, x1, y1). The far-left name/MRN/DOB block and
# the far-right institution/date/accession block are both outside [0.30, 0.70] in x,
# so the horizontal crop alone removes all burned-in identifiers; the vertical crop
# just trims the orientation letters and the workstation caption for a clean view.
CROP = (0.30, 0.10, 0.70, 0.82)

# De-identified airway cross-sectional area (sq.cm), max / min — transcribed from the
# report with all identifiers stripped. NOT read from the PHI PDF at runtime.
MEAS = {
    5: {"Trachea": (0.27, 0.16), "Right mainstem": (0.25, 0.21), "Left mainstem": (0.07, 0.04)},
    7: {"Trachea": (0.37, 0.22), "Right mainstem": (0.31, 0.19), "Left mainstem": (0.12, 0.05)},
    8: {"Trachea": (0.28, 0.21), "Right mainstem": (0.32, 0.21), "Left mainstem": (0.12, 0.08)},
}


def crop_box(im):
    w, h = im.size
    x0, y0, x1, y1 = CROP
    return im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))


def natural_frames(peep):
    d = os.path.join(RAW, f"PEEP {peep}", f"PEEP {peep} Reconstruction Model")
    files = glob.glob(os.path.join(d, "Image *.jpg"))
    # sort by the integer in "Image N.jpg" (not lexical: 1,10,11,...,2)
    return sorted(files, key=lambda p: int(re.search(r"Image (\d+)", os.path.basename(p)).group(1)))


def main():
    if not os.path.isdir(RAW):
        raise SystemExit(f"Raw folder not found: {RAW}")
    os.makedirs(OUT, exist_ok=True)
    peeps_meta = []
    for peep in (5, 7, 8):
        frames = natural_frames(peep)
        if not frames:
            print(f"[warn] no frames for PEEP {peep}")
            continue
        pdir = os.path.join(OUT, f"peep{peep}")
        os.makedirs(pdir, exist_ok=True)
        b64 = []
        for i, fp in enumerate(frames):
            im = Image.open(fp).convert("RGB")
            c = crop_box(im)
            c.save(os.path.join(pdir, f"rot_{i:02d}.jpg"), quality=85)
            buf = io.BytesIO()
            c.save(buf, format="JPEG", quality=82)
            b64.append(base64.b64encode(buf.getvalue()).decode())
        m = MEAS[peep]
        peeps_meta.append({
            "peep": peep,
            "n_frames": len(b64),
            "frames_b64": b64,
            "measurements": {
                seg: {"max": mx, "min": mn,
                      "change_pct": round((mx - mn) / mx * 100) if mx else None}
                for seg, (mx, mn) in m.items()
            },
        })
        print(f"PEEP {peep}: {len(b64)} frames cropped -> {pdir}")

    meta = {
        "deid": True,
        "title": "Dynamic 4D Airway CT (graded PEEP)",
        "subject": "infant male (under 1 year)",
        "indication": "evaluate for tracheomalacia / bronchomalacia",
        "technique": "low-dose dynamic 4D chest CT, no contrast; PEEP 5/7/8 cm H2O; "
                     "3D airway reconstructions on workstation",
        "dose": "CTDIvol 3.2 mGy; DLP 37 mGy-cm",
        "crop_norm": list(CROP),
        "axis": "PEEP (applied airway pressure)",
        "peeps": peeps_meta,
    }
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f)
    print("Wrote", os.path.join(OUT, "meta.json"),
          f"({os.path.getsize(os.path.join(OUT,'meta.json'))//1024} KB)")


if __name__ == "__main__":
    main()
