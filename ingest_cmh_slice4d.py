"""
ingest_cmh_slice4d.py
=====================
De-identify + cache the axial CT slice sweep per PEEP for the Whole Airway (CT) tab's
slice-to-3D viewer. The raw axial videos have BURNED-IN PHI (patient name, MRN, DOB,
accession) in every corner; the anatomy is centered. We CROP to the central anatomy
(dropping all corner text), sample the sweep, and write a light JPEG-b64 cache.

Outputs mmkg_cache_4d/cmh_slice4d/peep{5,7,8}.json = {peep, n, frames_b64}.
Also writes a verification montage (start/mid/end cropped) per PEEP to VERIFY no PHI
remains BEFORE anything is shown.

SAFETY: the crop keeps only x in [0.29,0.69]W (corner text lives at x<0.15 or x>0.73) and
y in [0.02,0.80]H — so all four PHI corners are removed by construction. Verify visually.

  python ingest_cmh_slice4d.py            # build all + montages
"""
import os, json, base64, argparse
import numpy as np, cv2
import imageio.v2 as iio

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "HCM data", "16-V1 4D-CT Chest", "16-V1 4D-CT Chest")
OUTDIR = os.path.join(BASE, "mmkg_cache_4d", "cmh_slice4d")
VERIFY = os.path.join(BASE, "analysis_out", "airway_ref")     # reuse for verification pngs
CROP = dict(x0=0.29, x1=0.69, y0=0.02, y1=0.80)               # text-free anatomy window
NSAMPLE, OUTW = 72, 340


def video_path(peep):
    return os.path.join(ROOT, f"PEEP {peep}", "Axial.avi")


def crop_deid(fr):
    H, W = fr.shape[:2]
    x0, x1 = int(CROP["x0"] * W), int(CROP["x1"] * W)
    y0, y1 = int(CROP["y0"] * H), int(CROP["y1"] * H)
    c = fr[y0:y1, x0:x1]
    h = int(c.shape[0] * OUTW / c.shape[1])
    return cv2.resize(c, (OUTW, h))


def build(peep):
    fp = video_path(peep)
    if not os.path.exists(fp):
        print(f"  PEEP {peep}: video missing {fp}"); return None
    rd = iio.get_reader(fp, "ffmpeg"); n = rd.count_frames()
    idx = np.linspace(0, n - 1, min(NSAMPLE, n)).round().astype(int)
    frames, samples = [], {}
    for k, i in enumerate(idx):
        try:
            fr = cv2.cvtColor(rd.get_data(int(i)), cv2.COLOR_RGB2BGR)
        except Exception:
            continue
        c = crop_deid(fr)
        _, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 82])
        frames.append(base64.b64encode(buf).decode())
        if k in (0, len(idx) // 2, len(idx) - 1):
            samples[k] = c
    rd.close()
    # verification montage (are the corners really gone?)
    if samples:
        strip = np.hstack([samples[k] for k in sorted(samples)])
        cv2.putText(strip, f"PEEP {peep}  DE-ID CHECK (start/mid/end)", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        os.makedirs(VERIFY, exist_ok=True)
        cv2.imwrite(os.path.join(VERIFY, f"slice4d_deid_peep{peep}.png"), strip)
    return {"peep": int(peep), "n": len(frames), "source": "CT THORAX 0.6 ST AXIAL (de-identified crop)",
            "frames_b64": frames}


def main():
    ap = argparse.ArgumentParser(); ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    for peep in (5, 7, 8):
        doc = build(peep)
        if not doc:
            continue
        p = os.path.join(OUTDIR, f"peep{peep}.json")
        json.dump(doc, open(p, "w"))
        print(f"  PEEP {peep}: {doc['n']} de-id slices -> {os.path.relpath(p, BASE)} "
              f"({os.path.getsize(p)/1e6:.1f} MB) | verify: slice4d_deid_peep{peep}.png")


if __name__ == "__main__":
    main()
