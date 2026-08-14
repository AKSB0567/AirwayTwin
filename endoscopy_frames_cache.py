"""
endoscopy_frames_cache.py
=========================
Cache a frame-by-frame sequence per reconstructed endoscopy clip so the app can show the
SOURCE frames (the exact undistorted frames that built the 3D) next to the mesh, as an
easy step-through. Reads PILOT/<scope>/images (already produced by the pipeline), samples
up to N, downsamples to a light JPEG, writes mmkg_cache_endoscopy/frames/<scope>.json.

Decoupled: does NOT touch endoscopy_3d.json, and SKIPS clips currently being written by
endoscopy_recover.py so it can run while recovery is in flight.

  python endoscopy_frames_cache.py            # all 'done' clips
  python endoscopy_frames_cache.py --only 7-V1
"""
import os, json, base64, argparse
import numpy as np, cv2

BASE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(BASE, "analysis_out", "endoscopy", "PILOT")
CACHE = os.path.join(BASE, "mmkg_cache_endoscopy")
FRAMES_DIR = os.path.join(CACHE, "frames")
RECOVERING = {"2-V1", "18-V1", "33-V1", "31-V1", "14-V2", "25-V1"}   # being written by endoscopy_recover.py
MAXN, WIDTH = 50, 480


def done_scopes():
    d = json.load(open(os.path.join(CACHE, "endoscopy_3d.json")))
    return [c["scope"] for c in d["cases"] if c["recon"]["status"] == "done"]


def build(scope):
    img_dir = os.path.join(PILOT, scope, "images")
    if not os.path.isdir(img_dir):
        return None
    names = sorted(n for n in os.listdir(img_dir) if n.endswith(".png"))
    if not names:
        return None
    if len(names) > MAXN:
        idx = np.linspace(0, len(names) - 1, MAXN).round().astype(int)
        names = [names[i] for i in idx]
    frames = []
    for nm in names:
        im = cv2.imread(os.path.join(img_dir, nm))
        h = int(im.shape[0] * WIDTH / im.shape[1])
        im = cv2.resize(im, (WIDTH, h))
        _, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])
        frames.append(base64.b64encode(buf).decode())
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(FRAMES_DIR, exist_ok=True)
    scopes = a.only.split(",") if a.only else done_scopes()
    for s in scopes:
        if s in RECOVERING and not a.only:
            print(f"  skip {s} (being recovered)"); continue
        fr = build(s)
        if not fr:
            print(f"  {s}: no frames on disk"); continue
        p = os.path.join(FRAMES_DIR, s + ".json")
        json.dump({"scope": s, "n": len(fr), "width": WIDTH, "frames_b64": fr}, open(p, "w"))
        print(f"  {s}: {len(fr)} frames -> {os.path.relpath(p, BASE)} ({os.path.getsize(p)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
