"""
build_atw_videos.py
===================
Transcode the 15 bronchoscopy clips into web-playable copies for the console.

The originals are 1920x1080 and 300-400 MB each — ~5 GB total, which a browser
will happily choke on when the operator switches case mid-demo. These are
re-encoded to 960px-wide H.264 with faststart, which is small enough to seek
instantly over localhost and still perfectly readable on a projector.

Output goes to `static/atw/video/` because a component iframe cannot be handed
5 GB inline but CAN load `<video src>` from the app's static route.

Run:  python build_atw_videos.py            # skips clips already converted
      python build_atw_videos.py --force
      python build_atw_videos.py --crf 30 --width 960
"""
import os
import re
import glob
import json
import argparse
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "HCM data", "First 15 Videos")
OUT = os.path.join(BASE, "static", "atw", "video")
INDEX = os.path.join(BASE, "mmkg_cache_airway_twin", "video_index.json")


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def scope_of(fn):
    """'11-V2 (video 1).MP4' -> '11-V2'; the suffixes are part of the filename."""
    m = re.match(r"(\d+-V\d+)", os.path.basename(fn))
    return m.group(1) if m else os.path.splitext(os.path.basename(fn))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.dirname(INDEX), exist_ok=True)
    exe = ffmpeg()
    srcs = sorted(glob.glob(os.path.join(SRC, "*.MP4")))
    print(f"{len(srcs)} source clips -> {os.path.relpath(OUT, BASE)}")

    index = {}
    if os.path.exists(INDEX):
        try:
            index = json.load(open(INDEX, encoding="utf-8")).get("clips", {})
        except Exception:
            index = {}

    for i, s in enumerate(srcs, 1):
        scope = scope_of(s)
        # a scope with two clips ('11-V2 (video 1/2)') keeps the first only —
        # the console shows one clip per case and the second is a continuation
        dst = os.path.join(OUT, f"{scope}.mp4")
        if os.path.exists(dst) and not a.force:
            if scope not in index:
                index[scope] = {"file": os.path.basename(dst), "source": os.path.basename(s),
                                "bytes": os.path.getsize(dst)}
            print(f"  [{i:2d}/{len(srcs)}] {scope:8} cached")
            continue
        if scope in index and not a.force:
            print(f"  [{i:2d}/{len(srcs)}] {scope:8} skipped (second clip for this scope)")
            continue
        cmd = [exe, "-y", "-i", s,
               "-vf", f"scale={a.width}:-2",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               "-an",                       # no audio: none of these carry any
               dst]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(dst):
            print(f"  [{i:2d}/{len(srcs)}] {scope:8} FAILED\n     "
                  + "\n     ".join(r.stderr.strip().splitlines()[-3:]))
            continue
        index[scope] = {"file": os.path.basename(dst), "source": os.path.basename(s),
                        "bytes": os.path.getsize(dst)}
        print(f"  [{i:2d}/{len(srcs)}] {scope:8} {os.path.getsize(s)/1e6:6.0f} MB -> "
              f"{os.path.getsize(dst)/1e6:5.1f} MB", flush=True)
        with open(INDEX, "w") as f:
            json.dump({"clips": index, "width": a.width, "crf": a.crf}, f, indent=1)

    with open(INDEX, "w") as f:
        json.dump({"clips": index, "width": a.width, "crf": a.crf}, f, indent=1)
    tot = sum(c["bytes"] for c in index.values())
    print(f"\n{len(index)} clips, {tot/1e6:.0f} MB total -> {os.path.relpath(INDEX, BASE)}")


if __name__ == "__main__":
    main()
