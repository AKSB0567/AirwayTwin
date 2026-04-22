"""
Screen recorder for PDAC MMKG Platform demo.
Records the full screen for a set duration while you interact with the app.

Usage:
    python record_demo.py              # record 120s (2 min)
    python record_demo.py 300          # record 300s (5 min)
    python record_demo.py 60 --fps 15  # 60s at 15 fps

Output: demo_recording.mp4

Instructions:
1. Open http://localhost:8503 in your browser (maximize it)
2. Run this script
3. You have 3 seconds to switch to the browser
4. Interact with the app (switch queries, scroll, etc.)
5. Recording stops automatically after the set duration
"""
import sys, time, os
import cv2
import numpy as np
import mss

BASE = os.path.dirname(os.path.abspath(__file__))
DURATION = int(sys.argv[1]) if len(sys.argv) > 1 else 120
FPS = 15
for i, arg in enumerate(sys.argv):
    if arg == "--fps" and i + 1 < len(sys.argv):
        FPS = int(sys.argv[i + 1])

OUT = os.path.join(BASE, "demo_recording.mp4")

print(f"Recording: {DURATION}s at {FPS} fps -> {OUT}")
print(f"Switch to the browser window now...")
print(f"Recording starts in:")
for i in range(3, 0, -1):
    print(f"  {i}...")
    time.sleep(1)
print("RECORDING!")

sct = mss.mss()
monitor = sct.monitors[1]  # primary monitor
w, h = monitor["width"], monitor["height"]

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT, fourcc, FPS, (w, h))

t0 = time.time()
frame_interval = 1.0 / FPS
next_frame = t0

try:
    while time.time() - t0 < DURATION:
        now = time.time()
        if now < next_frame:
            time.sleep(max(0, next_frame - now - 0.001))
            continue
        next_frame += frame_interval

        img = sct.grab(monitor)
        frame = np.array(img)[:, :, :3]  # BGRA -> BGR
        writer.write(frame)

        elapsed = int(now - t0)
        remaining = DURATION - elapsed
        if elapsed % 10 == 0:
            print(f"\r  Recording... {elapsed}s / {DURATION}s ({remaining}s remaining)", end="", flush=True)
except KeyboardInterrupt:
    print("\n  Stopped early.")

writer.release()
elapsed = int(time.time() - t0)
size_mb = os.path.getsize(OUT) / 1e6
print(f"\n\nDone! Recorded {elapsed}s -> {OUT} ({size_mb:.1f} MB)")
