#!/usr/bin/env python3
"""Pass 1: run tiled YOLOv8 once and save every raw detection per frame.

Output: detections.json  {"width","height","fps","frames": {frame: [[x1,y1,x2,y2,conf],...]}}
Pass 2 (link_tracks.py) links these detections over time, so thresholds can be
tuned in seconds without re-running the 18-minute detection.
"""
import argparse
import json
import time

import cv2
from ultralytics import YOLO

from detect_track import detect, tile_origins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", default="1572378-uhd_2560_1440_24fps.mp4")
    p.add_argument("--out", default="detections.json")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.02)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--tile-imgsz", type=int, default=640)
    p.add_argument("--full-imgsz", type=int, default=2560)
    p.add_argument("--min-side", type=int, default=6)
    a = p.parse_args()

    cap = cv2.VideoCapture(a.video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    model = YOLO(a.model)
    origins = tile_origins(w, h, a.tile, a.overlap)

    out = {"width": w, "height": h, "fps": fps, "frames": {}}
    t0, i = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        b, s = detect(model, frame, origins, a)
        out["frames"][str(i)] = [[round(float(v), 1) for v in box] + [round(float(c), 3)]
                                 for box, c in zip(b, s)]
        i += 1
        if i % 50 == 0 or i == 1:
            with open(a.out, "w") as f:
                json.dump(out, f)
            print(f"frame {i}  elapsed {time.time() - t0:.0f}s", flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"DONE: {i} frames saved to {a.out}", flush=True)


if __name__ == "__main__":
    main()
