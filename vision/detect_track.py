#!/usr/bin/env python3
"""OKTANT UAV task - Part 2: detect and track all cars, highlight the target.

Method: tiled YOLOv8 inference (sliding windows at native resolution, so
tiny far-away cars are not lost when the 2560x1440 frame is downscaled)
+ one full-frame pass at native size, merged with NMS, then ByteTrack.
Green box = other cars, thick red box = target (the car on the road,
nearest the image centre in the first processed frame).
"""
import argparse
import time
from collections import Counter

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 255), (0, 255, 255)


class Dets:
    """Minimal detections container for BYTETracker (centre xywh)."""

    def __init__(self, xywh, conf, cls):
        self.xywh, self.conf, self.cls = xywh, conf, cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return Dets(self.xywh[i], self.conf[i], self.cls[i])

    @property
    def xyxy(self):
        x, y, w, h = self.xywh.T
        return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", default="1572378-uhd_2560_1440_24fps.mp4")
    p.add_argument("--out", default="result.mp4")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.02)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--tile-imgsz", type=int, default=640)
    p.add_argument("--full-imgsz", type=int, default=2560)
    p.add_argument("--min-side", type=int, default=6, help="drop tiny boxes")
    p.add_argument("--min-hits", type=int, default=8,
                   help="draw a non-target track only after N frames")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=10**9)
    p.add_argument("--max-jump", type=float, default=150.0)
    return p.parse_args()


def tile_origins(w, h, t, ov):
    step = max(1, int(t * (1 - ov)))
    xs = list(range(0, max(w - t, 0) + 1, step))
    ys = list(range(0, max(h - t, 0) + 1, step))
    if xs[-1] != max(w - t, 0):
        xs.append(max(w - t, 0))
    if ys[-1] != max(h - t, 0):
        ys.append(max(h - t, 0))
    return [(x, y) for y in ys for x in xs]


def detect(model, frame, origins, a):
    crops = [frame[y:y + a.tile, x:x + a.tile] for x, y in origins]
    boxes, scores = [], []
    for r, (ox, oy) in zip(
            model.predict(crops, classes=[2, 7], conf=a.conf,
                          imgsz=a.tile_imgsz, verbose=False), origins):
        if len(r.boxes):
            b = r.boxes.xyxy.cpu().numpy()
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
            boxes.append(b)
            scores.append(r.boxes.conf.cpu().numpy())
    r = model.predict(frame, classes=[2, 7], conf=a.conf,
                      imgsz=a.full_imgsz, verbose=False)[0]
    if len(r.boxes):
        boxes.append(r.boxes.xyxy.cpu().numpy())
        scores.append(r.boxes.conf.cpu().numpy())
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    b, s = np.concatenate(boxes), np.concatenate(scores)
    keep = nms(torch.tensor(b), torch.tensor(s), 0.5).numpy()
    b, s = b[keep], s[keep]
    ok = ((b[:, 2] - b[:, 0]) >= a.min_side) & ((b[:, 3] - b[:, 1]) >= a.min_side)
    return b[ok], s[ok]


def draw(frame, box, text, color, thick):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    cv2.putText(frame, text, (x1, max(30, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


def main():
    a = parse_args()
    cap = cv2.VideoCapture(a.video)
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps_in, (w, h))
    model = YOLO(a.model)
    origins = tile_origins(w, h, a.tile, a.overlap)
    print(f"{len(origins)} tiles of {a.tile}px per frame")

    tracker = BYTETracker(IterableSimpleNamespace(
        tracker_type="bytetrack", track_high_thresh=0.06,
        track_low_thresh=0.02, new_track_thresh=0.06, track_buffer=72,
        match_thresh=0.9, fuse_score=True))

    target_id, last = None, (w / 2, h / 2)
    found = total = max_cars = 0
    frames_per_id = Counter()
    last_pos = {}
    fps, t_prev, i = 0.0, time.time(), a.start

    while i <= a.end:
        ok, frame = cap.read()
        if not ok:
            break
        b, s = detect(model, frame, origins, a)
        xywh = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                         b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1) \
            if len(b) else np.zeros((0, 4))
        trk = tracker.update(Dets(xywh, s, np.zeros(len(s))), frame)

        cars = []  # (id, conf, xyxy, cx, cy)
        for t in trk:
            x1, y1, x2, y2, tid, conf = t[:6]
            cars.append((int(tid), float(conf), (x1, y1, x2, y2),
                         (x1 + x2) / 2, (y1 + y2) / 2))
            frames_per_id[int(tid)] += 1
            last_pos[int(tid)] = (round((x1 + x2) / 2), round((y1 + y2) / 2), round(float(conf), 2))

        target = None
        if target_id is not None:
            target = next((c for c in cars if c[0] == target_id), None)
        if target is None and cars:
            pool = [(((c[3] - last[0]) ** 2 + (c[4] - last[1]) ** 2) ** 0.5, c)
                    for c in cars]
            d, c = min(pool, key=lambda z: z[0])
            if target_id is None or d <= a.max_jump:
                target = c
        if target:
            target_id, last = target[0], (target[3], target[4])
            found += 1

        shown = 1 if target else 0
        for c in cars:
            if c is not target and frames_per_id[c[0]] >= a.min_hits:
                draw(frame, c[2], f"car id:{c[0]} {c[1]:.2f}", GREEN, 2)
                shown += 1
        if target:
            draw(frame, target[2],
                 f"TARGET car id:{target[0]} {target[1]:.2f}", RED, 4)

        total += 1
        max_cars = max(max_cars, shown)
        now = time.time()
        inst = 1 / max(now - t_prev, 1e-6)
        fps = inst if total == 1 else 0.9 * fps + 0.1 * inst
        t_prev = now
        cv2.putText(frame, f"FPS: {fps:.2f}  cars: {shown}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, YELLOW, 3)
        writer.write(frame)
        if total % 10 == 1:
            print(f"frame {i}: cars={shown} "
                  f"target={'yes' if target else 'NO'} fps={fps:.2f}")
        i += 1

    writer.release()
    print(f"\nTarget found in {found}/{total} frames; "
          f"max cars shown in one frame: {max_cars}")
    print("Frames per track id:", dict(frames_per_id.most_common()))
    print("Last position per id (x, y, conf):", last_pos)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
