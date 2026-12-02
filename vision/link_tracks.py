#!/usr/bin/env python3
"""Pass 2: link raw detections over time, then (optionally) render the video.

Input : detections.json written by detect_dump.py (every raw detection).
Why   : a real car moves smoothly, noise does not. We link detections into
        tracklets with a constant-velocity prediction, keep tracklets that are
        seen often enough, and fill the missed frames by linear interpolation
        (interpolated boxes are labelled with '~' so nothing is hidden).

Usage :
  python3 link_tracks.py --report              # table of tracklets, no video
  python3 link_tracks.py --render              # auto-select tracklets, write video
  python3 link_tracks.py --render --keep 12 40 # render only these tracklet ids
"""
import argparse
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 255), (0, 255, 255)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dets", default="detections.json")
    p.add_argument("--video", default="1572378-uhd_2560_1440_24fps.mp4")
    p.add_argument("--out", default="result_linked.mp4")
    p.add_argument("--report", action="store_true")
    p.add_argument("--render", action="store_true")
    p.add_argument("--keep", type=int, nargs="*", default=None,
                   help="tracklet ids to draw (default: automatic selection)")
    p.add_argument("--gate", type=float, default=12.0, help="base gate (px)")
    p.add_argument("--gate-gap", type=float, default=0.7,
                   help="extra gate per missed frame (px)")
    p.add_argument("--max-gap", type=int, default=24, help="max missed frames")
    p.add_argument("--min-hits", type=int, default=15)
    p.add_argument("--min-ratio", type=float, default=0.30,
                   help="hits / span a kept tracklet must reach")
    p.add_argument("--min-maxconf", type=float, default=0.06)
    p.add_argument("--report-top", type=int, default=25)
    p.add_argument("--det-fps", type=float, default=0.0,
                   help="detection speed to display on the video")
    return p.parse_args()


class Tracklet:
    def __init__(self, tid):
        self.id = tid
        self.obs = {}  # frame -> (x1, y1, x2, y2, conf)

    @property
    def last(self):
        return max(self.obs)

    @property
    def first(self):
        return min(self.obs)

    def add(self, f, d):
        self.obs[f] = tuple(d)

    def center(self, f):
        d = self.obs[f]
        return (d[0] + d[2]) / 2, (d[1] + d[3]) / 2

    def width(self):
        d = self.obs[self.last]
        return max(d[2] - d[0], 1.0)

    def predict(self, f, n=6):
        """Constant-velocity prediction of the centre at frame f."""
        fr = sorted(self.obs)[-n:]
        cx, cy = self.center(fr[-1])
        if len(fr) < 2:
            return cx, cy
        x0, y0 = self.center(fr[0])
        dt = fr[-1] - fr[0]
        vx, vy = (cx - x0) / dt, (cy - y0) / dt
        return cx + vx * (f - fr[-1]), cy + vy * (f - fr[-1])

    def stats(self):
        fr = sorted(self.obs)
        c = np.array([self.obs[f][4] for f in fr])
        return dict(id=self.id, first=fr[0], last=fr[-1], hits=len(fr),
                    ratio=len(fr) / (fr[-1] - fr[0] + 1),
                    meanc=float(c.mean()), maxc=float(c.max()),
                    start=tuple(round(v) for v in self.center(fr[0])),
                    end=tuple(round(v) for v in self.center(fr[-1])))


def link(frames, a):
    active, done, nid = [], [], 0
    for f in sorted(frames):
        dets = frames[f]
        keep = []
        for t in active:
            (keep if f - t.last <= a.max_gap + 1 else done).append(t)
        active = keep
        used = set()
        if len(dets) and active:
            P = np.array([t.predict(f) for t in active])
            W = np.array([t.width() for t in active])
            gap = np.array([f - t.last for t in active])
            D = np.stack([(dets[:, 0] + dets[:, 2]) / 2,
                          (dets[:, 1] + dets[:, 3]) / 2], 1)
            Dw = np.maximum(dets[:, 2] - dets[:, 0], 1.0)
            dist = np.linalg.norm(P[:, None, :] - D[None, :, :], axis=2)
            gate = (a.gate + a.gate_gap * gap)[:, None]
            ratio = Dw[None, :] / W[:, None]
            ok = (dist <= gate) & (ratio >= 0.5) & (ratio <= 2.0)
            cost = np.where(ok, dist / gate - 0.1 * dets[None, :, 4], 1e6)
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < 1e5:
                    active[i].add(f, dets[j])
                    used.add(j)
        for j in range(len(dets)):
            if j not in used:
                t = Tracklet(nid)
                nid += 1
                t.add(f, dets[j])
                active.append(t)
    return done + active


def print_report(tls, a):
    rows = sorted((t.stats() for t in tls if len(t.obs) >= 8),
                  key=lambda s: -s["hits"])[:a.report_top]
    print(f"{len(tls)} tracklets in total; showing those with >= 8 hits")
    print(" id  first  last  hits  ratio  meanC  maxC   start(x,y)     end(x,y)")
    for s in rows:
        print(f"{s['id']:4d} {s['first']:5d} {s['last']:5d} {s['hits']:5d} "
              f"{s['ratio']:6.2f} {s['meanc']:6.2f} {s['maxc']:5.2f}  "
              f"{str(s['start']):13s}  {s['end']}")


def select(tls, a, w, h):
    if a.keep is not None:
        chosen = [t for t in tls if t.id in a.keep]
    else:
        chosen = []
        for t in tls:
            s = t.stats()
            if (s["hits"] >= a.min_hits and s["ratio"] >= a.min_ratio
                    and s["maxc"] >= a.min_maxconf):
                chosen.append(t)
    # target: kept tracklet whose first box is nearest the image centre
    target = None
    if chosen:
        def d0(t):
            cx, cy = t.center(t.first)
            return np.hypot(cx - w / 2, cy - h / 2) + 10 * t.first
        target = min(chosen, key=d0).id
    return dedupe(chosen, target), target


def dedupe(chosen, target, thr=0.6, scale=1.3):
    """Drop tracklets that sit on top of a stronger one (e.g. balloons on the
    target's roof): centre inside the stronger box in most shared frames."""
    order = sorted(chosen, key=lambda t: (t.id != target, -t.stats()["meanc"]))
    kept = []
    for t in order:
        dup = False
        for k in kept:
            shared = sorted(set(t.obs) & set(k.obs))
            if len(shared) < 5:
                continue
            inside = 0
            for f in shared:
                cx, cy = t.center(f)
                x1, y1, x2, y2 = k.obs[f][:4]
                mx, my = (scale - 1) * (x2 - x1) / 2, (scale - 1) * (y2 - y1) / 2
                inside += (x1 - mx <= cx <= x2 + mx) and (y1 - my <= cy <= y2 + my)
            if inside / len(shared) >= thr:
                dup = True
                break
        if not dup:
            kept.append(t)
    return kept


def box_at(t, f):
    """Return (box, conf, interpolated?) for tracklet t at frame f."""
    if f in t.obs:
        d = t.obs[f]
        return d[:4], d[4], False
    fr = sorted(t.obs)
    xs = np.array([t.obs[k] for k in fr])
    box = [float(np.interp(f, fr, xs[:, i])) for i in range(4)]
    return box, float(np.interp(f, fr, xs[:, 4])), True


def render(chosen, target, meta, a):
    import cv2
    cap = cv2.VideoCapture(a.video)
    w, h, fps = meta["width"], meta["height"], meta["fps"]
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        shown = 0
        for t in chosen:
            if not (t.first <= n <= t.last):
                continue
            box, conf, interp = box_at(t, n)
            x1, y1, x2, y2 = [int(v) for v in box]
            is_t = t.id == target
            color, thick = (RED, 4) if is_t else (GREEN, 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            label = f"{'TARGET ' if is_t else ''}car #{t.id} {conf:.2f}{'~' if interp else ''}"
            cv2.putText(frame, label, (x1, max(30, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            shown += 1
        info = f"cars: {shown}"
        if a.det_fps > 0:
            info = f"detection FPS (CPU): {a.det_fps:.2f}  " + info
        cv2.putText(frame, info, (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, YELLOW, 3)
        writer.write(frame)
        n += 1
    writer.release()
    print(f"Saved {a.out} ({n} frames); '~' in a label = interpolated box")


def main():
    a = parse_args()
    meta = json.load(open(a.dets))
    frames = {int(k): np.array(v, dtype=float).reshape(-1, 5)
              for k, v in meta["frames"].items()}
    tls = link(frames, a)
    if a.report or not a.render:
        print_report(tls, a)
    if a.render:
        chosen, target = select(tls, a, meta["width"], meta["height"])
        print(f"Drawing {len(chosen)} tracklets: "
              f"{[t.id for t in chosen]}; target = #{target}")
        for t in chosen:
            print(" ", t.stats())
        render(chosen, target, meta, a)


if __name__ == "__main__":
    main()
