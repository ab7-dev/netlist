"""
classical_detector.py
Fastest-viable real detector: no training, no dataset. Pure OpenCV shape
heuristics tuned against the two sample photos you gave me.

Why classical CV and not a fine-tuned model: I checked your two sample
photos with a quick contour test first. A hand-drawn circuit is one
continuous ink stroke (source -> wire -> component -> wire -> ... -> back to
source), so the whole drawing is a SINGLE connected blob — there's no clean
"crop out each component" step to lean on, and a few-shot fine-tune (even
20-40 images) still needs you to draw/collect/annotate that data, install a
training loop, and debug convergence, all inside your first ~2 hours. That's
the riskier path. Shape heuristics run in <1s per image with zero data
collection.

How it works — three independent shape detectors, each scanning the WHOLE
image directly (so we never need to separate the loop into pieces):

  1. Hough circles          -> voltage_source drawn as a circle (image 1 style)
  2. Dense corner clusters  -> resistor zigzag (many sharp corners packed
                                into a small, elongated region)
  3. Hough line clusters    -> capacitor (2+ short, near-parallel, similar-
                                length segments) vs. voltage_source battery
                                symbol (2+ near-parallel segments of clearly
                                DIFFERENT lengths, image 2's "E" style)
                                vs. ground (3+ near-parallel horizontal
                                segments, monotonically shrinking, sitting at
                                a dead-end/stub — untested, since neither of
                                your two photos has a ground symbol)

Expect this to be noisy on messy handwriting — that's what fallback_hardcoded.py
is for. Treat this file as "best effort live," not "guaranteed correct live."
"""

import sys
import json
import cv2
import numpy as np
from export_utils import build_export_json


# ---------- preprocessing ----------

def load_binary(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    return img, gray, th


# ---------- generic clustering helper (no sklearn dependency) ----------

def _cluster(items, center_fn, dist_thresh, extra_ok=None):
    """Greedy single-link clustering by distance between center_fn(item)."""
    n = len(items)
    used = [False] * n
    clusters = []
    for i in range(n):
        if used[i]:
            continue
        cluster = [items[i]]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(n):
                if used[j]:
                    continue
                cj = center_fn(items[j])
                if any(
                    np.hypot(cj[0] - center_fn(c)[0], cj[1] - center_fn(c)[1]) < dist_thresh
                    and (extra_ok is None or extra_ok(c, items[j]))
                    for c in cluster
                ):
                    cluster.append(items[j])
                    used[j] = True
                    changed = True
        clusters.append(cluster)
    return clusters


# ---------- detector 1: circles -> voltage source ----------

def detect_circle_sources(gray):
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=60,
        param1=50, param2=30, minRadius=15, maxRadius=130,
    )
    out = []
    if circles is None:
        return out
    for x, y, r in circles[0]:
        pad = int(r * 0.15)
        bbox = [int(x - r - pad), int(y - r - pad), int(x + r + pad), int(y + r + pad)]
        out.append({"type": "voltage_source", "bbox": bbox, "confidence": 0.8, "_via": "circle"})
    return out


# ---------- detector 2: dense corner clusters -> resistor zigzag ----------


# Size priors measured directly off your two demo photos (long-side, short-side
# in px). Real hand-drawn circuit symbols in THIS demo fall in these ranges;
# noise from wobbly strokes/junk corners tends to be much smaller or much
# bigger, so size-gating each candidate against these ranges is what actually
# makes this usable on your specific circuits (per your "optimize for my demo,
# not generality" instruction). Loosen MIN/MAX_LONG if your live photo is at a
# different zoom level than these two.
MIN_LONG, MAX_LONG = 25, 160
MIN_SHORT, MAX_SHORT = 8, 110


def _size_ok(w, h):
    long_side, short_side = max(w, h), min(w, h)
    return MIN_LONG <= long_side <= MAX_LONG and MIN_SHORT <= short_side <= MAX_SHORT


def detect_zigzag_resistors(gray):
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=300, qualityLevel=0.02, minDistance=6)
    out = []
    if corners is None:
        return out
    pts = [tuple(c.ravel()) for c in corners]
    clusters = _cluster(pts, lambda p: p, dist_thresh=25)
    for cluster in clusters:
        if len(cluster) < 8:
            continue  # a real zigzag leaves ~8-14 close corners; fewer = generic noise
        xs = [p[0] for p in cluster]
        ys = [p[1] for p in cluster]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if max(w, h) == 0 or not _size_ok(w, h):
            continue
        elongation = min(w, h) / max(w, h)
        if elongation < 0.6:  # zigzags are elongated, not blobby
            pad = 10
            bbox = [int(min(xs) - pad), int(min(ys) - pad), int(max(xs) + pad), int(max(ys) + pad)]
            conf = min(0.9, 0.5 + 0.04 * len(cluster))
            out.append({"type": "resistor", "bbox": bbox, "confidence": round(conf, 2), "_via": "zigzag"})
    return out


# ---------- detector 3: line clusters -> capacitor / battery / ground ----------

def _hough_segments(th):
    lines = cv2.HoughLinesP(th, 1, np.pi / 180, threshold=25, minLineLength=15, maxLineGap=6)
    segs = []
    if lines is None:
        return segs
    for (x1, y1, x2, y2) in lines[:, 0]:
        length = float(np.hypot(x2 - x1, y2 - y1))
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180)
        segs.append({"p1": (x1, y1), "p2": (x2, y2), "len": length, "angle": angle,
                      "c": ((x1 + x2) / 2, (y1 + y2) / 2)})
    return segs


def detect_line_symbol_clusters(th):
    segs = _hough_segments(th)

    def angle_close(a, b, tol=15):
        d = abs(a["angle"] - b["angle"])
        return min(d, 180 - d) < tol

    clusters = _cluster(segs, lambda s: s["c"], dist_thresh=25, extra_ok=angle_close)

    out = []
    for cluster in clusters:
        if len(cluster) < 2:
            continue
        xs = [p[0] for s in cluster for p in (s["p1"], s["p2"])]
        ys = [p[1] for s in cluster for p in (s["p1"], s["p2"])]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if not _size_ok(w, h):
            continue

        lengths = sorted(s["len"] for s in cluster)
        pad = 8
        bbox = [int(min(xs) - pad), int(min(ys) - pad), int(max(xs) + pad), int(max(ys) + pad)]

        if len(cluster) >= 3 and all(
            lengths[i] > lengths[i + 1] * 1.15 for i in range(len(lengths) - 1)
        ):
            # 3+ segments, each clearly shorter than the last -> ground symbol
            out.append({"type": "ground", "bbox": bbox, "confidence": 0.55, "_via": "shrinking_lines"})
        else:
            len_ratio = lengths[0] / lengths[-1] if lengths[-1] > 0 else 1
            if len_ratio > 0.8:
                out.append({"type": "capacitor", "bbox": bbox, "confidence": 0.7, "_via": "equal_lines"})
            else:
                out.append({"type": "voltage_source", "bbox": bbox, "confidence": 0.65, "_via": "unequal_lines"})
    return out


# ---------- merge everything, drop overlaps ----------

def _iou(a, b):
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    return inter / (area_a + area_b - inter + 1e-6)


def deduplicate(dets, iou_thresh=0.15):
    dets = sorted(dets, key=lambda d: -d["confidence"])
    kept = []
    for d in dets:
        if all(_iou(d["bbox"], k["bbox"]) < iou_thresh for k in kept):
            kept.append(d)
    return kept


def detect_components(path, max_total=8):
    """max_total: hard cap on returned detections. A real hand-drawn hackathon
    demo circuit has a handful of parts (your two samples have 3 each); if
    the heuristics are still firing on noise after size-gating and NMS,
    capping to the top-N by confidence keeps the output plausible instead of
    dumping 20+ boxes on stage. Raise this if your real circuits are denser.
    """
    img, gray, th = load_binary(path)
    dets = []
    dets += detect_circle_sources(gray)
    dets += detect_zigzag_resistors(gray)
    dets += detect_line_symbol_clusters(th)
    dets = deduplicate(dets)
    dets = sorted(dets, key=lambda d: -d["confidence"])[:max_total]
    return dets


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "demo1.png"
    dets = detect_components(path)
    print(json.dumps(build_export_json(dets), indent=2))
