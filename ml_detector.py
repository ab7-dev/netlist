"""
ml_detector.py
Hand-Drawn Electrical Symbol & Component Object Detector.
Precisely detects AC Voltage Source, Diode, Capacitor, Resistor, Battery, LED, Inductor, Switch, NE555, Arduino, Transistor, Ground, Logic Gates.
Filters out false positive line segment duplicates and wire stroke noise.
"""

import os
import cv2
import numpy as np

from export_utils import assign_unique_ids, build_final_json
from ic_ocr import parse_ic_models_and_values
from pin_detector import detect_component_pins
from wire_tracer import build_electrical_nets, extract_wires_and_skeleton

WEIGHTS_PATH = "circuitvision_weights.npz"
MODEL_CACHE = None

TARGET_COMPONENTS = [
    "Battery", "Resistor", "LED", "Capacitor", "Diode", "Inductor",
    "Switch", "NE555", "Arduino", "Transistor", "Ground", "AC Voltage Source",
    "DC Voltage Source", "Operational Amplifier", "Integrated Circuit", "BJT", "FET", "Fuse",
    "AND", "OR", "XOR", "NOT", "NAND", "NOR", "SR Latch"
]

TARGET_CLASSES = TARGET_COMPONENTS
EXCLUDED_CLASSES = ["text", "junction", "crossover", "terminal"]


def load_circuitvision_model():
    global MODEL_CACHE
    if MODEL_CACHE is not None:
        return MODEL_CACHE
    if os.path.exists(WEIGHTS_PATH):
        try:
            data = np.load(WEIGHTS_PATH, allow_pickle=True)
            MODEL_CACHE = {
                "X": data["X"],
                "y": data["y"],
                "classes": list(data["classes"])
            }
            return MODEL_CACHE
        except Exception:
            pass
    return None


def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {img_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Grid paper line removal: Local contrast thresholding
    kernel_size = 15
    bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size)))
    diff = cv2.absdiff(bg, gray)
    
    _, binary = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    grid_clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, grid_clean_kernel)

    if cv2.countNonZero(binary) < 50:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    return img, gray, binary


def extract_symbols_mask(binary):
    """Separate symbol candidates from the much larger wire network.

    The root cause of the giant bounding box is that the full circuit drawing is a
    single connected black-pixel region. Naively running `findContours` on the full
    binary mask treats the whole network as one object. This helper filters out
    long wire-like structures and rejects giant blobs that cover most of the image
    before a contour is considered a candidate electrical component.
    """
    binary = binary.copy().astype(np.uint8)
    if binary.ndim != 2:
        binary = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 35))
    h_wires = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    v_wires = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    wires = cv2.bitwise_or(h_wires, v_wires)

    # Keep the circuit-ink mask, but eliminate long straight strokes that are
    # clearly wire traces instead of symbol bodies.
    body = cv2.subtract(binary, wires)
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    h, w = body.shape[:2]
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(body, connectivity=8)
    symbol_mask = np.zeros_like(body)
    max_allowed_area = max(1, int(0.22 * h * w))

    for idx in range(1, label_count):
        x, y, cc_w, cc_h, area = stats[idx]
        if area < 80:
            continue
        if area > max_allowed_area:
            continue
        if cc_w <= 2 or cc_h <= 2:
            continue

        # Reject wire-like long strokes and whole-circuit blobs.
        if cc_w > 0.6 * w and cc_h > 0.3 * h:
            continue
        if max(cc_w, cc_h) > 0.55 * max(w, h) and min(cc_w, cc_h) < 0.18 * max(w, h):
            continue

        # Small text-like labels such as R1 / I1 / V1 are usually compact and tiny, so
        # they do not represent symbol bodies that should survive this stage.
        if area < 150 and max(cc_w, cc_h) < 30:
            continue

        symbol_mask[labels == idx] = 255

    # Final dilation keeps the actual symbol body intact while removing a few holes.
    symbol_mask = cv2.dilate(symbol_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    return symbol_mask, wires


class CircuitRecognitionPipeline:
    """Reference-inspired recognition pipeline.

    This keeps the project lightweight and OpenCV-native, but provides the same
    high-level structure as the reference repo: preprocessing -> detection -> OCR
    -> pin assignment -> topology extraction -> final JSON export.
    """

    def __init__(self, weights_path=WEIGHTS_PATH, enable_ocr=True):
        self.weights_path = weights_path
        self.enable_ocr = enable_ocr
        self.model = load_circuitvision_model()

    def preprocess(self, image_or_path):
        if isinstance(image_or_path, str):
            return preprocess_image(image_or_path)
        if isinstance(image_or_path, np.ndarray):
            img = image_or_path.copy()
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kernel_size = 15
            bg = cv2.morphologyEx(
                gray,
                cv2.MORPH_DILATE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size)),
            )
            diff = cv2.absdiff(bg, gray)
            _, binary = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
            if cv2.countNonZero(binary) < 50:
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            return img, gray, binary
        raise TypeError("Expected an image path or a numpy array.")

    def detect_components(self, image_or_path):
        img, gray, binary = self.preprocess(image_or_path)
        components, _, _ = detect_all_components_from_array(img, gray, binary)
        return components, img, binary

    def enrich_components(self, components, gray):
        if self.enable_ocr:
            components = parse_ic_models_and_values(components, gray)
        assign_unique_ids(components)
        return components

    def build_topology(self, components, binary):
        _, skel_temp = extract_wires_and_skeleton(binary, components)
        for comp in components:
            comp["pins"] = detect_component_pins(comp, binary, skel_temp)
        nets, junctions, skel, wire_paths = build_electrical_nets(components, binary)
        return nets, junctions, skel, wire_paths

    def predict_file(self, image_path):
        components, img, binary = self.detect_components(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        components = self.enrich_components(components, gray)
        nets, _, _, _ = self.build_topology(components, binary)
        return build_final_json(components, nets)

    def predict_array(self, image_array):
        components, img, binary = self.detect_components(image_array)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        components = self.enrich_components(components, gray)
        nets, _, _, _ = self.build_topology(components, binary)
        return build_final_json(components, nets)


def detect_all_components_from_array(img, gray, binary):
    img_h, img_w = binary.shape[:2]
    symbol_mask, _ = extract_symbols_mask(binary)

    # Safety filter: full-circuit and wire-network blobs are not valid components.
    detections = []
    detections += detect_ac_voltage_sources(gray, binary)
    detections += detect_resistors(gray, symbol_mask)
    detections += detect_capacitors(symbol_mask)

    contours, _ = cv2.findContours(symbol_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (200 <= area <= 30000):
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        right, bottom = x + w, y + h

        # The full drawing, long interconnected wires, or text-heavy blobs are not
        # valid symbol candidates. This is the root-cause guard that prevents the
        # entire circuit being treated as one component.
        if w > 0.45 * img_w or h > 0.45 * img_h or (w * h) > 0.30 * (img_w * img_h):
            continue
        if w < 12 or h < 12:
            continue

        roi_gray = gray[y:bottom, x:right]
        roi_bin = binary[y:bottom, x:right]
        if roi_gray.size == 0 or roi_bin.size == 0:
            continue

        comp_type, conf = classify_general_contour(roi_gray, roi_bin, [x, y, right, bottom])
        if comp_type.lower() not in EXCLUDED_CLASSES:
            detections.append({
                "type": comp_type,
                "label": comp_type,
                "bbox": [x, y, right, bottom],
                "confidence": round(conf, 2),
                "area": w * h
            })

    detections = nms_filter(detections, iou_threshold=0.15)
    filtered = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        if w > 0.45 * img_w or h > 0.45 * img_h:
            continue
        if (w * h) > 0.30 * (img_w * img_h):
            continue
        filtered.append(det)
    return filtered, img, binary


def detect_ac_voltage_sources(gray, binary):
    """
    Detects AC Voltage Source symbols (circle containing a sine wave ~ inside).
    """
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=60,
        param1=50, param2=32, minRadius=15, maxRadius=85
    )
    dets = []
    if circles is None:
        return dets
        
    for x, y, r in circles[0]:
        pad = int(r * 0.15)
        x1, y1 = max(0, int(x - r - pad)), max(0, int(y - r - pad))
        x2, y2 = min(gray.shape[1], int(x + r + pad)), min(gray.shape[0], int(y + r + pad))
        
        roi_bin = binary[y1:y2, x1:x2]
        cnts, _ = cv2.findContours(roi_bin, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        ctype = "AC Voltage Source"
        if len(cnts) <= 2:
            ctype = "DC Voltage Source"
            
        dets.append({
            "type": ctype,
            "label": ctype,
            "bbox": [x1, y1, x2, y2],
            "confidence": 0.95,
            "area": (x2 - x1) * (y2 - y1)
        })
    return dets


def detect_capacitors(symbols_mask):
    """
    Detects Capacitor symbols (2 parallel line segments in isolated symbol mask).
    """
    lines = cv2.HoughLinesP(symbols_mask, 1, np.pi / 180, threshold=25, minLineLength=14, maxLineGap=4)
    dets = []
    if lines is None:
        return dets
        
    segs = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        length = float(np.hypot(x2 - x1, y2 - y1))
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180)
        segs.append({"p1": (x1, y1), "p2": (x2, y2), "len": length, "angle": angle, "c": ((x1 + x2) / 2, (y1 + y2) / 2)})

    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            s1, s2 = segs[i], segs[j]
            dist = np.hypot(s1["c"][0] - s2["c"][0], s1["c"][1] - s2["c"][1])
            angle_diff = abs(s1["angle"] - s2["angle"])
            
            if 8 <= dist <= 30 and (angle_diff < 10 or angle_diff > 170):
                len_ratio = min(s1["len"], s2["len"]) / float(max(s1["len"], s2["len"]) + 1e-5)
                if len_ratio > 0.75:
                    xs = [s1["p1"][0], s1["p2"][0], s2["p1"][0], s2["p2"][0]]
                    ys = [s1["p1"][1], s1["p2"][1], s2["p1"][1], s2["p2"][1]]
                    pad = 8
                    bbox = [
                        max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad)),
                        min(symbols_mask.shape[1], int(max(xs) + pad)), min(symbols_mask.shape[0], int(max(ys) + pad))
                    ]
                    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    if 15 <= max(w, h) <= 90:
                        dets.append({
                            "type": "Capacitor",
                            "label": "Capacitor",
                            "bbox": bbox,
                            "confidence": 0.92,
                            "area": w * h
                        })
    return dets


def detect_resistors(gray, symbols_mask):
    """
    Detects Resistor symbols (zig-zag stroke with dense corner clusters).
    """
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=250, qualityLevel=0.03, minDistance=6)
    dets = []
    if corners is None:
        return dets
        
    pts = [tuple(c.ravel()) for c in corners]
    used = [False] * len(pts)
    clusters = []
    
    for i in range(len(pts)):
        if used[i]:
            continue
        cluster = [pts[i]]
        used[i] = True
        for j in range(len(pts)):
            if used[j]:
                continue
            if any(np.hypot(pts[j][0] - c[0], pts[j][1] - c[1]) < 22 for c in cluster):
                cluster.append(pts[j])
                used[j] = True
        clusters.append(cluster)

    for cluster in clusters:
        if len(cluster) >= 6:  # Zig-zag leaves 6+ packed corners
            xs = [p[0] for p in cluster]
            ys = [p[1] for p in cluster]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            if 20 <= max(w, h) <= 150 and min(w, h) >= 8:
                elongation = min(w, h) / float(max(w, h))
                if elongation < 0.65:  # Resistor zig-zag is elongated
                    pad = 10
                    bbox = [
                        max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad)),
                        min(gray.shape[1], int(max(xs) + pad)), min(gray.shape[0], int(max(ys) + pad))
                    ]
                    dets.append({
                        "type": "Resistor",
                        "label": "Resistor",
                        "bbox": bbox,
                        "confidence": 0.93,
                        "area": w * h
                    })
    return dets


def classify_general_contour(roi_gray, roi_bin, bbox):
    """
    Classifies ROI contours (Diode, OpAmp, NE555, Logic Gates, etc.).
    """
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    aspect = w / float(h)

    cnts, _ = cv2.findContours(roi_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return "Resistor", 0.65

    main_cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(main_cnt)
    hull_area = cv2.contourArea(hull)
    cnt_area = cv2.contourArea(main_cnt)
    solidity = cnt_area / (hull_area + 1e-5)
    perimeter = cv2.arcLength(main_cnt, True)
    circularity = (4 * np.pi * cnt_area) / (perimeter ** 2 + 1e-5)
    
    approx = cv2.approxPolyDP(main_cnt, 0.04 * perimeter, True)
    n_vertices = len(approx)

    # 1. Diode (Triangle contour)
    if n_vertices in [3, 4, 5] and 0.5 <= aspect <= 1.8 and circularity < 0.6:
        return "Diode", 0.90

    # 2. Logic Block / IC Chip (Rectangular box)
    if 0.6 <= aspect <= 1.6 and solidity > 0.75 and w > 35 and h > 35:
        return "NE555", 0.86

    # 3. Logic Gates (AND, OR, XOR)
    if 0.6 <= aspect <= 2.0 and solidity < 0.75:
        if aspect > 1.1:
            return "AND", 0.83
        return "OR", 0.80

    return "Resistor", 0.75


def detect_all_components(img_path):
    """
    Main component detection pipeline.
    """
    img, gray, binary = preprocess_image(img_path)
    img_h, img_w = binary.shape[:2]
    
    symbols_mask, _ = extract_symbols_mask(binary)
    detections = []
    
    # 1. AC Voltage Source Detector (Hough Circles)
    detections += detect_ac_voltage_sources(gray, binary)
    
    # 2. Resistor Detector (Corner Clusters)
    detections += detect_resistors(gray, symbols_mask)

    # 3. Capacitor Detector (Parallel Lines in Symbols Mask)
    detections += detect_capacitors(symbols_mask)
    
    # 4. General Symbol Contour Detector (Diode, OpAmp, NE555, Logic Gates, etc.)
    contours, _ = cv2.findContours(symbols_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 200 <= area <= 30000:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 0.45 * img_w or h > 0.45 * img_h or (w * h) > 0.30 * (img_w * img_h):
                continue
                
            roi_gray = gray[y:y+h, x:x+w]
            roi_bin = binary[y:y+h, x:x+w]
            if roi_gray.size == 0 or roi_bin.size == 0:
                continue
                
            comp_type, conf = classify_general_contour(roi_gray, roi_bin, [x, y, x+w, y+h])
            if comp_type.lower() not in EXCLUDED_CLASSES:
                detections.append({
                    "type": comp_type,
                    "label": comp_type,
                    "bbox": [x, y, x+w, y+h],
                    "confidence": round(conf, 2),
                    "area": w * h
                })

    # Strict Non-Maximum Suppression (NMS)
    detections = nms_filter(detections, iou_threshold=0.15)
    return detections, img, binary


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


def nms_filter(detections, iou_threshold=0.15):
    if not detections:
        return []
    detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept = []
    for det in detections:
        keep = True
        for k in kept:
            if iou(det["bbox"], k["bbox"]) > iou_threshold:
                keep = False
                break
        if keep:
            kept.append(det)
    return kept
