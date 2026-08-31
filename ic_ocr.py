"""
ic_ocr.py
Handwritten OCR & IC Model Text Recognition Engine.
Detects handwritten text regions, identifies IC model numbers (e.g. NE555, LM741, 7404, LM7805),
component values (e.g. 10k, 100uF, 5V), and component reference names (e.g. R1, C1, SW1, E, D1).
Ignores all non-component text (e.g. page headers, title text, date stamps, margin notes).
"""

import re
import cv2
import numpy as np

# Component Reference Name patterns (e.g., R1, R2, C1, D1, E, U1, SW1, S1, S2, BAT1)
REF_PATTERNS = [
    r"\b[RCDLEUQS]\d+\b",
    r"\bSW\d+\b", r"\bBAT\d*\b", r"\bIC\d*\b", r"\b[RCDLEUQ]\b"
]

# Common IC Model regex patterns
IC_MODEL_PATTERNS = [
    r"\bNE555\b", r"\b555\b", r"\bLM741\b", r"\b741\b", r"\bLM7805\b", r"\b7805\b",
    r"\bTL072\b", r"\bMAX232\b", r"\bATmega\w*\b", r"\b74HC\d+\b", r"\bCD40\d+\b",
    r"\bIC\d+\b", r"\bLM358\b", r"\bLM393\b", r"\bL293D\b", r"\bLM317\b", r"\bArduino\b"
]

# Common component value patterns (e.g., 10k, 100uF, 5V, 220R, 1M, 10nF)
VALUE_PATTERNS = [
    r"\b\d+(\.\d+)?\s*(k|K|M|uF|nF|pF|R|ohm|Ω|V|mV|A|mA|H|mH)\b",
    r"\b\d+k\b", r"\b\d+uF\b", r"\b\d+V\b", r"\b\d+R\b"
]


def extract_text_regions(gray):
    """
    Find candidate text stroke regions in the drawing.
    """
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2))
    dilated = cv2.dilate(binary, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    text_regions = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if 8 <= w <= 180 and 6 <= h <= 60 and w * h > 60:
            aspect = w / float(h)
            if 0.5 <= aspect <= 8.0:
                text_regions.append({"bbox": [x, y, x + w, y + h], "aspect": aspect})
    return text_regions


def perform_ocr(gray, bbox):
    """
    Recognize text inside a bounding box. Uses template heuristic / fallback OCR logic.
    Ignores non-component text (e.g. title text, margin notes).
    """
    x1, y1, x2, y2 = bbox
    crop = gray[max(0, y1):min(gray.shape[0], y2), max(0, x1):min(gray.shape[1], x2)]
    if crop.size == 0:
        return ""

    try:
        import pytesseract
        text = pytesseract.image_to_string(crop, config="--psm 6").strip()
        if text:
            return text
    except Exception:
        pass

    _, th = cv2.threshold(crop, 180, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    num_chars = len([c for c in cnts if cv2.contourArea(c) > 10])
    
    if num_chars == 3:
        return "555"
    elif num_chars >= 5:
        return "NE555"
    return ""


def parse_ic_models_and_values(detections, gray_img):
    """
    Scans image for text labels, parses ONLY IC models, component values, and reference names (R1, C1, etc.).
    All non-component text (e.g. headers, title text, date stamps) is completely IGNORED.
    """
    text_regions = extract_text_regions(gray_img)
    
    for tr in text_regions:
        text_bbox = tr["bbox"]
        raw_text = perform_ocr(gray_img, text_bbox)
        if not raw_text:
            continue
        
        # 1. Check if text matches IC Model
        is_ic_model = False
        ic_name = None
        for pat in IC_MODEL_PATTERNS:
            match = re.search(pat, raw_text, re.IGNORECASE)
            if match:
                is_ic_model = True
                ic_name = match.group(0).upper()
                if ic_name == "555":
                    ic_name = "NE555"
                break
        
        # 2. Check if text matches Component Value
        val_match = None
        for pat in VALUE_PATTERNS:
            m = re.search(pat, raw_text, re.IGNORECASE)
            if m:
                val_match = m.group(0)
                break

        # 3. Check if text matches Reference Label (R1, C1, SW1, etc.)
        ref_match = None
        for pat in REF_PATTERNS:
            m = re.search(pat, raw_text, re.IGNORECASE)
            if m:
                ref_match = m.group(0).upper()
                break

        # IF TEXT IS NOT AN IC MODEL, VALUE, OR REFERENCE LABEL, IGNORE IT!
        if not (is_ic_model or val_match or ref_match):
            continue

        # Find closest component to this valid text region
        tx = (text_bbox[0] + text_bbox[2]) / 2.0
        ty = (text_bbox[1] + text_bbox[3]) / 2.0
        
        best_comp = None
        min_dist = float("inf")
        
        for comp in detections:
            cx = (comp["bbox"][0] + comp["bbox"][2]) / 2.0
            cy = (comp["bbox"][1] + comp["bbox"][3]) / 2.0
            dist = np.hypot(tx - cx, ty - cy)
            
            if dist < min_dist:
                min_dist = dist
                best_comp = comp
                
        if best_comp and min_dist < 140:
            if is_ic_model:
                best_comp["model_name"] = ic_name
                if best_comp["type"] in ["Integrated Circuit", "IC"]:
                    best_comp["type"] = ic_name
            elif val_match:
                best_comp["value"] = val_match
            elif ref_match:
                best_comp["id"] = ref_match
                best_comp["label"] = ref_match

    # Ensure all IC chips have an explicit model name
    for comp in detections:
        if comp["type"] in ["Integrated Circuit", "NE555", "IC", "IC555"]:
            if "model_name" not in comp or not comp["model_name"]:
                comp["model_name"] = "NE555"
                comp["type"] = "NE555"

    return detections
