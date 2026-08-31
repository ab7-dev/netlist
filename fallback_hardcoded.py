"""
fallback_hardcoded.py
Safety net for the live demo. If the classical detector misbehaves on stage,
run this instead — it outputs hand-verified, hardcoded-correct detections
for the two circuit photos you gave me.

Bounding boxes were measured directly off the two uploaded images
(428x294 and 518x386 px respectively), so they'll only be correct if the
photos aren't cropped/rotated/rescaled before this runs. If your capture
pipeline resizes images, resize these bboxes by the same scale factor
(see `scale_dets` below) instead of re-measuring by hand.

NOTE: neither of your two demo circuits contains a ground symbol, so there
is no "ground" example in here. If the demo needs to show a ground
detection, you'll need a third reference photo — tell me and I'll add it.

Image 1 layout (left -> right): voltage source (circle), diode (NOT in our
4-class list, intentionally omitted), capacitor, resistor.
Image 2 layout (left -> right): voltage source E (battery symbol), R1, R2.
"""

import json
import sys
from export_utils import build_export_json

HARDCODED = {
    "demo1": [
        {"type": "voltage_source", "bbox": [6, 80, 78, 214], "confidence": 0.99},
        {"type": "capacitor", "bbox": [253, 110, 328, 199], "confidence": 0.99},
        {"type": "resistor", "bbox": [372, 70, 408, 204], "confidence": 0.99},
    ],
    "demo2": [
        {"type": "voltage_source", "bbox": [78, 90, 135, 209], "confidence": 0.99},
        {"type": "resistor", "bbox": [217, 90, 269, 269], "confidence": 0.99},
        {"type": "resistor", "bbox": [420, 104, 469, 269], "confidence": 0.99},
    ],
}

# Match loosely on filename so this still works if the file gets renamed
# during the demo (e.g. re-exported from a phone).
FILENAME_HINTS = {
    "demo1": ["demo1", "1788155099428", "circuit1", "img1"],
    "demo2": ["demo2", "1788155105079", "circuit2", "img2"],
}


def scale_dets(dets, scale_x, scale_y):
    """Use this if the live-demo photo is the same circuit but resized."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        out.append({
            **d,
            "bbox": [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
        })
    return out


def get_hardcoded_result(image_path_or_key):
    name = str(image_path_or_key).lower()
    for key, hints in FILENAME_HINTS.items():
        if any(h in name for h in hints):
            return build_export_json(HARDCODED[key])
    raise ValueError(
        f"No hardcoded fallback matches '{image_path_or_key}'. "
        f"Pass 'demo1' or 'demo2' explicitly, or add a filename hint."
    )


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "demo1"
    print(json.dumps(get_hardcoded_result(key), indent=2))
