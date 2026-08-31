"""
pin_detector.py
Spatially-Correct Pin Terminal Detection Engine.
Finds exact pixel coordinates where wire skeleton strokes enter component bounding boxes
and maps them to semantic pin names (e.g. E.p, E.n, R1.p, R1.n, U1.VCC, U1.GND).
"""

import cv2
import numpy as np


def detect_component_pins(comp, binary_ink, wire_skeleton):
    """
    Scans the perimeter of a component bounding box to locate exact pixel coordinates
    where hand-drawn wire strokes enter/leave the component.
    """
    # Guard: if caller passed the full tuple (wires_mask, skel), extract skeleton only
    if isinstance(wire_skeleton, tuple):
        wire_skeleton = wire_skeleton[1]
    # Ensure it is a contiguous uint8 numpy array
    wire_skeleton = np.asarray(wire_skeleton, dtype=np.uint8)

    x1, y1, x2, y2 = comp["bbox"]
    w, h = x2 - x1, y2 - y1
    ctype = comp["type"].lower()
    comp_id = comp["id"]

    # Boundary perimeter search region (3px padding around bbox)
    img_h, img_w = binary_ink.shape[:2]
    px1, py1 = max(0, x1 - 3), max(0, y1 - 3)
    px2, py2 = min(img_w - 1, x2 + 3), min(img_h - 1, y2 + 3)

    # Perimeter mask
    perim_mask = np.zeros(binary_ink.shape[:2], dtype=np.uint8)
    cv2.rectangle(perim_mask, (px1, py1), (px2, py2), 255, 2)
    # Exclude interior
    cv2.rectangle(perim_mask, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), 0, -1)

    # Find stroke intersection points on perimeter
    intersections = cv2.bitwise_and(wire_skeleton, perim_mask)
    cnts, _ = cv2.findContours(intersections, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    entry_points = []
    for cnt in cnts:
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            entry_points.append([cx, cy])

    # Default pin placement if no entrance strokes detected
    if not entry_points:
        # Prefer side-aligned pins for source/battery/passive parts; this matches
        # how hand-drawn wires typically connect to the symbol body.
        if any(token in ctype for token in ["voltage source", "battery", "resistor", "capacitor", "inductor", "switch", "diode", "led", "fuse"]):
            if w >= h:
                cy = int(y1 + h / 2)
                entry_points = [[x1, cy], [x2, cy]]
            else:
                cx = int(x1 + w / 2)
                entry_points = [[cx, y1], [cx, y2]]
        elif h >= w:
            entry_points = [[int(x1 + w / 2), y1], [int(x1 + w / 2), y2]]
        else:
            entry_points = [[x1, int(y1 + h / 2)], [x2, int(y1 + h / 2)]]

    # Map entry points to semantic pin names based on component layout
    pins = []
    
    # 1. Multi-pin ICs (NE555, Arduino, OpAmp)
    if "ne555" in ctype or "555" in ctype:
        pin_names = ["GND", "TRIG", "OUT", "RESET", "CTRL", "THRESH", "DISCH", "VCC"]
        for idx, pt in enumerate(entry_points[:8]):
            pname = pin_names[idx] if idx < len(pin_names) else f"p{idx+1}"
            pins.append({"name": pname, "position": pt, "pin_id": f"{comp_id}.{pname}"})
            
    elif "arduino" in ctype:
        for idx, pt in enumerate(entry_points):
            pname = f"D{idx}" if idx < 14 else f"A{idx-14}"
            pins.append({"name": pname, "position": pt, "pin_id": f"{comp_id}.{pname}"})

    elif "operational" in ctype or "opamp" in ctype:
        pin_names = ["IN-", "IN+", "OUT", "VCC", "VEE"]
        for idx, pt in enumerate(entry_points):
            pname = pin_names[idx] if idx < len(pin_names) else f"p{idx+1}"
            pins.append({"name": pname, "position": pt, "pin_id": f"{comp_id}.{pname}"})

    # 2. Passive & 2-pin components (Battery, Resistor, LED, Diode, Capacitor, Switch, Inductor, Voltage Source)
    else:
        # Sort entry points (top-to-bottom or left-to-right)
        if h >= w:
            entry_points = sorted(entry_points, key=lambda p: p[1])
        else:
            entry_points = sorted(entry_points, key=lambda p: p[0])

        pin_labels = ["p", "n"] if len(entry_points) <= 2 else [f"p{i+1}" for i in range(len(entry_points))]
        for idx, pt in enumerate(entry_points):
            plabel = pin_labels[idx] if idx < len(pin_labels) else f"p{idx+1}"
            pins.append({"name": plabel, "position": pt, "pin_id": f"{comp_id}.{plabel}"})

    return pins
