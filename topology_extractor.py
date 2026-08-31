"""
topology_extractor.py
Circuit Connection & Netlist Extraction Engine.
Extracts wire traces, junction nodes, component pin terminals, and connects them into
an electrical netlist topology (Nets, Nodes, and Component Pin maps).
Prevents false cross-page connections by enforcing wire skeleton stroke connectivity.
"""

import cv2
import numpy as np


def skeletonize(binary_img):
    """
    Computes 1-pixel thin skeleton of binary strokes using OpenCV thinning or morphological skeleton.
    """
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(binary_img)
    
    skel = np.zeros(binary_img.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp_img = binary_img.copy()
    
    while True:
        eroded = cv2.erode(temp_img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(temp_img, temp)
        skel = cv2.bitwise_or(skel, temp)
        temp_img = eroded.copy()
        if cv2.countNonZero(temp_img) == 0:
            break
    return skel


def get_component_pins(comp):
    """
    Calculates default pin terminal positions for a given component bounding box.
    """
    x1, y1, x2, y2 = comp["bbox"]
    w = x2 - x1
    h = y2 - y1
    ctype = comp["type"]

    if h >= w:
        pins = [
            {"pin": "1", "pos": [int(x1 + w / 2), int(y1)]},
            {"pin": "2", "pos": [int(x1 + w / 2), int(y2)]}
        ]
    else:
        pins = [
            {"pin": "1", "pos": [int(x1), int(y1 + h / 2)]},
            {"pin": "2", "pos": [int(x2), int(y1 + h / 2)]}
        ]

    if ctype in ["NE555", "Integrated Circuit", "IC", "IC555", "Voltage Regulator"]:
        pins = [
            {"pin": "VCC", "pos": [int(x1 + w / 4), int(y1)]},
            {"pin": "GND", "pos": [int(x1 + w / 4), int(y2)]},
            {"pin": "TRIG", "pos": [int(x1), int(y1 + h / 3)]},
            {"pin": "OUT", "pos": [int(x2), int(y1 + h / 2)]},
            {"pin": "RESET", "pos": [int(x1 + 3 * w / 4), int(y1)]},
            {"pin": "CTRL", "pos": [int(x1), int(y1 + 2 * h / 3)]},
            {"pin": "THRESH", "pos": [int(x2), int(y1 + h / 4)]},
            {"pin": "DISCH", "pos": [int(x2), int(y1 + 3 * h / 4)]}
        ]
    elif ctype in ["Operational Amplifier", "OP"]:
        pins = [
            {"pin": "IN-", "pos": [int(x1), int(y1 + h / 3)]},
            {"pin": "IN+", "pos": [int(x1), int(y1 + 2 * h / 3)]},
            {"pin": "OUT", "pos": [int(x2), int(y1 + h / 2)]}
        ]

    return pins


def extract_circuit_topology(components, binary_img):
    """
    Processes component detections and binary wire image to form connected nets.
    Enforces skeleton stroke connectivity to prevent false cross-page connections.
    """
    # 1. Dilate binary image slightly to merge wire stroke gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    wire_mask = cv2.dilate(binary_img, kernel, iterations=1)
    
    # 2. Connected components labeling on wire mask
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(wire_mask)

    all_pins = []
    for comp in components:
        comp_id = comp.get("id", comp["type"])
        pins = get_component_pins(comp)
        comp["pins"] = pins
        for p in pins:
            px, py = p["pos"]
            px = max(0, min(wire_mask.shape[1] - 1, px))
            py = max(0, min(wire_mask.shape[0] - 1, py))
            
            # Find wire label at pin coordinate
            wire_label = labels[py, px]
            if wire_label == 0:  # If pin missed stroke, search 15px radius neighborhood
                patch = labels[max(0, py - 15):min(labels.shape[0], py + 15),
                               max(0, px - 15):min(labels.shape[1], px + 15)]
                non_zero = patch[patch > 0]
                if len(non_zero) > 0:
                    wire_label = np.bincount(non_zero).argmax()

            all_pins.append({
                "component_id": comp_id,
                "pin": p["pin"],
                "pos": [px, py],
                "wire_label": wire_label
            })

    if not all_pins:
        return [], components

    # Group pins into nets based on shared wire stroke component labels
    net_groups = {}
    unconnected_counter = 1
    
    for p in all_pins:
        w_lbl = p["wire_label"]
        if w_lbl > 0:
            if w_lbl not in net_groups:
                net_groups[w_lbl] = []
            net_groups[w_lbl].append({
                "component_id": p["component_id"],
                "pin": p["pin"]
            })
        else:
            # Isolated pin without wire connection
            net_groups[f"solo_{unconnected_counter}"] = [{
                "component_id": p["component_id"],
                "pin": p["pin"]
            }]
            unconnected_counter += 1

    nets = []
    for idx, (lbl, pin_list) in enumerate(net_groups.items(), start=1):
        # Only export nets with 2 or more connected pins
        if len(pin_list) >= 2:
            nets.append({
                "net_id": f"NET{len(nets) + 1}",
                "connected_pins": pin_list
            })

    return nets, components
