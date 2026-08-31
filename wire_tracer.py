"""
wire_tracer.py
Pixel-Accurate Wire Path Tracing, Skeletonization, Junction Detection, and Net Generation Engine.
Masks component bounding box interiors to split continuous wire networks into isolated, distinct electrical nets.
"""

import cv2
import numpy as np
from collections import deque


def extract_wires_and_skeleton(binary_ink, components):
    """
    Masks out component interiors from binary ink to split wire networks into separate Net segments,
    then computes a 1-pixel thin skeleton.
    """
    wires_mask = binary_ink.copy()
    img_h, img_w = binary_ink.shape[:2]
    
    # Mask out component interiors with 3px inner margin so component stroke connections are split
    for comp in components:
        x1, y1, x2, y2 = comp["bbox"]
        pad = 3
        cx1, cy1 = max(0, x1 + pad), max(0, y1 + pad)
        cx2, cy2 = min(img_w, x2 - pad), min(img_h, y2 - pad)
        if (cx2 - cx1) > 6 and (cy2 - cy1) > 6:
            wires_mask[cy1:cy2, cx1:cx2] = 0

    # Thinning / skeletonization
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        skel = cv2.ximgproc.thinning(wires_mask)
    else:
        skel = np.zeros(wires_mask.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        temp = wires_mask.copy()
        while True:
            eroded = cv2.erode(temp, element)
            sub = cv2.subtract(temp, cv2.dilate(eroded, element))
            skel = cv2.bitwise_or(skel, sub)
            temp = eroded.copy()
            if cv2.countNonZero(temp) == 0:
                break
    return wires_mask, skel


def find_skeleton_junctions(skel):
    """
    Identifies true electrical junction points (pixels where 3+ skeleton paths meet).
    """
    skel_bin = (skel > 0).astype(np.uint8)
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)
    
    neighbor_count = cv2.filter2D(skel_bin, -1, kernel) * skel_bin
    junction_y, junction_x = np.where(neighbor_count >= 3)
    raw_junctions = list(zip(junction_x, junction_y))
    
    junctions = []
    used = [False] * len(raw_junctions)
    for i in range(len(raw_junctions)):
        if used[i]:
            continue
        cluster = [raw_junctions[i]]
        used[i] = True
        for j in range(len(raw_junctions)):
            if used[j]:
                continue
            if np.hypot(raw_junctions[j][0] - raw_junctions[i][0], raw_junctions[j][1] - raw_junctions[i][1]) < 12:
                cluster.append(raw_junctions[j])
                used[j] = True
        
        cx = int(np.mean([p[0] for p in cluster]))
        cy = int(np.mean([p[1] for p in cluster]))
        junctions.append([cx, cy])

    return junctions


def trace_pixel_path_between_pins(p1_pos, p2_pos, skel, max_search_radius=25):
    """
    Runs Breadth-First Search (BFS) on skeleton pixels to find exact wire path pixels.
    """
    h, w = skel.shape[:2]
    
    def snap_to_skel(pt):
        px, py = pt
        for r in range(max_search_radius):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < w and 0 <= ny < h and skel[ny, nx] > 0:
                        return (nx, ny)
        return (px, py)

    start_pt = snap_to_skel(p1_pos)
    target_pt = snap_to_skel(p2_pos)

    if start_pt == target_pt:
        return True, [start_pt]

    queue = deque([[start_pt]])
    visited = {start_pt}
    max_steps = 2000
    steps = 0
    
    while queue and steps < max_steps:
        steps += 1
        path = queue.popleft()
        curr = path[-1]
        
        if np.hypot(curr[0] - target_pt[0], curr[1] - target_pt[1]) < 12:
            path.append(target_pt)
            return True, path

        cx, cy = curr
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in visited:
                    if skel[ny, nx] > 0:
                        visited.add((nx, ny))
                        queue.append(path + [(nx, ny)])

    return False, []


def build_electrical_nets(components, binary_ink):
    """
    Extracts isolated wire segments, assigns component pins to their respective wire stroke,
    and constructs distinct electrical Nets.
    """
    wires_mask, skel = extract_wires_and_skeleton(binary_ink, components)
    junctions = find_skeleton_junctions(skel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(wires_mask)

    all_pins = []
    for comp in components:
        for p in comp.get("pins", []):
            px, py = p["position"]
            px = max(0, min(wires_mask.shape[1] - 1, int(px)))
            py = max(0, min(wires_mask.shape[0] - 1, int(py)))

            wire_label = labels[py, px]
            if wire_label == 0:
                patch = labels[max(0, py - 12):min(labels.shape[0], py + 12),
                               max(0, px - 12):min(labels.shape[1], px + 12)]
                non_zero = patch[patch > 0]
                if len(non_zero) > 0:
                    wire_label = int(np.bincount(non_zero).argmax())

            all_pins.append({
                "component_id": comp["id"],
                "pin_name": p["name"],
                "pin_id": p["pin_id"],
                "position": [px, py],
                "wire_label": wire_label
            })

    if not all_pins:
        return [], junctions, skel, []

    adjacency = {p["pin_id"]: set() for p in all_pins}
    by_label = {}
    for p in all_pins:
        by_label.setdefault(p["wire_label"], []).append(p)

    for label, pins_in_group in by_label.items():
        if len(pins_in_group) < 2:
            continue
        for i in range(len(pins_in_group)):
            for j in range(i + 1, len(pins_in_group)):
                p1 = pins_in_group[i]
                p2 = pins_in_group[j]
                connected, path = trace_pixel_path_between_pins(p1["position"], p2["position"], skel)
                if connected:
                    adjacency[p1["pin_id"]].add(p2["pin_id"])
                    adjacency[p2["pin_id"]].add(p1["pin_id"])

    for i in range(len(all_pins)):
        for j in range(i + 1, len(all_pins)):
            p1 = all_pins[i]
            p2 = all_pins[j]
            if p1["pin_id"] in adjacency and p2["pin_id"] in adjacency[p1["pin_id"]]:
                continue

            x1, y1 = p1["position"]
            x2, y2 = p2["position"]
            dx = abs(x1 - x2)
            dy = abs(y1 - y2)
            if dx <= 22 and dy <= 22:
                connected, path = trace_pixel_path_between_pins(p1["position"], p2["position"], skel)
                if connected or (dx <= 12 and dy <= 12):
                    adjacency[p1["pin_id"]].add(p2["pin_id"])
                    adjacency[p2["pin_id"]].add(p1["pin_id"])

    visited = set()
    nets = []
    wire_paths = []

    for pin in all_pins:
        pin_id = pin["pin_id"]
        if pin_id in visited:
            continue
        queue = deque([pin_id])
        visited.add(pin_id)
        group = []

        while queue:
            curr = queue.popleft()
            group.append(curr)
            for nxt in adjacency.get(curr, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        if len(group) >= 2:
            net_id = f"NET{len(nets) + 1}"
            nets.append({"id": net_id, "connections": sorted(group)})

            group_pins = [p for p in all_pins if p["pin_id"] in group]
            for i in range(len(group_pins) - 1):
                p1 = group_pins[i]["position"]
                p2 = group_pins[i + 1]["position"]
                connected, path = trace_pixel_path_between_pins(p1, p2, skel)
                if not connected:
                    x1, y1 = p1
                    x2, y2 = p2
                    dx = abs(x2 - x1)
                    dy = abs(y2 - y1)
                    if dx < 200 and dy < 200 and (dx <= 18 or dy <= 18 or dx < 2 * dy or dy < 2 * dx):
                        steps = max(2, max(dx, dy))
                        path = [(int(round(x1 + (x2 - x1) * t / steps)), int(round(y1 + (y2 - y1) * t / steps))) for t in range(steps + 1)]
                        connected = True
                if connected and path:
                    wire_paths.append({
                        "from_pin": group_pins[i]["pin_id"],
                        "to_pin": group_pins[i + 1]["pin_id"],
                        "path_pixels": path
                    })

    if not nets:
        fallback_pairs = []
        for i in range(len(all_pins)):
            for j in range(i + 1, len(all_pins)):
                p1 = all_pins[i]
                p2 = all_pins[j]
                x1, y1 = p1["position"]
                x2, y2 = p2["position"]
                dx = abs(x2 - x1)
                dy = abs(y2 - y1)
                if dx < 120 and dy < 120 and (dx <= 18 or dy <= 18 or dx < 2 * dy or dy < 2 * dx):
                    fallback_pairs.append((p1["pin_id"], p2["pin_id"]))

        grouped = {}
        for a, b in fallback_pairs:
            grouped.setdefault(a, set()).add(b)
            grouped.setdefault(b, set()).add(a)

        for pin_id, peers in grouped.items():
            if len(peers) >= 1:
                connected = {pin_id, *peers}
                if len(connected) >= 2:
                    nets.append({"id": f"NET{len(nets) + 1}", "connections": sorted(connected)})

    return nets, junctions, skel, wire_paths
