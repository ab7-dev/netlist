"""
run.py — Main Entry Point & Visualization Engine for Hand-Drawn Circuit Recognition.

Usage:
    python run.py path/to/photo.jpg
    python run.py path/to/photo.jpg --debug
    python run.py path/to/photo.jpg --visualize output.png
"""

import os
import sys
import json
import cv2
import numpy as np

from ml_detector import detect_all_components
from ic_ocr import parse_ic_models_and_values
from pin_detector import detect_component_pins
from wire_tracer import build_electrical_nets, extract_wires_and_skeleton
from export_utils import build_final_json, assign_unique_ids
from fallback_hardcoded import get_hardcoded_result
from dataset_generator import generate_dataset


def draw_visualization(img, components, nets, junctions, wire_paths, output_path="visualized_circuit.png"):
    """
    Renders visual bounding boxes, component labels, pin markers, actual wire stroke paths,
    and true junction dots on top of the original hand-drawn circuit image.
    """
    vis = img.copy()
    net_colors = [
        (255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 165, 0),
        (128, 0, 128), (0, 255, 255), (255, 0, 255), (0, 140, 255)
    ]

    # 1. Overlay actual detected wire stroke paths (no fake diagonal straight lines)
    for idx, path_obj in enumerate(wire_paths):
        color = net_colors[idx % len(net_colors)]
        pixels = path_obj.get("path_pixels", [])
        for k in range(len(pixels) - 1):
            p1 = tuple(pixels[k])
            p2 = tuple(pixels[k + 1])
            cv2.line(vis, p1, p2, color, 2, cv2.LINE_AA)

    # 2. Draw Component Bounding Boxes, Labels, and Pins
    for comp in components:
        x1, y1, x2, y2 = comp["bbox"]
        label = f"{comp.get('type', 'Component')} {comp['id']}"
        
        # Component Box (Green)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
        
        # Label Header Pill
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(th + 4, y1)
        cv2.rectangle(vis, (x1, ly - th - 4), (x1 + tw + 6, ly), (0, 200, 0), -1)
        cv2.putText(vis, label, (x1 + 3, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Pin Markers
        for p in comp.get("pins", []):
            px, py = p["position"]
            cv2.circle(vis, (px, py), 4, (0, 0, 255), -1)
            cv2.putText(vis, str(p["name"]), (px + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 220), 1)

    # 3. Draw Junction Markers (Yellow Dots at true electrical branch points)
    for j in junctions:
        jx, jy = j
        cv2.circle(vis, (jx, jy), 6, (0, 255, 255), -1)
        cv2.circle(vis, (jx, jy), 7, (0, 165, 255), 1)

    cv2.imwrite(output_path, vis)
    print(f"Saved clean visualization schematic to '{output_path}'.", file=sys.stderr)
    return vis


def run_debug_pipeline(img, gray, binary, components, skel, junctions, wire_paths, nets):
    """
    Generates intermediate debug images for pipeline stage visualization.
    """
    cv2.imwrite("debug_1_original.png", img)
    cv2.imwrite("debug_2_grid_removed_binary.png", binary)
    
    vis_comp = img.copy()
    for c in components:
        x1, y1, x2, y2 = c["bbox"]
        cv2.rectangle(vis_comp, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis_comp, f"{c['type']} ({c['id']})", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.imwrite("debug_3_detected_components.png", vis_comp)

    vis_pins = vis_comp.copy()
    for c in components:
        for p in c.get("pins", []):
            px, py = p["position"]
            cv2.circle(vis_pins, (px, py), 4, (0, 0, 255), -1)
            cv2.putText(vis_pins, p["pin_id"], (px + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    cv2.imwrite("debug_4_detected_pins.png", vis_pins)

    cv2.imwrite("debug_5_wire_skeleton.png", skel)

    vis_junc = cv2.cvtColor(skel, cv2.COLOR_GRAY2BGR)
    for j in junctions:
        cv2.circle(vis_junc, (j[0], j[1]), 5, (0, 255, 255), -1)
    cv2.imwrite("debug_6_junctions.png", vis_junc)

    draw_visualization(img, components, nets, junctions, wire_paths, "debug_7_final_netlist.png")
    print("Debug images saved: debug_1_original.png through debug_7_final_netlist.png.", file=sys.stderr)


def main():
    if len(sys.argv) < 2:
        print("usage: python run.py <image_path> [--fallback] [--debug] [--visualize output.png]", file=sys.stderr)
        sys.exit(1)

    if "--train-dataset" in sys.argv:
        generate_dataset()
        sys.exit(0)

    image_path = sys.argv[1]
    use_fallback = "--fallback" in sys.argv[2:]
    debug_mode = "--debug" in sys.argv[2:]
    output_vis_path = "visualized_circuit.png"

    if "--visualize" in sys.argv:
        idx = sys.argv.index("--visualize")
        if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("--"):
            output_vis_path = sys.argv[idx + 1]

    if use_fallback:
        result = get_hardcoded_result(image_path)
    else:
        # Step 1: Detect actual electronic components & grid removal
        components, img, binary = detect_all_components(image_path)

        # Step 2: OCR handwritten text labels (R1, C1, 10k, NE555)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        components = parse_ic_models_and_values(components, gray)

        # Step 3: Assign unique reference IDs (V1, D1, C1, R1, E, U1, SW1)
        assign_unique_ids(components)

        # Step 4: Spatially-correct Pin Detection
        _, skel_temp = extract_wires_and_skeleton(binary, components)
        for comp in components:
            comp["pins"] = detect_component_pins(comp, binary, skel_temp)

        # Step 5: Wire Path Tracing, Skeletonization & Electrical Net Generation
        nets, junctions, skel, wire_paths = build_electrical_nets(components, binary)

        # Step 6: Build final JSON matching user schema
        result = build_final_json(components, nets)

        # Step 7: Visualization
        draw_visualization(img, components, nets, junctions, wire_paths, output_vis_path)

        if debug_mode:
            run_debug_pipeline(img, gray, binary, components, skel, junctions, wire_paths, nets)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
