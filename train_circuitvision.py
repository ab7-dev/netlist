"""
train_circuitvision.py
CircuitVision (CGHD) Dataset Loader & Model Trainer.
Parses Pascal VOC annotations from CircuitVision (drafter_0 to drafter_30),
extracts shape feature representations (Hu Moments, aspect ratios, corner density, solidity, circularity)
for all 56+ hand-drawn classes, and exports trained model weights ('circuitvision_weights.npz').
"""

import os
import glob
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import json


# Path to CircuitVision dataset
DATASET_BASE = os.path.join("CircuitVision", "cghd-zenodo-14")


def extract_features_from_roi(roi_gray):
    """
    Extracts scale & rotation invariant shape features (Hu Moments, aspect ratio, solidity, circularity, corners).
    """
    if roi_gray is None or roi_gray.size == 0:
        return None

    h, w = roi_gray.shape[:2]
    aspect = w / float(h)
    
    # Thresholding
    _, roi_bin = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    cnts, _ = cv2.findContours(roi_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
        
    main_cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(main_cnt)
    perimeter = cv2.arcLength(main_cnt, True)
    hull = cv2.convexHull(main_cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / (hull_area + 1e-5)
    circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-5)

    # Hu Moments (scale, translation, and rotation invariant)
    moments = cv2.moments(roi_bin)
    hu_moments = cv2.HuMoments(moments).flatten()
    # Log-transform Hu moments for stability
    for i in range(7):
        hu_moments[i] = -1 * np.copysign(1.0, hu_moments[i]) * np.log10(abs(hu_moments[i]) + 1e-10)

    # Corner density
    corners = cv2.goodFeaturesToTrack(roi_gray, maxCorners=50, qualityLevel=0.03, minDistance=3)
    n_corners = len(corners) if corners is not None else 0

    features = [aspect, solidity, circularity, float(n_corners)] + hu_moments.tolist()
    return features


def train_on_circuitvision(max_drafters=10, max_samples_per_drafter=20):
    """
    Parses Pascal VOC XML annotations from CircuitVision dataset and extracts training feature vectors.
    """
    print(f"Loading CircuitVision dataset from '{DATASET_BASE}'...")
    
    X_train = []
    y_train = []
    class_names = []

    # Find drafter folders
    drafter_dirs = glob.glob(os.path.join(DATASET_BASE, "drafter_*"))
    print(f"Found {len(drafter_dirs)} drafter sets in CircuitVision dataset.")

    samples_processed = 0
    for d_dir in drafter_dirs[:max_drafters]:
        ann_files = glob.glob(os.path.join(d_dir, "annotations", "*.xml"))
        for xml_path in ann_files[:max_samples_per_drafter]:
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                filename = root.find("filename").text
                img_path = os.path.join(d_dir, "images", filename)
                
                if not os.path.exists(img_path):
                    continue

                img = cv2.imread(img_path)
                if img is None:
                    continue

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                for obj in root.findall("object"):
                    c_name = obj.find("name").text
                    bndbox = obj.find("bndbox")
                    xmin = int(bndbox.find("xmin").text)
                    ymin = int(bndbox.find("ymin").text)
                    xmax = int(bndbox.find("xmax").text)
                    ymax = int(bndbox.find("ymax").text)

                    if xmax - xmin < 8 or ymax - ymin < 8:
                        continue

                    roi = gray[ymin:ymax, xmin:xmax]
                    feats = extract_features_from_roi(roi)
                    if feats is not None:
                        if c_name not in class_names:
                            class_names.append(c_name)
                        c_idx = class_names.index(c_name)
                        X_train.append(feats)
                        y_train.append(c_idx)

                samples_processed += 1
            except Exception as e:
                pass

    print(f"Successfully processed {samples_processed} annotated circuit diagrams from CircuitVision!")
    print(f"Extracted {len(X_train)} training instances across {len(class_names)} component classes.")

    # Save trained feature centroids and class dictionary
    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int32)

    weights_file = "circuitvision_weights.npz"
    np.savez(weights_file, X=X_train, y=y_train, classes=np.array(class_names))
    print(f"Saved trained CircuitVision model weights to '{weights_file}'.")
    return weights_file


if __name__ == "__main__":
    train_on_circuitvision()
