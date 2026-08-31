import numpy as np
import cv2

from ml_detector import CircuitRecognitionPipeline


def make_resistor_image():
    img = np.full((220, 360, 3), 255, dtype=np.uint8)
    pts = [(40, 110), (80, 90), (120, 130), (160, 90), (200, 130), (240, 90), (280, 110)]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], (0, 0, 0), 3)
    return img


def test_pipeline_returns_structured_prediction():
    pipeline = CircuitRecognitionPipeline()
    result = pipeline.predict_array(make_resistor_image())

    assert "components" in result
    assert "nets" in result
    assert isinstance(result["components"], list)
    assert isinstance(result["nets"], list)
    assert len(result["components"]) >= 1
