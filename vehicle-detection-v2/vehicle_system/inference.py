from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .analytics import estimate_traffic_density
from .config import PipelineConfig
from .detector import OnnxYoloVehicleDetector
from .enhancement import enhance_low_light, night_vision_view


def _global_nms(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    """Remove duplicate detections across tiles using global NMS."""
    if not detections:
        return []

    boxes  = [[d["box"][0], d["box"][1],
               d["box"][0] + d["box"][2],
               d["box"][1] + d["box"][3]] for d in detections]
    scores = [d["confidence"] for d in detections]

    # Convert to x,y,w,h for cv2.dnn.NMSBoxes
    xywh = [[d["box"][0], d["box"][1], d["box"][2], d["box"][3]] for d in detections]

    kept = cv2.dnn.NMSBoxes(xywh, scores, score_threshold=0.0, nms_threshold=iou_threshold)
    if kept is None or len(kept) == 0:
        return []

    kept = np.array(kept).reshape(-1)
    return [detections[i] for i in kept]


class VehicleInferenceEngine:
    def __init__(
        self,
        model_path: str | Path = "",
        labels_path: str | Path | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.labels = ["bike", "bus", "car", "truck", "van", "three_wheeler"]
        try:
            self.detector = OnnxYoloVehicleDetector(config=self.config)
        except FileNotFoundError:
            self.detector = None

    def detect_vehicles(
        self,
        image: np.ndarray,
        enhance: bool = False,
        night_mode: bool = False,
        fallback_to_full_frame: bool = False,
        detector_confidence_threshold: float = 0.14,
        classifier_confidence_threshold: float = 0.3,
    ) -> dict:
        self.config.detector_confidence_threshold = detector_confidence_threshold

        processed = enhance_low_light(image) if enhance else image.copy()
        preview   = night_vision_view(processed) if night_mode else processed

        detections: list[dict] = []
        if self.detector is not None:
            raw = self.detector.detect(processed)
            # Apply global NMS to remove duplicates from tiled detection
            detections = _global_nms(raw, iou_threshold=0.45)

        class_counts: Counter = Counter()
        for det in detections:
            class_counts[det["label"]] += 1

        if class_counts:
            top_label = class_counts.most_common(1)[0][0]
            top_conf  = max(d["confidence"] for d in detections if d["label"] == top_label)
        else:
            top_label = "unknown"
            top_conf  = 0.0

        h, w      = image.shape[:2]
        total_area = h * w or 1
        occupied   = sum(d["box"][2] * d["box"][3] for d in detections)
        occupied_ratio = min(occupied / total_area, 1.0)

        return {
            "processed_image":  processed,
            "preview_image":    preview,
            "detections":       detections,
            "image_prediction": {"label": top_label, "confidence": top_conf},
            "class_counts":     dict(class_counts),
            "density":          estimate_traffic_density(len(detections), occupied_ratio),
        }
