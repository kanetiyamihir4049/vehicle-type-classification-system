from __future__ import annotations

import math
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
import onnxruntime as ort

from .config import PipelineConfig


DETECTOR_MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx"
DETECTOR_MODEL_NAME = "yolo11n.onnx"
COCO_CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]
COCO_TO_TARGET = {
    "bicycle": "bike",
    "motorcycle": "bike",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
}


def detector_asset_paths(model_dir: str | Path = "models/detector") -> tuple[Path]:
    model_dir = Path(model_dir)
    return (model_dir / DETECTOR_MODEL_NAME,)


def download_detector_assets(model_dir: str | Path = "models/detector") -> tuple[Path]:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_path,) = detector_asset_paths(model_dir)

    if not model_path.exists():
        urlretrieve(DETECTOR_MODEL_URL, model_path)

    if not model_path.exists():
        raise FileNotFoundError("Detector assets could not be prepared.")

    return (model_path,)


class OnnxYoloVehicleDetector:
    def __init__(
        self,
        config: PipelineConfig | None = None,
        model_dir: str | Path = "models/detector",
    ) -> None:
        self.config = config or PipelineConfig()
        (model_path,) = detector_asset_paths(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(
                "Detector assets missing. Run scripts/download_detector_assets.py first."
            )

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        input_shape = list(input_meta.shape)
        self.input_height = (
            int(input_shape[2]) if isinstance(input_shape[2], int) else 640
        )
        self.input_width = (
            int(input_shape[3]) if isinstance(input_shape[3], int) else 640
        )

    def _tile_regions(self, width: int, height: int) -> list[tuple[int, int, int, int]]:
        cols, rows = self.config.tile_grid
        overlap = self.config.tile_overlap_ratio
        regions = [(0, 0, width, height)]

        tile_width = min(width, math.ceil((width / cols) * (1 + overlap)))
        tile_height = min(height, math.ceil((height / rows) * (1 + overlap)))
        step_x = 0 if cols == 1 else max(1, math.floor((width - tile_width) / (cols - 1)))
        step_y = 0 if rows == 1 else max(1, math.floor((height - tile_height) / (rows - 1)))

        for row in range(rows):
            y = min(row * step_y, max(height - tile_height, 0))
            for col in range(cols):
                x = min(col * step_x, max(width - tile_width, 0))
                regions.append((x, y, tile_width, tile_height))

        unique_regions: list[tuple[int, int, int, int]] = []
        seen = set()
        for region in regions:
            if region in seen:
                continue
            seen.add(region)
            unique_regions.append(region)
        return unique_regions

    def _letterbox(
        self,
        image: np.ndarray,
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        original_height, original_width = image.shape[:2]
        scale = min(self.input_width / original_width, self.input_height / original_height)
        new_width = int(round(original_width * scale))
        new_height = int(round(original_height * scale))
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        pad_x = (self.input_width - new_width) / 2
        pad_y = (self.input_height - new_height) / 2
        left = int(round(pad_x - 0.1))
        top = int(round(pad_y - 0.1))
        canvas[top : top + new_height, left : left + new_width] = resized
        return canvas, scale, (pad_x, pad_y)

    def _postprocess(
        self,
        output: np.ndarray,
        original_shape: tuple[int, int],
        scale: float,
        padding: tuple[float, float],
        region_offset: tuple[int, int],
    ) -> list[dict]:
        if output.ndim == 3:
            output = output[0]
        if output.shape[0] < output.shape[1]:
            output = output.T

        class_scores = output[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(class_ids)), class_ids]
        mask = scores >= self.config.detector_confidence_threshold
        if not np.any(mask):
            return []

        output = output[mask]
        class_ids = class_ids[mask]
        scores = scores[mask]

        boxes_xywh = output[:, :4]
        boxes_xyxy = np.empty_like(boxes_xywh)
        boxes_xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes_xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes_xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes_xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        pad_x, pad_y = padding
        boxes_xyxy[:, [0, 2]] -= pad_x
        boxes_xyxy[:, [1, 3]] -= pad_y
        boxes_xyxy /= max(scale, 1e-6)

        original_height, original_width = original_shape
        boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, original_width - 1)
        boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, original_height - 1)
        boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, original_width - 1)
        boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, original_height - 1)

        nms_boxes: list[list[int]] = []
        nms_scores: list[float] = []
        raw_detections: list[tuple[int, float, list[int]]] = []
        for class_id, score, box in zip(class_ids, scores, boxes_xyxy, strict=False):
            class_name = COCO_CLASS_NAMES[int(class_id)]
            target_label = COCO_TO_TARGET.get(class_name)
            if target_label is None:
                continue
            x1, y1, x2, y2 = box
            width = max(0, int(round(x2 - x1)))
            height = max(0, int(round(y2 - y1)))
            if width < 10 or height < 10:
                continue
            candidate = [int(round(x1)), int(round(y1)), width, height]
            raw_detections.append((int(class_id), float(score), candidate))
            nms_boxes.append(candidate)
            nms_scores.append(float(score))

        if not nms_boxes:
            return []

        kept_indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            nms_scores,
            self.config.detector_confidence_threshold,
            self.config.detector_nms_threshold,
        )
        if kept_indices is None or len(kept_indices) == 0:
            return []

        region_x, region_y = region_offset
        kept_indices = np.array(kept_indices).reshape(-1)
        detections: list[dict] = []
        for index in kept_indices:
            class_id, score, box = raw_detections[int(index)]
            class_name = COCO_CLASS_NAMES[class_id]
            target_label = COCO_TO_TARGET[class_name]
            x, y, width, height = box
            detections.append(
                {
                    "label": target_label,
                    "nms_label": target_label,
                    "detector_label": target_label,
                    "confidence": float(score),
                    "box": (x + region_x, y + region_y, width, height),
                }
            )
        return detections

    def _detect_in_region(
        self,
        image: np.ndarray,
        region: tuple[int, int, int, int],
    ) -> list[dict]:
        x0, y0, width, height = region
        y1 = min(y0 + height, image.shape[0])
        x1 = min(x0 + width, image.shape[1])
        tile = image[y0:y1, x0:x1]
        if tile.size == 0:
            return []

        letterboxed, scale, padding = self._letterbox(tile)
        blob = letterboxed.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        outputs = self.session.run(None, {self.input_name: blob})
        return self._postprocess(
            outputs[0],
            original_shape=tile.shape[:2],
            scale=scale,
            padding=padding,
            region_offset=(x0, y0),
        )

    def detect(self, image: np.ndarray) -> list[dict]:
        height, width = image.shape[:2]
        detections: list[dict] = []
        for region in self._tile_regions(width, height):
            detections.extend(self._detect_in_region(image, region))
        return detections
