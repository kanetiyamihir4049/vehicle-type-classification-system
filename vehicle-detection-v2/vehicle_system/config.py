from __future__ import annotations
from dataclasses import dataclass, field

DEFAULT_CLASS_NAMES = ["bike", "bus", "car", "truck", "van", "three_wheeler"]

@dataclass(slots=True)
class PipelineConfig:
    image_size: tuple[int, int] = (224, 224)
    confidence_threshold: float = 0.3
    max_regions: int = 180
    min_box_area_ratio: float = 0.005
    max_box_area_ratio: float = 0.55
    nms_iou_threshold: float = 0.45
    detector_input_size: tuple[int, int] = (320, 320)
    detector_confidence_threshold: float = 0.14
    detector_nms_threshold: float = 0.45
    tile_grid: tuple[int, int] = (4, 3)
    tile_overlap_ratio: float = 0.2
    allowed_classes: list[str] = field(default_factory=lambda: DEFAULT_CLASS_NAMES.copy())
