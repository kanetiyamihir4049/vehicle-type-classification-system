from __future__ import annotations
import cv2
import numpy as np

LABEL_COLORS = {
    "bike":          (255, 140,   0),
    "bus":           ( 34, 197,  94),
    "car":           ( 59, 130, 246),
    "truck":         (239,  68,  68),
    "van":           (168,  85, 247),
    "three_wheeler": (234, 179,   8),
}
DEFAULT_COLOR = (156, 163, 175)


def draw_detections(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = image.copy()
    for det in detections:
        x, y, w, h = det["box"]
        label = det.get("label", "vehicle")
        conf  = det.get("confidence", 0.0)
        color = LABEL_COLORS.get(label, DEFAULT_COLOR)

        # filled semi-transparent box overlay
        overlay = out.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
        cv2.addWeighted(overlay, 0.08, out, 0.92, 0, out)

        # border
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

        # label pill
        text  = f"{label}  {conf:.0%}"
        scale = 0.52
        thick = 1
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        pad = 4
        rx1, ry1 = x, max(0, y - th - pad * 2)
        rx2, ry2 = x + tw + pad * 2, y
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), color, -1)
        cv2.putText(out, text, (rx1 + pad, ry2 - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out
