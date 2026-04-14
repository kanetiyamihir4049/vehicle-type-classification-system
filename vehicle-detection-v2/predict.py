from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from vehicle_system.analytics import extract_timestamp
from vehicle_system.inference import VehicleInferenceEngine
from vehicle_system.visualization import draw_detections


def parse_args():
    parser = argparse.ArgumentParser(description="Run Indian-road vehicle inference on an image")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument(
        "--model",
        default="models/indian_roads/vehicle_classifier.keras",
        help="Model path",
    )
    parser.add_argument(
        "--labels",
        default="models/indian_roads/labels.json",
        help="Labels path",
    )
    parser.add_argument(
        "--output",
        default="outputs/indian_roads/prediction_result.png",
        help="Output image path",
    )
    parser.add_argument("--enhance", action="store_true", help="Enable image enhancement")
    parser.add_argument("--night-mode", action="store_true", help="Enable night vision preview")
    return parser.parse_args()


def main():
    args = parse_args()
    image = np.array(Image.open(args.image).convert("RGB"))
    engine = VehicleInferenceEngine(model_path=args.model, labels_path=args.labels)
    result = engine.detect_vehicles(
        image,
        enhance=args.enhance,
        night_mode=args.night_mode,
        fallback_to_full_frame=False,
    )
    annotated = draw_detections(result["processed_image"], result["detections"])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(annotated).save(output_path)

    print(f"Prediction saved to: {output_path}")
    print(
        f"Overall prediction: {result['image_prediction']['label']} "
        f"({result['image_prediction']['confidence']:.3f})"
    )
    print(f"Vehicle counts: {result['class_counts']}")
    print(f"Traffic density: {result['density']['density_level']}")
    print(f"Timestamp from filename: {extract_timestamp(Path(args.image).name)}")


if __name__ == "__main__":
    main()
