from __future__ import annotations

import argparse
from pathlib import Path

from vehicle_system.data import load_datasets
from vehicle_system.model import train_classifier


def parse_args():
    parser = argparse.ArgumentParser(description="Train the vehicle classifier")
    parser.add_argument(
        "--data-dir",
        default="data/indian_roads/train",
        help="Training dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        default="models/indian_roads",
        help="Directory to save model files",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--image-size", type=int, default=224, help="Input image size")
    return parser.parse_args()


def main():
    args = parse_args()
    image_size = (args.image_size, args.image_size)
    train_ds, val_ds, class_names = load_datasets(
        data_dir=Path(args.data_dir),
        image_size=image_size,
        batch_size=args.batch_size,
    )
    _, history, model_path, labels_path = train_classifier(
        train_ds=train_ds,
        val_ds=val_ds,
        class_names=class_names,
        output_dir=args.output_dir,
        epochs=args.epochs,
        image_size=image_size,
    )
    final_accuracy = history.history.get("val_accuracy", [None])[-1]
    print(f"Model saved to: {model_path}")
    print(f"Labels saved to: {labels_path}")
    if final_accuracy is not None:
        print(f"Final validation accuracy: {final_accuracy:.4f}")


if __name__ == "__main__":
    main()
