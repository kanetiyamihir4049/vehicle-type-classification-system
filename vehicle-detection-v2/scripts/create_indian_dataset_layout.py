from __future__ import annotations

import argparse
from pathlib import Path


INDIAN_CLASS_NAMES = ["bike", "bus", "car", "truck", "van", "three_wheeler"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a dataset folder layout for Indian-road vehicle classification."
    )
    parser.add_argument(
        "--output-dir",
        default="data/indian_roads/train",
        help="Base directory where the class folders will be created.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    test_inputs_dir = output_dir.parent / "test_inputs"
    test_inputs_dir.mkdir(parents=True, exist_ok=True)

    for class_name in INDIAN_CLASS_NAMES:
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        readme_path = class_dir / "README.txt"
        if not readme_path.exists():
            readme_path.write_text(
                f"Add {class_name} training images in this folder.\n",
                encoding="utf-8",
            )

    test_readme = test_inputs_dir / "README.txt"
    if not test_readme.exists():
        test_readme.write_text(
            "Put Indian-road test images here. Recommended quick-test filename: sample.jpg\n",
            encoding="utf-8",
        )

    print(f"Indian-road dataset layout ready in {output_dir}")


if __name__ == "__main__":
    main()
