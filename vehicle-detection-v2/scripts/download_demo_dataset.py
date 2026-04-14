from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve


BASE_URL = "https://tcd.miovision.com/static/dataset/Samples"

CLASSIFICATION_MAP = {
    "bike": ["bicycle.jpg", "motorcycle.jpg"],
    "bus": ["bus.jpg"],
    "car": ["car.jpg"],
    "truck": ["articulated_truck.jpg", "pickup_truck.jpg", "single_unit_truck.jpg"],
    "van": ["work_van.jpg"],
}

SCENE_FILES = [f"{index:08d}.jpg" for index in range(12)]


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_file(url: str, destination: Path) -> None:
    ensure_directory(destination.parent)
    print(f"Downloading {url} -> {destination}")
    urlretrieve(url, destination)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    demo_root = project_root / "data" / "demo"
    train_root = demo_root / "train"
    scenes_root = demo_root / "scenes"

    for target_label, sample_files in CLASSIFICATION_MAP.items():
        for sample_file in sample_files:
            url = f"{BASE_URL}/classification/{sample_file}"
            destination = train_root / target_label / sample_file
            download_file(url, destination)

    for scene_file in SCENE_FILES:
        url = f"{BASE_URL}/localization/{scene_file}"
        destination = scenes_root / scene_file
        download_file(url, destination)

    print("\nDemo dataset ready in data/demo/")


if __name__ == "__main__":
    main()
