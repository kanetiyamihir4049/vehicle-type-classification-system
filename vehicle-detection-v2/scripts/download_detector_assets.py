from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vehicle_system.detector import download_detector_assets


def main() -> None:
    (model_path,) = download_detector_assets()
    print(f"Detector model ready at: {model_path}")


if __name__ == "__main__":
    main()
