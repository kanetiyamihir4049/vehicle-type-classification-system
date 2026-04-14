from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
import tarfile


CLASSIFICATION_URL = "https://tcd.miovision.com/static/dataset/MIO-TCD-Classification.tar"
FOLDER_MAP = {
    "bicycle": "bike",
    "motorcycle": "bike",
    "bus": "bus",
    "car": "car",
    "articulated_truck": "truck",
    "pickup_truck": "truck",
    "single_unit_truck": "truck",
    "work_van": "van",
}
TARGET_CLASSES = ["bike", "bus", "car", "truck", "van"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract a contiguous official MIO-TCD training subset."
    )
    parser.add_argument(
        "--output-dir",
        default="data/mio_subset/train",
        help="Directory where the extracted subset will be stored.",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=300,
        help="Number of images to extract per mapped target class.",
    )
    return parser.parse_args()


def subset_complete(counts: Counter[str], per_class: int) -> bool:
    return all(counts.get(label, 0) >= per_class for label in TARGET_CLASSES)


def extract_subset(output_dir: Path, per_class: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    total_needed = len(TARGET_CLASSES) * per_class
    extracted = 0

    print(f"Connecting to {CLASSIFICATION_URL}")
    with urlopen(CLASSIFICATION_URL, timeout=120) as response:
        with tarfile.open(fileobj=response, mode="r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue

                parts = PurePosixPath(member.name).parts
                if len(parts) != 3 or parts[0] != "train":
                    continue

                source_folder = parts[1]
                target_label = FOLDER_MAP.get(source_folder)
                if target_label is None:
                    continue
                if counts[target_label] >= per_class:
                    continue

                file_obj = archive.extractfile(member)
                if file_obj is None:
                    continue

                destination_dir = output_dir / target_label
                destination_dir.mkdir(parents=True, exist_ok=True)
                destination_path = destination_dir / Path(parts[2]).name
                destination_path.write_bytes(file_obj.read())

                counts[target_label] += 1
                extracted += 1

                if extracted % 50 == 0 or extracted == total_needed:
                    progress = ", ".join(
                        f"{label}={counts.get(label, 0)}" for label in TARGET_CLASSES
                    )
                    print(f"Extracted {extracted}/{total_needed} ({progress})")

                if subset_complete(counts, per_class):
                    break

    if not subset_complete(counts, per_class):
        raise RuntimeError(
            "Subset extraction incomplete. "
            f"Counts: {dict(counts)}; requested {per_class} per target class."
        )

    metadata_path = output_dir / "_mio_subset_info.txt"
    metadata_path.write_text(
        "\n".join(
            [
                "dataset=MIO-TCD classification subset",
                f"source_url={CLASSIFICATION_URL}",
                "license=CC BY-NC-SA 4.0",
                f"per_class={per_class}",
                "strategy=first contiguous images encountered in target class folders",
                "mapping=bicycle+motorcycle->bike; bus->bus; car->car; articulated_truck+pickup_truck+single_unit_truck->truck; work_van->van",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nOfficial subset ready in {output_dir}")


def main() -> None:
    args = parse_args()
    extract_subset(Path(args.output_dir), per_class=args.per_class)


if __name__ == "__main__":
    main()
