from __future__ import annotations
import re
from collections import Counter
from datetime import datetime


def extract_timestamp(filename: str) -> datetime | None:
    patterns = [
        r"(\d{4}[-_]?\d{2}[-_]?\d{2}[_\s]?\d{2}[-_]?\d{2}[-_]?\d{2})",
        r"(\d{8}_\d{6})",
    ]
    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            raw = match.group(1).replace("-", "").replace("_", "").replace(" ", "")
            try:
                return datetime.strptime(raw, "%Y%m%d%H%M%S")
            except ValueError:
                continue
    return None


def estimate_traffic_density(vehicle_count: int, occupied_ratio: float) -> dict:
    if vehicle_count == 0:
        level = "empty"
    elif vehicle_count <= 3:
        level = "low"
    elif vehicle_count <= 8:
        level = "moderate"
    elif vehicle_count <= 15:
        level = "high"
    else:
        level = "very high"
    return {
        "vehicle_count": vehicle_count,
        "occupied_ratio": round(occupied_ratio, 3),
        "density_level": level,
    }


def analyze_batch_results(results: list[dict]) -> dict:
    total_vehicles = 0
    class_counts: Counter = Counter()
    hourly_counts: Counter = Counter()
    density_distribution: Counter = Counter()
    per_image_summary = []

    for result in results:
        count = result.get("density", {}).get("vehicle_count", 0)
        total_vehicles += count
        for cls, n in result.get("class_counts", {}).items():
            class_counts[cls] += n
        ts = result.get("timestamp")
        if ts:
            hourly_counts[ts.hour] += count
        level = result.get("density", {}).get("density_level", "unknown")
        density_distribution[level] += 1
        per_image_summary.append({
            "filename": result.get("filename", ""),
            "vehicles": count,
            "top_class": result.get("image_prediction", {}).get("label", ""),
            "density": level,
            "timestamp": str(ts) if ts else "",
        })

    peak_hour = int(hourly_counts.most_common(1)[0][0]) if hourly_counts else None
    return {
        "total_images": len(results),
        "total_vehicles": total_vehicles,
        "class_counts": dict(class_counts),
        "hourly_counts": dict(hourly_counts),
        "density_distribution": dict(density_distribution),
        "peak_hour": peak_hour,
        "per_image_summary": per_image_summary,
    }
