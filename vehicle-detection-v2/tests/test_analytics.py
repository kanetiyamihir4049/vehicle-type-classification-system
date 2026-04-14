from vehicle_system.analytics import analyze_batch_results, estimate_traffic_density, extract_timestamp


def test_extract_timestamp_iso_style():
    timestamp = extract_timestamp("traffic_2026-03-22_08-15-00.jpg")
    assert timestamp is not None
    assert timestamp.year == 2026
    assert timestamp.hour == 8


def test_extract_timestamp_compact_style():
    timestamp = extract_timestamp("cam_20260322_181530.png")
    assert timestamp is not None
    assert timestamp.month == 3
    assert timestamp.minute == 15


def test_estimate_traffic_density_high():
    detections = [{"box": (0, 0, 100, 100)} for _ in range(10)]
    density = estimate_traffic_density((400, 400, 3), detections)
    assert density["density_level"] == "High"


def test_analyze_batch_results_peak_hour():
    ts1 = extract_timestamp("traffic_2026-03-22_08-15-00.jpg")
    ts2 = extract_timestamp("traffic_2026-03-22_08-30-00.jpg")
    ts3 = extract_timestamp("traffic_2026-03-22_18-00-00.jpg")

    results = [
        {"filename": "a.jpg", "timestamp": ts1, "detections": [{"label": "car", "box": (0, 0, 10, 10)}], "density": {"density_level": "Low"}},
        {"filename": "b.jpg", "timestamp": ts2, "detections": [{"label": "car", "box": (0, 0, 10, 10)}, {"label": "bus", "box": (0, 0, 10, 10)}], "density": {"density_level": "Medium"}},
        {"filename": "c.jpg", "timestamp": ts3, "detections": [{"label": "bike", "box": (0, 0, 10, 10)}], "density": {"density_level": "Low"}},
    ]

    summary = analyze_batch_results(results)
    assert summary["peak_hour"] == 8
    assert summary["total_vehicles"] == 4
