@echo off
cd /d "%~dp0"
if exist data\indian_roads\test_inputs\sample.jpg (
    python predict.py --image data/indian_roads/test_inputs/sample.jpg --model models/indian_roads/vehicle_classifier.keras --labels models/indian_roads/labels.json --output outputs/indian_roads/sample_result.png
) else (
    echo Put an Indian-road image at data\indian_roads\test_inputs\sample.jpg and rerun this script.
)
