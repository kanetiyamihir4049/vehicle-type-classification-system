# Indian Road Vehicle Classification System

This project is an India-focused vehicle classification and traffic analysis system for:

- Vehicle type prediction from a single image
- Multi-vehicle detection in one image
- Batch image processing
- Vehicle counting
- Low-light and night-vision enhancement
- Traffic density analysis
- Peak-hour analysis from timestamped image batches

## Features

- Upload an Indian-road traffic image and classify vehicles
- Detect multiple vehicles using a YOLO ONNX detector plus CNN label refinement
- Count vehicles by class
- Enhance dark or low-quality traffic images
- Process multiple images in one run
- Estimate traffic density from count and occupied road area
- Find peak-hour traffic when image filenames contain timestamps
- Support a dedicated `three_wheeler` class for auto rickshaws, tuk-tuks, and tempos

## Project Structure

```text
vehicle detection/
|-- app.py
|-- train.py
|-- predict.py
|-- requirements.txt
|-- vehicle_system/
|   |-- __init__.py
|   |-- analytics.py
|   |-- config.py
|   |-- data.py
|   |-- enhancement.py
|   |-- inference.py
|   |-- model.py
|   |-- proposals.py
|   |-- detector.py
|   |-- tf_runtime.py
|   |-- visualization.py
|-- data/
|   |-- README.md
|-- models/
|   |-- README.md
|-- outputs/
|   |-- README.md
|-- tests/
|   |-- test_analytics.py
```

## Python Version

This project was validated here with **Python 3.13.5** and **TensorFlow 2.20.0**.

If you install dependencies in a fresh environment, keep `protobuf>=5.28,<7` alongside TensorFlow to avoid import errors.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Primary Dataset

The primary workflow now uses:

```text
data/indian_roads/train/
|-- bike/
|-- bus/
|-- car/
|-- truck/
|-- van/
|-- three_wheeler/
```

Use:

- `three_wheeler` for auto rickshaw, tuk-tuk, passenger tempo, and cargo tempo
- `bike` for motorcycles and scooters
- `car` for hatchbacks, sedans, and SUVs
- `van` for passenger vans and light goods vans
- `truck` for heavier goods vehicles
- `bus` for buses and minibuses

Test images can go in:

```text
data/indian_roads/test_inputs/
```

Recommended quick-test filename:

- `data/indian_roads/test_inputs/sample.jpg`

Create the India-focused folder layout with:

```bash
python scripts/create_indian_dataset_layout.py
```

## Legacy Datasets

The project now includes a bundled starter dataset in `data/train/`.

It already follows this structure:

```text
data/train/
|-- bike/
|-- bus/
|-- car/
|-- truck/
|-- van/
|-- three_wheeler/
```

Each folder name becomes a class label.

The bundled `data/train/` dataset is generated from official MIO-TCD sample images with augmentation so the project can train immediately. It is useful for a working demo, but it is not large enough for strong real-world accuracy.

## Included Demo Dataset

A small demo dataset is available in `data/demo/` for smoke testing:

```text
data/demo/
|-- train/
|   |-- bike/
|   |-- bus/
|   |-- car/
|   |-- truck/
|   |-- van/
|-- scenes/
```

- `data/demo/train` contains a tiny official sample set mapped into this project's five labels
- `data/demo/scenes` contains sample traffic scenes for testing multi-vehicle analysis
- This is only for demo and pipeline validation, not for meaningful model accuracy

To re-download the demo dataset:

```bash
python scripts/download_demo_dataset.py
```

To regenerate the bundled starter training set:

```bash
python scripts/build_starter_dataset.py --output-dir data/train
```

To extract a larger official subset from MIO-TCD:

```bash
python scripts/download_mio_tcd_subset.py --output-dir data/mio_subset/train --per-class 250
```

That larger subset uses the official MIO-TCD classification archive and maps its labels into this project's five target classes.

This workspace already includes a stronger official subset in `data/mio_subset/train/` with 250 images per class.

## Train the Model

```bash
python train.py --data-dir data/indian_roads/train --output-dir models/indian_roads
```

Shortcut:

```bash
run_indian_train.bat
```

This saves:

- `models/indian_roads/vehicle_classifier.keras`
- `models/indian_roads/labels.json`

## Run the App

```bash
streamlit run app.py
```

The app now uses a YOLO ONNX detector for multi-vehicle Indian-road scenes and the TensorFlow classifier for vehicle-type refinement.

## Batch Analysis and Peak Hour

Peak-hour analysis works best when uploaded filenames include timestamps such as:

- `traffic_2026-03-22_08-15-00.jpg`
- `cam1_20260322_181530.png`
- `2026-03-22 17-45-10.jpeg`

If no timestamp is found, the image is still processed, but peak-hour charts will skip that file.

## Detection Strategy

The system uses:

1. Image enhancement for low-light frames
2. YOLO ONNX tiled detection for crowded traffic scenes
3. TensorFlow CNN refinement for vehicle-type mapping
4. Non-max suppression to merge overlapping detections

This gives a stronger hybrid workflow for dense traffic images while keeping the TensorFlow classifier in the project.

## Indian-Road Notes

- The current codebase is organized around Indian-road categories by default.
- To predict `three_wheeler`, you must retrain with actual images in `data/indian_roads/train/three_wheeler/`.
- The detector has no native auto-rickshaw class, so `three_wheeler` is learned through the classifier after detection.

## Outputs

Processed images and exported summaries can be stored in `outputs/`.

## Notes

- For best results, train with balanced vehicle classes.
- Multi-vehicle detection quality depends on the trained classifier and scene quality.
- Night images benefit from enabling enhancement in the Streamlit UI.
- The bundled demo dataset comes from the official MIO-TCD samples and follows the MIO-TCD non-commercial license terms.
- The starter dataset in `data/train/` is augmented from the sample images to make the project runnable immediately.
