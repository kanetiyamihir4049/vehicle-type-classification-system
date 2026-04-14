# Indian Roads Dataset Layout

Use this area for India-focused training data.

Suggested training structure:

```text
data/indian_roads/train/
|-- bike/
|-- bus/
|-- car/
|-- truck/
|-- van/
|-- three_wheeler/
|-- ../test_inputs/
```

`three_wheeler` should include:

- auto rickshaw
- tuk-tuk
- passenger tempo
- cargo tempo

You can generate the folder layout with:

```bash
python scripts/create_indian_dataset_layout.py
```

Then retrain with:

```bash
python train.py --data-dir data/indian_roads/train --output-dir models/indian_roads
```

Quick prediction flow:

1. Put a test image in `data/indian_roads/test_inputs/sample.jpg`
2. Run `.\run_demo_prediction.bat`
