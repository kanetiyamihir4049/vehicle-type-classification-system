Model files for the India-focused project live here.

Expected outputs:

- `vehicle_classifier.keras`
- `labels.json`

Train with:

```bash
python train.py --data-dir data/indian_roads/train --output-dir models/indian_roads
```

Note:

- The currently copied baseline model may not include the `three_wheeler` class yet.
- Retrain after adding India-focused images to `data/indian_roads/train/` for the final Indian-road model.
