The primary project dataset is now India-focused.

Main training location:

- `data/indian_roads/train/`

Main test-image location:

- `data/indian_roads/test_inputs/`

This repository also includes legacy/demo datasets for smoke testing and bootstrapping.

Expected structure:

```text
data/train/
|-- bike/
|-- bus/
|-- car/
|-- truck/
|-- van/
|-- three_wheeler/
```

Notes:

- `data/indian_roads/train/` is the primary dataset path for this project now
- `data/train/` is a legacy starter dataset
- `data/demo/` is a tiny official sample dataset for smoke testing only
- `data/mio_subset/train/` is a legacy larger subset from MIO-TCD
- `data/indian_roads/train/` can be used for India-focused retraining, including a `three_wheeler` class
