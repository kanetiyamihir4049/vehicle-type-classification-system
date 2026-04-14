# Demo Dataset

This folder contains a tiny demo dataset downloaded from the official MIO-TCD sample images:

- Source: https://tcd.miovision.com/challenge/dataset.html
- License: CC BY-NC-SA 4.0

## Structure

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

## Label Mapping

- `bike`: official `bicycle` and `motorcycle` samples
- `bus`: official `bus` sample
- `car`: official `car` sample
- `truck`: official `articulated_truck`, `pickup_truck`, and `single_unit_truck` samples
- `van`: official `work_van` sample

## Important

This dataset is intentionally tiny and is included only for demo/testing purposes. Use a larger dataset in `data/train/` for actual training.

You can turn these demo samples into a runnable starter dataset with:

```bash
python scripts/build_starter_dataset.py --output-dir data/train
```
