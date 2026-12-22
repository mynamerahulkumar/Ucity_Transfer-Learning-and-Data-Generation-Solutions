# Submission: Transfer Learning and Data Generation

This folder contains the completed Udacity project outputs. Starter datasets and the original Word template were left in place.

## Environment

```bash
cd /Users/rahulkumar/Documents/GitHub/Ucity_Transfer-Learning-and-Data-Generation-Solutions
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r starter_code/requirements.txt
```

The 22 December 2026 run used Python 3.12, PyTorch with Apple MPS, and the packages listed in `starter_code/requirements.txt`.

## Reproduce Part 1 report

The completed analysis report is:

`submission/Small_Data_Problem_Analysis_Report.docx`

## Reproduce Part 2: Travel Planner

```bash
cd starter_code/part1-transfer
python transfer_learning.py
```

This inspects `imagedata-50`, freezes every existing VGG16 layer, trains the new 3-class head for 5 epochs, evaluates the test split, and writes:

- `submission/part2/models/vgg16_travel_model.pth`
- `submission/part2/results/`
- `submission/part2/plots/`

Measured test accuracy: **100.00%**.

### New images

No `new/` folder was present in the repository. To score additional images:

1. Create `starter_code/part1-transfer/new/`
2. Copy `.jpeg`, `.jpg`, or `.png` files into that folder
3. Rerun `python transfer_learning.py`

Predictions are written to `submission/part2/results/new_image_predictions.csv` with filename, predicted class, and confidence.

## Reproduce Part 3: Loan synthetic data

```bash
cd starter_code/part2-synthetic
python synthetic_data.py
```

This baselines the original CSV, trains the provided VAE for 800 epochs on `Loan Status == 1`, generates 50,000 synthetic minority rows, augments the original table, and re-evaluates.

Outputs:

- `submission/part3/models/vae_model.pth`
- `submission/part3/generated/synthetic_loan_data.csv`
- `submission/part3/generated/augmented_loan_data.csv`
- `submission/part3/results/`
- `submission/part3/plots/`

Official `test_model` comparison from the 22 December 2026 run:

| Metric | Status | Original | Augmented |
|---|---:|---:|---:|
| Precision | 0 | 0.9075 | 0.9074 |
| Recall | 0 | 1.0000 | 0.4943 |
| F1 | 0 | 0.9515 | 0.6400 |
| Precision | 1 | 0.0000 | 0.6319 |
| Recall | 1 | 0.0000 | 0.9451 |
| F1 | 1 | 0.0000 | 0.7574 |

## Reports

- `submission/PROJECT_IMPLEMENTATION_REPORT.md`
- `submission/RUBRIC_VALIDATION_REPORT.md`

## Notes

- Part 1 `TrainModel.py` and `TestModel.py` received minimal fixes for device selection, `optimizer.zero_grad()`, sample-count metrics, and headless evaluation.
- Part 3 official metrics use the provided `test_model()` full-table protocol. A separate held-out real test comparison is saved in `submission/part3/results/holdout_model_comparison.csv`.
- Large model weights and generated loan CSVs are gitignored. Recreate them with the commands above.
