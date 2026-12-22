# Rubric Validation Report

Validation date: 22 December 2026  
Sources: `docs/project_rubrics.md` and `docs/project_requirements.md`  
All metrics below come from the executed 22 December 2026 runs. No scores were hardcoded.

## Official rubrics 1–9

| Rubric | Criterion | Status | Location | Evidence from this rerun |
|---|---|---|---|---|
| 1 | Select the correct solution | PASS | `submission/Small_Data_Problem_Analysis_Report.docx` | Scenario 1 selects Transfer Learning. Scenario 2 selects Synthetic Data. |
| 2 | Explain the rationale | PASS | same document | Scenario 1 explains image-data transfer learning and VGG16 reuse in 5 sentences. Scenario 2 explains tabular class imbalance and VAE-generated minority records in 5 sentences. |
| 3 | Create transforms for training, validation, and testing | PASS | `transfer_learning.py` | Train: `RandomResizedCrop(224)`, `RandomHorizontalFlip`, `ToTensor`, `Normalize`. Val/test: `Resize(256)`, `CenterCrop(224)`, `ToTensor`, `Normalize`. |
| 4 | Create data loaders | PASS | `build_datasets_and_loaders()` | `ImageFolder` plus train, validation, and test DataLoaders. |
| 5 | Modify VGG16 to retrain just the classification layer | PASS | `build_vgg16_model()` | Loaded `VGG16_Weights.DEFAULT`. Froze every existing parameter. Replaced `classifier[6]` with `Linear(4096, 3)`. Only `classifier.6.weight` and `classifier.6.bias` remain trainable. |
| 6 | Train with appropriate hyperparameters and exceed 90% accuracy | PASS | `transfer_learning.py` `main()` and `submission/part2/results/test_metrics.csv` | 5 epochs, `CrossEntropyLoss`, Adam, `StepLR(step_size=1, gamma=0.5)`. Test accuracy **1.0000**. |
| 7 | Create a dataset with just Loan Status = 1 | PASS | `extract_minority_class()` | `starter_code/part2-synthetic/data/loan_status_1.csv` has 6,241 rows and only status `{1}`. VAE training uses this extract. |
| 8 | Train and validate the VAE | PASS | `fit_vae()`, `train_vae()`, `validate_vae()` | 800 epochs. Train and validation ran every epoch. Train loss 45.16 → 16.30; val loss 24.99 → 14.98. |
| 9 | Combine synthetic data with real data and test the full set | PASS | `synthetic_data.py` `main()` and `TestModel.test_model()` | 50,000 synthetic rows combined with 67,463 original rows. `test_model()` scored the full 117,463-row augmented table. |

The original template `small-data-project-small-data-problem-analysis-report.docx` was left unchanged.

## Executed Part 2 results

From `python transfer_learning.py` on 22 December 2026, after freezing all existing VGG16 layers:

- Train accuracy: 0.9267
- Validation accuracy: 0.9500
- Test accuracy: 1.0000
- Test precision / recall / F1: 1.0000 / 1.0000 / 1.0000
- Best validation accuracy during training: 0.9500; `train_model()` restored those weights

## Executed Part 3 results

### Official `test_model` comparison

The provided evaluator fits and scores on the same full table. That protocol matches Rubric 9 and the README support counts.

| Metric | Status | Original Dataset | Augmented Dataset |
|---|---:|---:|---:|
| Precision | 0 | 0.9075 | 0.9074 |
| Recall | 0 | 1.0000 | 0.4943 |
| F1 | 0 | 0.9515 | 0.6400 |
| Precision | 1 | 0.0000 | 0.6319 |
| Recall | 1 | 0.0000 | 0.9451 |
| F1 | 1 | 0.0000 | 0.7574 |

On this official protocol, minority-class precision, recall, and F1 improved from 0. Majority-class recall and F1 decreased.

### Held-out real test comparison

A stratified 80/20 split of the original real records was also evaluated. Synthetic rows were added only to the training side.

| Metric | Status | Original train | Augmented train |
|---|---:|---:|---:|
| Precision | 0 | 0.9075 | 0.9074 |
| Recall | 0 | 0.9999 | 0.9949 |
| F1 | 0 | 0.9515 | 0.9491 |
| Precision | 1 | 0.0000 | 0.0735 |
| Recall | 1 | 0.0000 | 0.0040 |
| F1 | 1 | 0.0000 | 0.0076 |

The held-out real-test metrics do not show a meaningful minority-class improvement. The provided `generate_fake()` helper samples one latent Gaussian from averaged posterior statistics, so the official full-table score overstates how well the synthetic records help on unseen real denied-loan examples.

## Additional requirements checks

These items come from `docs/project_requirements.md` and the project README. They are extra to the 9 official rubrics.

| Criterion | Status | Location | Evidence |
|---|---|---|---|
| Completed Word report with 3–5 sentences per answer | PASS | `submission/Small_Data_Problem_Analysis_Report.docx` | 5 sentences per scenario |
| Uses the provided `train_model` function | PASS | `TrainModel.py` | called from `transfer_learning.py` `main()` |
| Predicts images from the `new` folder, if available | BLOCKED | `predict_image_directory()` | No `new/` folder exists. Helper and instructions are in place. No fabricated predictions. |
| Loads `loan_continuous.csv` | PASS | `synthetic_data.py` | 67,463 rows, 24 columns |
| Establishes baseline precision, recall, and F1 | PASS | `submission/part3/results/baseline_metrics.csv` | class 1 precision/recall/F1 = 0/0/0 |
| Uses `DataBuilder`, provided `Autoencoder`, and `CustomLoss` | PASS | `synthetic_data.py` | used in `main()` |
| Generates 50,000 synthetic records | PASS | `submission/part3/generated/synthetic_loan_data.csv` | 50,000 rows, all `Loan Status = 1` |
| Measures and compares precision, recall, and F1 for both statuses | PASS | `submission/part3/results/model_comparison.csv` | official comparison saved |

## Remaining notes

- No `new/` image folder was present, so no new-image prediction rows were written.
- `DataBuilder` includes the constant `Loan Status` column when trained on the minority extract. Generated labels were reset to 1 after inverse scaling.
- Starter device, gradient, and metric-averaging bugs in Part 1 helpers were fixed so training and evaluation could run on Apple MPS.
