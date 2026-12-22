# ROLE: Senior Machine Learning Engineer and Udacity Project Implementation Specialist

You are an expert Python, PyTorch, Computer Vision, Transfer Learning, Variational Autoencoder (VAE), and Machine Learning engineer.

Your task is to COMPLETE the entire Udacity project:

**Project: Transfer Learning and Data Generation Solutions**

You must work directly with the existing starter repository, understand its architecture, implement all incomplete code, execute the notebooks/scripts, debug errors, validate results, and ensure that every project instruction and assessment rubric is satisfied.

This is an END-TO-END implementation task, not just a code review or explanation.

Do not stop after analysing the repository. Continue implementing and testing until the project is complete, subject to available hardware, execution time, and dataset availability.

---

# 1. EXISTING PROJECT STRUCTURE

The existing repository has the following structure:

```text
UCITY_TRANSFER-LEARNING-AND-DATA-GENERATION/
│
├── starter_code/
│   │
│   ├── part1-transfer/
│   │   │
│   │   ├── imagedata-50/
│   │   │   ├── train/
│   │   │   │   ├── beach/
│   │   │   │   ├── desert/
│   │   │   │   └── forest/
│   │   │   │
│   │   │   ├── val/
│   │   │   │   ├── beach/
│   │   │   │   ├── desert/
│   │   │   │   └── forest/
│   │   │   │
│   │   │   └── test/
│   │   │       ├── beach/
│   │   │       ├── desert/
│   │   │       └── forest/
│   │   │
│   │   ├── TestModel.py
│   │   ├── TrainModel.py
│   │   └── transfer_learning.py
│   │
│   ├── part2-synthetic/
│   │   ├── data/
│   │   │   └── loan_continuous.csv
│   │   │
│   │   ├── synthetic_data.py
│   │   └── TestModel.py
│   │
│   └── requirements.txt
│
├── CODEOWNERS
├── LICENSE.txt
├── README.md
└── small-data-project-small-data-problem-analysis-report.docx
```

This structure is based on the existing VS Code workspace. First inspect the actual filesystem and confirm all paths, files, and subdirectories.

Some files or directories may contain additional code or resources not visible in the screenshots.

IMPORTANT:
- Preserve the existing starter code.
- Do not delete original datasets.
- Do not rename the original folders.
- Do not replace existing helper classes or functions without understanding them.
- Do not create duplicate implementations of functions that already exist.
- Extend existing code wherever possible.
- Keep the project compatible with the existing Udacity starter repository.

---

# 2. FIRST PHASE: COMPLETE REPOSITORY INSPECTION

Before changing anything, inspect the entire project.

Read the following files completely:

1. README.md
2. requirements.txt
3. part1-transfer/transfer_learning.py
4. part1-transfer/TrainModel.py
5. part1-transfer/TestModel.py
6. part2-synthetic/synthetic_data.py
7. part2-synthetic/TestModel.py

Also inspect:

- All dataset directories.
- Image counts for each class and split.
- CSV column names and data types.
- Existing model architectures.
- Existing helper methods.
- Function signatures and return types.
- Existing training and evaluation logic.
- Any TODO, pass, NotImplementedError, or incomplete implementation.

Create a project inspection report:

`PROJECT_IMPLEMENTATION_REPORT.md`

Include:

- Existing project structure.
- Purpose of every Python file.
- Existing implemented functionality.
- Missing functionality.
- Dataset statistics.
- Identified implementation problems.
- Mapping between project rubrics and source code files.

Do not assume that any function has a particular signature. Read its actual implementation first.

After inspection, proceed to implementation without waiting for approval unless an essential resource is missing.

---

# 3. PART 1: SMALL DATA PROBLEM ANALYSIS REPORT

The existing Word document is:

`small-data-project-small-data-problem-analysis-report.docx`

Complete the two questions in this document.

Scenario 1: Travel Planner Problem

Correct solution: Transfer Learning.

Explain:
- Why image classification is suitable for transfer learning.
- Why training a CNN from scratch with fewer than 500 labelled images is challenging.
- How a pre-trained model such as VGG16 can reuse previously learned visual features.
- How the final classifier can be adapted to Forest, Desert, and Beach.

Scenario 2: Loan Funding Prediction Problem

Correct solution: Synthetic Data Generation.

Explain:
- Why the loan dataset has a class imbalance problem.
- Why the minority class needs additional examples.
- How a Variational Autoencoder can learn the distribution of minority-class records.
- How synthetic records can augment the original dataset.

Requirements:
- Each answer must contain 3–5 sentences.
- Use clear professional English.
- Preserve the original document structure and formatting.
- Do not leave the response placeholders empty.
- Save the completed document as:

`submission/Small_Data_Problem_Analysis_Report.docx`

Do not overwrite the original template.

If document editing is unavailable, create a separate completed document.

---

# 4. PART 2: TRAVEL PLANNER – TRANSFER LEARNING

Location:

`starter_code/part1-transfer/`

Dataset:

`starter_code/part1-transfer/imagedata-50/`

Classes:
- beach
- desert
- forest

Existing Python files:
- transfer_learning.py
- TrainModel.py
- TestModel.py

Business objective:

Build an image classification model using transfer learning and VGG16 that predicts whether an image represents:

1. Beach
2. Desert
3. Forest

The model must achieve OVER 90% accuracy.

## 4.1 Dataset inspection

Inspect all three existing splits:

- train
- val
- test

Use Python to calculate:

- Number of images in each class.
- Total images in each split.
- Total images in the complete dataset.
- Class distribution.
- Invalid or corrupted image files.
- Image dimensions where practical.

Create a dataset summary CSV:

`submission/part2/results/dataset_summary.csv`

Do not move or rename existing images.

The screenshots show the three existing splits. Use these folders rather than creating an unnecessary new train/validation/test structure.

## 4.2 Create three image transformations

Implement the following transforms.

Training transform MUST include:

- RandomResizedCrop
- RandomHorizontalFlip
- ToTensor
- Normalize

Validation transform MUST include:

- Resize
- CenterCrop
- ToTensor
- Normalize

Testing transform MUST include:

- Resize
- CenterCrop
- ToTensor
- Normalize

Use the standard ImageNet normalization appropriate for VGG16.

Use appropriate image dimensions compatible with VGG16.

Ensure augmentation is applied only to training data.

## 4.3 Create three ImageFolder datasets and DataLoaders

Use:

`torchvision.datasets.ImageFolder`

Create:

- train_dataset
- valid_dataset
- test_dataset

Create:

- train_loader
- valid_loader
- test_loader

Requirements:

- Training DataLoader should shuffle.
- Validation DataLoader should not shuffle.
- Testing DataLoader should not shuffle.
- Use a suitable batch size.
- Ensure all splits have consistent class-to-index mappings.
- Ensure DataLoaders work with the available CPU/MPS/CUDA device.

Do not use test images for model training or hyperparameter selection.

## 4.4 Load pre-trained VGG16

Use torchvision VGG16 with pre-trained ImageNet weights.

Use the modern weights API:

`models.VGG16_Weights.DEFAULT`

Requirements:

1. Load the pre-trained model.
2. Freeze existing feature extraction layers.
3. Replace the final classification layer.
4. Configure the final layer to output exactly three categories.

The three output categories must correspond to the actual ImageFolder class mapping.

Do not accidentally freeze the newly added classifier.

## 4.5 Training configuration

The rubric requires:

| Parameter | Requirement |
|---|---|
| Model | VGG16 |
| Epochs | Normally no more than 5 |
| Loss | CrossEntropyLoss |
| Optimizer | Adam |
| Scheduler | StepLR |
| Step size | 1 |
| Gamma | 0.5 |

Implement the configuration exactly as required.

Use only trainable classifier parameters in the optimizer when the feature layers are frozen.

Inspect the provided TrainModel.py file and reuse the existing train_model function.

Do not replace it unnecessarily.

Ensure the training method:
- Performs forward propagation.
- Calculates training loss.
- Performs backpropagation.
- Updates model weights.
- Runs validation.
- Records epoch metrics.
- Applies the learning-rate scheduler correctly.

If the existing function has a different parameter signature, adapt your calling code to it rather than breaking the starter implementation.

## 4.6 Model evaluation

Inspect and reuse TestModel.py.

Evaluate the trained model on the test dataset.

Calculate:

- Test accuracy.
- Training accuracy.
- Validation accuracy.
- Precision.
- Recall.
- F1 score.
- Confusion matrix.
- Per-class classification report.

Accuracy MUST be greater than 90% to satisfy the rubric.

Do not fabricate or hardcode accuracy.

If accuracy is below 90%:

1. Investigate the training and validation losses.
2. Check class mapping.
3. Inspect image preprocessing.
4. Check dataset balance.
5. Check the classifier architecture.
6. Verify that the optimizer updates the correct parameters.
7. Experiment with reasonable classifier learning rates within the project constraints.
8. Re-run training and evaluation.

Preserve the required VGG16 architecture and rubric configuration.

Do not claim the target has been achieved until the actual evaluation confirms it.

## 4.7 Predict new images

The project instruction requires using images labelled `new` to test model predictions.

Inspect the entire repository for a folder called `new`.

If it exists:
- Load the images.
- Apply the testing transformations.
- Run inference.
- Return predicted class and confidence.

If it does not exist:
- Do not fabricate new images or claim predictions were made.
- Implement a reusable inference function that accepts an arbitrary image directory.
- Create a sample prediction workflow and document how to supply the required new images.

Save predictions to:

`submission/part2/results/new_image_predictions.csv`

Include:
- Image filename.
- Predicted class.
- Prediction confidence.

## 4.8 Save the model

Save the trained model in:

`submission/part2/models/vgg16_travel_model.pth`

Prefer saving:
- Model state dictionary.
- Class-to-index mapping.
- Model configuration.
- Necessary inference metadata.

Make the model easy to reload for future predictions.

## 4.9 Part 2 deliverables

Create or complete:

- transfer_learning.py
- TrainModel.py
- TestModel.py

Do not unnecessarily replace the existing source files.

Generate:

- Training history CSV.
- Validation history CSV.
- Test evaluation report.
- Confusion matrix image.
- Training/validation loss graph.
- Accuracy graph.
- Dataset summary CSV.
- New-image prediction CSV, when images are available.
- Saved model weights.

Save generated outputs under:

`submission/part2/`

---

# 5. PART 3: LOAN FUNDING – SYNTHETIC DATA GENERATION

Location:

`starter_code/part2-synthetic/`

Dataset:

`starter_code/part2-synthetic/data/loan_continuous.csv`

Existing Python files:

- synthetic_data.py
- TestModel.py

Business objective:

The dataset has a class imbalance problem, particularly a shortage of denied-loan examples.

Use the provided Variational Autoencoder to generate 50,000 additional synthetic records for the minority class.

The project explicitly requires:

`Loan Status == 1`

Use this condition to identify the records for synthetic data generation.

Do not reverse or change the label mapping.

## 5.1 Inspect the original dataset

Load:

`loan_continuous.csv`

Inspect:

- Number of rows.
- Number of columns.
- Column names.
- Data types.
- Missing values.
- Duplicate records.
- Numerical columns.
- Categorical columns.
- Loan Status distribution.
- Minimum and maximum values.
- Feature distributions.

Create:

`submission/part3/results/original_dataset_summary.csv`

Do not assume all features are continuous without inspecting the actual CSV.

Preserve the original data.

## 5.2 Extract minority-class records

Create a separate dataset containing only:

`Loan Status == 1`

This dataset must be used to train the VAE.

Verify:

- Only the intended class exists.
- The target column is correctly interpreted.
- The feature columns are correctly identified.
- Missing values and scaling are handled consistently.

Do not include the target label as an ordinary continuous feature in the VAE unless the existing starter architecture explicitly requires it.

## 5.3 Establish baseline performance

Inspect and reuse the existing TestModel.py.

Use the provided test_model method to evaluate the original loan dataset.

Record:

- Precision for Loan Status 0.
- Recall for Loan Status 0.
- F1 for Loan Status 0.
- Precision for Loan Status 1.
- Recall for Loan Status 1.
- F1 for Loan Status 1.
- Overall accuracy, if available.

Save:

`submission/part3/results/baseline_metrics.csv`

This baseline must be established before adding synthetic data.

## 5.4 Use the provided DataBuilder class

Inspect synthetic_data.py.

Locate the provided DataBuilder class.

Understand:
- Its constructor.
- Input data format.
- Data preprocessing.
- Dataset output format.
- Training and validation dataset creation.
- Batch structure.

Use the provided class to create training and validation datasets.

Use an appropriate train-validation split.

Ensure that the VAE validation dataset is not used to generate training examples.

## 5.5 Use the provided Autoencoder class

Locate the provided Autoencoder class.

Understand its:
- Encoder.
- Latent space.
- Mean and variance/log-variance calculations.
- Reparameterization method.
- Decoder.
- Forward method.
- Expected input dimensions.
- Output dimensions.

Use the provided VAE implementation.

Do not replace it with a generic autoencoder that does not implement variational sampling.

Ensure that the model is trained on the minority-class feature records.

## 5.6 Use the provided CustomLoss class

Inspect the CustomLoss class.

Understand its exact input parameters and return values.

A VAE normally uses:

Total Loss = Reconstruction Loss + KL Divergence

Ensure the provided loss correctly calculates the intended VAE objective.

Pay attention to:
- Tensor dimensions.
- Reduction methods.
- Numerical stability.
- Correct use of latent mean and log variance.
- Device compatibility.

Do not introduce an incompatible loss implementation.

## 5.7 Implement the training method

Implement the missing VAE training functionality.

Each training epoch should:

1. Set model.train().
2. Iterate through training batches.
3. Clear previous gradients.
4. Perform the forward pass.
5. Calculate CustomLoss.
6. Perform backward propagation.
7. Update optimizer parameters.
8. Accumulate epoch loss.
9. Return average training loss.

Use a suitable optimizer and learning rate based on the existing starter code.

## 5.8 Implement the validation method

Implement a separate validation method.

Each validation epoch must:

1. Set model.eval().
2. Use torch.no_grad().
3. Iterate through validation batches.
4. Perform the forward pass.
5. Calculate the same VAE loss.
6. Calculate average validation loss.

Training and validation must occur in EVERY epoch.

Record both losses.

## 5.9 Train the VAE

The project rubric states that sufficient training is typically between 500 and 1,500 epochs.

Use a suitable configuration within this range.

Requirements:

- Training loop.
- Validation loop.
- Training loss history.
- Validation loss history.
- Model checkpoint saving.
- Device support.
- Reproducibility where practical.

Monitor loss trends and detect:
- NaN loss.
- Infinite loss.
- Training instability.
- Overfitting.
- Failure to converge.

Do not simply run 1,500 epochs without checking whether the model is learning.

If the runtime is constrained, use checkpoints and report the actual number of completed epochs.

## 5.10 Generate 50,000 synthetic records

Use the existing provided:

`generate_fake` method.

Generate exactly:

`50,000`

additional records.

Do not write an unrelated generation function if the starter code already provides one.

Verify:

- Generated row count is 50,000.
- Feature dimensions are correct.
- Column ordering matches the original data.
- Data types are correct.
- Values are finite.
- No unexpected missing values exist.
- Generated values are within reasonable feature ranges.
- The generated samples have realistic feature distributions.

If preprocessing uses scaling, inverse-transform the generated data before combining it with the original dataset.

Save:

`submission/part3/generated/synthetic_loan_data.csv`

## 5.11 Combine original and synthetic data

Combine:

- Original loan records.
- 50,000 synthetic minority-class records.

Assign:

`Loan Status = 1`

to synthetic records if the generator does not already include the correct label.

Preserve original columns and their order.

Verify:
- Original row count.
- Synthetic row count.
- Final row count.
- Class distribution before augmentation.
- Class distribution after augmentation.

Save:

`submission/part3/generated/augmented_loan_data.csv`

## 5.12 Evaluate augmented dataset

Use the existing test_model method.

Compare baseline and augmented results for BOTH loan statuses.

Required metrics:

- Precision.
- Recall.
- F1 score.

Create a comparison table:

| Metric | Status | Original Dataset | Augmented Dataset |
|---|---|---|---|
| Precision | 0 | Actual result | Actual result |
| Recall | 0 | Actual result | Actual result |
| F1 | 0 | Actual result | Actual result |
| Precision | 1 | Actual result | Actual result |
| Recall | 1 | Actual result | Actual result |
| F1 | 1 | Actual result | Actual result |

Save:

`submission/part3/results/model_comparison.csv`

Also generate:
- Original class distribution graph.
- Augmented class distribution graph.
- Precision comparison graph.
- Recall comparison graph.
- F1 comparison graph.
- VAE training and validation loss graph.

IMPORTANT EVALUATION RULE:

Inspect the existing test_model method and understand its training/evaluation methodology before using it.

Avoid data leakage.

Use a consistent, untouched real test set for both baseline and augmented model evaluations.

Do not allow:
- Synthetic records into the test set.
- Validation records into the training set.
- Test data to train the VAE.
- Duplicate or leaked records between training and testing.

If the provided test_model method uses a different split strategy, document it and preserve its required interface while making the evaluation methodology scientifically valid.

Do not claim synthetic data improved performance unless the actual metrics support that conclusion.

---

# 6. IMPORTANT TECHNICAL REQUIREMENTS

## Python and PyTorch

- Use the installed Python environment.
- Check PyTorch and torchvision compatibility.
- Use torch.device dynamically.
- Support CUDA, Apple MPS and CPU where available.
- Do not hardcode CUDA.
- Use appropriate tensor devices.
- Avoid unnecessary GPU memory consumption.
- Use deterministic seeds where practical.

## Code quality

- Follow PEP 8.
- Use meaningful function names.
- Add useful comments.
- Use logging or informative print statements.
- Avoid duplicated code.
- Avoid unnecessary global variables.
- Handle missing files gracefully.
- Handle corrupted images gracefully.
- Use pathlib for filesystem operations.
- Use appropriate exception handling.

## Requirements

Inspect requirements.txt first.

Do not unnecessarily upgrade every dependency.

Ensure all required libraries are available.

If dependencies are missing, update requirements.txt with compatible versions.

## Performance

The project must be practical to execute in the Udacity workspace or a normal development environment.

Avoid:
- Loading all images into memory unnecessarily.
- Creating unnecessarily large batches.
- Repeatedly loading the VGG16 model.
- Generating all synthetic samples in a single memory-intensive operation if batching is safer.
- Saving large unnecessary intermediate files.

---

# 7. FINAL PROJECT STRUCTURE

Organise new outputs without damaging the starter repository.

Use this structure:

```text
submission/
│
├── Small_Data_Problem_Analysis_Report.docx
│
├── part2/
│   ├── models/
│   │   └── vgg16_travel_model.pth
│   │
│   ├── results/
│   │   ├── dataset_summary.csv
│   │   ├── training_history.csv
│   │   ├── test_metrics.csv
│   │   ├── classification_report.csv
│   │   └── new_image_predictions.csv
│   │
│   └── plots/
│       ├── confusion_matrix.png
│       ├── training_validation_loss.png
│       └── accuracy.png
│
├── part3/
│   ├── models/
│   │   └── vae_model.pth
│   │
│   ├── generated/
│   │   ├── synthetic_loan_data.csv
│   │   └── augmented_loan_data.csv
│   │
│   ├── results/
│   │   ├── original_dataset_summary.csv
│   │   ├── baseline_metrics.csv
│   │   ├── model_comparison.csv
│   │   └── class_distribution.csv
│   │
│   └── plots/
│       ├── vae_training_loss.png
│       ├── class_distribution.png
│       └── metrics_comparison.png
│
├── PROJECT_IMPLEMENTATION_REPORT.md
├── RUBRIC_VALIDATION_REPORT.md
└── README.md
```

Preserve the original starter files in their existing locations.

---

# 8. FINAL RUBRIC VALIDATION

Create:

`submission/RUBRIC_VALIDATION_REPORT.md`

This is mandatory.

Validate every assessment criterion.

## Part 1 rubric

- [ ] Correctly selected Transfer Learning for Travel Planner.
- [ ] Correctly selected Synthetic Data for Loan Funding.
- [ ] Explained applicability to image and tabular data.
- [ ] Explained both techniques.
- [ ] Completed the Word report with 3–5 sentences per answer.

## Part 2 rubric

- [ ] Training transform includes RandomResizedCrop.
- [ ] Training transform includes RandomHorizontalFlip.
- [ ] Validation transform includes Resize and CenterCrop.
- [ ] Testing transform includes Resize and CenterCrop.
- [ ] All transforms include ToTensor and Normalize.
- [ ] Uses ImageFolder.
- [ ] Creates training DataLoader.
- [ ] Creates validation DataLoader.
- [ ] Creates testing DataLoader.
- [ ] Loads pre-trained VGG16 weights.
- [ ] Freezes existing feature layers.
- [ ] Replaces final classification layer.
- [ ] Uses CrossEntropyLoss.
- [ ] Uses Adam.
- [ ] Uses StepLR with step_size=1 and gamma=0.5.
- [ ] Uses the provided train_model function.
- [ ] Trains with an appropriate number of epochs.
- [ ] Achieves over 90% accuracy.
- [ ] Predicts images from the new folder, if available.

## Part 3 rubric

- [ ] Loads loan_continuous.csv.
- [ ] Extracts only Loan Status = 1 for synthetic data generation.
- [ ] Establishes baseline precision, recall and F1.
- [ ] Uses DataBuilder.
- [ ] Uses provided Autoencoder.
- [ ] Uses provided CustomLoss.
- [ ] Implements training.
- [ ] Implements validation.
- [ ] Trains and validates every epoch.
- [ ] Uses sufficient epochs, typically 500–1,500.
- [ ] Generates 50,000 synthetic records.
- [ ] Combines synthetic data with original data.
- [ ] Evaluates the augmented dataset.
- [ ] Measures precision, recall and F1 for both loan statuses.
- [ ] Compares baseline and augmented results.

For every item, record:

- Status: PASS / FAIL / BLOCKED.
- Relevant Python file.
- Function or implementation location.
- Evidence from execution.
- Explanation if incomplete.

Do not mark something PASS merely because code exists. It must actually work or be verified through a suitable test.

---

# 9. EXECUTION AND DEBUGGING

After implementation:

1. Verify all Python files compile.
2. Verify imports.
3. Verify dataset paths.
4. Execute the Part 2 workflow.
5. Execute the Part 3 baseline workflow.
6. Train and validate the VAE.
7. Generate 50,000 records.
8. Execute the augmented evaluation.
9. Generate all required results and plots.
10. Run the final rubric validation.

Fix errors rather than merely reporting them.

If an execution fails:
- Read the complete error.
- Identify its root cause.
- Fix the relevant code.
- Re-run the failed stage.

Do not silently skip a failed requirement.

For long-running VAE training:
- Save checkpoints.
- Save loss histories.
- Resume from a checkpoint if necessary.
- Never report an incomplete training run as complete.

Do not invent:
- Model accuracy.
- Precision.
- Recall.
- F1 scores.
- Generated record counts.
- Training epochs.
- Successful execution results.

Report actual results only.

---

# 10. FINAL COMPLETION SUMMARY

When everything is completed, provide a concise but detailed final summary containing:

1. Files inspected.
2. Files modified.
3. Files created.
4. Part 1 completion status.
5. Part 2 training results.
6. Part 2 test accuracy.
7. Whether the 90% target was achieved.
8. Part 3 baseline metrics.
9. Number of VAE epochs completed.
10. Number of synthetic records generated.
11. Part 3 augmented evaluation results.
12. Improvements or regressions in precision, recall and F1.
13. Remaining incomplete or blocked rubric items.
14. Exact commands to reproduce the complete project.

FINAL INSTRUCTION:

Work autonomously and complete the project end to end.

Do not stop at repository inspection.
Do not stop after creating code.
Do not stop after training without evaluation.
Do not fabricate successful results.
Do not remove or damage the provided Udacity starter implementation.

Prioritise satisfying the original Udacity assessment rubric while maintaining correct machine learning methodology and reproducible execution.

Begin by inspecting the entire repository, then implement, execute, debug, evaluate and validate every project component.