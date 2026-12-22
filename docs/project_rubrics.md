# **Project Rubrics – Transfer Learning and Data Generation Solutions**

**Total: 9 Rubrics**

## **Part 1: Solution Selection**

| **Rubric No.** | **Criteria**                                                                             | **Submission Requirements**                                                                                                                                                                                                                                                                                                                                                          |
| -------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1**          | Select the correct solution in the Small Data Problem Analysis Report                    | Scenario #1: Travel Planner problem should be **Transfer Learning**. Scenario #2: Loan Funding Prediction Problem should be **Synthetic Data**.                                                                                                                                                                                                                                      |
| **2**          | Explain the rationale for the correct solution in the Small Data Problem Analysis Report | Ideally, the learner will explain the applicability of the solution to the type of data (i.e., tabular, image, etc.). In addition, the learner should also explain at a high level what each solution will do. Transfer learning will take advantage of pre-training on much larger sets of data, whereas synthetic data will allow us to train our own model on the generated data. |

## **Part 2: Travel Planner Problem**

| **Rubric No.** | **Criteria**                                                                           | **Submission Requirements**                                                                                                                                                                                                                                                                        |
| -------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **3**          | Create transforms for training, validation, and testing                                | Training transform should do `RandomResizedCrop` and `RandomHorizontalFlip` to mitigate overtraining. Validation and Testing transforms should resize and center crop. All transforms should call `ToTensor` and `Normalize`.                                                                      |
| **4**          | Create data loaders                                                                    | Learner should use `ImageFolder` from torchvision to load the images and then create data loaders. There should be one for training, validation, and testing.                                                                                                                                      |
| **5**          | Modify the VGG16 model to be re-trained with just the classification layer             | Learner should: 1. Get trained model weights. 2. Freeze layers so they won't all be trained again with our data. 3. Replace top layer classifier with a classifier for the new categories.                                                                                                         |
| **6**          | Train the model with appropriate hyperparameters and create a model that performs well | Learner should include these: 1. `num_epochs` (shouldn't need more than 5). 2. `criterion` (`CrossEntropyLoss` for categorical). 3. `optimizer` (`optim.Adam` is most appropriate). 4. `train_lr_scheduler` (`StepLR`, step size 1, gamma 0.5). The model should perform at over **90% accuracy**. |

## **Part 3: Loan Funding Prediction Problem**

| **Rubric No.** | **Criteria**                                           | **Submission Requirements**                                                                                                                                                                                                |
| -------------- | ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **7**          | Create a dataset with just the low count loan statuses | The learner should have created a dataset that has just the loan status equal to `1`. This is what they should use to generate the synthetic data.                                                                         |
| **8**          | Train and validate the model                           | The learner should use a sufficient number of epochs to train the model well. Typically between **500 and 1500** will be sufficient. Because this is a VAE, the learner should train and validate the model in each epoch. |
| **9**          | Combine synthetic data with real data                  | Augments the original dataset with the synthetic data to help with the class imbalance problem. The full set of data should be used to test the model.                                                                     |

## **Rubric Summary**

| Part                        | Rubrics | Total |
| --------------------------- | ------- | ----- |
| Part 1 – Solution Selection | 1–2     | 2     |
| Part 2 – Travel Planner     | 3–6     | 4     |
| Part 3 – Loan Funding       | 7–9     | 3     |
| **Total**                   | **1–9** | **9** |

**Note:** To maintain the requested total of 9 rubrics, Part 2's VGG16 modification and hyperparameter/training performance requirements are grouped into one rubric (Rubric 6). All original submission requirements are retained.