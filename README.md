# Unimelb MAST90138 Rainfall Classification

## Acknowledgement

I would like to extend my sincere gratitude to the Unimelb MAST90138 2021S2 teaching team for providing the task description and data that this project builds on.

## Project Introduction

This project uses the rainfall of each day of the year to predict whether a place in Australia is in the **North** or the **South** of the country. With 365 predictors and only 150 training instances, **logistic regression** and **quadratic discriminant analysis (QDA)** cannot be used directly. The project reduces the dimension with **principal component analysis (PCA)** and **partial least squares (PLS)**, and compares the resulting classifiers with a **random forest**. It is implemented in R.

## Data

Each instance is a place in Australia. The columns `X1` to `X365` are the amounts of rainfall on the 365 days of a year, and the label `G` is `0` for the North and `1` for the South.

| Dataset  | Instances | Features | North (0) | South (1) |
|----------|:---------:|:--------:|:---------:|:---------:|
| Training |    150    |   365    |    58     |    92     |
| Test     |    41     |   365    |    16     |    25     |

The two classes differ mostly in the timing of the rain. The North has much more rain in summer (the start and the end of the year), while the South has more rain in winter.

![Average daily rainfall](figures/average_rainfall.png)

## Project Tasks

### Task 1: Data Loading

Load the CSV files and plot the average daily rainfall of each class.

### Task 2: Classifiers on All Predictors

Fit logistic regression (Task 2.1) and QDA (Task 2.2) on all 365 predictors.

- **Logistic regression** cannot estimate 216 of its 366 coefficients, and separates the training data perfectly, so the estimates are not meaningful.
- **QDA** cannot be fitted, as each class needs more instances than predictors to have an invertible covariance matrix.

### Task 3: Dimension Reduction

- **Task 3.1:** Compute the principal components, and recompute them from the projection matrix as a check.
- **Task 3.2:** Do the same for PLS, which maximises the covariance between the predictors and the indicator of the South.
- **Task 3.3:** Compare the explained variance, the loadings and the first two components of the two methods.

The first PCA component mainly measures rainfall around summer, and the second contrasts winter with summer.

![Loadings of the first two components](figures/loadings.png)

### Task 4: Choosing the Number of Components

Choose between 1 and 50 components for each classifier by leave-one-out cross validation (LOOCV). In case of ties, the smallest number is chosen.

- **Task 4.1:** Implement LOOCV with the projection and the centring learnt again in every fold, without the held-out instance.
- **Task 4.2:** Compare the LOOCV errors and choose the number of components.
- **Task 4.3:** Show the data leakage that occurs if PLS is computed once from the whole training set. The smallest LOOCV error then falls to 0 for both classifiers, compared with 0.040 (QDA) and 0.067 (logistic regression) with refitting.

![LOOCV errors](figures/loocv_errors.png)

### Task 5: Test Errors of the Reduced Classifiers

Fit the four classifiers on the whole training set and predict the test set. The test data is centred with the means of the training data.

### Task 6: Random Forest

- **Task 6.1:** Follow the out-of-bag (OOB) error up to 1000 trees. It levels off early, and 500 trees are used with the default of 19 candidate variables at each split.
- **Task 6.2:** Measure variable importance by the decrease in OOB accuracy and in the Gini index.
- **Task 6.3:** Evaluate the forest on the test set.
- **Task 6.4:** Train forests with 100 random seeds to study their stability.

The most important days are mainly in summer, where the difference between North and South is largest, followed by a group of days in winter.

![Variable importance](figures/variable_importance.png)

### Task 7: Comparison

Compare the five classifiers, with exact 95% confidence intervals for the test error rates.

## Results

The CV error is the LOOCV error for the first four classifiers and the OOB error for the random forest. The test errors are out of 41 instances.

| Classifier     | Components | CV Error | Test Errors | Test Error Rate | 95% Confidence Interval |
|----------------|:----------:|:--------:|:-----------:|:---------------:|:-----------------------:|
| QDA + PCA      |     20     |  0.067   |      6      |      0.146      |     [0.056, 0.292]      |
| QDA + PLS      |     10     |  0.040   |      2      |      0.049      |     [0.006, 0.165]      |
| Logistic + PCA |     10     |  0.040   |      2      |      0.049      |     [0.006, 0.165]      |
| Logistic + PLS |     2      |  0.067   |    **1**    |    **0.024**    |     [0.001, 0.129]      |
| Random Forest  |     -      |  0.073   |      3      |      0.073      |     [0.015, 0.199]      |

Test errors of the random forest over 100 random seeds:

| Trees | Mean | Standard Deviation | Range |
|:-----:|:----:|:------------------:|:-----:|
|  10   | 2.96 |        1.18        |  0–6  |
|  50   | 2.80 |        0.86        |  1–4  |
|  100  | 2.80 |        0.83        |  1–4  |
|  500  | 3.02 |        0.79        |  2–4  |
| 1000  | 3.08 |        0.77        |  2–4  |

- Logistic regression with 2 PLS components has the fewest test errors, although it did not have the lowest LOOCV error.
- QDA with PCA components has the most test errors. A likely reason is that it estimates two covariance matrices of 20 dimensions from few instances.
- PLS needs fewer components than PCA, but it must be refitted inside cross validation to avoid leakage.
- More trees make the random forest more stable, but do not remove all of the variation between seeds.
- The test set is small and all the confidence intervals overlap, so no classifier is shown to be reliably better than another.

## Files Structure

- **`rainfall_classification.Rmd`**: Implementation, evaluation and analysis.
- **`data/`**
  - **`rainfall_train.csv`**: The training data.
  - **`rainfall_test.csv`**: The test data.
- **`figures/`**: The figures shown in this README.

## Pipeline


1. Clone the repository.

```bash
git clone https://github.com/fan5211v/Unimelb_MAST90138_Rainfall_Classification.git
cd Unimelb_MAST90138_Rainfall_Classification
```

2. Install the required R packages.

```bash
Rscript -e 'install.packages(c("MASS", "pls", "randomForest", "rmarkdown"), repos = "https://cloud.r-project.org")'
```

3. Knit the R Markdown file in RStudio or using the command line.

```bash
Rscript -e 'rmarkdown::render("rainfall_classification.Rmd")'
```
