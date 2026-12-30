# Machine Learning Final Project – Food Security & Health Outcomes Analysis

## Overview

This project applies machine learning techniques to predict three key public health and food security indicators at the county level in the United States:

1. **Food Insecurity (2021–2023)** – Regression task predicting the percentage of food-insecure individuals
2. **Diabetes Prevalence (2019)** – Regression task predicting the percentage of adults with diabetes
3. **Obesity Hotspots** – Binary classification task identifying counties with elevated obesity rates

The analysis leverages socioeconomic, demographic, and food-access indicators from the USDA Food Environment Atlas and related county-level datasets.

---

## Dataset

- **Training Set**: 2,514 counties. Each task uses those with a known target and features from the target's year or earlier: 2,508 counties and 276 features for food insecurity, 2,495 and 207 for diabetes, 2,514 and 288 for obesity
- **Test Set**: 623 counties for generating final predictions
- **Features**: Mixed indicators across multiple categories:
  - **Access & Proximity**: Food store availability, low-access populations
  - **Assistance Programs**: SNAP, WIC, NSLP, CACFP participation rates
  - **Health & Demographics**: Obesity rates, diabetes prevalence, poverty, age/race composition
  - **Local Economy**: Prices, taxes, recreation facilities, agricultural resources

**Data Cleaning**: Sentinel values (−9999, −8888) representing missing data were converted to NaN. Features with >40% missingness were dropped to prevent noise and model degradation.

---

## Methodology

### 1. Exploratory Data Analysis (EDA)

- **Target distributions**: Examined skewness and outliers in regression targets; class balance for obesity classification
- **Correlation analysis**: Computed Spearman correlations between features and targets to identify top predictors
- **Missingness patterns**: Histogram analysis revealing that 207 features had <5% missing values, while 25 exceeded 40%
- **Feature categories**: Stratified features by domain (access, assistance, health, etc.) to ensure balanced representation

### 2. Data Preprocessing Pipeline

A scikit-learn `Pipeline` was constructed with four stages:

1. **SentinelToNaN**: Converts sentinel codes to NaN for proper imputation
2. **DropHighMissingFeatures**: Removes features with >40% missingness (threshold=0.4)
3. **SimpleImputer**: Fills remaining missing values using median strategy (robust to skewed distributions)
4. **StandardScaler**: Normalizes all features to zero mean, unit variance (required for PCA and distance-based algorithms)

**Rationale**: Median imputation is more robust than mean when data contains outliers or strong skew. Standardization ensures all features contribute equally in PCA, clustering, and gradient-based models.

### 3. Model Selection & Hyperparameter Tuning

#### **Nested Cross-Validation**

- **Outer loop** (5-fold): Provides unbiased generalization error estimates
- **Inner loop** (3-fold): Tunes hyperparameters via GridSearchCV

This approach separates hyperparameter selection from performance evaluation, preventing overfitting to validation folds.

#### **Food Insecurity & Diabetes (Regression)**

Models trained:
- **Gradient Boosting Regressor**: Best performer
  - Parameters: n_estimators ∈ {100, 200}, learning_rate ∈ {0.05, 0.1}, max_depth ∈ {3, 5}
- **Random Forest Regressor**: Secondary model
  - Parameters: n_estimators ∈ {100, 200}, max_depth ∈ {10, 20, None}, min_samples_split ∈ {5, 10}

**Metrics**: Nested CV RMSE, MAE, and R²

#### **Obesity Hotspot (Binary Classification)**

Model trained:
- **Logistic Regression** (L2 penalty, balanced class weights)
  - Parameters: C ∈ {0.1, 1.0, 10.0}, solver='lbfgs'

**Rationale**: A simple, interpretable baseline that outputs probabilities. Its near-perfect score comes from the features, as explained in [Results](#why-two-of-the-scores-are-too-good).

**Metrics**: Nested CV ROC-AUC, PR-AUC, confusion matrix, and calibration curves

### 4. Unsupervised Learning: PCA & Clustering

**Purpose**: Understand socioeconomic heterogeneity among counties and identify distinct policy-relevant groups.

**Steps**:
1. Applied preprocessing pipeline to food insecurity feature set
2. **PCA** with n_components=0.80 reduced 255 features to **48 principal components** explaining 80.4% of variance
3. **KMeans** (k=4) clustered counties based on PCA-transformed data

| Cluster | Counties | Mean food insecurity | What sets it apart |
|---|---|---|---|
| 0 | 1,087 | 11.0% | Lower WIC, SNAP and school breakfast participation |
| 1 | 1,022 | 14.2% | Higher assistance participation and child poverty |
| 2 | 41 | 11.9% | Far more stores and restaurants |
| 3 | 358 | 11.8% | More residents with low access to stores |

Cluster 1 stands out on food insecurity. Clusters 2 and 3 differ in food environment but have almost the same food insecurity rate.

### 5. Feature Importance & Stability Analysis

**Bootstrap Resampling** (200 iterations):
- Trained Random Forest models on 200 bootstrap samples
- Tracked feature importance distributions
- Computed mean, standard deviation, and coefficient of variation (CV)

**Top features for food insecurity**:
1. **PCT_WICWOMEN16** (0.66 ± 0.01): WIC participation among women
2. **FOODINSEC_18_20** (0.17 ± 0.01): Food insecurity rate, 2018–20
3. **PCT_NSLP17** (0.04 ± 0.01): School lunch program participation
4. **PCT_SNAP17** (0.02 ± 0.01): SNAP participation rate

Only the first two are stable across resamples (CV 0.02 and 0.05). From the third feature on, CV is about 0.3 or higher.

### 6. Model Validation & Uncertainty Quantification

**Bootstrap Analysis** (200 iterations):
- Evaluated final models on bootstrap samples
- Computed confidence intervals (95% CI) for RMSE and ROC-AUC

| Metric | Mean | 95% interval |
|---|---|---|
| Food insecurity RMSE | 0.04 | 0.02–0.20 |
| Diabetes RMSE | 0.87 | 0.80–0.95 |
| Obesity ROC-AUC | 0.9996 | 0.997–1.000 |

---

## Results

| Task | Nested CV | 20% validation split | How to read it |
|---|---|---|---|
| Diabetes prevalence | RMSE 1.02 ± 0.06, MAE 0.78 | RMSE 1.05, MAE 0.81, **R² 0.62** | The meaningful result |
| Food insecurity | RMSE 0.06 ± 0.07, MAE 0.005 | RMSE 0.19, MAE 0.02, R² 0.994 | Inflated: mostly identifies the state |
| Obesity hotspot | ROC-AUC 0.9995, PR-AUC 0.997 | 503 of 503 correct | Inflated: features include past obesity |

RMSE and MAE are in percentage points.

### Why two of the scores are too good

**Food insecurity.** The target is a state-level estimate repeated for every county in the state, and the top features are largely state-level program figures too. Random folds put counties from the same state in both training and validation, so the model mostly learns which state a county is in. The R² of 0.994 does not show that county-level food insecurity can be predicted. A fair test would group the folds by state.

**Obesity hotspots.** The label is a threshold on the 2022 obesity rate, and the features include the county's 2017 obesity rate. Obesity rates change slowly, so this is closer to a lookup than a prediction. A fair test would drop earlier obesity measures or predict the change.

**Diabetes** is the result to judge the project by. Its top features are the 2015 diabetes rate (59.8% of importance), SNAP benefits per capita (3.3%) and the 2017 adult obesity rate (2.6%), so much of the signal is the earlier diabetes rate.

---

## Output

**Predictions File**: `predictions.csv`

Contains:
- **FIPS**: County FIPS code (identifier)
- **y_pred_foodinsec2123**: Predicted food insecurity percentage (2021–2023)
- **y_pred_diabetes19**: Predicted diabetes prevalence percentage (2019)
- **p_hat_obesityhot**: Predicted probability of obesity hotspot (0–1)

---

## Files

- **`Machine_Learning_Final_Project.ipynb`**: Complete analysis notebook (Jupyter/Colab format)
- **`predictions.csv`**: Test set predictions (623 counties × 4 columns)
- **`README.md`**: This file

---

## Takeaways

1. **Check what a high score is made of.** Two of the three tasks scored near-perfectly because of how the targets and features were built, not because the problem was solved.
2. **Split by the level the target varies at.** A state-level target needs folds grouped by state.
3. **Feature importance is not causation.** Assistance-program participation is the strongest predictor of food insecurity here, but this analysis cannot say whether those programs raise or lower it.

---

## Technical Stack

- **Language**: Python 3.x
- **ML Framework**: scikit-learn (pipelines, cross-validation, models)
- **Data Analysis**: pandas, NumPy, SciPy
- **Visualization**: Matplotlib, Seaborn
- **Dimensionality Reduction**: PCA from scikit-learn
- **Clustering**: KMeans from scikit-learn
- **Metrics**: ROC-AUC, precision-recall curves, confusion matrices, calibration curves

---

## Course Information

**Course**: IE 593 – Machine Learning (Fall 2025)  
**Institution**: West Virginia University (WVU)

---

## Authors

Akshay Patel, Mahfuza Maisha Mouri and Juan Marino

---
