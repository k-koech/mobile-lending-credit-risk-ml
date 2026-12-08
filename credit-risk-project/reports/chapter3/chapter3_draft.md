# Chapter Three: Methodology

## 3.1 Introduction

This chapter explains the methodological approach used in the study, including the data sources, data preparation steps, feature engineering, model development process, validation strategy, and evaluation metrics. The study is designed as a reproducible machine-learning experiment for credit-risk prediction in mobile lending.

The project uses two distinct datasets and keeps them separate throughout the analysis:

1. A kaggle Kenya mobile-lending dataset used for the Kenya-oriented prototype experiment.
2. The UCI Default of Credit Card Clients dataset used as a public benchmark experiment.

These datasets are not merged because they represent different populations and different variable definitions.

## 3.2 Research Design

The study follows a quantitative, experimental, and comparative design. It does not attempt to build a causal econometric model or a field survey. Instead, it evaluates how well different machine-learning algorithms can predict loan default from structured tabular data.

The research is grounded in a pragmatic data-science approach: the emphasis is on reproducible prediction, leakage-safe evaluation, and model comparison rather than on testing a narrow statistical hypothesis.

## 3.3 Research Setting and Data Sources

### 3.3.1 Kaggle Kenya Mobile-Lending Dataset

The primary Kenya-oriented dataset is fully kaggle. It was created to support thesis development, model prototyping, and demonstration of the credit-risk workflow when real borrower records are not available.

The kaggle schema contains borrower demographics, loan attributes, and mobile-money transaction variables, including:

- borrower age,
- county,
- employment status,
- monthly income,
- income volatility,
- mobile-money transaction count,
- wallet balance,
- active digital loan count,
- previous loan history,
- late payments,
- previous default,
- loan amount,
- loan tenure,
- interest rate,
- loan-to-income ratio,
- days since last mobile-money transaction,
- binary default outcome.

For the final large-data experiment, the kaggle source file was expanded to 10,000,000 rows. The enlarged file is used only as a controlled modelling benchmark and must not be interpreted as real Kenyan borrower data.

### 3.3.2 UCI Default of Credit Card Clients Dataset

The UCI Default of Credit Card Clients dataset is used as a separate public benchmark. It provides a real-world credit-default classification problem that can be compared with the Kenya-oriented prototype experiment, but it remains analytically separate from the kaggle dataset.

## 3.4 Variables and Feature Construction

The dependent variable in both experiments is binary default:

- `default = 1` indicates that the borrower defaulted.
- `default = 0` indicates non-default.

The kaggle dataset includes categorical and numerical predictors. In addition to the raw fields, the study engineers a small set of derived features that are available at scoring time and therefore do not create leakage:

- `net_mobile_flow_30d_kes` = mobile-money inflow minus mobile-money outflow.
- `mobile_activity_per_day` = mobile-money transaction count divided by time since the last transaction plus one.
- `loan_pressure_index` = loan amount divided by monthly income plus one.
- `wallet_buffer_ratio` = wallet balance divided by loan amount plus one.

These derived variables are intended to capture transactional activity, liquidity, and borrowing pressure more directly than the raw variables alone.

## 3.5 Data Preparation

Before modelling, the datasets undergo a consistent set of preparation steps:

1. Schema validation to confirm that all required columns are present.
2. Type normalization for numeric and categorical fields.
3. Duplicate and missing identifier checks.
4. Feature engineering for leakage-safe derived variables.
5. Memory-friendly dtype optimization for large tables.

For the kaggle dataset, the engineered features are created before splitting so that the same transformation logic is available to both the training and test partitions. The transformations only use information that would be available at scoring time.

## 3.6 Train-Test Strategy

The final modelling experiment uses a stratified 80/20 train-test split. Stratification is important because the default outcome is imbalanced.

The split is performed once, and the test set is never used for fitting, resampling, or hyperparameter tuning. This preserves an untouched evaluation sample for the final performance comparison.

Within the training split, the workflow is:

1. preprocessing,
2. optional imbalance handling,
3. cross-validation-based tuning,
4. final refit,
5. evaluation on the untouched test set.

For large-data mode, the tuning stage uses a stratified sample of the training split to keep the experiment computationally manageable. The final refit then uses the full training split.

## 3.7 Preprocessing and Leakage Control

Preprocessing is embedded inside the modelling pipeline rather than being applied to the full dataset before splitting. This prevents test-set information from leaking into the training process.

The preprocessing pipeline includes:

- median imputation for numeric variables,
- most-frequent imputation for categorical variables,
- standard scaling for numeric predictors,
- one-hot encoding for categorical predictors.

The pipeline is fit only on training data. The fitted preprocessing steps are then applied to the holdout test set during evaluation.

## 3.8 Class Imbalance Handling

The default outcome is imbalanced, so the study uses imbalance-aware methods.

In the small-data path, SMOTE is applied only inside the training pipeline. This ensures that kaggle samples are generated only from the training folds and never from the test set.

In the large-data path, the study uses class weighting and model-specific imbalance handling instead of applying SMOTE to the full 10 million-row training split. This choice is more practical at scale and avoids the memory pressure that would come from oversampling a very large dataset.

## 3.9 Model Specification

The study validates and compares four algorithms:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. Artificial Neural Network

These models were selected because they cover a useful range of interpretability and nonlinear modelling capability.

### 3.9.1 Logistic Regression

Logistic Regression provides a baseline linear classifier and remains useful for interpretation because its coefficients can be converted into directional risk signals.

### 3.9.2 Random Forest

Random Forest is a tree ensemble that can model nonlinear relationships and interactions while remaining more interpretable than many black-box methods.

### 3.9.3 XGBoost

XGBoost is used because gradient-boosted trees often perform well on tabular credit-risk data and can capture complex interactions efficiently.

### 3.9.4 Artificial Neural Network

The Artificial Neural Network provides a flexible nonlinear benchmark and helps test whether a multilayer model can outperform the other approaches on this problem.

## 3.10 Hyperparameter Tuning

Hyperparameter tuning is performed using stratified cross-validation on the training data only. The tuning objective is ROC-AUC because the study is concerned with ranking and discrimination under class imbalance.

The final large-data run uses a smaller tuning sample than the full training split so that the experiment remains practical on a single machine. This is a controlled compute decision, not a change to the holdout evaluation design.

## 3.11 Evaluation Metrics

The following evaluation metrics are reported for each model:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

The study also generates ROC curves for visual comparison. These metrics are suitable because they capture both overall classification quality and the trade-off between identifying default cases and avoiding false alarms.

## 3.12 Explainability Strategy

Model interpretability is assessed using the following methods:

- Logistic Regression coefficients,
- Random Forest feature importance,
- XGBoost feature importance,
- permutation importance for the neural network.

The feature-importance outputs are used to identify the variables that most strongly influence default predictions across model families.

## 3.13 Reproducibility

The experiment is reproducible because it uses:

- a fixed random seed,
- deterministic train-test splitting,
- saved model artefacts,
- generated tables and figures,
- reusable code in `src/`.

The codebase is designed so that the core results are generated automatically rather than typed manually.

## 3.14 Summary

This chapter described the methodology used for the study. The project uses a reproducible, leakage-aware machine-learning workflow with stratified splitting, controlled imbalance handling, cross-validation tuning, and multiple model families. The next chapter presents the descriptive analysis, model performance results, and explainability outputs.
