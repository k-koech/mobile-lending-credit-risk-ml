# Chapter Four: Results and Discussion

## 4.1 Introduction

This chapter presents the study results and discusses how they relate to the research objectives. The chapter has two main parts. First, the descriptive analysis addresses Objective 1 by examining borrower characteristics, loan attributes, and transaction patterns associated with default. Second, the modelling results evaluate the four required classifiers: Logistic Regression, Random Forest, XGBoost, and Artificial Neural Network.

Important note: the Kenya mobile-lending dataset used in this project is kaggle. It is suitable for methodological validation and thesis development, but it must not be interpreted as evidence about actual Kenyan borrowers or lenders.

## 4.2 Dataset Overview

The descriptive outputs currently stored in the repository were generated from a smaller prototype sample derived from the kaggle Kenya-oriented feature schema. That prototype sample contains 30,000 observations and 20 variables, including borrower demographics, mobile-money activity, loan characteristics, and the binary default target. The overall default rate is 15.59%, confirming that the prediction task is moderately imbalanced.

For the final large-data modelling run, the same kaggle schema was expanded to 10,000,000 rows and split into an 80% training set and a 20% untouched test set. That larger file was used for the training experiment reported later in this chapter.

The main outputs for this chapter are stored in:

- `results/tables/kaggle_overall_default_rate.csv`
- `results/tables/kaggle_default_by_employment_status.csv`
- `results/tables/kaggle_default_by_county.csv`
- `results/tables/kaggle_default_by_previous_default.csv`
- `results/tables/kaggle_default_by_num_active_digital_loans.csv`
- `results/tables/kaggle_default_by_late_payments_12m.csv`
- `results/tables/kaggle_numeric_summary_by_default.csv`
- `results/tables/kaggle_correlation_with_default.csv`
- `results/tables/kaggle_model_comparison_results.csv`
- `results/tables/kaggle_feature_importance.csv`

Supporting visualisations are stored in `results/figures/`.

## 4.3 Descriptive Analysis for Objective 1

### 4.3.1 Overall Default Rate

The default rate is 15.59% in the prototype kaggle dataset. This confirms the need for imbalance-aware modelling strategies and performance metrics that go beyond accuracy alone.

### 4.3.2 Default by Employment Status

Employment status is associated with noticeably different default rates:

- Casual: 21.98%
- Unemployed: 21.28%
- Self-Employed: 13.98%
- Employed: 12.12%

The pattern suggests that less stable income categories are associated with higher default risk in the kaggle data. This is consistent with the intuition that repayment capacity is more fragile when income is irregular or uncertain.

### 4.3.3 Default by County

County-level default rates vary moderately across the dataset. The highest rates among the observed county groups include:

- Nakuru: 16.77%
- Kisii: 16.09%
- Uasin Gishu: 15.99%
- Nairobi: 15.72%

The differences are not extreme, but they still indicate geographical variation in the kaggle sample. In this study, county acts as a proxy for location-specific differences in economic activity and financial behaviour.

### 4.3.4 Default by Previous Default

Borrowers with a previous default record show a much higher default rate:

- Previous default = 0: 11.54%
- Previous default = 1: 34.87%

This is one of the strongest descriptive signals in the dataset. It indicates that past repayment behaviour is highly informative for future default risk.

### 4.3.5 Default by Number of Active Digital Loans

The number of active digital loans shows a strong monotonic relationship with default:

- 0 active loans: 8.75%
- 1 active loan: 13.05%
- 2 active loans: 19.03%
- 3 active loans: 25.21%
- 4 active loans: 31.14%
- 5 active loans: 46.08%
- 6 active loans: 46.25%
- 7 active loans: 47.06%

This pattern suggests that growing loan burden is associated with higher default probability. It also supports the inclusion of debt pressure measures in the modelling stage.

### 4.3.6 Default by Late Payments

Late payments over the previous 12 months are also strongly associated with default:

- 0 late payments: 9.13%
- 1 late payment: 13.70%
- 2 late payments: 19.43%
- 3 late payments: 24.75%
- 4 late payments: 33.58%
- 5 late payments: 42.56%
- 6 late payments: 53.92%

This is another strong risk signal and one of the most interpretable indicators of repayment stress.

### 4.3.7 Numerical Relationship with Default

The summary statistics show that the default group differs from the non-default group in several important ways:

- Monthly income is lower for defaulters.
- Income volatility is higher for defaulters.
- Loan amount is slightly higher for defaulters.
- Loan-to-income ratio is higher for defaulters.
- Wallet balance is lower for defaulters.
- Mobile-money transaction count is slightly lower for defaulters.

The class-level means indicate that defaulters are more financially pressured and less buffered by liquid balances.

### 4.3.8 Correlation with Default

The strongest observed correlations with the binary default outcome are:

- income_volatility_index: 0.1365
- loan_to_income_ratio: 0.1198
- monthly_income_kes: -0.0937
- wallet_balance_avg_kes: -0.0661
- mobile_money_txn_count_30d: -0.0601
- loan_amount_kes: 0.0307
- age: -0.0005

The direction of these relationships suggests that unstable income, high relative borrowing burden, and weaker liquidity are associated with greater default risk in the kaggle dataset.

## 4.4 Model Development and Performance

The four required models were trained and evaluated using a leakage-aware pipeline with:

- stratified train/test splitting,
- preprocessing inside the training pipeline,
- class-weighted training in large-data mode,
- ROC-AUC-based hyperparameter tuning,
- evaluation on an untouched test set.

The observed holdout results from the final large-data run are summarised below.

### 4.4.1 Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7060 | 0.2893 | 0.6098 | 0.3924 | 0.7228 |
| Random Forest | 0.7931 | 0.4033 | 0.6853 | 0.5078 | 0.8337 |
| XGBoost | 0.7053 | 0.2914 | 0.6238 | 0.3973 | 0.7308 |
| Artificial Neural Network | 0.8521 | 0.6150 | 0.1343 | 0.2205 | 0.7600 |

Random Forest produced the strongest overall ROC-AUC and F1-score in the final run. Logistic Regression and XGBoost delivered similar recall and ROC-AUC values, while the Artificial Neural Network achieved the highest accuracy and precision but a much lower recall. That makes the neural network less suitable when the priority is to capture as many risky borrowers as possible.

### 4.4.2 Confusion Matrix Interpretation

The confusion matrices confirm the trade-off between identifying default cases and avoiding false positives.

| Model | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 1,222,050 | 466,528 | 121,505 | 189,917 |
| Random Forest | 1,372,744 | 315,834 | 97,991 | 213,431 |
| XGBoost | 1,216,263 | 472,315 | 117,163 | 194,259 |
| Artificial Neural Network | 1,662,391 | 26,187 | 269,597 | 41,825 |

Random Forest provides the best balance between true positives and false positives in this run. Logistic Regression and XGBoost detect more default cases than the neural network, but they also produce more false alarms. The neural network is conservative in positive predictions, which explains its high accuracy but weak recall.

### 4.4.3 ROC Curves

The ROC curves show that Random Forest provides the best overall discrimination between default and non-default cases. Logistic Regression, XGBoost, and the Artificial Neural Network all produce usable discrimination, but none surpasses Random Forest on ROC-AUC in the final run.

## 4.5 Feature Importance and Model Explainability

The feature-importance outputs show that repayment history and debt pressure dominate the prediction task.

Across models, the most important predictors include:

- previous_default
- late_payments_12m
- num_active_digital_loans
- income_volatility_index
- loan_to_income_ratio
- loan_pressure_index
- interest_rate_pct
- employment_status

The logistic regression coefficients show that previous default, late payments, income volatility, and unemployment are strongly associated with higher predicted risk. By contrast, stronger employment stability and better liquidity indicators are associated with lower predicted risk in the fitted model.

This result is consistent with the descriptive findings and indicates that the models are capturing a coherent risk structure rather than arbitrary patterns.

## 4.6 Discussion of Findings

The results support Objective 1 by showing that loan default is associated with borrower stability, past repayment behaviour, loan burden, and transaction regularity. The strongest descriptive patterns are the links between default and:

- prior default history,
- late payments,
- number of active digital loans,
- higher loan-to-income ratio,
- lower income and wallet balance,
- higher income volatility.

For Objective 2, all four requested machine-learning models were implemented and evaluated successfully. For Objective 3, the explainability outputs point to a small set of recurring predictors that repeatedly dominate across model families. For Objective 4, the models were compared using Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrices.

In practical terms, the best model depends on the lender’s objective:

- Random Forest is strongest on overall discrimination and F1-score.
- Logistic Regression and XGBoost provide stronger recall than the neural network.
- The Artificial Neural Network produces the highest accuracy, but it misses too many defaults to be the preferred model if risk capture is the priority.

## 4.7 Chapter Summary

This chapter showed that the kaggle mobile-lending dataset contains meaningful and interpretable default patterns. The evidence suggests that repayment history, loan burden, and transaction behaviour are the most important predictors of default risk. The model comparison also confirmed that the four required algorithms were implemented correctly and that the evaluation metrics were generated as required.

The next chapter presents the conclusion, recommendations, limitations, and directions for further work.
