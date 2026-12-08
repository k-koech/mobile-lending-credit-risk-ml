# Chapter Five: Conclusion and Recommendations

## 5.1 Introduction

This chapter summarises the findings of the study, states the conclusions drawn from the results, and presents recommendations for future work. The chapter is based on the same kaggle Kenya mobile-lending schema used throughout the project, together with the model evaluation outputs generated in the final experiment.

Important note: the kaggle dataset used in this project is intended only for research prototyping, model development, and thesis demonstration. It must not be interpreted as empirical evidence about actual Kenyan borrowers.

## 5.2 Summary of Findings

The study set out to meet four specific objectives:

1. Analyse borrower characteristics, loan attributes, and transaction patterns associated with loan default.
2. Develop machine-learning models for predicting loan default.
3. Identify and evaluate the most significant factors influencing loan default.
4. Validate and compare Logistic Regression, Random Forest, XGBoost, and Artificial Neural Network models.

The results show that the kaggle dataset contains clear and consistent default patterns. Borrowers with previous defaults, higher late-payment counts, more active digital loans, higher income volatility, and higher loan-to-income ratios are more likely to default. Borrowers with lower income and lower wallet balances also show higher risk.

The descriptive analysis for Objective 1 was especially strong. The default rate was higher among Casual and Unemployed borrowers than among Employed borrowers. Default probability also rose sharply as the number of active digital loans increased and as late payments accumulated.

The modelling results show that all four required algorithms were successfully trained and evaluated. Random Forest achieved the strongest overall ROC-AUC and accuracy, while Logistic Regression and the Artificial Neural Network produced better recall. XGBoost was competitive but underperformed on recall in this run.

## 5.3 Conclusions

### 5.3.1 Conclusion on Objective 1

The kaggle mobile-lending data suggests that loan default is associated with borrower stability, repayment history, borrowing pressure, and transaction behaviour. In particular, previous default status, late payments, active loan burden, and income volatility are important risk indicators.

### 5.3.2 Conclusion on Objective 2

The project successfully developed the required machine-learning models:
- Logistic Regression
- Random Forest
- XGBoost
- Artificial Neural Network

The models were implemented in a leakage-aware pipeline with stratified splitting, preprocessing, and SMOTE inside the training flow only.

### 5.3.3 Conclusion on Objective 3

The most influential predictors were consistent across the fitted models. The strongest recurring drivers were:
- previous_default
- late_payments_12m
- num_active_digital_loans
- income_volatility_index
- loan_to_income_ratio
- loan_pressure_index
- interest_rate_pct
- employment_status

These predictors are useful because they align with sensible credit-risk intuition and are also interpretable enough to support practical decision-making.

### 5.3.4 Conclusion on Objective 4

The four models were successfully compared using Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrices. The comparison shows that no single model dominates every metric. Random Forest performed best on ROC-AUC and precision, while Logistic Regression and the Neural Network offered a stronger balance of recall and F1-score.

## 5.4 Practical Implications

The findings suggest that mobile-lending platforms can improve credit-risk decisions by giving attention to repayment history, loan pressure, and transactional behaviour rather than relying only on one or two borrower attributes.

The results also show that model choice should depend on business priority:
- If the lender wants stronger ranking and fewer false positives, Random Forest is attractive.
- If the lender wants better recall of risky borrowers, Logistic Regression or the Neural Network may be preferable.
- If interpretability is a priority, Logistic Regression offers the clearest explanation of the main risk drivers.

## 5.5 Limitations

This study has several limitations.

First, the Kenya-oriented mobile-lending dataset is kaggle. It is useful for prototyping and thesis development, but it does not represent actual lender records or actual Kenyan borrower behaviour.

Second, the large-data experiment was made computationally practical through stratified sampling for tuning and final fitting. This keeps the workflow manageable, but it is not the same as training every model on all 10 million rows in memory.

Third, the project focuses on classification performance rather than calibration, threshold optimisation, or fairness audits. Those would be useful in a live credit-decision environment.

Fourth, the benchmark UCI dataset is kept separate from the kaggle Kenya-oriented experiment. This separation is correct methodologically, but it means the two datasets should not be merged or interpreted as one population.

## 5.6 Recommendations

Based on the results, the following recommendations are made:

1. Use repayment history, loan pressure, and transaction patterns as key risk signals in the credit-risk workflow.
2. Keep leakage-safe training practices, especially train/test splitting before SMOTE and preprocessing.
3. Use interpretable models such as Logistic Regression when explainability matters, and ensemble models such as Random Forest when discriminative performance is the priority.
4. Apply threshold tuning and probability calibration before using the model in a real lending decision workflow.
5. Validate any future real-world deployment with lender-specific data, because kaggle results should not be used to justify operational decisions on actual borrowers.

## 5.7 Future Work

Future research should extend this project in several directions:

- test the workflow on proprietary lender data if it becomes available,
- evaluate calibration and threshold selection,
- add fairness and bias checks,
- compare the kaggle Kenya-oriented experiment with the separate UCI benchmark experiment in a controlled reporting structure,
- explore additional explainability methods such as SHAP,
- investigate incremental or streaming training methods for larger production-scale datasets.

## 5.8 Final Remarks

This study demonstrates that machine learning can be used to build a coherent credit-risk modelling workflow for mobile lending research. The project meets the stated objectives at the prototype and thesis level, and it now has the core outputs required for presentation: descriptive analysis, model comparison, confusion matrices, ROC curves, and explainability results.

For operational deployment in a real lending environment, however, further validation, calibration, governance, and data protection work would still be necessary.
