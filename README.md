# churn-prediction-sklearn
Data analyst portfolio: ML churn prediction (scikit-learn), PySpark sales analytics, and an agentic AI SQL analyst. Python, SQL, Spark, DuckDB.  Shorter:
# Customer Churn Prediction

Predict which streaming-service customers are likely to cancel, explain why, and estimate the value of a retention campaign.

> All data is synthetic practice data created for learning.

## Business problem
The retention team can only phone a limited number of customers. Which customers should they call, and what is the campaign worth?

## Data
- `data/churn_customers_raw.csv`: 8,080 rows with duplicates, missing charges and inconsistent contract labels
- `data/churn_customers_clean.csv`: 8,000 customers after cleaning (29.0% churn)

## Method
1. **Clean:** remove duplicates, fix labels, fill missing monthly charges.
2. **Explore:** churn rate by contract, plan, tenure and support tickets, with a chi-square test.
3. **Model:** compare logistic regression, random forest and gradient boosting with 5-fold cross-validation on the training set only.
4. **Evaluate:** score the test set once, using ROC-AUC, precision, recall and lift.
5. **Explain and act:** permutation importance, a ranked call list, and an impact estimate with stated assumptions.

## Results
| Measure | Value |
|---|---|
| Cross-validated ROC-AUC (logistic / forest / boosting) | 0.795 / 0.785 / 0.769 |
| Test ROC-AUC (logistic regression) | 0.799 |
| Top 20% of risk scores | hold 44% of all churners (2.2x lift) |
| Churn: month-to-month vs two-year contract | 40.7% vs 10.3% |
| Churn: 0 vs 4+ support tickets | 21.5% vs 51.9% |

Estimated net benefit of calling the top 20% (assuming 25% of reached churners are saved and Rs.150 per call): about Rs.3.0 lakh.

## Run it
```
pip install pandas numpy scikit-learn scipy matplotlib jupyter
jupyter notebook Churn_Project_2026.ipynb
```

## Limitations
- Synthetic data, so results won't match a real company.
- The impact estimate depends on an assumed 25% save rate.
- Drivers are associations, not proven causes. A real campaign needs an A/B test and monthly model monitoring.
