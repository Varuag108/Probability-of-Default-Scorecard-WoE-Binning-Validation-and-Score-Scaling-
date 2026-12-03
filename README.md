# Credit Risk Scorecard

A credit scorecard built in Python to predict serious delinquency (90+ days past due) within 2 years.

## Data
- 150,000 borrowers, 6.68% default rate
- Source: https://www.kaggle.com/c/GiveMeSomeCredit
- The data file is not included in this repository.

## What I did
1. Cleaned the data: filled missing income with the median and capped extreme values.
2. Split the data 70/30, stratified on the default flag.
3. Grouped variables into buckets and calculated Weight of Evidence (WoE) and Information Value (IV) on the training set only, to avoid leakage into the test set.
4. Fitted a logistic regression on the WoE variables.
5. Converted predicted probabilities into scores (base 600, 20 points to double the odds).
6. Compared the scorecard with gradient boosting, with and without monotonic constraints.

## Results (test set)
| Model | AUC | Gini | KS |
|---|---|---|---|
| Scorecard (logistic + WoE) | 0.848 | 0.696 | 0.540 |
| Gradient boosting | 0.866 | 0.732 | 0.574 |
| Gradient boosting, monotonic | 0.864 | 0.729 | 0.571 |

## Limitations
- The data has no dates, so there is no out-of-time test.
- One random split, and no tuning of the gradient boosting settings.
- A learning project on a public dataset, not a production model.

## Tools
Python, pandas, scikit-learn, matplotlib
