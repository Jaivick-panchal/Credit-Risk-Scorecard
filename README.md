# Credit Risk Scorecard 💳

A Machine Learning model that predicts loan defaults — helping banks 
and fintech companies like CRED decide who to lend money to.

## Business Problem
6.68% of borrowers default on loans. Banks need to identify 
high-risk applicants BEFORE giving them credit — saving crores 
in bad loans.

## Dataset
- Source: Kaggle — Give Me Some Credit (2011)
- 150,000 loan applicants
- 10 financial features per applicant

## Tools Used
- Python, Pandas — data cleaning & analysis
- Scikit-learn — Random Forest model
- Seaborn, Matplotlib — visualizations

## Data Cleaning
- Filled 29,731 missing MonthlyIncome values with median
- Filled 3,924 missing NumberOfDependents values with median

## Model Results
| Metric | Paid Back | Defaulted |
|---|---|---|
| Precision | 0.94 | 0.57 |
| Recall | 0.99 | 0.19 |
| F1-Score | 0.97 | 0.28 |
| Accuracy | 94% | — |

## Top Risk Factors
| Factor | Importance |
|---|---|
| Credit Utilization | 19.3% |
| Debt Ratio | 18.0% |
| Monthly Income | 14.6% |
| Age | 12.8% |
| Times 90 Days Late | 9.4% |

## Key Insights
- High credit card utilization is the strongest default predictor
- Middle-aged borrowers (40-50) default most frequently
- Low income + high debt ratio = highest risk combination
- Previous late payments strongly predict future defaults

