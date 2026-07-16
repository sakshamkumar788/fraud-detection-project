# Credit Card Fraud Detection

🔗 **[Try the live app here](PASTE_YOUR_STREAMLIT_LINK_HERE)** *(add this link after Part 10)*

## Problem
Detecting fraudulent transactions in a highly imbalanced dataset — fraud makes up
only ~0.17% of all transactions. This project demonstrates why standard accuracy
is misleading here, and builds models that are properly evaluated for this
real-world imbalance.

## Dataset
[Credit Card Fraud Detection — Kaggle (mlg-ulb)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
284,807 transactions, 492 labeled as fraud (0.17%).

## Approach
1. Exploratory Data Analysis — visualized class imbalance, amount distributions,
   feature correlations.
2. Baseline model (Logistic Regression) — showed high accuracy (~99.9%) but weaker
   fraud recall, proving accuracy is the wrong metric for this problem.
3. Balanced models (class_weight='balanced' Logistic Regression + Random Forest) —
   improved fraud detection performance.
4. Evaluated all models using Precision-Recall AUC and ROC-AUC instead of accuracy.
5. Deployed the best model (Random Forest) as an interactive Streamlit app.

## Results
| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Baseline Logistic Regression | 0.7428 | 0.9573 |
| Balanced Logistic Regression | 0.7639 | 0.9722 |
| Random Forest (balanced) | **0.8715** | 0.9581 |

![PR Curve Comparison](pr_curve_comparison.png)

## Key Takeaway
Random Forest was the strongest model, achieving a PR-AUC of 0.8715 compared to 0.7428
for the baseline Logistic Regression — a substantial improvement in the model's ability
to correctly identify fraudulent transactions. Interestingly, Random Forest did not have
the highest ROC-AUC (0.9581, versus 0.9722 for Balanced Logistic Regression), which
highlights why PR-AUC is the more appropriate metric here: ROC-AUC can appear inflated
on imbalanced data because it's influenced by the large number of easily-identified
normal transactions, whereas PR-AUC focuses specifically on performance on the rare
fraud class.

## Tech Stack
Python, Pandas, Scikit-Learn, Matplotlib, Seaborn, Streamlit

## How to Run
1. Download `creditcard.csv` from Kaggle and place it in a `data/` folder
2. `pip install -r requirements.txt`
3. Run `notebook.ipynb` to reproduce the analysis, or `streamlit run app.py` to try the app locally