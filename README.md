# Customer Churn Prediction

**Predicting which telecom customers are about to leave, and why.** This project explores a customer dataset, compares six classification models, tunes the best one, and identifies the factors most tied to churn.

## Results

Six models were compared on the same data (`model_comparison_results.csv`):

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Gradient Boosting | 0.808 | **0.844** |
| Logistic Regression | 0.800 | 0.840 |
| Random Forest | 0.796 | 0.825 |
| SVM | 0.800 | 0.791 |
| K-Nearest Neighbors | 0.749 | 0.770 |
| Decision Tree | 0.774 | 0.764 |

The saved model (`churn_model.pkl`) scores **0.842 ROC-AUC** and **0.658 average precision** on its evaluation set (`evaluation_results.json`). At the chosen decision threshold of 0.45, it catches about **75% of customers who churn** (recall 0.75) with **55% precision** when it flags a customer.

Gradient Boosting had the highest ROC-AUC, while Logistic Regression was nearly as strong and easier to interpret.

## What drives churn

The model's top features, by importance:

1. **Contract type.** Month-to-month contracts churn the most.
2. **Tenure.** Newer customers are more likely to leave.
3. **Total charges**
4. **Monthly charges**
5. **Online security**

Feature importance shows how strongly the model relies on each factor. It doesn't establish cause and effect.

## Approach

1. **Explore.** Clean the data and examine how churn varies across customer attributes.
2. **Train.** Fit six models, including Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN, and Decision Tree.
3. **Tune and select.** Tune the strongest candidate and choose a decision threshold that balances missed churners against false alarms.
4. **Explain.** Rank features by importance to turn the model into business insight.

## Repository contents

| File | Purpose |
|---|---|
| `data_exploration.ipynb` | Data cleaning and exploratory analysis |
| `model_training.ipynb` | Trains and compares the models |
| `model_evaluation.ipynb` | Evaluates the tuned model |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Raw dataset (Telco customer churn) |
| `processed_churn_data.csv` | Cleaned, model-ready data |
| `churn_model.pkl`, `scaler.pkl`, `label_encoders.pkl`, `feature_names.pkl` | Saved model and preprocessing artifacts |
| `model_comparison_results.csv`, `evaluation_results.json` | Metrics referenced above |

## Running it

```bash
pip install pandas scikit-learn jupyter
jupyter notebook
```

Run the notebooks in order: exploration, then training, then evaluation.

## Tech stack

Python, pandas, scikit-learn, Jupyter

## Author

Pranav Kumarsubha · [LinkedIn](https://linkedin.com/in/pranav-kumarsubha) · [GitHub](https://github.com/pranavks12345)
