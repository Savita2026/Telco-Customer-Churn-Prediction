# Telco Customer Churn Prediction

## Problem Statement

Customer churn is a critical issue in the telecom industry where customers switch from one service provider to another. The objective of this project is to build and evaluate multiple machine learning classification models to predict whether a telecom customer will churn (leave the company) or not, based on their usage patterns, demographics, and account information. Identifying customers who are likely to churn helps the company take proactive retention measures and reduce revenue loss.

## Dataset Description

The dataset used is the **Telco Customer Churn** dataset sourced from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). It contains **7,043 customer records** with **21 features** including:

- **Demographics:** gender, SeniorCitizen, Partner, Dependents
- **Account Info:** tenure (months with company), Contract type, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges
- **Services:** PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
- **Target Variable:** Churn (Yes/No) — indicates whether the customer left the company

The dataset has a class imbalance with approximately **26.5% churn rate**. Data preprocessing steps included handling missing values in TotalCharges, removing duplicates, standardizing service values, and label encoding categorical features.

## Models Used

Six classification models were trained and evaluated on the dataset using an 80-20 train-test split with stratified sampling. The following evaluation metrics were computed for each model:

### Model Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7999 | 0.8405 | 0.6438 | 0.5508 | 0.5937 | 0.4644 |
| Decision Tree | 0.7551 | 0.7482 | 0.5389 | 0.5374 | 0.5382 | 0.3716 |
| kNN | 0.7473 | 0.7534 | 0.5243 | 0.5187 | 0.5215 | 0.3499 |
| Naive Bayes | 0.7424 | 0.8187 | 0.5104 | 0.7193 | 0.5971 | 0.4289 |
| Random Forest (Ensemble) | 0.7906 | 0.8235 | 0.6330 | 0.5027 | 0.5604 | 0.4302 |
| XGBoost (Ensemble) | 0.7814 | 0.8196 | 0.6058 | 0.5053 | 0.5510 | 0.4110 |

### Model Performance Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Achieves the highest accuracy (0.7999) and AUC (0.8405) among all models. It provides a good balance between precision and recall. Being a linear model, it works well here because many features have a roughly linear relationship with churn. Best overall performer for this dataset. |
| Decision Tree | Shows moderate performance across all metrics. The accuracy (0.7551) and AUC (0.7482) are the lowest among all models, indicating overfitting tendencies even with max_depth=10. The equal precision and recall values suggest the model is not biased toward either class, but the overall discriminative ability is limited. |
| kNN | Performs slightly below Decision Tree in accuracy (0.7473). The lower precision (0.5243) means it generates more false positives. KNN is sensitive to the curse of dimensionality and since the dataset has many categorical features that were label encoded, the distance metric may not capture feature relationships optimally. |
| Naive Bayes | Has the lowest accuracy (0.7424) but achieves the highest recall (0.7193) among all models, meaning it identifies the most actual churners. However, precision is low (0.5104), leading to more false alarms. This trade-off makes it useful when the cost of missing a churner is higher than the cost of false positives. Also has a strong AUC (0.8187). |
| Random Forest (Ensemble) | Second best accuracy (0.7906) and good AUC (0.8235). As an ensemble of decision trees, it reduces overfitting compared to a single Decision Tree. Has the second highest precision (0.6330) but recall is lower (0.5027), meaning it misses some churners but is more confident about the ones it flags. Works well as a robust baseline model. |
| XGBoost (Ensemble) | Performs comparably to Random Forest with accuracy of 0.7814 and AUC of 0.8196. XGBoost uses gradient boosting which builds trees sequentially to correct errors. Performance is slightly lower than Random Forest here, possibly because hyperparameter tuning was not extensively done. With proper tuning, XGBoost typically performs better on structured/tabular data. |

## Project Structure

```
project-folder-ml/
├── app.py                              # Streamlit web application
├── model/
│   └── pipeline.py                     # ML pipeline (preprocessing + training + evaluation)
├── Dataset/
│   └── Telco_customer_churn.csv        # Raw dataset
├── pyproject.toml
├── requirements.txt
└── README.md
```

## How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Streamlit App
```bash
streamlit run app.py
```

### Run the Pipeline (CLI)
```bash
python model/pipeline.py
```

## Requirements

- Python 3.12+
- streamlit
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- xgboost
- plotly
