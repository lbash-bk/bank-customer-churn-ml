# Bank Customer Churn Prediction

An end-to-end machine learning project that predicts whether a bank customer is likely to leave the bank (churn). The project covers data preparation, exploratory analysis, model development, evaluation, decision-threshold optimization, and deployment through an interactive Streamlit application.

> **Project status:** Deployed application; documentation and explainability are being finalized.

## Live application

- **Streamlit app:** https://bank-customer-churn-ml-4me7maexmc7zo24vsasqlw.streamlit.app/#bank-customer-churn-prediction
- **GitHub repository:** https://github.com/lbash-bk/bank-customer-churn-ml.git

## Business problem

Customer churn is an important business problem for banks. Losing existing customers can affect revenue, customer lifetime value, and long-term relationships. A churn prediction model can help identify customers who may be at risk so that a bank can investigate and consider appropriate retention strategies.

The objective of this project is to build a binary classification model that estimates the likelihood of a customer leaving the bank.

## Project objectives

- Prepare and explore customer data for machine learning.
- Identify patterns associated with customer churn.
- Train and compare classification models.
- Evaluate performance with metrics that account for class imbalance.
- Tune the Random Forest model and its classification threshold.
- Deploy the fitted preprocessing-and-model pipeline in a Streamlit application.
- Explain individual predictions using SHAP.

## Dataset

The project uses a bank customer churn dataset containing customer demographic and account-related information.

**Dataset source:** ## The dataset used in this project is the Bank Customer Churn Prediction dataset, sourced from Kaggle. Source: https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data

The dataset contains 10,000 customer records and information about customer demographics, account characteristics, and churn status.

The modelling features used by the application are:

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Customer's country/region category |
| Gender | Customer gender category |
| Age | Customer age |
| Tenure | Number of years with the bank |
| Balance | Customer account balance |
| NumOfProducts | Number of bank products held |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Customer estimated salary |

**Target:** `Exited` (1 = churned, 0 = stayed), subject to the target encoding used in the training notebook.

## Workflow

1. **Data preparation:** inspect the dataset, handle data quality issues, prepare features and target.
2. **Exploratory data analysis:** examine churn distribution and relationships between customer attributes and churn.
3. **Preprocessing:** encode categorical variables and prepare numerical/categorical features through a fitted preprocessing pipeline.
4. **Model development:** establish a baseline and train Logistic Regression, Decision Tree, and Random Forest classifiers.
5. **Evaluation:** compare accuracy, precision, recall, F1-score, ROC-AUC, and the confusion matrix.
6. **Model improvement:** use cross-validation, hyperparameter tuning, and decision-threshold selection.
7. **Deployment:** save the complete fitted pipeline and decision threshold, then load them in Streamlit.
8. **Explainability:** use SHAP to explain the contribution of features to an individual prediction.

## Model development and results

### Initial model comparison

The initial experiment produced the following results:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.7965 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.7135 | 0.3872 | 0.7002 | 0.4987 | 0.7772 |
| Decision Tree | 0.7840 | 0.4696 | 0.4742 | 0.4719 | 0.6687 |
| Random Forest | 0.8590 | 0.7660 | 0.4423 | 0.5607 | 0.8532 |

The baseline accuracy is relatively high because the target classes are imbalanced. However, it fails to identify churn cases, which demonstrates why accuracy alone is not sufficient for this problem.

### Random Forest tuning

The selected tuned Random Forest configuration was:

```python
{
    "n_estimators": 200,
    "min_samples_split": 20,
    "min_samples_leaf": 2,
    "max_features": "log2",
    "max_depth": 20,
    "class_weight": "balanced"
}
```

Best cross-validation F1-score during hyperparameter search: **0.6202**.

### Final tuned model evaluation

| Metric | Result |
|---|---:|
| Accuracy | 0.8360 |
| Precision | 0.5864 |
| Recall | 0.6585 |
| F1-score | 0.6204 |
| ROC-AUC | 0.8621 |

The tuned model improves the balance between precision and recall compared with the initial Random Forest. Recall is particularly important in this use case because failing to identify a customer who later churns may mean missing an opportunity to investigate or offer retention support.

The model still produces false positives, so predictions should be treated as risk indicators rather than certain outcomes.

### Decision-threshold optimization

Rather than relying only on the default 0.50 threshold, the project evaluated alternative thresholds to find a more suitable precision-recall balance.

The application loads the saved threshold from `models/decision_threshold.joblib` and uses it to convert the predicted churn probability into a class label.

**Important:** The threshold is part of the model decision policy. The probability and the final predicted class are related but are not the same thing.

## Feature importance

Permutation importance from the model analysis identified the following influential features:

| Feature | Permutation importance |
|---|---:|
| Age | 0.134041 |
| NumOfProducts | 0.117782 |
| Geography | 0.053990 |
| Balance | 0.050897 |
| IsActiveMember | 0.033174 |
| EstimatedSalary | 0.008679 |
| Tenure | 0.005686 |
| Gender | 0.004516 |
| HasCrCard | 0.002458 |
| CreditScore | 0.001977 |

These values describe how much model performance changes when a feature is shuffled. They indicate predictive usefulness in this model, not causation or proof that a feature causes churn.

## Application

The Streamlit application allows a user to:

- Enter customer demographic and account information.
- Generate a churn probability using the saved machine learning pipeline.
- View the predicted churn/stay classification using the optimized threshold.
- Review the submitted customer information.
- View an individual SHAP explanation when the explainability dependency and model structure are supported.

## Repository structure

The repository should follow a structure similar to:

```text
bank-customer-churn/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── churn_pipeline.joblib
│   └── decision_threshold.joblib
│   └── models/preprocessor.joblib
|
├── notebooks/
│   └── notebooks/01_data_understanding.ipynb
│   └── notebooks/02_data_preprocessing.ipynb
└── images/
    ├── app_home.png
    └── prediction_result.png
```

Adjust the notebook and image filenames to match the actual files in the repository.

## Run locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd bank-customer-churn
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Ensure the two model artifacts are present in the `models/` directory.

## Limitations and responsible use

- Model performance depends on the dataset and its representativeness.
- A predicted churn probability is an estimate, not a guarantee of future behaviour.
- The classification threshold reflects a chosen trade-off between false positives and false negatives.
- Feature importance and SHAP explanations describe model behaviour; they do not establish causality.
- The project is an educational portfolio demonstration and is not validated for real banking decisions.
- Before any real-world use, the model would require additional validation, monitoring, fairness assessment, privacy review, and business approval.

## Future improvements

- Further evaluate probability calibration.
- Monitor model performance on new data.
- Assess performance across relevant customer groups.
- Add a batch prediction workflow.
- Improve explainability and model monitoring.
- Evaluate the model on independent, more recent data.

## Tools and technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- SHAP

## Author

Bashir Lawan Isyaku

Software Engineering graduate interested in data analytics, data engineering, Python development, and machine learning engineering.

- LinkedIn: https://www.linkedin.com/in/bashir-lawan-isyaku-231a3b282/
- GitHub: https://github.com/lbash-bk/bank-customer-churn-ml.git
