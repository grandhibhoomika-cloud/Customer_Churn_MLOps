# 📊 Customer Churn Prediction using Machine Learning

## 📌 Project Overview

This project predicts whether a telecom customer is likely to churn (leave the service) based on customer information such as tenure, internet service, contract type, monthly charges, etc.

The project is built using a complete Machine Learning pipeline with preprocessing, model training, prediction pipeline, logging, exception handling, and a Streamlit web application.

---

## 🚀 Features

- Data Ingestion
- Data Transformation
- Missing Value Handling
- One-Hot Encoding
- Feature Scaling
- Logistic Regression Model
- Model Serialization
- Prediction Pipeline
- Streamlit Web Application
- Custom Exception Handling
- Logging

---

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Pickle
- Git
- GitHub

---

## 📂 Project Structure

```
Customer_Churn_MLOps
│
├── artifacts
│   ├── model.pkl
│   └── preprocessor.pkl
│
├── notebooks
│
├── src
│   ├── components
│   ├── pipeline
│   ├── logger.py
│   ├── exception.py
│   └── utils.py
│
├── app.py
├── requirements.txt
├── setup.py
├── README.md
└── .gitignore
```

---

## 📈 Model Performance

Model Used:

- Logistic Regression

Accuracy:

- **82.11%**

Classification Report:

| Metric | Value |
|--------|-------|
| Accuracy | 82.11% |
| Precision | 86% |
| Recall | 90% |
| F1 Score | 88% |

---

## ▶️ Run Locally

Clone the repository

```bash
git clone <https://github.com/grandhibhoomika-cloud/Customer_Churn_MLOps>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Streamlit App

```bash
streamlit run app.py
```

---


## 🔮 Future Improvements

- Random Forest
- XGBoost
- Hyperparameter Tuning
- MLflow
- Docker
- AWS Deployment
- CI/CD using GitHub Actions

---

## 👨‍💻 Author

**Bhoomika Grandhi**

Aspiring AI/ML Engineer
