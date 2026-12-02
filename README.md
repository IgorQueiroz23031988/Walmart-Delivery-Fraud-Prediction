![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Status](https://img.shields.io/badge/Project-Completed-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

# 🚚 Walmart Delivery Fraud Risk Prediction

![Walmart Delivery Fraud Prediction](images/Walmart-Delivery-Fraud-Prediction.jpg)

## 📌 Project Overview

This project evaluates whether Machine Learning algorithms can identify and predict fraud-related risk patterns in Walmart delivery operations, building upon a previously developed **Fraud Risk Score Framewor**k.

The previous project used Exploratory Data Analysis (EDA), Hypothesis Testing, and a statistical risk scoring methodology to identify and prioritise operational and financial risk.

This follow-up project investigates whether Machine Learning can provide additional predictive capabilities by learning relationships and interactions between multiple features.

### 🔍 Final Solution Includes:
- Comprehensive Machine Learning report 
- Executive PowerPoint presentation
- Feature engineering and synthetic target creation
- Two Machine Learning modelling approaches
- Target leakage analysis
- Model evaluation and comparative analysis
- Final recommendations and future directions

---

## 💼 Business Problem

Walmart delivery operations have experienced missing items in orders marked as completed, resulting in customer dissatisfaction, operational issues, and financial losses.

The previous project addressed this problem by developing a **Fraud Risk Score Framework**, using statistical indicators and predefined weighting procedures to identify and prioritise higher-risk operational segments.

However, the framework evaluates individual risk indicators through a structured scoring methodology and may not fully capture complex relationships and interactions between multiple variables.

### 🎯 Why Machine Learning?

While the Fraud Risk Score Framework provides a transparent and interpretable approach to risk prioritisation, Machine Learning offers a complementary approach.

Machine Learning algorithms can learn relationships and interactions between multiple features, potentially identifying patterns that a predefined statistical scoring framework may not capture.

### 🎯 Project Objective:

Evaluate whether the available delivery data can support Machine Learning-based prediction of fraud-related risk patterns.

The project focuses on:

- Creating a suitable order-level dataset and engineered features.
- Developing a synthetic target based on the existing risk criteria.
- Evaluating different Machine Learning algorithms.
- Investigating target leakage and its impact on model performance.
- Comparing the predictive capability of Machine Learning with the existing Fraud Risk Score Framework.

---

## 🧩 Project Structure

The project follows a structured Machine Learning workflow:

1.Business Understanding
2.Data Understanding
3.Solution Strategy
4.Feature Engineering
5.Synthetic Target Creation
6.Exploratory Data Analysis
7.ML Model A — Target Reproduction
8.Target Leakage Analysis
9.ML Model B — Predictive Assessment
10.Feature Selection and Model Evaluation
11.Comparative Analysis
12.Final Recommendations

---

## 📊 Data Sources

The dataset consists of the following tables:

| Table          | Description                          |
|----------------|--------------------------------------|
| Orders         | Delivery transaction records         |
| Missing Items  | Reported missing products            |
| Drivers        | Driver information                   |
| Customers      | Customer characteristics             |
| Products       | Product attributes                   |

### 📊 Data Understanding

The project uses the delivery dataset and previously developed risk information, combining order, product, customer, driver, and missing-item information.

The data was consolidated into an **order-level dataset**, ensuring one record per order for the Machine Learning experiments.

The preparation process included:

- Data integration and merging.
- Data cleaning and consistency checks.
- Feature engineering and categorical transformations.
- Integration of Fraud Risk Score and Risk Level information.

---

## 🔬 Methodology

### 📈 Exploratory Data Analysis (EDA)

The project builds upon the EDA conducted in the previous Fraud Risk Framework project.

Additional analysis was performed to understand the modelling dataset and synthetic target through:

- Univariate analysis
- Bivariate analysis
- Multivariate analysis
- Categorical feature association and correlation analysis

The findings supported feature understanding, model preparation, and feature selection.

---

## ⚙️ Feature Engineering

New attributes were created from the original dataset to support Machine Learning, including:

- Delivery time features (period, month, day of week).
- Customer and driver age groups.
- Driver identification attributes.
- Trip volume categories.
- Product price categories.
- Product macro-categories.
- Fraud Risk Score and Risk Level information.

### 🎯 Synthetic Target Creation

Since the original dataset did not contain confirmed fraud labels, a synthetic target variable (fraud_flag) was created using the existing risk criteria.

An order was assigned:

- Fraud Flag = 1: when both missing-item rate and revenue-loss rate exceeded their respective 90th-percentile thresholds.
- Fraud Flag = 0: otherwise.

The resulting target distribution was:

| Target Class | Distribution |
|------------|-------------|
| 0 | 93.46% |
| 1 | 6.54%  |

**Important:** The synthetic target is a proxy label based on predefined criteria. It does not represent confirmed fraudulent transactions. Therefore, the models evaluate the ability to reproduce or predict this synthetic classification, not verified fraud.

---

## 🤖 Machine Learning Models

Two modelling approaches were developed to evaluate different aspects of the available data.

**Model A — Target Reproduction**

The first experiment evaluated how accurately Machine Learning algorithms could reproduce the synthetic target using the available feature set.

The models achieved near-perfect performance.

However, feature importance analysis revealed that several highly influential features were directly related to the criteria used to construct the target.

This exposed **target leakage**, meaning that the high performance did not demonstrate reliable fraud prediction.

**Conclusion:** Model A served as a diagnostic baseline to understand target reproducibility and identify leakage.

**Model B — Predictive Assessment**

The second experiment removed target-related and leakage-prone features to evaluate the predictive capability of the remaining feature set.

Different algorithms were evaluated using cross-validation and performance metrics.

The results showed substantially lower predictive performance compared with Model A.

Random Forest provided the best overall balance, while SVM achieved the highest Recall but generated more false positives.

**Conclusion:** Model B provided a more realistic assessment of predictive capability, but its results were not sufficient to support reliable operational fraud prediction.

### 📊 Model Comparison

| Approach                       | Main Purpose                     | Outcome                                             |
|--------------------------------|----------------------------------|-----------------------------------------------------|
| Fraud Risk Score Framework     | Statistical risk prioritisation  | Most actionable approach currently                  |
| ML Model A                     | Synthetic target reproduction    | Near-perfect results affected by target leakage     |
| ML Model B                     | Predictive capability assessment | Moderate discrimination and limited precision       |

### 🔍 Key Findings

- Model A achieved near-perfect performance but was affected by target leakage.
- Removing leakage-prone features significantly reduced model performance.
- Random Forest provided the best overall balance in Model B.
- The available data did not demonstrate sufficient predictive capability for reliable fraud prediction.
- The Fraud Risk Score Framework remains the most actionable approach for operational risk prioritisation.

---

## 💡 Final Recommendations

The **Fraud Risk Score Framework** remains the most practical solution for identifying and prioritising relatively high-risk operational segments using the available data.

Machine Learning provided valuable insights into the limitations of the dataset and the challenges of predicting the synthetic target.

However, the current models should not be considered validated fraud detection solutions.

---

## 🚀 Future Improvements

Possible extensions include:

- Obtain confirmed fraud labels for supervised learning.
- Incorporate more detailed product-level information.
- Improve delivery and operational data granularity.
- Evaluate additional predictive features and modelling techniques.
- Validate model performance against real operational outcomes.
- Assess business value, false-positive rates, and investigation workload.

---

## 📦 Project Deliverables

### 📄 Technical Report  
Comprehensive PDF document covering the full Machine Learning workflow, methodology, experiments, results, and conclusions.

### 📊 Executive Presentation  
PowerPoint presentation summarising the business context, project evolution, feature engineering, synthetic target, model experiments, and final recommendations.

### 💻 Jupyter Notebook
Complete Python implementation of data preparation, feature engineering, EDA, synthetic target creation, Model A, Model B, and model evaluation.

---

## 🛠️ Tools Used

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Boruta
- Matplotlib
- Seaborn
- Jupyter Notebook
- Git / GitHub

---

## 👤 Author

**Igor Queiroz**

---

# Project Structure

## 📁 Project Structure

```bash
Walmart-Delivery-Fraud-Prediction/
│
├── README.md
├── LICENSE
│
├── datasets/
│   ├── df_customers_4.csv
│   ├── df_drivers_4.csv
│   ├── df_final_risk_summary.csv
│   └── df_merge_ord_miss_prod.csv
│
├── documents/
│
├── images/
│   └── Walmart-Delivery-Fraud-Prediction.jpg
│
├── notebooks/
│   └── Walmart_Delivery_Fraud_Prediction.ipynb
│
├── presentation/
│   └── Walmart_Delivery_Fraud_Prediction_Portfolio_Presentation.pptx
│
├── report/
│   └── Walmart_Delivery_Fraud_Prediction.pdf
│
└── scripts/
    └── Walmart_Delivery_Fraud_Prediction.py
```

---

## 🔗 Related Project: Machine Learning Detection

This project builds upon the previous **Walmart Delivery Fraud Detection — Fraud Risk Score Framework** project.

The previous project focused on Exploratory Data Analysis, Hypothesis Testing, and the development of a statistical framework to identify and prioritise operational risk.

The current project extends this work by evaluating whether Machine Learning algorithms can learn relationships and interactions between multiple features and provide useful predictive capability.

👉 [**Explore the Walmart Delivery Fraud Detection — Fraud Risk Framework**](https://github.com/IgorQueiroz23031988/Walmart-Delivery-Fraud-Detection)
