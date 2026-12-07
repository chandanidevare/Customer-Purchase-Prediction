# 🛒 Customer Purchase Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on predicting whether a customer is likely to purchase a product based on their **Age** and **Estimated Salary**.

Using the Social Network Ads dataset, I performed Exploratory Data Analysis (EDA), trained multiple Machine Learning classification algorithms, compared their performance, and applied Hyperparameter Tuning to improve the selected model.

The final model is integrated into an interactive Streamlit web application.

## 🎯 Project Objectives

- Analyze customer demographics and purchasing behavior.
- Identify patterns between age, estimated salary, and purchase decisions.
- Build and compare multiple Machine Learning classification models.
- Select the best-performing model using evaluation metrics.
- Develop an interactive application for customer purchase prediction.

## 📂 Dataset Information

- **Dataset:** Social Network Ads
- **Source:** Kaggle
- **Total Records:** 400
- **Total Columns:** 5

### Features

| Column | Description |
|---|---|
| User ID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| EstimatedSalary | Estimated annual salary |
| Purchased | Purchase decision (0 = No, 1 = Yes) |

For the initial model, Age and EstimatedSalary were selected as input features. User ID was excluded because it is an identifier.

## 🔍 Exploratory Data Analysis (EDA)

The following analysis was performed:

- Dataset overview and statistical summary
- Missing value and duplicate record analysis
- Age and salary distributions
- Age vs. purchase behavior
- Salary vs. purchase behavior
- Gender-wise purchase distribution
- Correlation heatmap

### Key Findings

- Age has a stronger correlation with purchase decisions than Estimated Salary.
- Age vs Purchased correlation: **0.6225**
- Estimated Salary vs Purchased correlation: **0.3621**

## ⚙️ Machine Learning Algorithms

The following classification algorithms were implemented:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest

## 📊 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 83.75% | 86.36% | 65.52% | 74.51% |
| KNN | 90.00% | 86.21% | 86.21% | 86.21% |
| SVM | 82.50% | 85.71% | 62.07% | 72.00% |
| Decision Tree | 86.25% | 76.47% | 89.66% | 82.54% |
| Random Forest | 90.00% | 83.87% | 89.66% | 86.67% |

### 🏆 Final Model: Random Forest

Random Forest was selected based on its F1-score and overall performance.

Hyperparameter tuning was performed using GridSearchCV with 5-fold cross-validation.

**Best Parameters:**
- `n_estimators`: 50
- `max_depth`: 5
- `min_samples_split`: 10
- `min_samples_leaf`: 1

**Best Cross-Validation F1-Score:** 88.84%

**Final Test Accuracy:** 90%

**Final Test F1-Score:** 86.67%

## 💻 Streamlit Web Application

An interactive Streamlit application was developed to allow users to enter customer details and predict purchase behavior.

### Application Features

- Customer age and estimated salary inputs
- Purchase prediction
- Purchase and non-purchase probability display
- Interactive probability visualization
- Prediction history
- Prediction summary
- Download prediction history as CSV
- Clear prediction history

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook
- VS Code

## 📁 Project Structure

```text
Customer_Purchase_Prediction/
│
├── dataset/
│   └── Social_Network_Ads.csv
│
├── models/
│   └── best_customer_purchase_model.pkl
│
├── notebooks/
│   └── Customer_Purchase_Prediction.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 How to Run the Project Locally

**1. Clone the repository**

```bash
git clone  https://github.com/chandanidevare/Customer-Purchase-Prediction.git
```

**2. Navigate to the project folder**

```bash
cd Customer_Purchase_Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## 📌 Learning Outcomes

Through this project, I gained practical experience in:

- Data cleaning and preprocessing
- Exploratory Data Analysis
- Data visualization
- Classification algorithms
- Model evaluation and comparison
- Cross-validation
- Hyperparameter tuning using GridSearchCV
- Model serialization using Joblib
- Building interactive applications using Streamlit


## 📊 Model Performance Visualizations

### 1. Machine Learning Model Accuracy Comparison

![Model Accuracy Comparison](visuals/model_comparison.png)

### 2. Accuracy vs F1-Score Comparison

![Accuracy vs F1-Score](visuals/model_accuracy_f1_comparison.png)


## 👩‍💻 Author

**Chandani Devare**

BCA Graduate | Aspiring Data Analyst / Machine Learning Enthusiast

- GitHub: https://github.com/chandanidevare
- LinkedIn: https://linkedin.com/in/chandani-devare-6a4854312

## 🚀 Live Demo

Try the Customer Purchase Prediction application:

[Open Streamlit App](https://customer-purchase-prediction-azanvm2us5r6ccfy5rhqqj.streamlit.app/)
---

⭐ If you find this project interesting, feel free to explore the repository!
