# 📊 Telecom Customer Churn Analytics

An end-to-end **Data Analytics and Machine Learning** project that analyzes customer behavior and predicts telecom customer churn using the **IBM Telco Customer Churn Dataset**.

The project covers the complete analytics workflow—from data preprocessing and exploratory data analysis (EDA) to model building, evaluation, and deployment through an interactive **Streamlit dashboard**.

---

## 🚀 Features

- 📈 Exploratory Data Analysis (EDA)
- 🧹 Data Cleaning & Preprocessing
- 🔄 Missing Value Handling
- 🔢 One-Hot Encoding for Categorical Features
- 🤖 Multiple Machine Learning Models
  - Logistic Regression
  - Decision Tree
  - Random Forest
- 📊 Model Performance Comparison
- 🎯 Customer Churn Prediction
- 📉 Churn Probability Score
- 📥 Download Prediction as CSV
- 🌐 Interactive Streamlit Web Application

---

## 📂 Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains customer demographic information, account details, subscribed services, billing information, and churn status.

Target Variable:

- **Churn**
  - Yes
  - No

---

## 🛠️ Tech Stack

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

---

## 📊 Exploratory Data Analysis

The project performs comprehensive EDA, including:

- Customer Churn Distribution
- Contract Type Analysis
- Internet Service Analysis
- Monthly Charges Distribution
- Customer Tenure Analysis
- Correlation Analysis
- Feature Importance Visualization

---

## 🤖 Machine Learning Models

Three supervised learning models were trained and evaluated.

| Model | Accuracy | ROC-AUC |
|--------|---------:|---------:|
| Logistic Regression | **80.41%** | **84.24%** |
| Decision Tree | 73.88% | 66.64% |
| Random Forest | 79.13% | 82.76% |

### ✅ Best Performing Model

**Logistic Regression**

- Accuracy: **80.41%**
- ROC-AUC: **84.24%**

---

## 📈 Model Evaluation

The models were evaluated using:

- Accuracy
- ROC-AUC Score
- Classification Report
- Confusion Matrix

---

## 🖥️ Streamlit Dashboard

The dashboard allows users to:

- Enter customer details
- Predict churn probability
- View customer risk level
- View important customer information
- Download prediction results as CSV

---

## 📁 Project Structure

```text
Customer-Churn-Prediction
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── data
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── model
│   ├── churn_model.pkl
│   ├── features.pkl
│   └── feature_importance.png
│
└── notebooks
    └── EDA.ipynb
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/siddarth2103/Customer-Churn-Prediction.git
```

Go to the project folder

```bash
cd Customer-Churn-Prediction
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

### Windows

```bash
venv\Scripts\activate
```

### macOS/Linux

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train.py
```

---

## ▶️ Run the Streamlit Application

```bash
streamlit run app.py
```

---

## 📊 Future Improvements

- Hyperparameter Tuning
- SHAP Explainability
- Cross Validation
- Feature Engineering
- Model Deployment on Cloud
- Real-time Prediction API

---

## 📚 Skills Demonstrated

- Data Cleaning
- Exploratory Data Analysis
- Data Visualization
- Feature Engineering
- Machine Learning
- Model Evaluation
- Classification
- Predictive Analytics
- Streamlit Dashboard Development
- Python Programming

---

## 👨‍💻 Author

**Siddarth Syal**

GitHub: https://github.com/siddarth2103

---

---

---

# 📸 Project Screenshots

<p align="center">
  <img src="images/img1.png" width="900"/>
</p>

<p align="center">
  <img src="images/img2.png" width="900"/>
</p>

<p align="center">
  <img src="images/img3.png" width="900"/>
</p>

<p align="center">
  <img src="images/img4.png" width="900"/>
</p>

---

⭐ If you found this project useful, consider giving it a star!
## ⭐ If you found this project useful, consider giving it a star!