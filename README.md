# Disease Prediction from Medical Data

## Overview
This project implements machine learning models to predict diseases based on patient medical data. The current implementation focuses on Diabetes prediction using the Pima Indians Diabetes dataset with multiple classification algorithms.

## Features
- **Dataset**: Pima Indians Diabetes Dataset (768 samples)
- **Algorithms**: Logistic Regression, SVM, Random Forest, XGBoost
- **Features Used**: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- **Target**: Outcome (0 = No Diabetes, 1 = Diabetes)

## Project Structure
```
disease_predict/
├── dataset/
│   └── diabetes.csv
├── models/
│   ├── logistic_regression.pkl
│   ├── svm.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── scaler.pkl
├── plots/
│   ├── correlation_heatmap.png
│   ├── feature_distributions.png
│   ├── boxplots_by_diagnosis.png
│   ├── confusion_matrices.png
│   └── model_comparison.png
├── src/
│   ├── data_preprocessing.py
│   ├── train_models.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### Data Preprocessing and Exploration
```bash
python src/data_preprocessing.py
```

### Train Models
```bash
python src/train_models.py
```

### Make Predictions
```bash
python src/predict.py
```

## Model Performance
The project evaluates and compares all four models using:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

### Results on Test Set (154 samples):
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8081 |
| SVM | 0.7078 | 0.5849 | 0.5741 | 0.5794 | 0.7800 |
| Random Forest | 0.7403 | 0.6667 | 0.5185 | 0.5833 | 0.8193 |
| XGBoost | 0.7468 | 0.6415 | 0.6296 | 0.6355 | 0.8237 |

**Best Performing Model**: XGBoost (74.68% accuracy, 0.8237 ROC-AUC)

## Dataset Information
- **Source**: UCI Machine Learning Repository
- **File**: diabetes.csv
- **Total Samples**: 768
- **Training Set**: 614 samples (80%)
- **Test Set**: 154 samples (20%)
- **Features**: 8 medical indicators
- **Target**: Binary classification (Diabetes diagnosis)
- **Class Distribution**: No Diabetes (500), Diabetes (268)

### Feature Importance (Random Forest):
1. Glucose: 33.93%
2. BMI: 17.14%
3. Age: 12.80%
4. DiabetesPedigreeFunction: 10.60%
5. Pregnancies: 7.10%
6. Insulin: 6.46%
7. BloodPressure: 6.16%
8. SkinThickness: 5.81%

## Data Preprocessing
- Replaced zeros in medical measurements with median values (Glucose: 5, BloodPressure: 35, SkinThickness: 227, Insulin: 374, BMI: 11)
- Clipped extreme outliers using IQR method
- Applied StandardScaler for feature normalization
- Stratified train-test split (80-20)
