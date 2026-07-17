# 🚗 CarDekho — Used Car Price Prediction

> Predicting used car selling prices using Machine Learning on the CarDekho dataset.

---

## 📌 Project Overview

Accurately estimating the value of a used car is crucial for both buyers and sellers. This project builds and compares multiple machine learning regression models to predict the **selling price** of used cars based on features like vehicle age, mileage, engine capacity, brand, and more.

The project follows a clean, end-to-end pipeline:
- Data cleaning & quality fixes
- Exploratory Data Analysis (EDA)
- Feature encoding & preprocessing
- Model training with hyperparameter tuning
- Model comparison & evaluation

---

## 📂 Repository Structure

```
CarDekho-Used-Car-Price-Prediction/
│
├── Data/
│   └── cardekho_dataset.csv          # Raw dataset (15,411 entries)
│
├── Models/
│   ├── linear_regression_model.pkl   # Saved Linear Regression model
│   ├── sgd_regression_model.pkl      # Saved SGD Regressor model
│   └── xgb_tune.pkl                  # Saved XGBoost model (best performer)
│
├── Notebooks/
│   └── Used-Car-Price-Prediction-Clean.ipynb  # Full cleaned & improved notebook
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

- **Source**: [CarDekho](https://www.cardekho.com/)
- **Entries**: 15,411 (15,244 after cleaning)
- **Target**: `selling_price` (in INR)

| Feature | Description |
|---|---|
| `vehicle_age` | Years since manufactured |
| `km_driven` | Total kilometers driven |
| `fuel_type` | Petrol / Diesel / CNG / LPG / Electric |
| `transmission_type` | Manual / Automatic |
| `mileage` | Fuel efficiency (km/l) |
| `engine` | Engine capacity (CC) |
| `max_power` | Max power output (bhp) |
| `seats` | Number of seats |
| `brand` & `model` | Manufacturer and model name |

---

## 🧹 Data Cleaning & Fixes

- Removed the redundant `Unnamed: 0` index column and `car_name` column
- Fixed **2 rows** with invalid `seats = 0` (replaced with median value of 5)
- Dropped **167 duplicate rows** correctly before train-test split to prevent data leakage
- Applied **One-Hot Encoding** for categorical features (`fuel_type`, `transmission_type`, `seller_type`, `brand`, `model`)

---

## 🔍 Exploratory Data Analysis

- Distribution of `selling_price` (right-skewed, long tail for luxury cars)
- Scatter plot: `vehicle_age` vs `selling_price` (negative correlation)
- Correlation heatmap of all numeric features
- Key correlations: `max_power` and `engine` are most positively correlated with price

---

## 🤖 Models & Performance

Four models were trained and compared. All scores are on the **held-out test set (20%)**.

| Model | Train R2 | Test R2 | MAE | RMSE |
|---|---|---|---|---|
| Linear Regression | — | 0.803 | 1,69,042 INR | 3,45,879 INR |
| SGD Regressor (base) | — | 0.330 | — | — |
| SGD Regressor (tuned) | — | 0.800 | — | — |
| Random Forest (tuned) | 0.943 | 0.920 | 99,093 INR | 2,20,658 INR |
| XGBoost (tuned) | 0.918 | 0.908 | — | — |

> **Best Model: Random Forest Regressor** with Test R2 = **0.920**

---

## ⚙️ Hyperparameter Tuning

### SGD Regressor — RandomizedSearchCV (100 iterations, 4-fold CV)
```python
param = {
    'learning_rate': ['constant', 'optimal', 'invscaling', 'adaptive'],
    'eta0': [1e-4, 1e-3, 1e-2, 1e-1],
    'max_iter': [1000, 5000, 10000, 15000, 20000],
    'tol': [1e-3, 1e-4, 1e-5],
}
```

### Random Forest — RandomizedSearchCV (70 iterations, 4-fold CV)
Best params: `n_estimators=700, criterion=friedman_mse, max_depth=None, max_features=log2`

### XGBoost — RandomizedSearchCV (100 iterations, 5-fold CV)
Best params: `n_estimators=400, max_depth=5, learning_rate=0.06, subsample=0.6, reg_alpha=3`

---

## 💻 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Handling | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Modeling | scikit-learn, xgboost |
| Model Saving | pickle |

---

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/Sandeepssh/CarDekho-Used-Car-Price-Prediction.git
   cd CarDekho-Used-Car-Price-Prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Open the notebook**
   ```bash
   jupyter notebook Notebooks/Used-Car-Price-Prediction-Clean.ipynb
   ```

4. **Load a saved model for inference**
   ```python
   import pickle

   with open('Models/xgb_tune.pkl', 'rb') as f:
       model = pickle.load(f)

   # prediction = model.predict(your_preprocessed_data)
   ```

---

## 👤 Author

**Sandeep Hosamani**
- GitHub: [@Sandeepssh](https://github.com/Sandeepssh)
