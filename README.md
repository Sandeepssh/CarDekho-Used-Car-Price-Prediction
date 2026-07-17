# 🚗 CarDekho — Used Car Price Prediction

> Predicting used car selling prices using Machine Learning on the CarDekho dataset.

---

## 📌 Project Overview

Accurately estimating the value of a used car is crucial for both buyers and sellers. This project builds and compares multiple machine learning regression models to predict the **selling price** of used cars based on features like vehicle age, mileage, engine capacity, brand, and more.

The project follows a complete end-to-end ML pipeline:
- Data loading & inspection
- Data cleaning & quality fixes
- Exploratory Data Analysis (EDA)
- Feature encoding & preprocessing
- Model training with hyperparameter tuning
- Model evaluation & comparison
- Model serialization

---

## 📂 Repository Structure

```
CarDekho-Used-Car-Price-Prediction/
│
├── Data/
│   └── cardekho_dataset.csv
│
├── Models/
│   ├── lr.pkl
│   ├── hyp_sgd.pkl
│   ├── randomForest.pkl
│   └── xgb_tune.pkl
│
├── Notebooks/
│   └── Used-Car-Price-Prediction-Clean.ipynb
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

- **Source**: [CarDekho](https://www.cardekho.com/)
- **Raw entries**: 15,411 rows, 14 columns
- **After cleaning**: 15,244 rows
- **Target variable**: `selling_price` (in INR)

| Feature | Description |
|---|---|
| `vehicle_age` | Years since manufactured |
| `km_driven` | Total kilometers driven |
| `fuel_type` | Petrol / Diesel / CNG / LPG / Electric |
| `transmission_type` | Manual / Automatic |
| `seller_type` | Individual / Dealer / Trustmark Dealer |
| `mileage` | Fuel efficiency (km/l) |
| `engine` | Engine capacity (CC) |
| `max_power` | Max power output (bhp) |
| `seats` | Number of seats |
| `brand` & `model` | Manufacturer and model name |

---

## 🧹 Data Cleaning

- Dropped the `Unnamed: 0` index column and `car_name` (not predictive)
- Fixed **2 rows** with invalid `seats = 0` — replaced with median (5.0)
- Dropped **167 duplicate rows** *before* train-test split to prevent data leakage
- Applied **One-Hot Encoding** on all categorical features using `pd.get_dummies(drop_first=True)`
- Final feature matrix: **163 columns** after encoding

---

## 🔍 Exploratory Data Analysis

- Price distribution histogram — highly right-skewed (most cars under 20L INR, outliers up to 3.95 Cr)
- Scatter plot: `vehicle_age` vs `selling_price` — clear negative correlation
- Correlation heatmap — `max_power` and `engine` most positively correlated with price
- `km_driven` shows moderate negative correlation with price

---

## 🤖 Models & Results

All models trained on 80% data (12,195 samples), evaluated on 20% hold-out test set (3,049 samples).

| Model | Train R2 | Test R2 | MAE (INR) | RMSE (INR) |
|---|---|---|---|---|
| Linear Regression | — | 0.803 | 1,69,042 | 3,45,879 |
| SGD Regressor (base) | — | 0.330 | — | — |
| SGD Regressor (tuned) | — | 0.800 | 1,69,605 | 3,48,404 |
| Random Forest (tuned) | 0.943 | **0.920** | **99,093** | **2,20,658** |
| XGBoost (tuned) | 0.918 | 0.908 | 1,09,613 | 2,37,021 |


> **🏆 Best Model: Random Forest Regressor**
>
> | Metric | Score |
> |---|---|
> | Test R2 | **0.920** |
> | 5-Fold Cross-Validation R2 | **0.846 ± 0.111** |
> | MAE | **Rs. 99,093** |
> | RMSE | **Rs. 2,20,658** |
>
> The hold-out Test R² of 0.920 indicates strong performance on the random test split. The 5-Fold CV R² of 0.846 ± 0.111 reveals some variability across folds — one fold scored notably lower (0.636), likely due to an uneven distribution of high-value luxury cars across splits. This suggests the model's performance may vary depending on the composition of the data it is evaluated on, and future work could benefit from stratified splitting on price ranges or outlier treatment.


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
```
Best: n_estimators=700, criterion=friedman_mse, max_depth=None, max_features=log2,
      min_samples_split=7, min_samples_leaf=1
```

### XGBoost — RandomizedSearchCV (100 iterations, 5-fold CV)
```
Best: n_estimators=400, max_depth=5, learning_rate=0.06, subsample=0.6,
      reg_alpha=3, reg_lambda=20, gamma=0, colsample_bytree=0.8,
      colsample_bynode=0.5, colsample_bylevel=0.6
```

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
