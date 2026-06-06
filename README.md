# Used Car Price Prediction 🚗

A machine learning project designed to predict the market value of used cars based on historical data from CarDekho.

## 📌 Project Overview
Buying or selling a used car requires an accurate estimation of its value. This project leverages data-driven insights to predict car prices using features like vehicle age, engine capacity, mileage, and brand reputation. Two regression models were implemented and compared: **Multiple Linear Regression** and **Stochastic Gradient Descent (SGD) Regressor**.

## 📊 Dataset Description
The model is trained on a dataset containing 15,411 entries with the following features:
- **vehicle_age**: Years since the car was manufactured.
- **km_driven**: Total distance covered by the car.
- **fuel_type**: Petrol, Diesel, CNG, LPG, or Electric.
- **transmission_type**: Manual or Automatic.
- **mileage**: Fuel efficiency (km/l).
- **engine**: Engine capacity (CC).
- **max_power**: Maximum power output (bhp).
- **seats**: Number of passenger seats.
- **brand & model**: Manufacturer and specific car version.

## 🛠️ Data Preprocessing & EDA
- **Cleaning**: Removed irrelevant index columns and car names to focus on predictive features.
- **Visualization**: Analyzed price distributions and feature correlations using Matplotlib and Seaborn.
- **Encoding**: Converted categorical variables into numerical format using One-Hot Encoding.
- **Scaling**: Applied `StandardScaler` to ensure feature uniformity for the SGD algorithm.

## 🤖 Models & Performance
We evaluated two different regression approaches to find the most accurate predictor.

| Model | R² Score |
| :--- | :--- |
| **Linear Regression** | 0.7315 |
| **SGD Regressor** | **0.7590** |

The **SGD Regressor** outperformed the standard Linear Regression, demonstrating better convergence and predictive accuracy on this dataset.

## 💻 Tech Stack
- **Languages**: Python
- **Libraries**: 
  - `pandas`, `numpy` (Data Handling)
  - `scikit-learn` (Modeling & Preprocessing)
  - `matplotlib`, `seaborn` (Visualization)
- **Deployment Tools**: `pickle` (Model Serialization)

## 🚀 How to Use
1. **Clone the repository**:
   ```bash
   git clone https://github.com/Sandeepssh/CarDekho-Used-Car-Price-Prediction.git
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Notebook**: Open `Used-Car-Price-Prediction.ipynb` to view the full analysis and model training pipeline.
4. **Model Inference**: Load the `.pkl` files to make predictions on new data.

---
**Author**: Sandeep Hosamani
