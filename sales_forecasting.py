# -*- coding: utf-8 -*-
# sales_forecasting.ipynb
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb

# Cell 3: Upload files (if not in Colab yet)
from google.colab import files
uploaded = files.upload()
# Upload train.csv, test.csv, features.csv, sales.csv

# Cell 3: Upload files (if not in Colab yet)
from google.colab import files
uploaded = files.upload()
# Upload train.csv, test.csv, features.csv, sales.csv

# Cell 4: Load datasets
train = pd.read_csv('train.csv', parse_dates=['Date'])
test = pd.read_csv('test.csv', parse_dates=['Date'])
features = pd.read_csv('features.csv', parse_dates=['Date'])
stores = pd.read_csv('stores.csv')  # optional extra file

print("Train shape:", train.shape)
print("Test shape:", test.shape)

data = train.merge(stores, on="Store", how="left")
data = data.merge(features, on=["Store", "Date"], how="left")

# Convert Date to datetime
data["Date"] = pd.to_datetime(data["Date"])

data = data.sort_values(["Store", "Dept", "Date"])

# Lag features
data["lag_1"] = data.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1)
data["rolling_mean_3"] = data.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1).rolling(3).mean()

# Date features
data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month
data["Week"] = data["Date"].dt.isocalendar().week.astype(int)

# Fill missing values
data = data.fillna(0)

target = "Weekly_Sales"
ignore_cols = ["Date", "Weekly_Sales"]
X = data.drop(columns=ignore_cols)
y = data[target]

# One-hot encode the 'Type' column
X = pd.get_dummies(X, columns=['Type'], drop_first=True)

split_idx = int(len(data) * 0.7)  # 70% train, 30% test
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

params = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "seed": 42
}

model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, test_data],
    num_boost_round=200,
    callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=50)]
)

y_pred = model.predict(X_test, num_iteration=model.best_iteration)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"✅ RMSE: {rmse:.2f}")
print(f"✅ MAE: {mae:.2f}")

forecast = X_test.copy()
forecast["Predicted_Sales"] = y_pred
print(forecast.head())

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(12,5))
data.groupby("Date")["Weekly_Sales"].sum().plot()
plt.title("Total Weekly Sales Over Time")
plt.show()

plt.figure(figsize=(10,5))
plt.plot(y_test.values[:100], label="Actual", marker='o')
plt.plot(y_pred[:100], label="Predicted", marker='x')
plt.legend()
plt.title("Predicted vs Actual Sales (Sample)")
plt.show()