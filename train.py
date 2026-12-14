import os
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

# load the monthly car sales data
df = pd.read_csv("data/monthly-car-sales.csv")
df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)
print("rows:", len(df), "| from", df["Month"].min().date(), "to", df["Month"].max().date())

# lag features: sales from the last 6 months, most recent first
# so lag_1 = 1 month ago ... lag_6 = 6 months ago, the same order the form sends them in
n_lags = 6
for i in range(1, n_lags + 1):
    df[f"lag_{i}"] = df["Sales"].shift(i)
df = df.dropna().reset_index(drop=True)

feature_cols = [f"lag_{i + 1}" for i in range(n_lags)]
X = df[feature_cols].values
y = df["Sales"].values

# hold out the last 12 months to check the model before training on everything
test_size = 12
X_train, X_test = X[:-test_size], X[-test_size:]
y_train, y_test = y[:-test_size], y[-test_size:]

params = dict(n_estimators=300, learning_rate=0.05, max_depth=3,
              subsample=0.8, colsample_bytree=0.8, random_state=42)

model = XGBRegressor(**params)
model.fit(X_train, y_train)
pred = model.predict(X_test)

# compare against a naive guess (next month = last month)
naive = X_test[:, 0]
print("test months:", df["Month"].iloc[-test_size].date(), "to", df["Month"].iloc[-1].date())
print("xgboost mae:", round(mean_absolute_error(y_test, pred)))
print("naive mae (last month):", round(mean_absolute_error(y_test, naive)))

# retrain on all the data for the final model
final_model = XGBRegressor(**params)
final_model.fit(X, y)

# save in json format (safer than pickle across environments)
os.makedirs("model", exist_ok=True)
final_model.get_booster().save_model("model/model.json")
print("saved model/model.json")

# quick check: predict jan 1969 from jul-dec 1968 (most recent first)
last_six = df["Sales"].values[-6:][::-1]
print("last 6 months:", last_six.tolist())
print("forecast for next month:", round(float(final_model.predict(last_six.reshape(1, -1))[0])))
