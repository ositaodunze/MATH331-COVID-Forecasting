# ---------- forecast_models.py ----------

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"
FIG_DIR = "figures"
STATE = "Maryland"  # Change to another state if needed

# --- Load data ---
df = pd.read_csv(f"{DATA_DIR}/{STATE}_dataset.csv", parse_dates=["Date"])
df = df.set_index("Date")
y = df["WeeklyCases"].fillna(0)

# -------------------- FIGURE 1: Weekly case trend --------------------
plt.figure(figsize=(10,6))
plt.plot(df.index, df["WeeklyCases"], color="royalblue", linewidth=2)
plt.title(f"{STATE}: Weekly COVID-19 Cases", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Weekly Cases")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/{STATE}_weekly_cases.png", dpi=300)
plt.close()

# --- Auto ARIMA ---
print("🔍 Running auto-ARIMA to find best parameters...")
auto_model = auto_arima(y, seasonal=True, m=52, stepwise=True, suppress_warnings=True)
print(auto_model.summary())

# --- Fit SARIMA model ---
model = SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,1,52))
sarima_fit = model.fit(disp=False)

# --- Forecast next 12 weeks ---
steps = 12
forecast = sarima_fit.get_forecast(steps=steps)
pred_mean = forecast.predicted_mean
ci = forecast.conf_int()

future_dates = pd.date_range(df.index[-1] + pd.Timedelta(weeks=1), periods=steps, freq="W")

# -------------------- FIGURE 2: SARIMA Forecast --------------------
plt.figure(figsize=(10,6))
plt.plot(df.index, df["WeeklyCases"], label="Observed", color="blue")
plt.plot(future_dates, pred_mean, label="Forecast", color="red")
plt.fill_between(future_dates, ci.iloc[:, 0], ci.iloc[:, 1], color="pink", alpha=0.3)
plt.title(f"{STATE}: SARIMA Forecast (Next {steps} Weeks)")
plt.xlabel("Date")
plt.ylabel("Weekly Cases")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/{STATE}_sarima.png", dpi=300)
plt.close()

# --- Evaluate Model ---
train = y[:-steps]
test = y[-steps:]

model_eval = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,52)).fit(disp=False)
pred_test = model_eval.forecast(steps=len(test))

rmse = np.sqrt(mean_squared_error(test, pred_test))
mae = mean_absolute_error(test, pred_test)
mape = np.mean(np.abs((test - pred_test) / test)) * 100

print(f"✅ Evaluation Results for {STATE}:")
print(f"RMSE = {rmse:.2f}")
print(f"MAE  = {mae:.2f}")
print(f"MAPE = {mape:.2f}%")

print(f"\n✅ Figures saved in '{FIG_DIR}/' as:")
print(f" - {STATE}_weekly_cases.png")
print(f" - {STATE}_sarima.png")
