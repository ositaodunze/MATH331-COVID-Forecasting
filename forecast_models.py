import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import statsmodels.api as sm
from pmdarima import auto_arima

DATA_DIR = "data"
STATE = "Maryland"

df = pd.read_csv(f"{DATA_DIR}/{STATE}_dataset.csv", parse_dates=["Date"])
df = df.set_index("Date")

y = df["WeeklyCases"].fillna(0)

# --- auto ARIMA ---
print("🔍 Running auto-ARIMA to find best parameters...")
auto_model = auto_arima(y, seasonal=True, m=52, stepwise=True, suppress_warnings=True)
print(auto_model.summary())

# --- Fit SARIMA manually for comparison ---
model = sm.tsa.statespace.SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,1,52))
sarima_fit = model.fit(disp=False)

# --- Forecast ---
forecast = sarima_fit.get_forecast(steps=12)
pred = forecast.predicted_mean
ci = forecast.conf_int()

plt.figure(figsize=(10,5))
plt.plot(y, label="Observed")
plt.plot(pred, label="Forecast", color="red")
plt.fill_between(ci.index, ci.iloc[:,0], ci.iloc[:,1], color="pink", alpha=0.3)
plt.title(f"SARIMA Forecast - {STATE}")
plt.legend()
plt.savefig(f"figures/{STATE}_sarima.png")
plt.show()

# --- Evaluate ---
train = y[:-12]; test = y[-12:]
model2 = sm.tsa.statespace.SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,52)).fit(disp=False)
pred_test = model2.forecast(steps=len(test))
rmse = np.sqrt(mean_squared_error(test, pred_test))
mae = mean_absolute_error(test, pred_test)
mape = np.mean(np.abs((test - pred_test)/test))*100
print(f"RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.2f}%")
