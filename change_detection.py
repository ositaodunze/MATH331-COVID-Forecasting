# ---------- change_detection.py ----------

import matplotlib
matplotlib.use('Agg')  # NEW: render to files so the script exits cleanly

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy.stats import norm
import os
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"
FIG_DIR = "figures"
STATE = "Maryland"

os.makedirs(FIG_DIR, exist_ok=True)  # NEW: ensure output dir exists

# --- Load data and fit SARIMA (reuse model from forecast_models.py) ---
df = pd.read_csv(f"{DATA_DIR}/{STATE}_dataset.csv", parse_dates=["Date"])
df = df.set_index("Date")
y = df["WeeklyCases"].fillna(0).astype(float)

model = SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,1,52)).fit(disp=False)
residuals = model.resid.dropna()

# ----------------- 1️⃣ CUSUM detection -----------------
sigma = np.std(residuals.values)
k = 0.5 * sigma
h = 5.0 * sigma

S_pos, S_neg = [0.0], [0.0]
signals = []

for i in range(1, len(residuals)):
    S_pos.append(max(0.0, S_pos[-1] + residuals.iloc[i] - k))
    S_neg.append(max(0.0, S_neg[-1] - residuals.iloc[i] - k))
    if S_pos[-1] > h or S_neg[-1] > h:
        signals.append(residuals.index[i])
        S_pos[-1], S_neg[-1] = 0.0, 0.0

plt.figure(figsize=(10,6))
plt.plot(residuals.index, residuals.values, label="Residuals", color="gray")
for s in signals:
    plt.axvline(x=s, color="red", linestyle="--", alpha=0.7)
plt.title(f"{STATE}: CUSUM Change Detection")
plt.xlabel("Date"); plt.ylabel("Model Residuals")
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(f"{FIG_DIR}/{STATE}_CUSUM.png", dpi=300)
plt.close()

print(f"✅ Detected {len(signals)} change points via CUSUM")
for s in signals:
    print(" -", s.strftime("%Y-%m-%d"))

# ----------------- 2️⃣ Bayesian Online Change-Point Detection -----------------
# Simple approximate implementation
def online_bocpd(data, hazard=250):
    n = len(data)
    if n < 3:
        return np.zeros(n, dtype=int)
    log_likelihood = np.zeros((n, n))
    for t in range(1, n):
        segment = data[:t]
        mu, std = np.mean(segment), np.std(segment)
        if std <= 1e-8:
            std = 1.0
        for r in range(t):
            log_likelihood[t, r] = norm.logpdf(data[t-1], mu, std)
    R = np.zeros((n, n))
    R[0, 0] = 1.0
    for t in range(1, n):
        pred_prob = np.exp(log_likelihood[t, :t])
        growth_prob = R[t-1, :t] * pred_prob * (1 - 1/hazard)
        cp_prob = np.sum(R[t-1, :t] * pred_prob * (1/hazard))
        R[t, 1:t+1] = growth_prob
        R[t, 0] = cp_prob
        s = R[t, :].sum()
        if s > 0:
            R[t, :] /= s
        else:
            R[t, :] = 0.0
            R[t, 0] = 1.0
    return np.argmax(R, axis=1)

cp_indices = online_bocpd(residuals.values.astype(float))

# FIX: np.diff is length N-1; get the *next* index (+1). Use drops (diff < 0) to mark resets.
diff = np.diff(cp_indices)
change_idx = np.where(diff < 0)[0] + 1    # NEW
change_dates = residuals.index[change_idx] # NEW

plt.figure(figsize=(10,6))
plt.plot(residuals.index, residuals.values, label="Residuals", color="gray")
for cd in change_dates:
    plt.axvline(x=cd, color="orange", linestyle="--", alpha=0.6)
plt.title(f"{STATE}: Bayesian Online Change-Point Detection (BOCPD)")
plt.xlabel("Date"); plt.ylabel("Model Residuals")
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(f"{FIG_DIR}/{STATE}_BOCPD.png", dpi=300)
plt.close()

print(f"✅ Detected {len(change_dates)} change points via BOCPD")
for cd in change_dates:
    print(" -", cd.strftime("%Y-%m-%d"))
