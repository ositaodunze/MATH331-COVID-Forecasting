import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "data"
STATE = "California"
df = pd.read_csv(f"{DATA_DIR}/{STATE}_dataset.csv", parse_dates=["Date"])
y = df["WeeklyCases"].fillna(0).values

# --- CUSUM ---
threshold = 2*np.std(y)
S, changes = 0, []
for i in range(1, len(y)):
    S = max(0, S + (y[i] - y[i-1]))
    if S > threshold:
        changes.append(i)
        S = 0

plt.figure(figsize=(10,5))
plt.plot(y, label="Weekly Cases")
plt.scatter(changes, y[changes], color="red", label="CUSUM Change Points")
plt.title(f"CUSUM Detection - {STATE}")
plt.legend()
plt.savefig(f"figures/{STATE}_cusum.png")
plt.show()
