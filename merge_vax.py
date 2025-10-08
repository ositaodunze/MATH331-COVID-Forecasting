import pandas as pd
import os

DATA_DIR = "data"
weekly = pd.read_csv(os.path.join(DATA_DIR, "weekly_covid_incidence.csv"),
                     index_col=0, parse_dates=True)
vax = pd.read_csv(os.path.join(DATA_DIR, "vaccinations.csv"))
vax = vax[vax["location"]=="United States"]
vax["date"] = pd.to_datetime(vax["date"])
vax_weekly = vax.resample("W", on="date")["people_vaccinated_per_hundred"].mean().reset_index()

STATE = "Maryland"
cases = weekly[[STATE]].reset_index().rename(columns={"index":"Date", STATE:"WeeklyCases"})
merged = pd.merge(cases, vax_weekly, left_on="Date", right_on="date", how="left").drop(columns="date")

merged.to_csv(os.path.join(DATA_DIR, f"{STATE}_dataset.csv"), index=False)
print(f"✅ Saved {STATE}_dataset.csv")
