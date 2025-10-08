import pandas as pd
import os

DATA_DIR = "data"
covid = pd.read_csv(os.path.join(DATA_DIR, "time_series_covid19_confirmed_US.csv"))

covid = covid.groupby('Province_State').sum().drop(columns=['UID','code3','FIPS','Lat','Long_'])
covid = covid.T
covid = covid[covid.index.str.match(r'\d{1,2}/\d{1,2}/\d{2}')]
covid.index = pd.to_datetime(covid.index, format='%m/%d/%y')

weekly = covid.diff().resample('W').sum()
weekly.to_csv(os.path.join(DATA_DIR, "weekly_covid_incidence.csv"))

print("✅ Saved weekly_covid_incidence.csv")
