import os
import pandas as pd
import requests

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def download_file(url, filename):
    path = os.path.join(DATA_DIR, filename)
    r = requests.get(url)
    if r.status_code == 200:
        with open(path, "wb") as f:
            f.write(r.content)
        print(f"✅ Downloaded {filename}")
    else:
        raise RuntimeError(f"❌ Failed to download {filename}")
    return path

# Johns Hopkins COVID-19
COVID_URL = ("https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
             "csse_covid_19_data/csse_covid_19_time_series/"
             "time_series_covid19_confirmed_US.csv")
download_file(COVID_URL, "time_series_covid19_confirmed_US.csv")

# Our World in Data vaccination data
VAX_URL = ("https://raw.githubusercontent.com/owid/covid-19-data/master/public/"
           "data/vaccinations/vaccinations.csv")
download_file(VAX_URL, "vaccinations.csv")

print("⚠️ Manually download policy data if needed (OxCGRT).")
