import requests
import pandas as pd
from pathlib import Path

url = "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/8a4a771c-3929-4e56-93ad-cdf13219dea5/download/demanddataupdate_2026.csv"
path = Path("data/raw/demanddataupdate_2026.csv")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(requests.get(url, timeout=60).content)

df = pd.read_csv(path)
print(df["SETTLEMENT_DATE"].max())
print("Latest NESO data downloaded")