"""
Prepare the HLT005 public synthetic bed-utilization sample.
Source: https://huggingface.co/datasets/xpertsystems/hlt005-sample
The dataset card labels it synthetic and displays CC BY-NC 4.0.
Check current license, provenance and intended-use terms before publication.
"""
from pathlib import Path
import pandas as pd

URL = "https://huggingface.co/datasets/xpertsystems/hlt005-sample/resolve/main/bed_utilization.csv"
OUT = Path("data/external_hlt005")
OUT.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(URL)
required = {"date", "unit", "unit_capacity", "daily_census",
            "admits_today", "discharges_today"}
missing = required - set(raw.columns)
if missing:
    raise ValueError(f"Unexpected source schema; missing: {missing}")

raw["date"] = pd.to_datetime(raw["date"])
daily = (raw.groupby("date", as_index=False)
         .agg(admissions=("admits_today", "sum"),
              discharges=("discharges_today", "sum"),
              occupancy=("daily_census", "sum"),
              capacity=("unit_capacity", "sum")))
daily["occupancy_rate"] = daily["occupancy"] / daily["capacity"]
daily = daily.sort_values("date")
daily.to_csv(OUT / "hlt005_daily_aggregate.csv", index=False)
raw.to_csv(OUT / "hlt005_bed_utilization_raw.csv", index=False)
print("Saved", OUT / "hlt005_daily_aggregate.csv", daily.shape)
print("NOTE: This is synthetic data, not real hospital evidence.")
