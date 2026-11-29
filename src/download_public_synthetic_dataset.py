"""
Optional external synthetic dataset download.
This is a synthetic teaching/research-development dataset, NOT real hospital data.
Review the CC BY-NC 4.0 license and source documentation before reuse.
"""
from pathlib import Path
import pandas as pd

BASE = "https://huggingface.co/datasets/xpertsystems/hlt005-sample/resolve/main/"
out = Path("data/external_hlt005")
out.mkdir(parents=True, exist_ok=True)

for filename in ["admissions.csv", "bed_utilization.csv"]:
    url = BASE + filename
    print("Downloading", url)
    df = pd.read_csv(url)
    df.to_csv(out / filename, index=False)
    print(filename, df.shape, list(df.columns))

print("Source: https://huggingface.co/datasets/xpertsystems/hlt005-sample")
print("Synthetic dataset; license shown as CC BY-NC 4.0. Check terms.")
