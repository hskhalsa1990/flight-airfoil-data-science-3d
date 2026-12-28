"""python report.py  ->  data quality, unusual customers and flight evaluation in outputs/"""
from pathlib import Path

import pandas as pd

import extras
import models

OUT = Path("outputs")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in ["flights08", "airfoil", "retail_data"]:
        table = extras.quality(pd.read_csv(models.DATA / f"{name}.csv"))
        table.to_csv(OUT / f"quality_{name}.csv")
        print(f"\n{name}: {int((table.missing_pct > 0).sum())} columns with missing values")
    unusual = extras.unusual_customers()
    unusual.to_csv(OUT / "unusual_customers.csv")
    print(f"\nUnusual customers: {len(unusual)}")
    print(f"\n{extras.evaluate_flights(OUT).round(3)}")
