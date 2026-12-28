"""python co2_report.py [file.csv]  ->  rough CO2 by month (needs Month and Distance columns)"""
import sys

import pandas as pd

from co2 import co2_tonnes
import models


def by_month(df):
    missing = {"Month", "Distance"} - set(df)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.dropna(subset=["Month", "Distance"])
    out = df.assign(co2=co2_tonnes(df["Distance"])).groupby("Month")["co2"]
    return out.agg(flights="count", total_tonnes="sum", mean_tonnes="mean").round(2)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else models.DATA / "flights08.csv"
    print(by_month(pd.read_csv(path)))
