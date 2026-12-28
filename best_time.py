"""python best_time.py --distance 700 --day 15 --weekday 1"""
import argparse

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import models


def by_hour(distance=700, day=15, weekday=1):
    """Estimated delay chance for departures from 06:00 to 21:00."""
    model = HistGradientBoostingClassifier(learning_rate=0.05, random_state=0)
    model.fit(*models.load_flights())
    minutes = int(40 + distance / 8)  # rough scheduled duration (about 480 mph plus taxi)
    rows = []
    for h in range(6, 22):
        arrive = h * 60 + minutes
        rows.append([day, weekday, h * 100, (arrive // 60 % 24) * 100 + arrive % 60,
                     minutes, distance])
    prob = model.predict_proba(pd.DataFrame(rows, columns=models.FLIGHT_FEATURES))[:, 1]
    return pd.Series(prob, index=[f"{h:02d}:00" for h in range(6, 22)], name="delay_chance")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name, default in [("distance", 700), ("day", 15), ("weekday", 1)]:
        ap.add_argument(f"--{name}", type=int, default=default)
    chances = by_hour(**vars(ap.parse_args()))
    for hour, p in chances.items():
        print(f"{hour}  {p:5.1%}  {'#' * round(p * 50)}")
    print(f"\nLowest estimate: {chances.idxmin()} (a model estimate, not a guarantee)")
