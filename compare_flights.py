"""python compare_flights.py 700 1500 --passengers 150

Compares two distances (miles): gases per flight and per passenger, plus the air that passes
through the combustion reaction without being part of it.
"""
import argparse

from emissions import emissions

O2_PER_KG_FUEL = 37 * 32.00 / (2 * 170.34)
# Dry air by mass is about 75.5 % N2, 1.29 % Ar and 23.1 % O2.
PASS_THROUGH = {"N2 (passes through)": 75.5 / 23.1, "Ar (passes through)": 1.29 / 23.1}


def all_gases(miles):
    out = emissions(miles)
    fuel = out["CO2"] / (12 * 44.01 / 170.34)
    out["N2O"] = fuel * 0.0001  # assumed
    for name, per_o2 in PASS_THROUGH.items():
        out[name] = fuel * O2_PER_KG_FUEL * per_o2  # minimum (stoichiometric) air only
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("first", type=float)
    ap.add_argument("second", type=float)
    ap.add_argument("--passengers", type=int, default=150)
    a = ap.parse_args()
    if a.passengers < 1:
        ap.error("passengers must be at least 1")
    x, y = all_gases(a.first), all_gases(a.second)
    print(f"{'gas (kg per flight)':22}{a.first:>12g} mi{a.second:>12g} mi")
    for gas in x:
        print(f"{gas:22}{x[gas]:>15.2f}{y[gas]:>15.2f}")
    print(f"{'CO2 per passenger':22}{x['CO2'] / a.passengers:>15.2f}{y['CO2'] / a.passengers:>15.2f}")
