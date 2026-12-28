"""python emissions.py 1000 [--kg-per-km 3.0]   rough exhaust gases for one flight"""
import argparse

# kg of gas per kg of fuel. CO2 and water follow from C12H26 combustion. The others are
# assumed typical cruise values: they vary a lot with engine and thrust setting.
FACTORS = {
    "CO2": 12 * 44.01 / 170.34,
    "H2O": 13 * 18.015 / 170.34,
    "NOx": 0.014,
    "CO": 0.003,
    "SO2": 2 * 0.0006,  # 0.06 % sulfur by mass; 1 kg S gives about 2 kg SO2
    "HC": 0.0004,  # unburned hydrocarbons (assumed)
    "soot": 0.00003,  # assumed
}


def emissions(miles, kg_per_km=3.0):
    """Return {gas: kilograms}."""
    fuel = miles * 1.609344 * kg_per_km
    return {gas: fuel * factor for gas, factor in FACTORS.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("miles", type=float)
    ap.add_argument("--kg-per-km", type=float, default=3.0)
    a = ap.parse_args()
    for gas, kg in emissions(a.miles, a.kg_per_km).items():
        print(f"{gas:4} {kg:10.2f} kg")
