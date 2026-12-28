"""python co2.py 1000 [--kg-per-km 3.0]   rough CO2 for one flight (distance in miles)"""
import argparse

CO2_PER_KG_FUEL = 12 * 44.01 / 170.34  # complete combustion of C12H26


def co2_tonnes(miles, kg_per_km=3.0):
    """kg_per_km is an assumed average fuel burn; it varies with aircraft and load."""
    return miles * 1.609344 * kg_per_km * CO2_PER_KG_FUEL / 1000


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("miles", type=float)
    ap.add_argument("--kg-per-km", type=float, default=3.0)
    a = ap.parse_args()
    print(f"{co2_tonnes(a.miles, a.kg_per_km):.2f} tonnes CO2 (rough estimate)")
