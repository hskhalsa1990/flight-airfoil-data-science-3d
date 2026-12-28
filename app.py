"""Local web app: python app.py, then open http://127.0.0.1:8000"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from co2 import co2_tonnes
from emissions import emissions
import models

FIELDS = {"DayofMonth": ("Day of January", 15, 1, 31),
          "DayOfWeek": ("Day of week (1=Mon)", 1, 1, 7),
          "CRSDepTime": ("Departure (hhmm)", 1700, 0, 2359),
          "CRSArrTime": ("Arrival (hhmm)", 1900, 0, 2359),
          "CRSElapsedTime": ("Scheduled minutes", 120, 15, 700),
          "Distance": ("Distance (miles)", 700, 20, 5000)}


def estimate(model, query):
    """Clamp the inputs to their ranges and return (values, delay probability)."""
    values = {}
    for name, (label, default, low, high) in FIELDS.items():
        try:
            values[name] = min(max(float(query[name][0]), low), high)
        except (KeyError, ValueError):
            values[name] = default
        if values[name] != values[name]:  # "nan" parses as a float
            values[name] = default
    prob = model.predict_proba(pd.DataFrame([values])[models.FLIGHT_FEATURES])[0, 1]
    return values, float(prob)


def page(model, query):
    values, prob = estimate(model, query)
    inputs = "".join(
        f"<p><label>{label}<br><input type=number name={name} min={low} max={high} "
        f"value={values[name]:g}></label></p>"
        for name, (label, _, low, high) in FIELDS.items())
    return ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            "<title>Flight delay</title><body style='font-family:sans-serif;margin:1em'>"
            f"<h1>Flight delay estimate</h1><h2>Chance of 15+ minute delay: {prob:.0%}</h2>"
            f"<p>CO2 (rough): {co2_tonnes(values['Distance']):.1f} tonnes per flight</p>"
            "<p>Other gases (rough): " + ", ".join(
                f"{g} {kg:,.0f} kg" for g, kg in emissions(values['Distance']).items() if g != 'CO2')
            + f"</p><form>{inputs}<button>Estimate</button></form>")


def make_server(port=8000):
    model = HistGradientBoostingClassifier(learning_rate=0.05, random_state=0)
    model.fit(*models.load_flights())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/api":
                values, prob = estimate(model, query)
                body = json.dumps({"delay_probability": round(prob, 4),
                                   "co2_tonnes": round(co2_tonnes(values["Distance"]), 2),
                                   "gases_kg": {g: round(k, 1) for g, k in
                                                emissions(values["Distance"]).items()},
                                   "inputs": values}).encode()
                kind = "application/json"
            else:
                body, kind = page(model, query).encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    server = make_server()
    print("Open http://127.0.0.1:8000  (Ctrl+C to stop)")
    server.serve_forever()
