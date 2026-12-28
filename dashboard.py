"""python dashboard.py  ->  outputs/dashboard.html from whatever is already in outputs/"""
import base64
from pathlib import Path

import pandas as pd

OUT = Path("outputs")


def build(out=OUT):
    parts = ["<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
             "<title>Results</title><style>body{font-family:sans-serif;margin:1em}img{max-width:100%}"
             "div{overflow-x:auto}td,th{padding:4px 8px}</style><h1>Results</h1>"]
    for f in sorted(out.glob("*.csv")):
        if f.stem.endswith(("_predictions", "customer_segments")):
            continue
        parts.append(f"<h2>{f.stem}</h2><div>{pd.read_csv(f).head(20).to_html(index=False)}</div>")
    for f in sorted(out.glob("*.png")):
        data = base64.b64encode(f.read_bytes()).decode()
        parts.append(f"<h2>{f.stem}</h2><img src='data:image/png;base64,{data}'>")
    path = out / "dashboard.html"
    path.write_text("".join(parts), encoding="utf-8")
    return path


if __name__ == "__main__":
    if not OUT.exists():
        raise SystemExit("Run python run.py and python report.py first.")
    print(build())
