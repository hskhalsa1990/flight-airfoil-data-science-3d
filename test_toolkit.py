import numpy as np
import pandas as pd

import predictive_model as pm
import models


def test_no_leaking_flight_columns():
    X, y = models.load_flights(500)
    assert "DepDelay" not in X and "ArrDelay" not in X
    assert set(y) <= {0, 1}


def test_every_customer_gets_a_segment():
    profile, labels, _ = models.segments(range(2, 4))
    assert profile["customers"].sum() == len(labels) and labels.notna().all()


def test_competition_train_predict(tmp_path):
    """Synthetic rows: checks the code path, not model quality."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "goal": rng.integers(100, 10000, n), "static_usd_rate": 1.0,
        "created_at": 1_400_000_000, "launched_at": 1_400_100_000,
        "deadline": 1_402_000_000, "name": "a", "blurb": None, "country": "US",
        "state": rng.choice(["successful", "failed"], n)})
    pm.train(df, tmp_path / "m.joblib")
    assert len(pm.predict(df.drop(columns="state"), tmp_path / "m.joblib")) == n


def test_quality_reports_missing():
    import extras
    table = extras.quality(pd.DataFrame({"a": [1.0, None], "b": ["x", "y"]}))
    assert table.loc["a", "missing_pct"] == 50


def test_unusual_customers_is_a_small_share():
    import extras
    assert 0 < len(extras.unusual_customers(0.02)) < 100


def test_clean():
    from cleaning import clean
    out = clean(pd.DataFrame({"n": [1.0, None, 1.0], "t": [" a ", "", "a"], "e": [None] * 3}))
    assert list(out) == ["n", "t"] and not out.isna().any().any() and len(out) == 2


def test_cnn_learns_digits():
    import vision
    assert vision.run()[1] > 0.9


def test_web_app_responds():
    import threading
    from urllib.request import urlopen

    import app
    server = app.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/?Distance=1000&DayofMonth=abc"
        html = urlopen(url).read().decode()
    finally:
        server.shutdown()
        server.server_close()
    assert "Chance of 15+ minute delay" in html and "15.0 tonnes" in html


def test_api_returns_json():
    import json
    import threading
    from urllib.request import urlopen

    import app
    server = app.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api?Distance=1000&DayofMonth=nan"
        data = json.load(urlopen(url))
    finally:
        server.shutdown()
        server.server_close()
    assert 0 <= data["delay_probability"] <= 1 and data["inputs"]["DayofMonth"] == 15


def test_co2_by_month():
    from co2_report import by_month
    out = by_month(pd.DataFrame({"Month": [1, 1], "Distance": [1000, 1000]}))
    assert out.loc[1, "flights"] == 2 and abs(out.loc[1, "total_tonnes"] - 29.94) < 0.01


def test_gases():
    from co2 import co2_tonnes
    from emissions import emissions
    gas = emissions(1000)
    assert set(gas) == {"CO2", "H2O", "NOx", "CO", "SO2", "HC", "soot"}
    assert abs(gas["CO2"] / 1000 - co2_tonnes(1000)) < 1e-9


def test_pass_through_gases():
    from compare_flights import all_gases
    gas = all_gases(1000)
    assert gas["N2 (passes through)"] > gas["CO2"] > gas["N2O"] > 0
