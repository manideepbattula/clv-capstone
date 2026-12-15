"""Week 14 dashboard tests.

Run from the project folder, after `python3 clv_pipeline.py` has saved the models:
    python3 -m pytest tests -q              about 1 to 2 minutes

What is checked:
* the form <-> model input conversion is exact for every customer, and every real customer passes the input checks
* impossible inputs are rejected with a clear message
* looking up a customer reproduces the pipeline's saved score for all customers
* the dashboard itself runs, returns a prediction for a new and an existing customer, and works without MLflow
* with the MLflow server running, a dashboard prediction is saved as a trace in experiment 1 (skipped otherwise)
"""
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
REAL_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:9"     # nothing listens here: the app tests run without MLflow

import joblib  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import dashboard_logic as logic  # noqa: E402

BUNDLE_PATH = ROOT / "models" / "production_bundle.joblib"
pytestmark = pytest.mark.skipif(not BUNDLE_PATH.exists(), reason="run python3 clv_pipeline.py first")


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(BUNDLE_PATH)


@pytest.fixture(scope="module")
def current():
    return logic.load_current_customers()[0]


@pytest.fixture(scope="module")
def scores():
    return pd.read_csv(logic.SCORES_PATH).set_index("Customer ID")


def typical_form(bundle):
    return logic.features_to_form(pd.Series(bundle["defaults"]))


# ---------------------------------------------------------------- the rules behind the form
def test_form_round_trip_is_exact(current, bundle):
    for customer_id, row in current.iterrows():
        back = logic.form_to_features(logic.features_to_form(row))
        for name in bundle["features"]:
            if isinstance(row[name], str):
                assert back[name] == row[name], (customer_id, name)
            else:
                assert back[name] == pytest.approx(float(row[name]), abs=1e-9), (customer_id, name)


def test_every_real_customer_passes_the_input_checks(current):
    rejected = {cid: logic.check_inputs(logic.features_to_form(row)) for cid, row in current.iterrows()}
    assert not any(rejected.values()), {k: v for k, v in rejected.items() if v}


def test_typical_customer_passes_the_input_checks(bundle):
    assert logic.check_inputs(typical_form(bundle)) == []


@pytest.mark.parametrize("change, phrase", [
    ({"orders_last_90d": 9, "frequency": 7, "recency_days": 10, "spend_last_90d": 50.0}, "more than total orders"),
    ({"spend_last_90d": 500.0, "orders_last_90d": 1, "recency_days": 10}, "more than total spent"),
    ({"recency_days": 700, "tenure_days": 639}, "more than days since first order"),
    ({"frequency": 1, "monetary_total": 50.0}, "only one order"),
    ({"orders_last_90d": 1, "spend_last_90d": 40.0}, "under 90 days ago"),
    ({"recency_days": 30}, "must be at least 1"),
    ({"orders_last_90d": 1, "recency_days": 10}, "spend in the last 90 days above $0"),
    ({"sessions_90d": 0, "days_since_last_session": 120}, "pages viewed and minutes per visit must be 0"),
    ({"sessions_90d": 3, "days_since_last_session": 150}, "last visit was under 90 days ago"),
    ({"emails_opened_90d": 9}, "can't be more than emails received"),
])
def test_impossible_inputs_are_rejected(bundle, change, phrase):
    problems = logic.check_inputs({**typical_form(bundle), **change})
    assert any(phrase in p for p in problems), problems


def test_lookup_reproduces_the_pipeline_scores(current, bundle, scores):
    """Every customer, through the form and back, gets exactly the score the pipeline saved."""
    X = pd.DataFrame([logic.form_to_features(logic.features_to_form(r)) for _, r in current.iterrows()],
                     index=current.index)[bundle["features"]]
    clv = np.clip(bundle["spend_model"].predict(X), 0, None)
    churn = bundle["churn_model"].predict_proba(X)[:, 1]
    saved = scores.loc[current.index]
    assert np.abs(clv.round(2) - saved["predicted_clv_180d"].to_numpy()).max() < 0.006
    assert np.abs(churn.round(4) - saved["churn_probability"].to_numpy()).max() < 0.00006


def test_explanation_is_zero_for_a_typical_customer(bundle):
    effects = logic.explain(dict(bundle["defaults"]), bundle)
    assert len(effects) == len(bundle["features"])
    assert np.allclose(effects["clv_effect"], 0) and np.allclose(effects["churn_effect"], 0)


def test_out_of_range_inputs_are_flagged(bundle):
    features = logic.form_to_features({**typical_form(bundle), "tenure_days": 5000})
    notes = logic.outside_training(features, bundle)
    assert len(notes) == 1 and "Days since first order" in notes[0]


# ---------------------------------------------------------------- the dashboard itself (no MLflow server)
def open_app():
    at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def click_predict(at):
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, at.exception


def metric(at, label, tab=0):
    """A metric's value, from the Score a customer tab unless another tab is given."""
    return next(m.value for m in at.tabs[tab].metric if m.label == label)


def test_new_customer_gets_a_prediction():
    at = open_app()
    assert "Fill in the form" in at.info[0].value
    at.number_input(key="in_spend_last_90d").set_value(140.0)
    at.number_input(key="in_orders_last_90d").set_value(2)
    at.number_input(key="in_recency_days").set_value(20)
    click_predict(at)
    assert metric(at, "Predicted spend, next 6 months").startswith("$")
    assert metric(at, "Chance of no order (6 months)").endswith("%")
    assert metric(at, "Value tier") in logic.TIER_ORDER
    assert metric(at, "Recommended action") in logic.ACTION_ORDER
    assert at.session_state["result"]["trace_id"] is None          # no MLflow server in this test
    assert any("MLflow" in w.value for w in at.sidebar.warning)    # and the sidebar says so


def test_what_if_shows_the_change_from_the_previous_prediction():
    at = open_app()
    click_predict(at)
    at.number_input(key="in_days_since_last_session").set_value(80)
    click_predict(at)
    deltas = [m.proto.delta for m in at.tabs[0].metric if m.label == "Predicted spend, next 6 months"]
    assert deltas and "vs previous" in deltas[0]


def test_existing_customer_matches_the_pipeline(scores):
    at = open_app()
    at.radio(key="mode").set_value("An existing customer").run()
    for customer_id in scores.index[[0, 1, 500]]:
        at.selectbox(key="customer").set_value(customer_id).run()
        click_predict(at)
        saved = scores.loc[customer_id]
        assert metric(at, "Predicted spend, next 6 months") == f"${saved['predicted_clv_180d']:,.2f}"
        assert metric(at, "Chance of no order (6 months)") == f"{saved['churn_probability']:.0%}"
        assert metric(at, "Value tier") == saved["value_tier"]
        assert metric(at, "Recommended action") == saved["recommended_action"]


def test_impossible_inputs_get_an_error_not_a_prediction():
    at = open_app()
    at.number_input(key="in_orders_last_90d").set_value(3)          # typical customer: last order 92 days ago
    click_predict(at)
    assert at.error and "under 90 days ago" in at.error[0].value
    assert not any(m.label == "Predicted spend, next 6 months" for m in at.tabs[0].metric)


def test_all_customers_tab(scores):
    at = open_app()
    assert metric(at, "Customers scored", tab=1) == f"{len(scores):,}"
    assert metric(at, "Retain now", tab=1) == f"{(scores['recommended_action'] == 'Retain now').sum():,}"
    assert metric(at, "Total predicted spend", tab=1).startswith("$")
    assert len(at.tabs[1].dataframe) == 1


# ---------------------------------------------------------------- with the MLflow server: the prediction is traced
def server_up(uri):
    try:
        return urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=2).status == 200
    except Exception:
        return False


@pytest.mark.skipif(not server_up(REAL_URI), reason=f"no MLflow server at {REAL_URI}")
def test_dashboard_prediction_is_traced_in_mlflow():
    import mlflow

    os.environ["MLFLOW_TRACKING_URI"] = REAL_URI
    st.cache_resource.clear()                                       # reconnect, this time to the real server
    try:
        at = open_app()
        assert any("experiment" in s.value for s in at.sidebar.success)
        click_predict(at)
        trace_id = at.session_state["result"]["trace_id"]
        assert trace_id
        mlflow.flush_trace_async_logging()
        trace = mlflow.get_trace(trace_id)
        expected = os.environ.get("MLFLOW_EXPERIMENT_ID", "1")
        assert str(trace.info.experiment_id) == expected
        assert trace.info.tags.get("source") == "dashboard"
        names = {s.name for s in trace.data.spans}
        assert {"score_customer", "predict_churn", "predict_clv", "assign_tier_and_action"} <= names
    finally:
        os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:9"
        st.cache_resource.clear()
