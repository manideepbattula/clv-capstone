"""Score one customer with the production models, traced with MLflow.

This is the application's prediction entry point: the Week 14 dashboard (dashboard.py) calls `score_customer()`.
Each call is one MLflow trace:

    score_customer                 CHAIN  root: the inputs given, the full model input, the answer
    ├── load_production_bundle     TASK   reads models/production_bundle.joblib (first call only, then cached)
    ├── predict_churn              TASK   churn model -> probability of no order in the next 180 days
    ├── predict_clv                TASK   spend model -> predicted 6-month CLV
    └── assign_tier_and_action     TASK   Week 11 tier rules + churn cut-off -> tier and recommended action

Where the traces go comes from the environment, so nothing secret is stored in the code:
    MLFLOW_TRACKING_URI   default http://127.0.0.1:5001   (the server from `mlflow ui ... --port 5001`)
    MLFLOW_EXPERIMENT_ID  default 1                        (the "CLV capstone pipeline" experiment that
                                                           clv_pipeline.py creates; this file never creates one)
If the server needs a login, set MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD (or MLFLOW_TRACKING_TOKEN) in the
environment; never in this file.

Try it (from this folder, after `python clv_pipeline.py` has saved the bundle):
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001      in one terminal
    python clv_scoring.py --verify                                     in another
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import pandas as pd
from mlflow.entities import SpanType

HERE = Path(__file__).resolve().parent
BUNDLE_PATH = HERE / "models" / "production_bundle.joblib"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5001"
DEFAULT_EXPERIMENT_ID = "1"
_bundle = None


def configure_tracing():
    """Point tracing at the MLflow server and experiment from the environment (or the defaults above).

    Call it once at application start-up, not on import, so importing this module never changes another program's
    MLflow settings (clv_pipeline.py logs its runs to its own experiment)."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    experiment_id = os.environ.get("MLFLOW_EXPERIMENT_ID", DEFAULT_EXPERIMENT_ID)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_id=experiment_id)        # must already exist: raises instead of creating one
    return tracking_uri, experiment_id


def _span():
    """The active span, or None when tracing is switched off or this request was sampled out."""
    return mlflow.get_current_active_span()


def _plain(value):
    """numpy numbers -> plain Python, so span inputs and outputs are clean JSON."""
    return value.item() if hasattr(value, "item") else value


def load_bundle():
    """The production models and rules saved by clv_pipeline.py. Read from disk once, then kept in memory."""
    global _bundle
    if _bundle is None:
        with mlflow.start_span(name="load_production_bundle", span_type=SpanType.TASK) as span:
            span.set_inputs({"path": str(BUNDLE_PATH.relative_to(HERE))})
            if not BUNDLE_PATH.exists():
                raise FileNotFoundError(f"{BUNDLE_PATH} is missing: run `python clv_pipeline.py` first.")
            _bundle = joblib.load(BUNDLE_PATH)
            span.set_outputs({"churn_model": _bundle["churn_model_name"], "spend_model": _bundle["spend_model_name"],
                              "trained_on": _bundle["trained_on"], "pipeline_run_id": _bundle["mlflow_run_id"],
                              "inputs": len(_bundle["features"])})
    return _bundle


@mlflow.trace(name="predict_churn", span_type=SpanType.TASK)
def predict_churn(bundle, X):
    span = _span()
    if span:
        span.set_inputs({"model": bundle["churn_model_name"]})      # the full input row is on the root span
    probability = float(bundle["churn_model"].predict_proba(X)[0, 1])
    if span:
        span.set_outputs({"churn_probability": round(probability, 4)})
    return probability


@mlflow.trace(name="predict_clv", span_type=SpanType.TASK)
def predict_clv(bundle, X):
    span = _span()
    if span:
        span.set_inputs({"model": bundle["spend_model_name"]})
    clv = max(0.0, float(bundle["spend_model"].predict(X)[0]))      # spend can't be negative
    if span:
        span.set_outputs({"predicted_clv_180d": round(clv, 2)})
    return clv


@mlflow.trace(name="assign_tier_and_action", span_type=SpanType.TASK)
def assign_tier_and_action(clv, churn_probability, high_min, low_below, risk_cutoff):
    tier = "High" if clv >= high_min else ("Medium" if clv >= low_below else "Low")
    likely_to_leave = churn_probability >= risk_cutoff
    if tier == "Low":
        action = "Monitor"
    elif likely_to_leave:
        action = "Retain now"
    else:
        action = "Protect" if tier == "High" else "Grow"
    return {"value_tier": tier, "likely_to_leave": likely_to_leave, "recommended_action": action}


@mlflow.trace(name="score_customer", span_type=SpanType.CHAIN)
def score_customer(customer, customer_id=None, source="cli"):
    """Churn probability, predicted 6-month CLV, value tier and recommended action for one customer.

    `customer` holds any of the model's inputs (e.g. {"recency_days": 20, "spend_last_90d": 140.0}); inputs left out
    get the typical value saved in the bundle, and the trace records which ones were filled in. `source` is saved as
    a trace tag ("cli" or "dashboard"), so the MLflow UI can show where each prediction came from."""
    bundle = load_bundle()
    unknown = sorted(set(customer) - set(bundle["features"]))
    if unknown:
        raise ValueError(f"Unknown inputs: {unknown}. Valid inputs: {bundle['features']}")
    given = {k: _plain(v) for k, v in customer.items()}
    defaulted = [f for f in bundle["features"] if f not in given]
    row = {f: _plain(given.get(f, bundle["defaults"][f])) for f in bundle["features"]}

    span = _span()
    if span:
        span.set_inputs({"customer_id": customer_id, "inputs_given": given,
                         "inputs_filled_with_typical_values": defaulted, "model_input": row})
        span.set_attributes({"app.component": "clv-scoring", "model.pipeline_run_id": bundle["mlflow_run_id"]})

    X = pd.DataFrame([row])[bundle["features"]]
    churn_probability = predict_churn(bundle, X)
    clv = predict_clv(bundle, X)
    decision = assign_tier_and_action(clv, churn_probability, bundle["tier_high_min"], bundle["tier_low_below"],
                                      bundle["risk_cutoff"])
    result = {"customer_id": customer_id, "churn_probability": round(churn_probability, 4),
              "predicted_clv_180d": round(clv, 2), **decision}
    if span:
        span.set_outputs(result)
        mlflow.update_current_trace(
            tags={"app": "clv-scoring", "source": source,
                  **({"customer_id": str(customer_id)} if customer_id is not None else {})},
            request_preview=f"customer {customer_id or '(new)'}: " + ", ".join(f"{k}={v}" for k, v in given.items()),
            response_preview=(f"CLV ${clv:,.2f}, churn {churn_probability:.0%}, {decision['value_tier']} tier -> "
                              f"{decision['recommended_action']}"))
    return result


EXAMPLE_CUSTOMER = {"recency_days": 20, "frequency": 9, "monetary_total": 610.0, "avg_order_value": 67.8,
                    "orders_last_90d": 2, "spend_last_90d": 140.0, "sessions_90d": 12, "page_views_90d": 48,
                    "days_since_last_session": 4, "email_open_rate": 0.5, "Subscription Status": "Yes"}


def verify(trace_id, experiment_id, start_ms, end_ms, deadline_s=60):
    """Read the trace back from the server: it must be stored, recent, in the right experiment, and have spans."""
    started = time.time()
    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_id)
    assert time.time() - started < deadline_s, "Readback took longer than the deadline"
    assert trace is not None, f"Trace {trace_id} was not found on the server"
    assert start_ms <= trace.info.request_time <= end_ms, "The trace found is not the one just sent"
    assert str(trace.info.experiment_id) == str(experiment_id), f"Trace is in experiment {trace.info.experiment_id}"
    assert trace.data.spans, "The trace has no spans"
    return trace


def main():
    parser = argparse.ArgumentParser(description="Score one customer and trace it in MLflow.")
    parser.add_argument("--json", help='customer inputs as JSON, e.g. \'{"recency_days": 30}\' (default: an example)')
    parser.add_argument("--customer-id", default="example-1")
    parser.add_argument("--verify", action="store_true", help="read the trace back from the server afterwards")
    args = parser.parse_args()
    tracking_uri, experiment_id = configure_tracing()
    customer = json.loads(args.json) if args.json else EXAMPLE_CUSTOMER

    start_ms = int(time.time() * 1000)
    result = score_customer(customer, customer_id=args.customer_id)
    trace_id = mlflow.get_last_active_trace_id()                   # saved straight away, in this process
    end_ms = int(time.time() * 1000)
    print(json.dumps({"trace_id": trace_id, "tracking_uri": tracking_uri, "experiment_id": experiment_id,
                      "start_ms": start_ms, "end_ms": end_ms, "result": result}), flush=True)
    mlflow.flush_trace_async_logging()                             # nothing left in the queue on exit

    if args.verify:
        trace = verify(trace_id, experiment_id, start_ms, end_ms)
        print(f"Verified: trace {trace_id} is stored in experiment {trace.info.experiment_id} at {tracking_uri} "
              f"with {len(trace.data.spans)} spans: " + ", ".join(s.name for s in trace.data.spans), flush=True)


if __name__ == "__main__":
    sys.exit(main())
