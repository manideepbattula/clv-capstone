"""Week 14 dashboard: the logic behind the screens.

There is no Streamlit code in this file, so every rule here can be tested on its own (tests/test_dashboard.py).

* FORM_FIELDS        what the user types, in plain words, grouped into three sections
* form_to_features   form -> the model's 31 inputs (the same formulas as clv_pipeline.py, so nothing drifts)
* features_to_form   the reverse, to pre-fill the form with an existing customer (an exact round trip)
* check_inputs       combinations that cannot happen, e.g. more spend in the last 90 days than in total
* outside_training   inputs beyond anything the model saw in training
* explain            what drives one customer's prediction: each input set to a typical value, one at a time
* load_current_customers   every customer's inputs as of the latest data, built by the pipeline's own code
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCORES_PATH = HERE / "outputs" / "week13_customer_scores_current.csv"
METRICS_PATH = HERE / "outputs" / "week13_metrics.csv"
DRIVERS_PATH = HERE / "outputs" / "week12_drivers_plain_english.csv"

BUYING, WEB, PROFILE = "Buying history", "Website and email, last 90 days", "Customer profile"
FREQUENCY_LABELS = {52: "Weekly", 26: "Every 2 weeks", 12: "Monthly", 4: "Every 3 months", 1: "Once a year"}

# What the user types. kind: int | money | decimal | choice. star = one of the five biggest drivers (Week 12).
# Limits are wide on purpose: they only stop typing mistakes; check_inputs() and outside_training() do the rest.
FORM_FIELDS = [
    dict(key="recency_days", label="Days since last order", section=BUYING, kind="int", min=0, max=5000, star=True),
    dict(key="frequency", label="Total orders", section=BUYING, kind="int", min=1, max=10000),
    dict(key="monetary_total", label="Total spent ($)", section=BUYING, kind="money", min=0.0, max=10_000_000.0),
    dict(key="tenure_days", label="Days since first order", section=BUYING, kind="int", min=0, max=5000),
    dict(key="orders_last_90d", label="Orders in the last 90 days", section=BUYING, kind="int", min=0, max=10000),
    dict(key="spend_last_90d", label="Spend in the last 90 days ($)", section=BUYING, kind="money", min=0.0,
         max=10_000_000.0, star=True),
    dict(key="sessions_90d", label="Site visits", section=WEB, kind="int", min=0, max=10000, star=True),
    dict(key="sessions_prev_90d", label="Site visits in the 90 days before that", section=WEB, kind="int", min=0,
         max=10000, help="Used to measure whether visits are going up or down."),
    dict(key="page_views_90d", label="Pages viewed", section=WEB, kind="int", min=0, max=100000, star=True),
    dict(key="avg_session_minutes", label="Average minutes per visit", section=WEB, kind="decimal", min=0.0,
         max=600.0),
    dict(key="days_since_last_session", label="Days since last site visit", section=WEB, kind="int", min=0,
         max=5000, star=True),
    dict(key="cart_abandons_90d", label="Abandoned carts", section=WEB, kind="int", min=0, max=1000),
    dict(key="wishlist_adds_90d", label="Wishlist adds", section=WEB, kind="int", min=0, max=1000),
    dict(key="support_tickets_90d", label="Support tickets", section=WEB, kind="int", min=0, max=1000),
    dict(key="emails_received_90d", label="Marketing emails received", section=WEB, kind="int", min=0, max=1000),
    dict(key="emails_opened_90d", label="Emails opened", section=WEB, kind="int", min=0, max=1000),
    dict(key="emails_clicked_90d", label="Emails clicked", section=WEB, kind="int", min=0, max=1000),
    dict(key="Age", label="Age", section=PROFILE, kind="int", min=0, max=120),
    dict(key="Gender", label="Gender", section=PROFILE, kind="choice"),
    dict(key="Subscription Status", label="Subscribed", section=PROFILE, kind="choice"),
    dict(key="Frequency_Numeric", label="Says they shop", section=PROFILE, kind="choice",
         help="From the Shopping Trends survey: how often the customer says they buy."),
    dict(key="Category", label="Favourite category", section=PROFILE, kind="choice"),
    dict(key="Season", label="Season of survey purchase", section=PROFILE, kind="choice"),
    dict(key="Purchase Amount (USD)", label="Survey purchase amount ($)", section=PROFILE, kind="money", min=0.0,
         max=100_000.0),
    dict(key="Review Rating", label="Review rating (1 to 5)", section=PROFILE, kind="decimal", min=1.0, max=5.0),
    dict(key="Size", label="Size", section=PROFILE, kind="choice"),
    dict(key="Payment Method", label="Payment method", section=PROFILE, kind="choice"),
    dict(key="Shipping Type", label="Shipping type", section=PROFILE, kind="choice"),
    dict(key="Discount Applied", label="Discount applied", section=PROFILE, kind="choice"),
    dict(key="Promo Code Used", label="Promo code used", section=PROFILE, kind="choice"),
]
FIELD = {f["key"]: f for f in FORM_FIELDS}
DERIVED = {"avg_order_value", "session_trend", "email_open_rate", "email_click_rate"}   # computed, not typed

# Plain-English names for all 31 model inputs (used in the "what drives this prediction" chart)
INPUT_LABELS = {
    "recency_days": "Days since last order", "frequency": "Total orders", "monetary_total": "Total spent",
    "avg_order_value": "Average order value", "tenure_days": "Days since first order",
    "orders_last_90d": "Orders in the last 90 days", "spend_last_90d": "Spend in the last 90 days",
    "sessions_90d": "Site visits (90 days)", "avg_session_minutes": "Minutes per visit",
    "page_views_90d": "Pages viewed (90 days)", "cart_abandons_90d": "Abandoned carts (90 days)",
    "wishlist_adds_90d": "Wishlist adds (90 days)", "support_tickets_90d": "Support tickets (90 days)",
    "emails_received_90d": "Emails received (90 days)", "email_open_rate": "Email open rate",
    "email_click_rate": "Email click rate", "days_since_last_session": "Days since last site visit",
    "session_trend": "Visit trend (vs the 90 days before)", "Age": "Age",
    "Purchase Amount (USD)": "Survey purchase amount", "Review Rating": "Review rating",
    "Frequency_Numeric": "Says they shop (times a year)", "Gender": "Gender", "Category": "Favourite category",
    "Season": "Season of survey purchase", "Subscription Status": "Subscribed", "Discount Applied": "Discount applied",
    "Promo Code Used": "Promo code used", "Payment Method": "Payment method", "Shipping Type": "Shipping type",
    "Size": "Size",
}
MONEY_INPUTS = {"monetary_total", "avg_order_value", "spend_last_90d", "Purchase Amount (USD)"}
RATE_INPUTS = {"email_open_rate", "email_click_rate"}


def _round(x, places):
    """numpy rounding, exactly what pandas .round() does in clv_pipeline.py (Python's round() can differ)."""
    return float(np.round(x, places))


def _plain(value, kind):
    """A clean Python value of the right type for a form widget."""
    if kind == "int":
        return int(round(float(value)))
    if kind in ("money", "decimal"):
        return _round(float(value), 2)
    value = value.item() if hasattr(value, "item") else value
    return int(value) if isinstance(value, float) and value.is_integer() else value     # 12.0 -> 12 for menus


def form_to_features(form):
    """The model's 31 inputs from the form. Derived inputs use the pipeline's formulas and rounding."""
    features = {k: form[k] for k in INPUT_LABELS if k not in DERIVED}
    features["avg_order_value"] = _round(form["monetary_total"] / form["frequency"], 2)
    features["session_trend"] = _round((form["sessions_90d"] + 1) / (form["sessions_prev_90d"] + 1), 3)
    received = form["emails_received_90d"]
    features["email_open_rate"] = _round(form["emails_opened_90d"] / received, 4) if received else 0.0
    features["email_click_rate"] = _round(form["emails_clicked_90d"] / received, 4) if received else 0.0
    return features


def features_to_form(row):
    """Form values for a customer whose 31 model inputs are known (the reverse of form_to_features)."""
    form = {k: _plain(row[k], FIELD[k]["kind"]) for k in FIELD if k in row}
    form["sessions_prev_90d"] = max(0, int(round((row["sessions_90d"] + 1) / row["session_trend"] - 1)))
    received = int(row["emails_received_90d"])
    form["emails_opened_90d"] = int(round(row["email_open_rate"] * received))
    form["emails_clicked_90d"] = int(round(row["email_click_rate"] * received))
    return form


def check_inputs(form):
    """Combinations that cannot happen. Every real customer passes (tested); each message says what to fix."""
    f, problems = form, []
    if f["orders_last_90d"] > f["frequency"]:
        problems.append("Orders in the last 90 days can't be more than total orders.")
    if f["spend_last_90d"] > f["monetary_total"]:
        problems.append("Spend in the last 90 days can't be more than total spent.")
    if f["recency_days"] > f["tenure_days"]:
        problems.append("Days since last order can't be more than days since first order.")
    if f["frequency"] == 1 and f["recency_days"] != f["tenure_days"]:
        problems.append("With only one order, days since first order and days since last order must be the same.")
    if f["orders_last_90d"] >= 1 and f["recency_days"] >= 90:
        problems.append("An order in the last 90 days means the last order was under 90 days ago: lower days since "
                        "last order, or set orders in the last 90 days to 0.")
    if f["orders_last_90d"] == 0 and f["recency_days"] < 90:
        problems.append(f"The last order was {f['recency_days']} days ago, inside the last 90 days, so orders in the "
                        "last 90 days must be at least 1.")
    if f["orders_last_90d"] == 0 and f["spend_last_90d"] > 0:
        problems.append("Spend in the last 90 days needs at least one order in the last 90 days.")
    if f["orders_last_90d"] >= 1 and f["spend_last_90d"] == 0:
        problems.append("Orders in the last 90 days need spend in the last 90 days above $0.")
    if f["sessions_90d"] == 0 and (f["page_views_90d"] > 0 or f["avg_session_minutes"] > 0):
        problems.append("With no site visits in the last 90 days, pages viewed and minutes per visit must be 0.")
    if f["sessions_90d"] >= 1 and f["days_since_last_session"] >= 90:
        problems.append("A site visit in the last 90 days means the last visit was under 90 days ago: lower days "
                        "since last site visit, or set site visits to 0.")
    if f["sessions_90d"] == 0 and f["days_since_last_session"] < 90:
        problems.append(f"The last site visit was {f['days_since_last_session']} days ago, inside the last 90 days, "
                        "so site visits must be at least 1.")
    if f["emails_opened_90d"] > f["emails_received_90d"] or f["emails_clicked_90d"] > f["emails_received_90d"]:
        problems.append("Emails opened and emails clicked can't be more than emails received.")
    return problems


def format_input(name, value):
    """A model input as a person would write it."""
    if isinstance(value, str):
        return value
    if name in MONEY_INPUTS:
        return f"${value:,.2f}"
    if name in RATE_INPUTS:
        return f"{value:.0%}"
    if name == "Frequency_Numeric":
        return f"{FREQUENCY_LABELS.get(int(value), int(value))} ({int(value)})"
    if name == "session_trend":
        return f"{value:.2f}x"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def outside_training(features, bundle):
    """Inputs beyond the training range. Tree models treat them like the nearest edge of that range."""
    notes = []
    for name in bundle["numeric"]:
        low, high = bundle["ranges"][name]
        if not low <= features[name] <= high:
            edge = low if features[name] < low else high
            notes.append(f"{INPUT_LABELS[name]} is {format_input(name, features[name])}; training customers ranged "
                         f"from {format_input(name, low)} to {format_input(name, high)}, so the model treats it as "
                         f"{format_input(name, edge)}.")
    return notes


def explain(features, bundle):
    """For each input: how much this customer's prediction changes if that one input were typical instead.

    "Typical" is the training median (numbers) or most common value (categories), saved in the bundle. Inputs are
    changed one at a time, so the effects don't add up to the total; they show which inputs matter for this customer.
    Positive effect = this customer's actual value raises the prediction compared with a typical value."""
    names = bundle["features"]
    rows = [dict(features)] + [{**features, name: bundle["defaults"][name]} for name in names]
    X = pd.DataFrame(rows)[names]
    clv = np.clip(bundle["spend_model"].predict(X), 0, None)
    churn = bundle["churn_model"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "input": names,
        "label": [INPUT_LABELS[n] for n in names],
        "this_customer": [format_input(n, features[n]) for n in names],
        "typical": [format_input(n, bundle["defaults"][n]) for n in names],
        "clv_effect": clv[0] - clv[1:],
        "churn_effect": churn[0] - churn[1:],
    })
    return out


def load_current_customers():
    """Every customer's 31 inputs as of the latest data, built with clv_pipeline.py's own functions, so a looked-up
    customer gets exactly the inputs the pipeline scored. Reading the Excel file takes 10 to 20 seconds."""
    import clv_pipeline as pipeline                       # imported here: only needed for looking customers up

    customers, orders, events = pipeline.load_data(HERE / pipeline.CONFIG["data_file"])
    data_end = max(orders["Transaction Date"].max(), events["Event Date"].max())
    table = pipeline.build_customer_table(customers, orders, events, data_end, pipeline.CONFIG["window_days"])
    return table.set_index("Customer ID")[pipeline.FEATURES], str(data_end.date())


def tier_reason(clv, bundle):
    high, low = bundle["tier_high_min"], bundle["tier_low_below"]
    if clv >= high:
        return f"predicted spend of ${clv:,.2f} is at or above the High tier line (${high:,.2f})"
    if clv >= low:
        return f"predicted spend of ${clv:,.2f} is between the Low line (${low:,.2f}) and the High line (${high:,.2f})"
    return f"predicted spend of ${clv:,.2f} is below one typical order (${low:,.2f})"


ACTIONS = {
    "Protect": "VIP treatment: early access, free shipping, a thank-you. No blanket discounts: they buy anyway.",
    "Grow": "Encourage the next order: recommendations, loyalty points, a subscription offer.",
    "Retain now": "Valuable but likely to leave: a personal retention offer, and fix any open support issue. "
                  "This is where the retention budget goes first.",
    "Monitor": "Low-cost automated emails and one win-back attempt; don't spend much here.",
}
ACTION_ORDER = ["Protect", "Grow", "Retain now", "Monitor"]
TIER_ORDER = ["High", "Medium", "Low"]
