"""Week 14: Customer Lifetime Value dashboard.

Type in a customer's details, or pick an existing customer, and the dashboard returns the predicted spend over the
next 6 months (CLV), the chance of no order in that time, the value tier and the recommended action, plus what drives
the prediction and where the customer sits among everyone else. Every prediction goes through
clv_scoring.score_customer(), so it is also logged to MLflow as a trace (when the MLflow server is running).

Run it from this folder, after `python clv_pipeline.py` has saved models/production_bundle.joblib:
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001     terminal 1 (optional: keeps a trace of each prediction)
    streamlit run dashboard.py                                         terminal 2, then open http://localhost:8501
"""
import os
import urllib.request

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

import clv_scoring
import dashboard_logic as logic
from dashboard_logic import ACTION_ORDER, ACTIONS, BUYING, PROFILE, TIER_ORDER, WEB

st.set_page_config(page_title="CLV Dashboard", page_icon=":material/monitoring:", layout="wide")
if tuple(int(n) for n in st.__version__.split(".")[:2]) < (1, 68):    # the version this dashboard was tested with
    st.error(f"This dashboard needs Streamlit 1.68 or newer (this computer has {st.__version__}). In a terminal, run "
             "`pip install -U streamlit`, then start the dashboard again.")
    st.stop()

NEW, EXISTING = "A new customer", "An existing customer"
TIER_COLORS = ["#1757ac", "#338ced", "#84b9f3"]        # High, Medium, Low: one blue ramp, darker = more value
HELPS, HURTS = "#257de0", "#ec4647"                     # driver chart: good for the business / bad for it
HIGHLIGHT, MUTED = "#f47230", "#8a8a8a"


# ---------------------------------------------------------------- loading (each runs once, then is kept in memory)
@st.cache_resource(show_spinner=False)
def get_bundle():
    if not clv_scoring.BUNDLE_PATH.exists():
        return None
    return joblib.load(clv_scoring.BUNDLE_PATH)


@st.cache_resource(show_spinner=False)
def start_tracing():
    """Connect to the MLflow server once. If it isn't running, predictions still work, just without traces."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", clv_scoring.DEFAULT_TRACKING_URI)
    experiment_id = os.environ.get("MLFLOW_EXPERIMENT_ID", clv_scoring.DEFAULT_EXPERIMENT_ID)
    mlflow.tracing.enable()
    try:
        if uri.startswith("http"):                      # quick check first: MLflow itself retries for minutes
            urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=2).read()
        uri, experiment_id = clv_scoring.configure_tracing()
        return {"on": True, "uri": uri.rstrip("/"), "experiment_id": str(experiment_id)}
    except Exception as error:                          # server down, or experiment missing: carry on untraced
        mlflow.tracing.disable()
        return {"on": False, "uri": uri, "experiment_id": str(experiment_id),
                "why": f"{type(error).__name__}: {error}"[:300]}


@st.cache_data(show_spinner=False)
def saved_scores():
    return pd.read_csv(logic.SCORES_PATH)


@st.cache_data(show_spinner=False)
def current_customers():
    return logic.load_current_customers()


def money(x):
    return f"${x:,.2f}"


def money_short(x):
    if abs(x) >= 999_500:                               # so $999,800 reads $1.00M, not $1,000k
        return f"${x / 1e6:,.2f}M"
    return f"${x / 1e3:,.0f}k" if abs(x) >= 1e3 else money(x)


def ui_link(tracing, path):
    return f"{tracing['uri']}/#/experiments/{tracing['experiment_id']}/{path}"


# ---------------------------------------------------------------- charts
def value_risk_chart(scores, bundle, highlight=None):
    """Every customer: chance of no order (x) against predicted spend (y). The dashed lines are the action rules."""
    high, low = bundle["tier_high_min"], bundle["tier_low_below"]
    top = float(max(6000, scores["predicted_clv_180d"].max(), highlight["clv"] if highlight else 0))
    data = scores.assign(spend=scores["predicted_clv_180d"].map(money),
                         chance=scores["churn_probability"].map(lambda p: f"{p:.0%}"))
    x = alt.X("churn_probability:Q", title="Chance of no order in the next 6 months",
              scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=False))
    y = alt.Y("predicted_clv_180d:Q", title="Predicted spend, next 6 months",
              scale=alt.Scale(type="symlog", constant=10, domain=[0, top]),
              axis=alt.Axis(values=[0, 10, 50, 100, 500, 1000, 5000], format="$,.0f", gridOpacity=0.4))
    points = alt.Chart(data).mark_circle(size=22, opacity=0.5).encode(
        x=x, y=y,
        color=alt.Color("value_tier:N", title="Value tier", scale=alt.Scale(domain=TIER_ORDER, range=TIER_COLORS),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("Customer ID:N", title="Customer"), alt.Tooltip("spend:N", title="Predicted spend"),
                 alt.Tooltip("chance:N", title="Chance of no order"), alt.Tooltip("value_tier:N", title="Tier"),
                 alt.Tooltip("recommended_action:N", title="Action")])
    rule_style = dict(color=MUTED, strokeDash=[4, 3], strokeWidth=1)
    h_rules = alt.Chart(pd.DataFrame({"y": [high, low]})).mark_rule(**rule_style).encode(y="y:Q")
    v_rule = alt.Chart(pd.DataFrame({"x": [bundle["risk_cutoff"]]})).mark_rule(**rule_style).encode(x="x:Q")
    labels = pd.DataFrame([
        {"x": 0.015, "y": top * 0.62, "text": "Protect", "side": "left"},
        {"x": 0.015, "y": 160, "text": "Grow", "side": "left"},
        {"x": 0.015, "y": 18, "text": "Monitor", "side": "left"},
        {"x": 0.985, "y": top * 0.62, "text": "Retain now", "side": "right"},
        {"x": 0.985, "y": 160, "text": "Retain now", "side": "right"},
    ])
    layers = [points, h_rules, v_rule]
    for side in ("left", "right"):                      # each label twice: a white outline first, so dots can't hide it
        for halo in (True, False):
            style = dict(stroke="white", strokeWidth=4, strokeJoin="round") if halo else {}
            layers.append(alt.Chart(labels[labels["side"] == side]).mark_text(
                align=side, fontSize=12, fontWeight="bold", color="#444444", **style).encode(
                x="x:Q", y="y:Q", text="text:N"))
    if highlight:
        spot = pd.DataFrame([{"churn_probability": highlight["churn"], "predicted_clv_180d": highlight["clv"],
                              "label": "This customer"}])
        layers.append(alt.Chart(spot).mark_point(filled=True, size=280, color=HIGHLIGHT, stroke="white",
                                                 strokeWidth=2, opacity=1).encode(x=x, y=y))
        align, dx = ("right", -14) if highlight["churn"] > 0.7 else ("left", 14)
        for halo in (True, False):
            style = dict(stroke="white", strokeWidth=4, strokeJoin="round") if halo else {}
            layers.append(alt.Chart(spot).mark_text(align=align, dx=dx, fontSize=13, fontWeight="bold",
                                                    color="#191919", **style).encode(x=x, y=y, text="label:N"))
    return alt.layer(*layers).properties(height=400)


def driver_chart(top, measure):
    """Top inputs for this customer: change in the prediction versus a typical value, one input at a time."""
    if measure == "spend":
        df = top.assign(effect=top["clv_effect"], good=top["clv_effect"] >= 0,
                        text=top["clv_effect"].map(lambda v: f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"))
        good_label, bad_label, title, fmt = "Raises predicted spend", "Lowers predicted spend", \
            "Change in predicted spend vs a typical value", "$,.0f"
    else:
        points = top["churn_effect"] * 100
        df = top.assign(effect=points, good=points <= 0,
                        text=points.map(lambda v: f"{'+' if v >= 0 else '-'}{abs(v):.0f} pts"))
        good_label, bad_label, title, fmt = "Lowers the chance of no order", "Raises the chance of no order", \
            "Change in chance of no order vs a typical value (percentage points)", ",.0f"
    df["direction"] = np.where(df["good"], good_label, bad_label)
    low, high = min(0.0, float(df["effect"].min())), max(0.0, float(df["effect"].max()))
    pad = (high - low) * 0.22 or 1.0                    # room for the value labels at both ends
    x = alt.X("effect:Q", title=title, scale=alt.Scale(domain=[low - (pad if low < 0 else 0), high + pad], nice=True),
              axis=alt.Axis(format=fmt, tickCount=6))
    y = alt.Y("label:N", sort=df["label"].tolist(), title=None, axis=alt.Axis(labelLimit=240))
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=x, y=y,
        color=alt.Color("direction:N", scale=alt.Scale(domain=[good_label, bad_label], range=[HELPS, HURTS]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("label:N", title="Input"), alt.Tooltip("this_customer:N", title="This customer"),
                 alt.Tooltip("typical:N", title="Typical"), alt.Tooltip("text:N", title="Effect")])
    pos = alt.Chart(df[df["effect"] >= 0]).mark_text(align="left", dx=5, color="#191919").encode(x=x, y=y,
                                                                                               text="text:N")
    neg = alt.Chart(df[df["effect"] < 0]).mark_text(align="right", dx=-5, color="#191919").encode(x=x, y=y,
                                                                                                text="text:N")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    return alt.layer(bars, zero, pos, neg).properties(height=44 * len(df) + 40)


def action_chart(scores):
    agg = (scores.groupby("recommended_action")
           .agg(customers=("Customer ID", "size"), spend=("predicted_clv_180d", "sum"))
           .reindex(ACTION_ORDER).fillna(0).reset_index())
    agg["text"] = [f"{money_short(s)} · {int(n):,} customers" for s, n in zip(agg["spend"], agg["customers"])]
    x = alt.X("spend:Q", title="Predicted spend, next 6 months", axis=alt.Axis(format="$~s"),
              scale=alt.Scale(domain=[0, float(agg["spend"].max()) * 1.6]))
    y = alt.Y("recommended_action:N", sort=ACTION_ORDER, title=None)
    bars = alt.Chart(agg).mark_bar(cornerRadiusEnd=4, height=26, color=HELPS).encode(
        x=x, y=y, tooltip=[alt.Tooltip("recommended_action:N", title="Action"),
                           alt.Tooltip("customers:Q", title="Customers", format=","),
                           alt.Tooltip("spend:Q", title="Predicted spend", format="$,.0f")])
    text = bars.mark_text(align="left", dx=6, color="#191919").encode(text="text:N")
    return alt.layer(bars, text).properties(height=260)


# ---------------------------------------------------------------- the form
def field_widget(field, bundle):
    key, label = f"in_{field['key']}", field["label"] + (" ★" if field.get("star") else "")
    help_text = field.get("help")
    if field["kind"] == "choice":
        if field["key"] == "Frequency_Numeric":
            options = list(logic.FREQUENCY_LABELS)
            fmt = logic.FREQUENCY_LABELS.get
        else:
            options, fmt = bundle["categories"][field["key"]], str
        st.selectbox(label, options, key=key, format_func=fmt, help=help_text)
    elif field["kind"] == "int":
        st.number_input(label, min_value=field["min"], max_value=field["max"], step=1, key=key, help=help_text)
    else:
        step = 10.0 if field["kind"] == "money" else 0.1
        st.number_input(label, min_value=field["min"], max_value=field["max"], step=step, format="%.2f", key=key,
                        help=help_text)


def section(title, bundle, note=None):
    fields = [f for f in logic.FORM_FIELDS if f["section"] == title]
    if note:
        st.caption(note)
    for i in range(0, len(fields), 2):
        cols = st.columns(2)
        for col, field in zip(cols, fields[i:i + 2]):
            with col:
                field_widget(field, bundle)


def load_form(values):
    for key, value in values.items():
        st.session_state[f"in_{key}"] = value
    st.session_state.pop("result", None)


def read_form():
    return {f["key"]: st.session_state[f"in_{f['key']}"] for f in logic.FORM_FIELDS}


# ---------------------------------------------------------------- results
def show_result(res, bundle, scores, tracing):
    if res.get("problems"):
        st.error("These inputs can't all be true at once, so there is no prediction yet:\n\n"
                 + "\n".join(f"* {p}" for p in res["problems"]))
        return
    r, prev = res["result"], res.get("previous")
    st.markdown(f"#### Prediction for {res['who']}")
    clv, churn = r["predicted_clv_180d"], r["churn_probability"]

    def delta_money():
        if prev is None:
            return None
        d = clv - prev["predicted_clv_180d"]
        return f"{'+' if d >= 0 else '-'}${abs(d):,.2f} vs previous" if abs(d) >= 0.005 else None

    def delta_points():
        if prev is None:
            return None
        d = (churn - prev["churn_probability"]) * 100
        return f"{'+' if d >= 0 else '-'}{abs(d):.1f} pts vs previous" if abs(d) >= 0.05 else None

    c1, c2 = st.columns(2)
    c1.metric("Predicted spend, next 6 months", money(clv), delta=delta_money(), border=True,
              help="Predicted 6-month customer lifetime value: dollars expected in the next 180 days. It already "
                   "allows for the chance that the customer doesn't come back.")
    c2.metric("Chance of no order (6 months)", f"{churn:.0%}", delta=delta_points(),
              delta_color="inverse", border=True,
              help="Chance the customer places no order at all in the next 180 days, from the churn model. 50% or "
                   "more counts as likely to leave.")
    c3, c4 = st.columns(2)
    c3.metric("Value tier", r["value_tier"], border=True,
              help=f"High: ${bundle['tier_high_min']:,.2f} or more (the customers making up 80% of predicted "
                   f"spend). Low: under ${bundle['tier_low_below']:,.2f} (less than one typical order).")
    c4.metric("Recommended action", r["recommended_action"], border=True)

    with st.container(border=True):
        action = r["recommended_action"]
        st.markdown(f"**{action}:** {ACTIONS[action]}")
        if r["value_tier"] == "Low":
            risk = "Low-tier customers get Monitor whatever their chance of leaving."
        else:
            side = "at or above" if r["likely_to_leave"] else "below"
            risk = f"The chance of no order ({churn:.0%}) is {side} the 50% line for “likely to leave”."
        st.caption(f"Why: {logic.tier_reason(clv, bundle)}. {risk}")

    if res["notes"]:
        with st.expander(f"Note: {len(res['notes'])} input(s) are outside what the model saw in training"):
            st.markdown("\n".join(f"* {n}" for n in res["notes"]))
            st.caption("The model was trained on customers as of 2026-03-28, so today's customers can have longer "
                       "histories than anyone it saw. Tree models can't extrapolate: they treat such a value like "
                       "the nearest edge of the training range.")

    st.markdown("##### What drives this prediction")
    measure = st.radio("Explain", ["Predicted spend", "Chance of no order"], horizontal=True, key="explain_measure",
                       label_visibility="collapsed")
    column = "clv_effect" if measure == "Predicted spend" else "churn_effect"
    exp = res["explanation"]
    top = exp.reindex(exp[column].abs().sort_values(ascending=False).index).head(6)
    small = 1.0 if column == "clv_effect" else 0.005
    if top[column].abs().max() < small:
        st.info("This customer is close to typical on every input, so no single input moves the prediction much.")
    else:
        st.altair_chart(driver_chart(top, "spend" if column == "clv_effect" else "churn"), width="stretch")
        st.caption("Each bar puts one input back to a typical value (the median training customer), keeps everything "
                   "else the same, and shows how much the prediction changes. Inputs interact, so the bars don't add "
                   "up to the total. This shows association, not cause.")
        with st.expander("Show as a table"):
            table = top[["label", "this_customer", "typical"]].copy()
            if column == "clv_effect":
                table["Effect"] = top["clv_effect"].map(lambda v: f"{'+' if v >= 0 else '-'}${abs(v):,.2f}")
            else:
                table["Effect"] = (top["churn_effect"] * 100).map(lambda v: f"{'+' if v >= 0 else '-'}{abs(v):.1f} pts")
            st.dataframe(table.rename(columns={"label": "Input", "this_customer": "This customer",
                                               "typical": "Typical"}), hide_index=True)

    st.markdown("##### Where this customer sits among all customers")
    st.altair_chart(value_risk_chart(scores, bundle, {"clv": clv, "churn": churn}), width="stretch")
    st.caption(f"Each dot is one of the {len(scores):,} current customers (hover for details); the orange dot is the "
               f"customer above. Dashed lines: High tier at ${bundle['tier_high_min']:,.2f}, Low tier below "
               f"${bundle['tier_low_below']:,.2f}, and the 50% chance-of-no-order line.")

    with st.expander("Model input and MLflow trace"):
        if res["trace_id"]:
            st.markdown(f"Logged to MLflow as trace `{res['trace_id']}` in experiment {tracing['experiment_id']}. "
                        f"[Open it in MLflow]({ui_link(tracing, 'traces')}?selectedEvaluationId={res['trace_id']})")
        else:
            st.markdown("Not logged to MLflow: the MLflow server isn't connected (see the sidebar).")
        rows = [{"Model input": logic.INPUT_LABELS[k], "Value": logic.format_input(k, v)}
                for k, v in res["features"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=300)


def predict(form, context, bundle, tracing, original):
    problems = logic.check_inputs(form)
    if problems:
        st.session_state["result"] = {"problems": problems}
        return
    features = logic.form_to_features(form)
    if context[0] == "existing":
        edited = any(features[k] != original[k] if isinstance(original[k], str)
                     else abs(float(features[k]) - float(original[k])) > 1e-9 for k in features)
        customer_id = f"{context[1]} (what-if)" if edited else str(context[1])
        who = f"customer {context[1]}" + (", with your changes" if edited else "")
    else:
        customer_id, who = None, "a new customer"
    result = clv_scoring.score_customer(features, customer_id=customer_id, source="dashboard")
    trace_id = mlflow.get_last_active_trace_id(thread_local=True) if tracing["on"] else None
    before = st.session_state.get("result")
    st.session_state["result"] = {
        "result": result, "features": features, "who": who, "trace_id": trace_id,
        "notes": logic.outside_training(features, bundle), "explanation": logic.explain(features, bundle),
        "previous": before["result"] if before and before.get("result") else None,
    }


# ---------------------------------------------------------------- page
bundle = get_bundle()
if bundle is None:
    st.error("The trained models aren't here yet. In a terminal, from this folder, run `python3 clv_pipeline.py` "
             "(about 2 minutes), then reload this page.")
    st.stop()
tracing = start_tracing()
scores = saved_scores()

with st.sidebar:
    st.markdown("### Customer Lifetime Value")
    st.caption("Predictive CLV capstone · Week 14 dashboard")
    st.markdown("**Models in use**")
    st.markdown(f"* Chance of no order: {bundle['churn_model_name']}\n"
                f"* Predicted spend: {bundle['spend_model_name']}\n"
                f"* Trained on {bundle['trained_on']}")
    if tracing["on"]:
        st.markdown(f"* Pipeline run [`{bundle['mlflow_run_id'][:8]}`]({ui_link(tracing, 'runs/' + bundle['mlflow_run_id'])})")
    else:
        st.markdown(f"* Pipeline run `{bundle['mlflow_run_id'][:8]}`")
    st.markdown("**MLflow tracing**")
    if tracing["on"]:
        st.success(f"On: each prediction is saved as a trace in experiment {tracing['experiment_id']}.",
                   icon=":material/check_circle:")
        st.markdown(f"[See the traces]({ui_link(tracing, 'traces')})")
    else:
        st.warning(f"Off: no MLflow server at {tracing['uri']}. Predictions still work. To save traces, run "
                   "`mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` in another terminal, then "
                   "press Try again.", icon=":material/info:")
        if st.button("Try again"):
            start_tracing.clear()
            st.rerun()
    saved = bundle.get("versions", {})
    installed = {"scikit-learn": sklearn.__version__, "pandas": pd.__version__}
    mismatched = [f"{k} {saved[k]} (this computer has {installed[k]})" for k in installed
                  if k in saved and saved[k] != installed[k]]
    if mismatched:
        st.warning("The models were saved with " + ", ".join(mismatched) + ". Re-run `python3 clv_pipeline.py "
                   "--quick` so they match.", icon=":material/warning:")
    st.caption("Data: simulated orders and site activity for the Shopping Trends customers (see the proposal).")

st.title("Customer Lifetime Value Dashboard")
st.caption("Predicts how much each customer will spend in the next 6 months and how likely they are not to order "
           "at all, then recommends what to do.")
tab_score, tab_all, tab_how = st.tabs(["Score a customer", "All customers", "How it works"])

with tab_score:
    form_col, result_col = st.columns([5, 7], gap="large")
    with form_col:
        mode = st.radio("Start from", [NEW, EXISTING], horizontal=True, key="mode")
        original = None
        if mode == EXISTING:
            with st.spinner("Reading the customer data (10 to 20 seconds, first time only)..."):
                table, as_of = current_customers()
            lookup = scores.set_index("Customer ID")
            customer = st.selectbox(
                "Customer", lookup.index.tolist(), key="customer",
                format_func=lambda i: f"Customer {i} · {lookup.at[i, 'value_tier']} tier · "
                                      f"{lookup.at[i, 'recommended_action']}")
            context = ("existing", int(customer))
            original = {k: (v.item() if hasattr(v, "item") else v) for k, v in table.loc[customer].items()}
            start_values = logic.features_to_form(table.loc[customer])
            reset_label = "Reset to this customer's data"
            st.caption(f"The form is filled with this customer's data as of {as_of}. Change anything to ask "
                       "“what if?”")
        else:
            context = ("new",)
            start_values = logic.features_to_form(pd.Series(bundle["defaults"]))
            reset_label = "Reset to typical values"
            st.caption("The form starts at a typical customer (the median of the training customers). Type in the "
                       "customer's details.")
        if st.session_state.get("context") != context:
            load_form(start_values)
            st.session_state["context"] = context
        if st.button(reset_label, icon=":material/restart_alt:"):
            load_form(start_values)

        with st.form("customer_form"):
            st.markdown(f"**{BUYING}**")
            section(BUYING, bundle)
            st.markdown(f"**{WEB}**")
            section(WEB, bundle)
            with st.expander(f"{PROFILE} (survey details; these move predictions only a little)"):
                section(PROFILE, bundle)
            st.caption("★ = one of the five inputs that move predictions most (Week 12).")
            submitted = st.form_submit_button("Predict", type="primary", icon=":material/insights:",
                                              width="stretch")
        if submitted:
            predict(read_form(), context, bundle, tracing, original)

    with result_col:
        if "result" in st.session_state:
            show_result(st.session_state["result"], bundle, scores, tracing)
        else:
            st.info("Fill in the form and press **Predict**. You can start from a typical customer or pick an "
                    "existing one.", icon=":material/arrow_back:")

with tab_all:
    as_of = scores["as_of"].iloc[0]
    st.markdown(f"#### All {len(scores):,} customers, scored as of {as_of}")
    total = scores["predicted_clv_180d"].sum()
    high = scores[scores["value_tier"] == "High"]
    retain = scores[scores["recommended_action"] == "Retain now"]
    cards = [
        ("Customers scored", f"{len(scores):,}", f"as of {as_of}", None),
        ("Total predicted spend", money_short(total), "over the next 6 months",
         "Sum of every customer's predicted spend over the next 6 months (their 6-month CLV)."),
        ("High-tier customers", f"{len(high):,}", f"{high['predicted_clv_180d'].sum() / total:.0%} of predicted spend",
         None),
        ("Retain now", f"{len(retain):,}", f"{money_short(retain['predicted_clv_180d'].sum())} predicted spend at stake",
         "High or Medium tier, with a 50% or higher chance of no order."),
    ]
    for column, (label, value, note, help_text) in zip(st.columns(4), cards):
        with column.container(border=True):
            st.metric(label, value, help=help_text)
            st.caption(note)
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("##### Predicted spend by action")
        st.altair_chart(action_chart(scores), width="stretch")
        for action in ACTION_ORDER:
            st.caption(f"**{action}:** {ACTIONS[action]}")
    with right:
        st.markdown("##### Value against risk")
        st.altair_chart(value_risk_chart(scores, bundle), width="stretch")

    st.markdown("##### Customer list")
    f1, f2, f3 = st.columns([2, 2, 1])
    pick_actions = f1.multiselect("Recommended action", ACTION_ORDER, default=["Retain now"], key="filter_action")
    pick_tiers = f2.multiselect("Value tier", TIER_ORDER, default=TIER_ORDER, key="filter_tier")
    shown = scores[scores["recommended_action"].isin(pick_actions) & scores["value_tier"].isin(pick_tiers)]
    shown = shown.sort_values("predicted_clv_180d", ascending=False)
    f3.metric("Customers in list", f"{len(shown):,}")
    st.dataframe(
        shown.assign(chance=shown["churn_probability"] * 100)[
            ["Customer ID", "predicted_clv_180d", "chance", "value_tier", "recommended_action"]],
        hide_index=True, height=320,
        column_config={"predicted_clv_180d": st.column_config.NumberColumn("Predicted spend, 6 months", format="dollar"),
                       "chance": st.column_config.NumberColumn("Chance of no order", format="%.0f%%"),
                       "value_tier": "Value tier", "recommended_action": "Recommended action"})
    st.download_button("Download this list (CSV)", shown.to_csv(index=False).encode(),
                       file_name=f"customers_{'_'.join(a.lower().replace(' ', '_') for a in pick_actions) or 'none'}.csv",
                       mime="text/csv", icon=":material/download:")
    st.caption("To see why a customer got their score, pick them under Score a customer → An existing customer.")

with tab_how:
    metrics = pd.read_csv(logic.METRICS_PATH).set_index("Metric")["Value"]
    drivers = pd.read_csv(logic.DRIVERS_PATH)
    st.markdown("#### How a prediction is made")
    st.markdown(
        "1. **Inputs.** 31 facts about the customer: buying history (how recently, how often, how much), website and "
        "email activity in the last 90 days, and the survey profile from the Shopping Trends data.\n"
        f"2. **Chance of no order** in the next 6 months, from the churn model: {bundle['churn_model_name'].lower()}.\n"
        f"3. **Predicted spend** in the next 6 months (6-month CLV), from the spend model: "
        f"{bundle['spend_model_name'].lower()}. It is trained on what customers really spent, including $0 for "
        "those who left, so it already allows for the risk of leaving.\n"
        "4. **Value tier and action** from the Week 11 rules below.\n"
        "5. **Logged to MLflow** as a trace: the inputs, each model's output and the final answer.")
    st.markdown("#### How accurate it is")
    st.caption("Measured on the test set: 30% of customers kept aside and never used to train or tune the models.")
    st.table(pd.DataFrame([
        ["Chance of no order", "Ranking quality (ROC AUC, 1.0 = perfect)", f"{metrics['test_roc_auc']:.3f}",
         f"{metrics['baseline_recency_auc']:.3f} (days since last order alone)"],
        ["Chance of no order", "Accuracy at the 50% line", f"{metrics['test_accuracy']:.1%}",
         f"{metrics['baseline_recency_accuracy']:.1%}"],
        ["Predicted spend", "Average error per customer (MAE)", money(metrics["test_mae"]),
         f"{money(metrics['baseline_s1_mae'])} (last 90 days' spend × 2)"],
        ["Predicted spend", "Share of real spend from the top 20% predicted", f"{metrics['test_top20_capture']:.0%}",
         "–"],
    ], columns=["Prediction", "Measure", "Model", "Simple baseline"]).set_index("Prediction"))
    st.markdown("#### Tiers and actions")
    st.table(pd.DataFrame([
        ["High", f"{money(bundle['tier_high_min'])} or more", "The smallest group making up 80% of predicted spend"],
        ["Medium", f"{money(bundle['tier_low_below'])} to {money(bundle['tier_high_min'])}",
         "Expected to buy again, below the High line"],
        ["Low", f"under {money(bundle['tier_low_below'])}", "Less than one typical order (the median order value)"],
    ], columns=["Tier", "Predicted 6-month spend", "Why this line"]).set_index("Tier"))
    st.table(pd.DataFrame([[a, w, ACTIONS[a]] for a, w in zip(ACTION_ORDER, [
        "High tier, chance of no order under 50%", "Medium tier, chance of no order under 50%",
        "High or Medium tier, chance of no order 50% or more", "Low tier"])],
        columns=["Action", "Who", "What to do"]).set_index("Action"))
    st.markdown("#### What drives predicted spend (Week 12)")
    st.table(drivers.head(5)[["Rank", "Driver", "Direction", "What a business can do"]].set_index("Rank"))
    st.markdown("#### Limits to keep in mind")
    st.markdown(
        "* The orders and website activity are **simulated** from the Shopping Trends customers, so real customers "
        "would be noisier and the scores less clean.\n"
        "* The models learned from customers as of 2026-03-28. Inputs beyond anything seen in training are treated "
        "like the nearest edge of the training range; the dashboard flags them.\n"
        "* The drivers show **association, not cause**: offers should be tested (for example with an A/B test) "
        "before rolling them out.\n"
        "* Tier lines and the 50% risk line should be recomputed whenever the models are retrained.")
