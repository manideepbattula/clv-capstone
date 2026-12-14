"""Predictive CLV engine: the whole project as one pipeline (Week 13).

Raw Excel file -> leak-free customer table -> train/test split -> model selection by cross-validation ->
one look at the test set -> value tiers -> production models -> scores for every customer today.
Every run is logged to MLflow: settings, metrics, files and models, with one nested run per candidate model.

Run it (from this folder, about 3 minutes):
    python clv_pipeline.py            full run: compares and tunes every candidate model
    python clv_pipeline.py --quick    reuses the choices of the last full run (read back from MLflow); about 1 minute

See the run history:
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001      then open http://127.0.0.1:5001
    (port 5001 because Macs use port 5000 for AirPlay)
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score, mean_absolute_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

try:
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
except ImportError:
    sys.exit("MLflow is not installed. Run:  pip install mlflow   and try again.")

HERE = Path(__file__).resolve().parent
os.chdir(HERE)

# ---------------------------------------------------------------- settings (one place for every choice)
CONFIG = {
    "data_file": "data/Capstone_Data_Complete.xlsx",
    "cutoff": "2026-03-28",        # "today" for the labelled snapshot: features up to here, labels after it
    "horizon_days": 180,           # labels: the 180 days after the cutoff
    "window_days": 90,             # recent-activity window for engagement and "last 90 days" features
    "test_size": 0.30,
    "seed": 42,
    "high_share": 0.80,            # High tier = customers making up 80% of predicted revenue (Week 11)
    "risk_cutoff": 0.50,           # churn probability that counts as "likely to leave"
    "experiment": "CLV capstone pipeline",
    "tracking_uri": "sqlite:///mlflow.db",
}
OUT, MODEL_DIR = Path("outputs"), Path("models")
AMOUNT, DAY = "Purchase Amount (USD)", pd.Timedelta(days=1)
GROUP_ORDER = ["Champions", "Loyal", "New or promising", "Needs attention", "At risk", "Lost"]
EVENT_TYPES = ["session", "email_sent", "email_open", "email_click", "cart_abandon", "wishlist_add", "support_ticket"]

PURCHASE = ["recency_days", "frequency", "monetary_total", "avg_order_value", "tenure_days", "orders_last_90d",
            "spend_last_90d"]
ENGAGEMENT = ["sessions_90d", "avg_session_minutes", "page_views_90d", "cart_abandons_90d", "wishlist_adds_90d",
              "support_tickets_90d", "emails_received_90d", "email_open_rate", "email_click_rate",
              "days_since_last_session", "session_trend"]
PROFILE_NUM = ["Age", "Purchase Amount (USD)", "Review Rating", "Frequency_Numeric"]
PROFILE_CAT = ["Gender", "Category", "Season", "Subscription Status", "Discount Applied", "Promo Code Used",
               "Payment Method", "Shipping Type", "Size"]
NUMERIC = PURCHASE + ENGAGEMENT + PROFILE_NUM
FEATURES = NUMERIC + PROFILE_CAT
LABELS = ["future_orders_180d", "future_spend_180d", "churned"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- step 1: load and validate the raw data
def load_data(path):
    sheets = pd.read_excel(path, sheet_name=["Customers", "Orders", "Events"])
    customers, orders, events = sheets["Customers"], sheets["Orders"], sheets["Events"]
    orders["Transaction Date"] = pd.to_datetime(orders["Transaction Date"])
    events["Event Date"] = pd.to_datetime(events["Event Date"])
    assert customers["Customer ID"].is_unique, "A Customer ID repeats in the Customers sheet"
    assert orders["Transaction ID"].is_unique and events["Event ID"].is_unique, "An order or event ID repeats"
    assert orders["Transaction Date"].notna().all() and orders[AMOUNT].notna().all(), "Orders with no date or amount"
    assert orders["Customer ID"].isin(customers["Customer ID"]).all(), "Orders for an unknown customer"
    assert events["Customer ID"].isin(customers["Customer ID"]).all(), "Events for an unknown customer"
    return customers, orders, events


# ---------------------------------------------------------------- step 2: features and labels (Weeks 4-5)
def rfm_features(orders, cutoff, window_days):
    past = orders[orders["Transaction Date"] <= cutoff]                     # leakage guard: the future is dropped
    g = past.groupby("Customer ID")
    f = pd.DataFrame({"last_order_date": g["Transaction Date"].max(), "first_order_date": g["Transaction Date"].min(),
                      "frequency": g.size(), "monetary_total": g[AMOUNT].sum().round(2)})
    f["recency_days"] = (cutoff - f["last_order_date"]).dt.days
    f["avg_order_value"] = (f["monetary_total"] / f["frequency"]).round(2)
    f["tenure_days"] = (cutoff - f["first_order_date"]).dt.days
    recent = past[past["Transaction Date"] > cutoff - window_days * DAY]
    f["orders_last_90d"] = recent.groupby("Customer ID").size().reindex(f.index, fill_value=0)
    f["spend_last_90d"] = recent.groupby("Customer ID")[AMOUNT].sum().reindex(f.index, fill_value=0).round(2)
    return f


def rfm_scores(f):
    def quintile(values, higher_is_better=True):          # Excel's CEILING(RANK.EQ(x, range, order) / COUNT * 5, 1)
        return np.ceil(values.rank(method="min", ascending=higher_is_better) * 5 / len(values)).astype(int)

    s = pd.DataFrame({"R_Score": quintile(f["recency_days"], False), "F_Score": quintile(f["frequency"]),
                      "M_Score": quintile(f["monetary_total"])}, index=f.index)
    s["RFM_Segment"] = s["R_Score"].astype(str) + s["F_Score"].astype(str) + s["M_Score"].astype(str)
    s["RFM_Total"] = s[["R_Score", "F_Score", "M_Score"]].sum(axis=1)
    r, fr = s["R_Score"], s["F_Score"]
    rules = [(r >= 4) & (fr >= 4), (r >= 3) & (fr >= 3), r >= 4, r == 3, fr >= 3]
    s["RFM_Group"] = np.select(rules, GROUP_ORDER[:5], default="Lost")
    return s


def engagement_features(events, cutoff, window_days):
    past = events[events["Event Date"] <= cutoff]                           # leakage guard
    window = past[past["Event Date"] > cutoff - window_days * DAY]
    before = past[(past["Event Date"] > cutoff - 2 * window_days * DAY) & (past["Event Date"] <= cutoff - window_days * DAY)]
    ids = pd.Index(sorted(past["Customer ID"].unique()), name="Customer ID")
    n = (window.groupby(["Customer ID", "Event Type"]).size().unstack(fill_value=0)
         .reindex(index=ids, columns=EVENT_TYPES, fill_value=0))
    sessions = window[window["Event Type"] == "session"].groupby("Customer ID")
    sent = n["email_sent"].replace(0, np.nan)
    last_session = past[past["Event Type"] == "session"].groupby("Customer ID")["Event Date"].max()
    sessions_before = before[before["Event Type"] == "session"].groupby("Customer ID").size().reindex(ids, fill_value=0)
    f = pd.DataFrame(index=ids)
    f["sessions_90d"] = n["session"]
    f["avg_session_minutes"] = sessions["Session Minutes"].mean().reindex(ids).round(2)
    f["page_views_90d"] = sessions["Page Views"].sum().reindex(ids, fill_value=0).astype(int)
    f["cart_abandons_90d"] = n["cart_abandon"]
    f["wishlist_adds_90d"] = n["wishlist_add"]
    f["support_tickets_90d"] = n["support_ticket"]
    f["emails_received_90d"] = n["email_sent"]
    f["email_open_rate"] = (n["email_open"] / sent).round(4)
    f["email_click_rate"] = (n["email_click"] / sent).round(4)
    f["days_since_last_session"] = (cutoff - last_session).dt.days.reindex(ids)
    f["session_trend"] = ((f["sessions_90d"] + 1) / (sessions_before + 1)).round(3)
    return f


def build_labels(orders, cutoff, ids, horizon_days):
    future = orders[(orders["Transaction Date"] > cutoff) & (orders["Transaction Date"] <= cutoff + horizon_days * DAY)]
    g = future.groupby("Customer ID")
    labels = pd.DataFrame(index=pd.Index(ids, name="Customer ID"))
    labels["future_orders_180d"] = g.size().reindex(labels.index, fill_value=0)
    labels["future_spend_180d"] = g[AMOUNT].sum().reindex(labels.index, fill_value=0).round(2)
    labels["churned"] = (labels["future_orders_180d"] == 0).astype(int)
    return labels


def build_customer_table(customers, orders, events, cutoff, window_days, horizon_days=None):
    """One row per customer as of the cutoff. Labels only when the whole label window is inside the data."""
    rfm = rfm_features(orders, cutoff, window_days)
    rfm = rfm.join(rfm_scores(rfm))
    eng = engagement_features(events, cutoff, window_days)
    no_session_days = (cutoff - events["Event Date"].min()).days + 1        # = no session since tracking began
    table = customers.merge(rfm.drop(columns="first_order_date").reset_index(), on="Customer ID", how="left",
                            validate="one_to_one")
    table.insert(customers.shape[1], "snapshot_date", cutoff)
    table = table.merge(eng.reset_index(), on="Customer ID", how="left", validate="one_to_one")
    counts = ["sessions_90d", "page_views_90d", "cart_abandons_90d", "wishlist_adds_90d", "support_tickets_90d",
              "emails_received_90d"]
    table[counts] = table[counts].fillna(0).astype(int)
    for c in ["avg_session_minutes", "email_open_rate", "email_click_rate"]:
        table[c] = table[c].fillna(0.0)
    table["days_since_last_session"] = table["days_since_last_session"].fillna(no_session_days).astype(int)
    table["session_trend"] = table["session_trend"].fillna(1.0)
    if horizon_days is not None:
        table = table.merge(build_labels(orders, cutoff, table["Customer ID"], horizon_days).reset_index(),
                            on="Customer ID", how="left", validate="one_to_one")
    assert table["Customer ID"].is_unique and table[FEATURES].notna().all().all(), "Blank or duplicate rows"
    return table


# ---------------------------------------------------------------- step 3: models (the Week 9 candidates)
def preprocessor(scale=False):
    return ColumnTransformer([("numeric", StandardScaler() if scale else "passthrough", NUMERIC),
                              ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), PROFILE_CAT)])


def gb_classifier(seed, **settings):
    return Pipeline([("prepare", preprocessor()),
                     ("model", HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **settings))])


def gb_regressor(seed, loss):
    return Pipeline([("prepare", preprocessor()),
                     ("model", HistGradientBoostingRegressor(loss=loss, random_state=seed, early_stopping=False))])


def churn_candidates(seed):
    skewed = ["recency_days", "frequency", "monetary_total", "avg_order_value", "tenure_days", "orders_last_90d",
              "spend_last_90d", "sessions_90d", "page_views_90d", "days_since_last_session"]
    log_skewed = ColumnTransformer([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), skewed)],
                                   remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    return {
        "Logistic regression": Pipeline([("log", log_skewed), ("prepare", preprocessor(scale=True)),
                                         ("model", LogisticRegression(max_iter=2000))]),
        "Random forest": Pipeline([("prepare", preprocessor()),
                                   ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                                    random_state=seed, n_jobs=-1))]),
        "Gradient boosting (default settings)": gb_classifier(seed),
    }


CHURN_GRID = {"model__learning_rate": [0.03, 0.1], "model__max_iter": [200, 400],
              "model__max_leaf_nodes": [4, 7, 15], "model__min_samples_leaf": [20, 50]}


class TwoPartSpend:
    """Spend = P(buy) x expected amount if they buy (Week 9)."""

    def __init__(self, churn_model, amount_model):
        self.churn_model, self.amount_model = churn_model, amount_model

    def fit(self, X, spend):
        self.churn_model.fit(X, (spend == 0).astype(int))
        buyers = spend.to_numpy() > 0
        self.amount_model.fit(X[buyers], spend[buyers])
        return self

    def predict(self, X):
        return (1 - self.churn_model.predict_proba(X)[:, 1]) * self.amount_model.predict(X)


def spend_makers(seed, churn_settings):
    return {
        "Gradient boosting, squared error": lambda: gb_regressor(seed, "squared_error"),
        "Gradient boosting, Poisson loss": lambda: gb_regressor(seed, "poisson"),
        "Random forest": lambda: Pipeline([("prepare", preprocessor()),
                                           ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=5,
                                                                           random_state=seed, n_jobs=-1))]),
        "Two-part (churn model x amount)": lambda: TwoPartSpend(gb_classifier(seed, **churn_settings),
                                                                gb_regressor(seed, "gamma")),
    }


def make_churn_model(name, settings, seed):
    return gb_classifier(seed, **settings) if name == "Gradient boosting (tuned)" else churn_candidates(seed)[name]


def oof_spend(make, X, spend, cv):
    pred = np.zeros(len(X))
    for fit_idx, val_idx in cv.split(X):
        pred[val_idx] = make().fit(X.iloc[fit_idx], spend.iloc[fit_idx]).predict(X.iloc[val_idx])
    return pred


def top20(pred, actual):
    order = np.argsort(-np.asarray(pred), kind="stable")
    actual = np.asarray(actual)
    return actual[order[:int(round(len(actual) * 0.2))]].sum() / actual.sum()


def log_model(model, name, X_example):
    """Log a scikit-learn model to MLflow (works with MLflow 2 and 3)."""
    reqs = [f"scikit-learn=={__import__('sklearn').__version__}", f"pandas=={pd.__version__}", f"numpy=={np.__version__}"]
    # Saved as cloudpickle: these are models this pipeline has just trained, so they are trusted. (MLflow 3's
    # default "skops" format refuses scikit-learn's gradient-boosting trees unless each internal type is listed.)
    kwargs = dict(input_example=X_example, pip_requirements=reqs, serialization_format="cloudpickle")
    try:
        mlflow.sklearn.log_model(model, name=name, **kwargs)
    except TypeError:
        mlflow.sklearn.log_model(model, artifact_path=name, **kwargs)


def last_full_run_choices(client, experiment_id):
    runs = client.search_runs([experiment_id], "tags.mode = 'full' and attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        return None
    p = runs[0].data.params
    return {"churn_model": p["churn_model"], "churn_settings": json.loads(p["churn_settings"]),
            "spend_model": p["spend_model"], "run_id": runs[0].info.run_id}


# ---------------------------------------------------------------- the pipeline
def run(quick=False):
    start = time.time()
    cfg = CONFIG
    seed, cutoff = cfg["seed"], pd.Timestamp(cfg["cutoff"])
    OUT.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    checks = {}

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = MlflowClient()
    exp = client.get_experiment_by_name(cfg["experiment"])
    exp_id = exp.experiment_id if exp else client.create_experiment(
        cfg["experiment"], artifact_location=(HERE / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    reuse = last_full_run_choices(client, exp_id) if quick else None
    if quick and reuse is None:
        log("No earlier full run found in MLflow, so this run does the full model search.")
        quick = False
    mode = "quick" if quick else "full"

    with mlflow.start_run(run_name=f"{mode} run {time.strftime('%Y-%m-%d %H:%M')}") as parent:
        mlflow.set_tags({"mode": mode, "stage": "pipeline"})
        mlflow.log_params({"cutoff": cfg["cutoff"], "horizon_days": cfg["horizon_days"],
                           "window_days": cfg["window_days"], "test_size": cfg["test_size"], "seed": seed,
                           "high_share": cfg["high_share"], "risk_cutoff": cfg["risk_cutoff"],
                           "data_file": cfg["data_file"], "python": sys.version.split()[0],
                           "scikit_learn": __import__("sklearn").__version__, "pandas": pd.__version__})

        # 1. Load
        log("Step 1/8  Loading the raw data")
        customers, orders, events = load_data(cfg["data_file"])
        data_end = max(orders["Transaction Date"].max(), events["Event Date"].max())
        mlflow.log_params({"customers": len(customers), "orders": len(orders), "events": len(events),
                           "data_end": str(data_end.date())})

        # 2. Customer table + leakage test
        log("Step 2/8  Building the leak-free customer table")
        table = build_customer_table(customers, orders, events, cutoff, cfg["window_days"], cfg["horizon_days"])
        no_future = build_customer_table(customers, orders[orders["Transaction Date"] <= cutoff],
                                         events[events["Event Date"] <= cutoff], cutoff, cfg["window_days"])
        checks["No leakage: features identical without any data after the cutoff"] = bool(
            table[FEATURES].equals(no_future[FEATURES]))
        reference = OUT / "Capstone_Customer_Table.xlsx"
        if reference.exists():
            ref = pd.read_excel(reference, sheet_name="Customer table", dtype={"RFM_Segment": str})
            a, b = table.set_index("Customer ID"), ref.set_index("Customer ID").loc[table["Customer ID"]]
            same = all(np.allclose(a[c].astype(float), b[c].astype(float), atol=1e-6) for c in NUMERIC + LABELS) and \
                all((a[c].astype(str) == b[c].astype(str)).all() for c in PROFILE_CAT + ["RFM_Group"])
            checks["Customer table identical to the Weeks 4-5 notebooks"] = bool(same)
        churn_rate = table["churned"].mean()
        mlflow.log_metric("churn_rate", churn_rate)

        # 3. Split
        log("Step 3/8  Splitting 70/30 (stratified on churn)")
        train, test = train_test_split(table, test_size=cfg["test_size"], random_state=seed, stratify=table["churned"])
        # Back into customer-table order (as in the notebooks): row order decides which customers share a
        # cross-validation fold, so without this the folds, and near-tie model choices, would differ.
        train, test = train.sort_index().reset_index(drop=True), test.sort_index().reset_index(drop=True)
        if (OUT / "week7_split.csv").exists():
            saved = pd.read_csv(OUT / "week7_split.csv")
            checks["Split identical to Week 7"] = set(saved.loc[saved["split"] == "train", "Customer ID"]) == set(
                train["Customer ID"])
        X_train, X_test = train[FEATURES], test[FEATURES]
        y_train, y_test = train["churned"], test["churned"]
        s_train, s_test = train["future_spend_180d"], test["future_spend_180d"]
        cv_class = StratifiedKFold(5, shuffle=True, random_state=seed)
        cv_reg = KFold(5, shuffle=True, random_state=seed)

        # 4. Model selection (cross-validation on the training set only), one nested MLflow run per candidate
        log(f"Step 4/8  Choosing models by 5-fold cross-validation ({mode} mode)")
        candidate_rows = []
        if quick:
            churn_name, churn_settings, spend_name = reuse["churn_model"], reuse["churn_settings"], reuse["spend_model"]
            mlflow.set_tag("reused_choices_from_run", reuse["run_id"])
            log(f"          reusing: {churn_name} {churn_settings} | {spend_name}")
        else:
            churn_scores = {}
            for name, model in churn_candidates(seed).items():
                s = cross_validate(model, X_train, y_train, cv=cv_class, scoring=["roc_auc", "accuracy"])
                churn_scores[name] = (s["test_roc_auc"].mean(), s["test_accuracy"].mean(), {})
            search = GridSearchCV(gb_classifier(seed), CHURN_GRID, cv=cv_class, scoring="roc_auc", n_jobs=-1)
            search.fit(X_train, y_train)
            tuned = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            tuned_acc = cross_validate(search.best_estimator_, X_train, y_train, cv=cv_class,
                                       scoring="accuracy")["test_score"].mean()
            churn_scores["Gradient boosting (tuned)"] = (search.best_score_, tuned_acc, tuned)
            churn_name = max(churn_scores, key=lambda k: churn_scores[k][0])
            churn_settings = churn_scores[churn_name][2]
            for name, (auc, acc, settings) in churn_scores.items():
                with mlflow.start_run(run_name=f"churn: {name}", nested=True):
                    mlflow.set_tags({"stage": "candidate", "task": "churn", "chosen": str(name == churn_name)})
                    mlflow.log_params({"model": name, **{k: v for k, v in settings.items()}})
                    mlflow.log_metrics({"cv_auc": auc, "cv_accuracy": acc})
                candidate_rows.append({"Task": "Churn", "Model": name, "CV AUC": auc, "CV accuracy": acc,
                                       "Chosen": name == churn_name})
            spend_scores = {}
            for name, make in spend_makers(seed, churn_settings if churn_name == "Gradient boosting (tuned)" else tuned).items():
                pred = oof_spend(make, X_train, s_train, cv_reg)
                spend_scores[name] = (mean_absolute_error(s_train, pred), float(np.sqrt(np.mean((s_train - pred) ** 2))))
            best_mae, best_rmse = min(v[0] for v in spend_scores.values()), min(v[1] for v in spend_scores.values())
            combined = {k: v[0] / best_mae + v[1] / best_rmse for k, v in spend_scores.items()}
            spend_name = min(combined, key=combined.get)
            for name, (mae, rmse) in spend_scores.items():
                with mlflow.start_run(run_name=f"spend: {name}", nested=True):
                    mlflow.set_tags({"stage": "candidate", "task": "spend", "chosen": str(name == spend_name)})
                    mlflow.log_param("model", name)
                    mlflow.log_metrics({"cv_mae": mae, "cv_rmse": rmse, "combined_score": combined[name]})
                candidate_rows.append({"Task": "Future spend", "Model": name, "CV MAE ($)": mae, "CV RMSE ($)": rmse,
                                       "Combined score": combined[name], "Chosen": name == spend_name})
            log(f"          chosen: {churn_name} {churn_settings} | {spend_name}")
        mlflow.log_params({"churn_model": churn_name, "churn_settings": json.dumps(churn_settings, sort_keys=True),
                           "spend_model": spend_name})
        makers = spend_makers(seed, churn_settings)

        # 5. Fit on the training set, score the test set once
        log("Step 5/8  Training on the training set and scoring the test set once")
        churn_model = make_churn_model(churn_name, churn_settings, seed).fit(X_train, y_train)
        spend_model = makers[spend_name]().fit(X_train, s_train)
        p_test = churn_model.predict_proba(X_test)[:, 1]
        flag = (p_test >= cfg["risk_cutoff"]).astype(int)
        spend_pred = np.clip(spend_model.predict(X_test), 0, None)
        threshold = max(np.unique(train["recency_days"]),
                        key=lambda c: ((train["recency_days"] > c).astype(int) == y_train).mean())
        s1 = test["spend_last_90d"] * 2
        metrics = {
            "test_accuracy": accuracy_score(y_test, flag), "test_precision": precision_score(y_test, flag),
            "test_recall": recall_score(y_test, flag), "test_f1": f1_score(y_test, flag),
            "test_roc_auc": roc_auc_score(y_test, p_test), "test_pr_auc": average_precision_score(y_test, p_test),
            "test_brier": brier_score_loss(y_test, p_test),
            "test_mae": mean_absolute_error(s_test, spend_pred),
            "test_rmse": float(np.sqrt(np.mean((s_test - spend_pred) ** 2))),
            "test_rank_correlation": pd.Series(spend_pred).corr(s_test, method="spearman"),
            "test_top20_capture": top20(spend_pred, s_test),
            "baseline_recency_accuracy": accuracy_score(y_test, (test["recency_days"] > threshold).astype(int)),
            "baseline_recency_auc": roc_auc_score(y_test, test["recency_days"]),
            "baseline_s1_mae": mean_absolute_error(s_test, s1),
            "baseline_s1_rmse": float(np.sqrt(np.mean((s_test - s1) ** 2))),
        }
        mlflow.log_metrics(metrics)
        checks["Main model beats the baselines (AUC, accuracy, MAE)"] = bool(
            metrics["test_roc_auc"] > metrics["baseline_recency_auc"]
            and metrics["test_accuracy"] > metrics["baseline_recency_accuracy"]
            and metrics["test_mae"] < metrics["baseline_s1_mae"])
        if (OUT / "week9_test_results.csv").exists():
            w9 = pd.read_csv(OUT / "week9_test_results.csv").set_index("Metric")["Week 9 main model"]
            checks["Test results identical to the Week 9 notebook"] = bool(
                np.isclose(w9["ROC AUC"], metrics["test_roc_auc"], atol=1e-4)
                and np.isclose(w9["MAE ($)"], metrics["test_mae"], atol=0.01))
        test_out = test[["Customer ID", "churned", "future_spend_180d"]].assign(
            churn_probability=p_test.round(4), spend_predicted=spend_pred.round(2))

        # 6. Value tiers (Week 11 rules), cut-offs from out-of-fold training predictions
        log("Step 6/8  Setting the value tiers")
        oof = np.clip(oof_spend(makers[spend_name], X_train, s_train, cv_reg), 0, None)
        ranked = np.sort(oof)[::-1]
        n_high = int(np.searchsorted(np.cumsum(ranked) / ranked.sum(), cfg["high_share"])) + 1
        high_min = float(np.floor(ranked[n_high - 1] * 100) / 100)
        train_orders = orders[(orders["Transaction Date"] <= cutoff) & orders["Customer ID"].isin(train["Customer ID"])]
        low_below = round(float(train_orders[AMOUNT].median()), 2)

        def tier(pred):
            return np.where(pred >= high_min, "High", np.where(pred >= low_below, "Medium", "Low"))

        test_out["value_tier"] = tier(spend_pred)
        for k in ["High", "Medium", "Low"]:
            m = test_out["value_tier"] == k
            mlflow.log_metrics({f"tier_{k.lower()}_share": m.mean(),
                                f"tier_{k.lower()}_revenue_share": s_test[m.to_numpy()].sum() / s_test.sum(),
                                f"tier_{k.lower()}_churn": y_test[m.to_numpy()].mean()})
        mlflow.log_params({"tier_high_min": high_min, "tier_low_below": low_below})
        if (OUT / "week11_tier_rules.csv").exists():
            rules = pd.read_csv(OUT / "week11_tier_rules.csv").set_index("Tier")["Min predicted CLV ($)"]
            checks["Tier cut-offs identical to the Week 11 notebook"] = bool(
                abs(rules["High"] - high_min) < 0.01 and abs(rules["Medium"] - low_below) < 0.01)

        # 7. Production models: refit on every labelled customer, then score everyone as of the latest data
        log("Step 7/8  Refitting on all labelled customers and scoring everyone as of the latest data")
        prod_churn = make_churn_model(churn_name, churn_settings, seed).fit(table[FEATURES], table["churned"])
        prod_spend = makers[spend_name]().fit(table[FEATURES], table["future_spend_180d"])
        current = build_customer_table(customers, orders, events, data_end, cfg["window_days"])
        p_now = prod_churn.predict_proba(current[FEATURES])[:, 1]
        clv_now = np.clip(prod_spend.predict(current[FEATURES]), 0, None)
        scores = current[["Customer ID"]].assign(
            as_of=str(data_end.date()), churn_probability=p_now.round(4), predicted_clv_180d=clv_now.round(2),
            value_tier=tier(clv_now), likely_to_leave=p_now >= cfg["risk_cutoff"])
        scores["recommended_action"] = np.select(
            [scores["value_tier"] == "Low", scores["likely_to_leave"], scores["value_tier"] == "High"],
            ["Monitor", "Retain now", "Protect"], default="Grow")
        for k, v in scores["recommended_action"].value_counts().items():
            mlflow.log_metric(f"current_{k.lower().replace(' ', '_')}_customers", int(v))

        bundle = {
            "churn_model": prod_churn, "spend_model": prod_spend, "features": FEATURES, "numeric": NUMERIC,
            "categorical": PROFILE_CAT, "tier_high_min": high_min, "tier_low_below": low_below,
            "risk_cutoff": cfg["risk_cutoff"],
            "defaults": {**table[NUMERIC].median().to_dict(), **table[PROFILE_CAT].mode().iloc[0].to_dict()},
            "ranges": {c: (float(table[c].min()), float(table[c].max())) for c in NUMERIC},
            "categories": {c: sorted(table[c].astype(str).unique()) for c in PROFILE_CAT},
            "trained_on": f"{len(table):,} customers, features as of {cfg['cutoff']}, outcomes to "
                          f"{(cutoff + cfg['horizon_days'] * DAY).date()}",
            "churn_model_name": churn_name, "spend_model_name": spend_name, "mlflow_run_id": parent.info.run_id,
            "versions": {"scikit-learn": __import__("sklearn").__version__, "pandas": pd.__version__},
        }
        joblib.dump(bundle, MODEL_DIR / "production_bundle.joblib")
        reloaded = joblib.load(MODEL_DIR / "production_bundle.joblib")
        checks["Production bundle reloads and predicts"] = bool(np.allclose(
            reloaded["churn_model"].predict_proba(current[FEATURES].head(50))[:, 1], p_now[:50]))

        # 8. Save, log to MLflow, report
        log("Step 8/8  Saving results and logging them to MLflow")
        files = {
            "week13_test_predictions.csv": test_out,
            "week13_customer_scores_current.csv": scores,
            "week13_metrics.csv": pd.DataFrame({"Metric": list(metrics), "Value": list(metrics.values())}),
        }
        if candidate_rows:
            files["week13_candidates.csv"] = pd.DataFrame(candidate_rows)
        for name, df in files.items():
            df.to_csv(OUT / name, index=False)
            mlflow.log_artifact(str(OUT / name), artifact_path="results")
        mlflow.log_dict({"high_min": high_min, "low_below": low_below, "risk_cutoff": cfg["risk_cutoff"]},
                        "results/tier_rules.json")
        if not isinstance(prod_spend, TwoPartSpend):
            log_model(prod_spend, "spend_model", current[FEATURES].head(3))
        else:
            log_model(prod_spend.amount_model, "spend_amount_model", current[FEATURES].head(3))
        log_model(prod_churn, "churn_model", current[FEATURES].head(3))

        seconds = time.time() - start
        all_ok = all(checks.values())
        mlflow.log_metrics({"pipeline_seconds": seconds, "checks_passed": sum(checks.values()),
                            "checks_total": len(checks)})
        report = [f"# Pipeline run ({mode}), {time.strftime('%Y-%m-%d %H:%M')}", "",
                  f"MLflow run id: `{parent.info.run_id}`  |  {seconds:.0f} seconds", "",
                  f"* Churn model: {churn_name} {churn_settings or ''}", f"* Spend model: {spend_name}",
                  f"* Test set ({len(test):,} customers): AUC {metrics['test_roc_auc']:.3f}, accuracy "
                  f"{metrics['test_accuracy']:.1%}, MAE ${metrics['test_mae']:,.0f}, RMSE ${metrics['test_rmse']:,.0f}",
                  f"* Baselines: recency rule AUC {metrics['baseline_recency_auc']:.3f}, last-90-day pace MAE "
                  f"${metrics['baseline_s1_mae']:,.0f}",
                  f"* Tiers: High = predicted CLV ${high_min:,.2f} or more; Low = under ${low_below:,.2f}",
                  f"* Customers scored as of {data_end.date()}: "
                  + ", ".join(f"{k} {v:,}" for k, v in scores['recommended_action'].value_counts().items()), "",
                  "## Checks", ""] + [f"* {'PASS' if ok else 'FAIL'}: {name}" for name, ok in checks.items()]
        (OUT / "week13_pipeline_report.md").write_text("\n".join(report) + "\n")
        mlflow.log_artifact(str(OUT / "week13_pipeline_report.md"), artifact_path="results")
        mlflow.set_tag("all_checks_passed", str(all_ok))

    print("\n".join(report))
    log(f"Done in {seconds:.0f} s. All checks passed: {all_ok}")
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the CLV pipeline end to end and log it to MLflow.")
    parser.add_argument("--quick", action="store_true", help="reuse the last full run's model choices")
    ok = run(quick=parser.parse_args().quick)
    sys.exit(0 if ok else 1)
