"""
train.py
--------
Trains the XGBoost churn model and writes everything the Streamlit app needs
into the `models/` folder.

Run from the project root:   python src/train.py

Pipeline
  1. Load CSV
  2. Split  70% train / 15% validation / 15% test  (stratified)
  3. Fit the preprocessor on TRAIN only (no leakage) -> cleaning + feature engineering
  4. Train XGBoost with early stopping on the validation set
  5. Choose the decision threshold on VALIDATION so recall >= TARGET_RECALL
  6. Report final metrics on the untouched TEST set
  7. Save model (models/churn_model.pkl), preprocessor, metrics, charts' data
  8. Save the cleaned feature table to data/processed/
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # project root (customer-churn-prediction/)
sys.path.insert(0, str(ROOT))

import joblib

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve,
                             accuracy_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.feature_engineering import pretty
from src.preprocessing import CATEGORICAL_COLS, TARGET, ChurnPreprocessor

DATA_PATH = ROOT / "data" / "raw" / "ecommerce_customer_churn_dataset.csv"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "models"
SEED = 42
TARGET_RECALL = 0.85       # we want to catch at least 85% of real churners

PARAMS = dict(
    n_estimators=2000,         # upper bound, early stopping picks the real number
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=3,
    subsample=0.85,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    eval_metric="auc",
    early_stopping_rounds=60,
    random_state=SEED,
    n_jobs=-1,
)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns | churn rate {df[TARGET].mean():.1%}")

    # ---------------------------------------------------------------- split
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df[TARGET], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df[TARGET], random_state=SEED)

    # ------------------------------------------------------- preprocessing
    pre = ChurnPreprocessor().fit(train_df)
    X_train, y_train = pre.transform(train_df), train_df[TARGET].values
    X_val, y_val = pre.transform(val_df), val_df[TARGET].values
    X_test, y_test = pre.transform(test_df), test_df[TARGET].values
    print(f"Model features: {X_train.shape[1]}")

    # ------------------------------------------------------------- training
    model = XGBClassifier(**PARAMS)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"Best iteration: {model.best_iteration}")

    # ------------------------------------------- threshold (chosen on VAL)
    val_proba = model.predict_proba(X_val)[:, 1]
    prec, rec, thr = precision_recall_curve(y_val, val_proba)
    ok = np.where(rec[:-1] >= TARGET_RECALL)[0]
    threshold = float(thr[ok[-1]]) if len(ok) else 0.5   # highest threshold that still hits the recall goal
    print(f"Decision threshold: {threshold:.3f} (recall target {TARGET_RECALL:.0%} on validation)")

    # ------------------------------------------------- final test metrics
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    fpr, tpr, _ = roc_curve(y_test, proba)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "threshold": round(threshold, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_train": int(len(train_df)), "n_val": int(len(val_df)), "n_test": int(len(test_df)),
        "churn_rate": round(float(df[TARGET].mean()), 4),
        "n_features": int(X_train.shape[1]),
        "best_iteration": int(model.best_iteration),
        # downsample the ROC curve so the JSON stays small
        "roc_curve": {"fpr": np.round(fpr[:: max(1, len(fpr) // 150)], 4).tolist(),
                      "tpr": np.round(tpr[:: max(1, len(tpr) // 150)], 4).tolist()},
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "roc_curve"}, indent=2))

    # --------------------------------------------- global feature importance
    imp = pd.Series(model.get_booster().get_score(importance_type="gain"))
    imp = (imp / imp.sum()).sort_values(ascending=False)
    metrics["feature_importance"] = [{"feature": pretty(k), "importance": round(float(v), 4)}
                                     for k, v in imp.head(15).items()]

    # -------------------------------------- risk-tier cut-offs (from probs)
    # Low < 20%  |  Medium 20-50%  |  High >= 50%.  (On the test set, observed
    # churn is roughly 5-10% / 18-34% / 72-98% in these bands, so they are meaningful.)
    metrics["risk_tiers"] = {"low_max": 0.20, "high_min": 0.50}

    # ----------------------------------------------------------------- save
    joblib.dump(model, OUT / "churn_model.pkl")       # main model file
    model.save_model(OUT / "churn_model.json")        # backup copy: plain-text, works across library versions
    pre.save(OUT / "preprocessor.json")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # typical value ranges used by the app's sliders / presets
    clean = pre.clean(df)
    ranges = {c: {"min": float(clean[c].quantile(0.005)), "median": float(clean[c].median()),
                  "max": float(clean[c].quantile(0.995))} for c in pre.medians}
    (OUT / "feature_ranges.json").write_text(json.dumps(ranges, indent=2))

    # ------------------------------------------------ preset customer profiles
    # Built from real data so the "quick profile" buttons in the app are realistic.
    all_proba = model.predict_proba(pre.transform(df))[:, 1]

    def profile(mask) -> dict:
        prof = {c: float(clean.loc[mask, c].median()) for c in pre.medians}
        for cat in CATEGORICAL_COLS:
            prof[cat] = str(df.loc[mask, cat].mode()[0])
        return prof

    high = profile((df[TARGET] == 1) & (all_proba > 0.9))
    vip_mask = (df[TARGET] == 0) & (all_proba < 0.05) & (clean["Total_Purchases"] >= clean["Total_Purchases"].quantile(0.75))
    vip = profile(vip_mask)
    # "Frustrated" = an on-the-fence customer (30-70% risk) who also has lots of
    # support calls, returns and abandoned carts.
    frustrated = profile((all_proba > 0.3) & (all_proba < 0.7))
    frustrated.update({
        "Customer_Service_Calls": float(clean["Customer_Service_Calls"].quantile(0.95)),
        "Cart_Abandonment_Rate": float(clean["Cart_Abandonment_Rate"].quantile(0.90)),
        "Returns_Rate": float(clean["Returns_Rate"].quantile(0.90)),
    })
    (OUT / "presets.json").write_text(json.dumps(
        {"high_risk": high, "vip": vip, "frustrated": frustrated}, indent=2))

    # ---------------------------------------------- dataset insights (charts)
    def rate_by(series) -> list:
        g = df.groupby(series)[TARGET].agg(["mean", "size"]).reset_index()
        g.columns = ["segment", "churn_rate", "customers"]
        g["segment"] = g["segment"].astype(str)
        return [{"segment": r.segment, "churn_rate": round(float(r.churn_rate), 4),
                 "customers": int(r.customers)} for r in g.itertuples()]

    calls_bucket = pd.cut(clean["Customer_Service_Calls"], [-1, 2, 4, 6, 9, 100],
                          labels=["0-2", "3-4", "5-6", "7-9", "10+"])
    days_bucket = pd.cut(clean["Days_Since_Last_Purchase"], [-1, 7, 14, 30, 60, 1000],
                         labels=["0-7", "8-14", "15-30", "31-60", "60+"])
    disc_bucket = pd.cut(clean["Discount_Usage_Rate"], [-1, 10, 20, 30, 40, 60, 100],
                         labels=["0-10%", "10-20%", "20-30%", "30-40%", "40-60%", "60-100%"])
    ltv_bucket = pd.cut(clean["Lifetime_Value"], [-1, 500, 700, 1000, 1500, 2000, 2600, 100000],
                        labels=["<500", "500-700", "700-1k", "1k-1.5k", "1.5k-2k", "2k-2.6k", "2.6k+"])
    age_bucket = pd.cut(clean["Age"], [17, 25, 35, 45, 55, 65, 100],
                        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"])
    insights = {
        "by_discount_usage": rate_by(disc_bucket),
        "by_lifetime_value": rate_by(ltv_bucket),
        "by_age": rate_by(age_bucket),
        "by_country": rate_by(df["Country"]),
        "by_gender": rate_by(df["Gender"]),
        "by_quarter": rate_by(df["Signup_Quarter"]),
        "by_service_calls": rate_by(calls_bucket),
        "by_days_since_purchase": rate_by(days_bucket),
    }
    (OUT / "insights.json").write_text(json.dumps(insights, indent=2))

    # a ready-made sample file for the Batch Scoring page
    sample = test_df.drop(columns=[TARGET]).head(200).copy()
    sample.insert(0, "Customer_ID", [f"CUST-{i:05d}" for i in range(1, len(sample) + 1)])
    sample.to_csv(ROOT / "data" / "raw" / "sample_customers.csv", index=False)

    # cleaned + engineered feature table (what the model actually sees)
    processed = pre.transform(df)
    processed.insert(0, TARGET, df[TARGET].values)
    processed.to_csv(PROCESSED / "processed_features.csv", index=False)
    print("Saved models/, data/processed/processed_features.csv and data/raw/sample_customers.csv")


if __name__ == "__main__":
    main()
