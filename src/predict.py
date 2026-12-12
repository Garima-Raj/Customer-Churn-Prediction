"""
predict.py
----------
Everything the app needs to turn raw customer data into:
  * a churn probability
  * a risk tier (Low / Medium / High)
  * the top reasons behind the score (per-customer explanation)
  * rule-based retention recommendations

No Streamlit code lives here, so it can be unit-tested on its own.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.feature_engineering import pretty
from src.preprocessing import ChurnPreprocessor

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "models"          # everything train.py saves lives here


# --------------------------------------------------------------------------- #
# Retention rules
# Each rule: (key, title, action text, condition(X) -> bool mask, features whose
# positive contribution to the score decides how important the rule is)
# Thresholds were picked from the dataset (e.g. 79% of high-risk customers made
# 6+ service calls vs 40% of safe customers).
# --------------------------------------------------------------------------- #
RULES = [
    dict(key="support", title="Fix support friction",
         action="Assign a senior support agent, close open tickets within 24h and add a service-recovery credit.",
         cond=lambda X: X["Customer_Service_Calls"] >= 6,
         feats=["Customer_Service_Calls", "Frustration_Score"]),
    dict(key="winback", title="Launch a win-back campaign",
         action="Send a personalised 'we miss you' message with products based on past orders and a time-limited incentive.",
         cond=lambda X: X["Days_Since_Last_Purchase"] >= 40,
         feats=["Days_Since_Last_Purchase", "Recency_Score"]),
    dict(key="cart", title="Recover abandoned carts",
         action="Trigger cart-reminder emails/push notifications and test free-shipping or limited-stock nudges.",
         cond=lambda X: X["Cart_Abandonment_Rate"] >= 65,
         feats=["Cart_Abandonment_Rate"]),
    dict(key="engage", title="Re-engage the customer",
         action="Run a re-activation journey: app push notifications, curated product feeds and a personalised email series.",
         cond=lambda X: X["Engagement_Score"] < 0.25,
         feats=["Engagement_Score", "Login_Frequency", "Session_Duration_Avg", "Pages_Per_Session",
                "Mobile_App_Usage", "Email_Open_Rate", "Wishlist_Items", "Product_Reviews_Written",
                "Social_Media_Engagement_Score"]),
    dict(key="promo", title="Activate with targeted offers",
         action="Customer rarely uses promotions. Send personalised category coupons or loyalty points to spark the next purchase.",
         cond=lambda X: X["Discount_Usage_Rate"] < 30,
         feats=["Discount_Usage_Rate", "Discount_Sensitivity"]),
    dict(key="returns", title="Investigate product / fit issues",
         action="Follow up on recent returns, check sizing or quality problems and offer a replacement or exchange.",
         cond=lambda X: X["Returns_Rate"] >= 12,
         feats=["Returns_Rate"]),
    dict(key="vip", title="Protect a high-value account",
         action="Assign an account manager, offer VIP perks or early access, and reach out personally before they leave.",
         cond=lambda X: X["Lifetime_Value"] >= 2000,
         feats=["Lifetime_Value", "Loyalty_Score", "Total_Spend"]),
    dict(key="lowvalue", title="Boost early-life value",
         action="Nudge towards a second and third purchase with bundles, a welcome journey and free-shipping thresholds.",
         cond=lambda X: X["Lifetime_Value"] < 600,
         feats=["Lifetime_Value", "Total_Purchases", "Purchase_Frequency"]),
    dict(key="young", title="Reach them on mobile and social",
         action="Customers under 25 churn more: use mobile-first, social-media and creator-led campaigns.",
         cond=lambda X: X["Age"] < 25,
         feats=["Age"]),
]

GENERIC_ACTION = dict(title="Personal outreach",
                      action="No single driver stands out. Have the customer-success team make a personal check-in call or email.")
HEALTHY_ACTION = dict(title="Standard nurture flow",
                      action="Customer shows healthy engagement. Continue the standard nurture flow and monitor monthly.")


@dataclass
class SingleResult:
    probability: float
    tier: str
    flagged: bool
    contributions: list          # [(pretty feature name, log-odds contribution)]
    actions: list                # [{"title", "action", "priority"}]
    features: dict               # engineered values for display
    latency_ms: float


class ChurnPredictor:
    def __init__(self, art_dir: Path = ART):
        self.pre = ChurnPreprocessor.load(art_dir / "preprocessor.json")
        self.model = self._load_model(art_dir)
        self.booster = self.model.get_booster()
        self.metrics = json.loads((art_dir / "metrics.json").read_text())
        self.ranges = json.loads((art_dir / "feature_ranges.json").read_text())
        self.presets = json.loads((art_dir / "presets.json").read_text())
        self.insights = json.loads((art_dir / "insights.json").read_text())
        t = self.metrics["risk_tiers"]
        self.low_max, self.high_min = t["low_max"], t["high_min"]
        self.threshold = self.metrics["threshold"]
        self.latency_ms = self._benchmark()

    @staticmethod
    def _load_model(art_dir: Path) -> xgb.XGBClassifier:
        """Load churn_model.pkl; if the library versions differ and the pickle
        can't be read, fall back to the plain-text churn_model.json backup."""
        try:
            return joblib.load(art_dir / "churn_model.pkl")
        except Exception:
            model = xgb.XGBClassifier()
            model.load_model(art_dir / "churn_model.json")
            return model

    # ------------------------------------------------------------------ core
    def _benchmark(self) -> float:
        """Median single-row inference time in ms (preprocess + predict)."""
        row = pd.DataFrame([{c: v["median"] for c, v in self.ranges.items()}])
        row["Gender"], row["Country"], row["Signup_Quarter"] = "Male", "USA", "Q1"
        self.predict_proba(row)  # warm-up
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            self.predict_proba(row)
            times.append((time.perf_counter() - t0) * 1000)
        return float(np.median(times))

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.pre.transform(raw))[:, 1]

    def tier(self, p: float) -> str:
        return "Low" if p < self.low_max else ("Medium" if p < self.high_min else "High")

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-feature push (log-odds) on each prediction, XGBoost's built-in SHAP values."""
        d = xgb.DMatrix(X, feature_names=list(X.columns))
        return self.booster.predict(d, pred_contribs=True)[:, :-1]   # drop bias column

    # --------------------------------------------------------------- actions
    def _action_scores(self, X: pd.DataFrame, contrib: np.ndarray) -> pd.DataFrame:
        """n x n_rules matrix. NaN = rule does not apply, otherwise relevance score."""
        c = pd.DataFrame(contrib, columns=X.columns, index=X.index)
        out = {}
        for r in RULES:
            applies = r["cond"](X)
            score = c[[f for f in r["feats"] if f in c.columns]].clip(lower=0).sum(axis=1)
            out[r["key"]] = score.where(applies)
        return pd.DataFrame(out, index=X.index)

    # ---------------------------------------------------------------- single
    def predict_one(self, raw_row: dict) -> SingleResult:
        t0 = time.perf_counter()
        raw = pd.DataFrame([raw_row])
        X = self.pre.transform(raw)
        p = float(self.model.predict_proba(X)[0, 1])
        latency = (time.perf_counter() - t0) * 1000

        contrib = self.contributions(X)
        pairs = sorted(zip(X.columns, contrib[0]), key=lambda t: -abs(t[1]))
        pairs = [(pretty(n), float(v)) for n, v in pairs if abs(v) > 0.02][:7]

        tier = self.tier(p)
        scores = self._action_scores(X, contrib).iloc[0].dropna().sort_values(ascending=False)
        by_key = {r["key"]: r for r in RULES}
        actions = []
        if tier == "Low":
            actions.append({**HEALTHY_ACTION, "priority": "Low"})
        else:
            for i, k in enumerate(scores.index[:3]):
                actions.append({"title": by_key[k]["title"], "action": by_key[k]["action"],
                                "priority": "High" if i == 0 else "Medium"})
            if not actions:
                actions.append({**GENERIC_ACTION, "priority": "High"})
        return SingleResult(p, tier, p >= self.threshold, pairs, actions,
                            {k: float(X[k].iloc[0]) for k in
                             ["Frustration_Score", "Recency_Score", "Engagement_Score",
                              "Loyalty_Score", "Discount_Sensitivity"]},
                            latency)

    # ----------------------------------------------------------------- batch
    def predict_batch(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = self.pre.transform(raw)
        p = self.model.predict_proba(X)[:, 1]
        contrib = self.contributions(X)
        scores = self._action_scores(X, contrib)
        titles = {r["key"]: r["title"] for r in RULES}

        # NaN-safe arg-max: rows where no rule applies get the generic action
        arr = scores.to_numpy(dtype=float)
        has_rule = ~np.isnan(arr).all(axis=1)
        best_idx = np.nanargmax(np.where(np.isnan(arr), -1.0, arr), axis=1)
        keys = np.array(list(scores.columns))
        action = pd.Series(keys[best_idx], index=raw.index).map(titles)
        action = action.where(has_rule, GENERIC_ACTION["title"])

        tier = pd.Series(np.where(p < self.low_max, "Low", np.where(p < self.high_min, "Medium", "High")),
                         index=raw.index)
        action = action.where(tier != "Low", HEALTHY_ACTION["title"])

        out = raw.copy()
        out["Churn_Probability"] = np.round(p, 4)
        out["Risk_Level"] = tier
        out["Flag_For_Outreach"] = np.where(p >= self.threshold, "Yes", "No")
        out["Recommended_Action"] = action
        return out
