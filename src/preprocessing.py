"""
preprocessing.py
----------------
Cleans raw customer rows so the model gets sensible numbers.

Steps (in order):
  1. Drop columns we don't use (City, Churned)
  2. Turn impossible values into missing   (age 5 or 200, negative purchases...)
  3. Fill missing values with the TRAINING median
  4. Cap extreme outliers (0.5% / 99.5% percentiles learned on training data)
  5. Add engineered features (see feature_engineering.py)
  6. One-hot encode text columns (Gender, Country, Signup_Quarter)

The same class is used by train.py (to LEARN the rules from training data) and
by predict.py / the app (to APPLY them to new customers), so there is no
mismatch between training and prediction.

What it learns is saved as plain JSON (models/preprocessor.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import ENGINEERED_COLS, engineer_features

TARGET = "Churned"

# City has 40 values and is already explained by Country, so we drop it.
DROP_COLS = ["City"]

CATEGORICAL_COLS = ["Gender", "Country", "Signup_Quarter"]

# Percentages must live in [0, 100]
PERCENT_COLS = ["Cart_Abandonment_Rate", "Discount_Usage_Rate", "Returns_Rate", "Email_Open_Rate"]

# Values outside these ranges are data-entry errors -> become NaN, then get filled.
HARD_RANGES = {
    "Age": (18, 100),
    "Total_Purchases": (0, None),
    "Membership_Years": (0, None),
}

RAW_NUMERIC_COLS = [
    "Age", "Membership_Years", "Login_Frequency", "Session_Duration_Avg",
    "Pages_Per_Session", "Cart_Abandonment_Rate", "Wishlist_Items",
    "Total_Purchases", "Average_Order_Value", "Days_Since_Last_Purchase",
    "Discount_Usage_Rate", "Returns_Rate", "Email_Open_Rate",
    "Customer_Service_Calls", "Product_Reviews_Written",
    "Social_Media_Engagement_Score", "Mobile_App_Usage",
    "Payment_Method_Diversity", "Lifetime_Value", "Credit_Balance",
]


class ChurnPreprocessor:
    """Cleans raw customer rows and builds model-ready features."""

    def __init__(self):
        self.medians: dict[str, float] = {}
        self.bounds: dict[str, list[float]] = {}      # outlier caps (low, high)
        self.categories: dict[str, list[str]] = {}
        self.columns: list[str] = []                  # final model columns, in order

    # ------------------------------------------------------------ 1-2: clean
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.drop(columns=[c for c in DROP_COLS + [TARGET] if c in df.columns])

        # a CSV may omit some columns -> create them as empty
        for col in RAW_NUMERIC_COLS:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # impossible values -> NaN
        for col, (lo, hi) in HARD_RANGES.items():
            if lo is not None:
                df.loc[df[col] < lo, col] = np.nan
            if hi is not None:
                df.loc[df[col] > hi, col] = np.nan

        # percentages can't be below 0 or above 100
        for col in PERCENT_COLS:
            df[col] = df[col].clip(0, 100)

        # negative counts / money make no sense
        for col in RAW_NUMERIC_COLS:
            if col not in HARD_RANGES and col not in PERCENT_COLS:
                df.loc[df[col] < 0, col] = np.nan
        return df

    # --------------------------------------------------- 3-4: fill and cap
    def _fill_and_cap(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # how many raw fields were missing is a signal in itself
        df["Missing_Fields"] = df[RAW_NUMERIC_COLS].isna().sum(axis=1)
        for col in RAW_NUMERIC_COLS:
            df[col] = df[col].fillna(self.medians[col])
            lo, hi = self.bounds[col]
            df[col] = df[col].clip(lo, hi)
        return df

    # ------------------------------------------------------------ 6: encode
    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in CATEGORICAL_COLS:
            vals = df[col] if col in df.columns else pd.Series("Unknown", index=df.index)
            vals = vals.fillna("Unknown").astype(str)
            for cat in self.categories[col]:
                df[f"{col}_{cat}"] = (vals == cat).astype(int)
            if col in df.columns:
                df = df.drop(columns=[col])
        return df

    # -------------------------------------------------------------------- API
    def fit(self, df: pd.DataFrame) -> "ChurnPreprocessor":
        """Learn medians, outlier caps and category lists from TRAINING data only."""
        clean = self.clean(df)
        for col in RAW_NUMERIC_COLS:
            self.medians[col] = float(clean[col].median())
            self.bounds[col] = [float(clean[col].quantile(0.005)),
                                float(clean[col].quantile(0.995))]
        for col in CATEGORICAL_COLS:
            self.categories[col] = sorted(df[col].dropna().astype(str).unique().tolist())
        self.columns = list(self.transform(df).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw customers in -> model-ready feature table out."""
        out = self._fill_and_cap(self.clean(df))
        out = engineer_features(out, self.bounds)
        out = self._encode(out)
        if self.columns:                       # enforce the exact training column order
            for col in self.columns:
                if col not in out.columns:
                    out[col] = 0
            out = out[self.columns]
        else:                                  # first call, inside fit()
            keep = RAW_NUMERIC_COLS + ENGINEERED_COLS
            out = out[keep + sorted(c for c in out.columns if c not in keep)]
        return out.astype(float)

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "medians": self.medians, "bounds": self.bounds,
            "categories": self.categories, "columns": self.columns,
        }, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ChurnPreprocessor":
        obj = cls()
        d = json.loads(Path(path).read_text())
        obj.medians, obj.bounds = d["medians"], d["bounds"]
        obj.categories, obj.columns = d["categories"], d["columns"]
        return obj
