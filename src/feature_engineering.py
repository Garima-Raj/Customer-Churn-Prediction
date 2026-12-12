"""
feature_engineering.py
----------------------
Creates NEW, more informative columns from the cleaned raw columns.

Example: "days since last purchase" is turned into a "recency score" where
recent buyers score higher. Business users understand these scores, and the
dashboard shows them next to the prediction.

Input to `engineer_features` must already be cleaned and filled (no NaN) -
that is done in preprocessing.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Order matters: this is the column order the model is trained with.
ENGINEERED_COLS = [
    "Recency_Score", "Loyalty_Score", "Discount_Sensitivity",
    "Frustration_Score", "Engagement_Score", "Purchase_Frequency",
    "Total_Spend", "Missing_Fields",   # Missing_Fields is added in preprocessing.py
]

# Columns averaged into the 0-1 Engagement_Score
ENGAGEMENT_INPUTS = ["Login_Frequency", "Session_Duration_Avg", "Pages_Per_Session",
                     "Mobile_App_Usage", "Email_Open_Rate"]

# Friendly names shown in the dashboard
PRETTY = {
    "Age": "Age",
    "Membership_Years": "Membership Years",
    "Login_Frequency": "Login Frequency",
    "Session_Duration_Avg": "Session Duration",
    "Pages_Per_Session": "Pages / Session",
    "Cart_Abandonment_Rate": "Cart Abandonment",
    "Wishlist_Items": "Wishlist Items",
    "Total_Purchases": "Total Purchases",
    "Average_Order_Value": "Avg Order Value",
    "Days_Since_Last_Purchase": "Days Since Purchase",
    "Discount_Usage_Rate": "Discount Usage",
    "Returns_Rate": "Returns Rate",
    "Email_Open_Rate": "Email Open Rate",
    "Customer_Service_Calls": "Service Calls",
    "Product_Reviews_Written": "Reviews Written",
    "Social_Media_Engagement_Score": "Social Engagement",
    "Mobile_App_Usage": "Mobile App Usage",
    "Payment_Method_Diversity": "Payment Diversity",
    "Lifetime_Value": "Lifetime Value",
    "Credit_Balance": "Credit Balance",
    "Recency_Score": "Recency Score",
    "Loyalty_Score": "Loyalty Score",
    "Discount_Sensitivity": "Discount Sensitivity",
    "Frustration_Score": "Frustration Score",
    "Engagement_Score": "Engagement Score",
    "Purchase_Frequency": "Purchase Frequency",
    "Total_Spend": "Total Spend",
    "Missing_Fields": "Missing Fields",
}


def pretty(name: str, categorical_cols=("Gender", "Country", "Signup_Quarter")) -> str:
    """Human-friendly feature name (handles one-hot columns like Country_USA too)."""
    if name in PRETTY:
        return PRETTY[name]
    for cat in categorical_cols:
        if name.startswith(cat + "_"):
            return f"{cat.replace('_', ' ')}: {name[len(cat) + 1:]}"
    return name.replace("_", " ")


def engineer_features(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """
    Add the derived features.

    bounds: {column: [low, high]} learned on the training data, used to scale
            the engagement inputs to 0-1.
    """
    df = df.copy()
    df["Recency_Score"] = 1.0 / (df["Days_Since_Last_Purchase"] + 1.0)
    df["Loyalty_Score"] = df["Total_Purchases"] * np.log1p(df["Membership_Years"])
    df["Discount_Sensitivity"] = (df["Discount_Usage_Rate"] / 100.0) * df["Total_Purchases"]
    df["Frustration_Score"] = df["Customer_Service_Calls"] * (1 + df["Returns_Rate"] / 100.0)
    df["Purchase_Frequency"] = df["Total_Purchases"] / df["Membership_Years"].clip(lower=0.1)
    df["Total_Spend"] = df["Total_Purchases"] * df["Average_Order_Value"]

    # engagement = average of 0-1 scaled behavioural activity signals
    parts = []
    for col in ENGAGEMENT_INPUTS:
        lo, hi = bounds[col]
        parts.append((df[col] - lo) / max(hi - lo, 1e-9))
    df["Engagement_Score"] = np.mean(parts, axis=0)
    return df
