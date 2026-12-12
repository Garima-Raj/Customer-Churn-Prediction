# ChurnIQ Pro: Customer Churn Prediction

An end-to-end machine-learning project that predicts which e-commerce customers are about to leave, explains **why**, and recommends **what to do** about it. Delivered as an interactive Streamlit dashboard with a dark, SaaS-style UI.

**Live app:** [_add your Streamlit Cloud link here_](https://customer-churn-prediction-garrimaa.streamlit.app/)

## What it does

| Page | What you can do |
|---|---|
| **Single Customer Audit** | Enter one customer's behaviour (or pick a preset) and get a churn probability gauge, a risk level, the top factors pushing the risk up or down, and a prioritised retention playbook. |
| **Batch Risk Scoring** | Upload a CSV of customers, score everyone at once, filter by risk level, and download the full results or just the high-risk list. |
| **Analytics & Model Specs** | ROC curve, confusion matrix, feature importance, churn rate by segment, and how the model was built. |

## Results (7,500 held-out test customers)

| Metric | Score |
|---|---|
| ROC-AUC | **0.928** |
| Recall (churners caught) | **84.3%** |
| Precision | 84.3% |
| F1 | 0.843 |
| Accuracy | 90.9% |

Data split: 70% train / 15% validation / 15% test (test used once, at the end). The decision threshold (32.8%) was tuned on validation so at least 85% of churners are caught.

**Honest notes**
* Engineered features improve validation AUC by only ~0.001. XGBoost already finds those patterns. They are kept because they make the dashboard explainable. See `notebooks/EDA.ipynb`, section 5.
* Probabilities are good for **ranking and risk bands**, not perfectly calibrated (notebook section 10).
* Retention recommendations are **rule-based** (thresholds taken from the data) on top of the model's explanations.

## Project structure

```
customer-churn-prediction/
│
├── data/
│   ├── raw/                          # original data + sample file for batch scoring
│   │   ├── ecommerce_customer_churn_dataset.csv
│   │   └── sample_customers.csv
│   └── processed/                    # cleaned + engineered features (created by train.py)
│
├── notebooks/
│   └── EDA.ipynb                     # exploration, cleaning, training, evaluation step by step
│
├── src/
│   ├── preprocessing.py              # cleaning: bad values, missing values, outliers, encoding
│   ├── feature_engineering.py        # new features: recency, loyalty, frustration, engagement...
│   ├── train.py                      # trains XGBoost, saves everything into models/
│   └── predict.py                    # loads model, predicts, explains (SHAP), recommends actions
│
├── models/                           # created by train.py
│   ├── churn_model.pkl               # trained XGBoost model
│   ├── churn_model.json              # same model, plain-text backup
│   ├── preprocessor.json             # cleaning rules learned from training data
│   └── metrics.json / presets.json / insights.json / feature_ranges.json
│
├── app/
│   └── streamlit_app.py              # the dashboard
│
├── .streamlit/config.toml            # dark theme (must stay in the project root)
├── requirements.txt
├── README.md
└── .gitignore
```

**Which file does what, in order:** `preprocessing.py` cleans raw rows → `feature_engineering.py` adds new columns → `train.py` trains and saves the model → `predict.py` uses the saved model → `streamlit_app.py` shows it all.

## Run it locally (VS Code)

Open the `customer-churn-prediction` folder in VS Code, then in the terminal (always from the project root):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python src/train.py               # optional: retrain; the included models/ already work
streamlit run app/streamlit_app.py
```

For the notebook: `pip install jupyter matplotlib`, open `notebooks/EDA.ipynb`, pick the `.venv` kernel.

## Deploy on Streamlit Cloud

New app → pick your repo and branch `main` → **Main file path: `app/streamlit_app.py`** → Deploy.

## Batch CSV format

One row per customer. Recognised columns:

`Age, Gender, Country, Membership_Years, Login_Frequency, Session_Duration_Avg, Pages_Per_Session, Cart_Abandonment_Rate, Wishlist_Items, Total_Purchases, Average_Order_Value, Days_Since_Last_Purchase, Discount_Usage_Rate, Returns_Rate, Email_Open_Rate, Customer_Service_Calls, Product_Reviews_Written, Social_Media_Engagement_Score, Mobile_App_Usage, Payment_Method_Diversity, Lifetime_Value, Credit_Balance, Signup_Quarter`

Extra columns (like `Customer_ID`) are kept. Missing columns are filled with typical values, with a warning.

## How the model works

1. **Clean**: impossible values (age 5 or 200, negative purchases, rates over 100%) become missing, gaps are filled with training medians, outliers are capped.
2. **Engineer**: Recency, Loyalty, Discount Sensitivity, Frustration, Engagement, Purchase Frequency, Total Spend.
3. **Train**: XGBoost with early stopping on a validation set.
4. **Threshold**: highest cut-off that still catches at least 85% of churners.
5. **Explain**: XGBoost's built-in SHAP values show what raised or lowered each customer's risk.
6. **Act**: rules map the strongest risk drivers to retention actions.

### What the data says
* More **service calls** and **cart abandonment** mean more churn.
* **Lifetime value is U-shaped**: very low and very high spenders churn more than the middle.
* Customers who rarely use **discounts**, and customers **under 25**, churn more.

## Tech stack

Python · Streamlit · XGBoost · scikit-learn · Pandas · NumPy · Plotly · Git / GitHub

## Note on `churn_model.pkl`

Pickle files can fail to load if the server has a different XGBoost version than your laptop. `predict.py` handles this: if the `.pkl` can't be read, it automatically loads the `churn_model.json` backup.
