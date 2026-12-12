"""
ChurnIQ Pro - AI Customer Churn Intelligence
Streamlit dashboard: single-customer scoring, batch CSV scoring, model analytics.

Run locally (from the project root):   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # project root (customer-churn-prediction/)
sys.path.insert(0, str(ROOT))                   # so `from src...` works

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import CATEGORICAL_COLS, RAW_NUMERIC_COLS
from src.predict import ChurnPredictor

# --------------------------------------------------------------------------- #
# CONFIG  (edit these two lines to personalise the footer)
# --------------------------------------------------------------------------- #
AUTHOR_NAME = "Garima Raj"
CONTACT_EMAIL = "garimaraj2005@gmail.com"
GITHUB_URL = "https://github.com/Garima-Raj/Customer-Churn-Prediction"

st.set_page_config(
    page_title="ChurnIQ Pro | AI Customer Churn Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="auto",   # open on desktop, collapsed on phones
)

# Colours
C_BG = "#050912"
C_TEXT = "#e8ecf4"
C_MUTED = "#8b97b1"
C_GRID = "#1a2438"
TIER_COLOR = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}
TIER_LABEL = {"Low": "LOW CHURN RISK", "Medium": "MEDIUM CHURN RISK", "High": "HIGH CHURN RISK"}

# --------------------------------------------------------------------------- #
# STYLE
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"], button, input, textarea {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif !important;
}
[data-testid="stAppViewContainer"] { background: #050912; }
[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
.block-container { padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1280px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #070c18; border-right: 1px solid #141d30; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
.side-brand { display:flex; gap:14px; align-items:center; margin-bottom:6px; }
.side-logo { width:56px; height:56px; border-radius:16px; display:flex; align-items:center; justify-content:center;
    font-size:26px; background: linear-gradient(135deg,#8b5cf6 0%,#6366f1 45%,#f97316 130%); box-shadow:0 8px 24px rgba(99,102,241,.35); }
.side-title { font-size:22px; font-weight:800; line-height:1.1; color:#fff; }
.side-sub { font-size:12.5px; color:#9aa6c0; margin-top:3px; }
.online-pill { display:inline-flex; align-items:center; gap:7px; margin:10px 0 4px 70px; padding:5px 13px;
    border-radius:999px; background:rgba(16,185,129,.1); border:1px solid rgba(16,185,129,.35);
    color:#34d399; font-size:12.5px; font-weight:600; }
.online-dot { width:7px; height:7px; border-radius:50%; background:#10b981; box-shadow:0 0 8px #10b981; }
.side-label { font-size:12px; font-weight:700; letter-spacing:.12em; color:#7d89a6; margin:22px 0 6px; text-transform:uppercase; }
.side-hr { border:none; border-top:1px solid #141d30; margin:18px 0 4px; }
.spec-card { background:#0a1120; border:1px solid #1a2438; border-radius:16px; padding:16px 18px; margin-top:14px; }
.spec-title { font-size:12px; font-weight:800; letter-spacing:.08em; color:#818cf8; margin-bottom:10px; text-transform:uppercase; }
.spec-row { display:flex; justify-content:space-between; font-size:13.5px; padding:5px 0; color:#9aa6c0; }
.spec-row b { color:#fff; font-weight:700; }
.spec-row b.g { color:#34d399; }
.spec-row b.i { color:#818cf8; }

/* ---------- hero ---------- */
.hero { position:relative; overflow:hidden; border:1px solid #1d2a47; border-radius:28px; padding:44px 50px 38px;
    background: radial-gradient(900px 380px at 85% 0%, rgba(59,89,152,.35), transparent 60%),
                linear-gradient(135deg,#0f172b 0%,#0a1020 100%); margin-bottom:22px; }
.hero-pill { display:inline-block; padding:8px 18px; border-radius:999px; border:1px solid #2d3b66;
    background:rgba(99,102,241,.1); color:#a5b4fc; font-weight:700; font-size:14px; margin-bottom:26px; }
.hero h1 { font-size:56px; font-weight:800; letter-spacing:-.025em; line-height:1.08; margin:0 0 18px; color:#fff; }
.hero h1 .grad { background:linear-gradient(90deg,#818cf8,#60a5fa); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero p { color:#a9b4cc; font-size:19px; line-height:1.65; max-width:880px; margin:0 0 28px; }
.hero-stats { display:flex; gap:36px; flex-wrap:wrap; border-top:1px solid #1d2a47; padding-top:24px; }
.hs { display:flex; gap:13px; align-items:center; }
.hs-ic { width:44px; height:44px; border-radius:12px; background:#131c33; border:1px solid #1f2b48; display:flex; align-items:center; justify-content:center; font-size:20px; }
.hs b { display:block; color:#fff; font-size:16.5px; font-weight:700; }
.hs small { color:#7d89a6; font-size:13.5px; }

/* ---------- section header ---------- */
.sec { display:flex; gap:20px; align-items:center; border:1px solid #1d2a47; border-radius:24px; padding:34px 36px;
    background:linear-gradient(135deg,#0f172b 0%,#0a1020 100%); margin:6px 0 22px; }
.sec-ic { width:50px; height:50px; flex:0 0 50px; border-radius:14px; background:#16203a; border:1px solid #243157;
    display:flex; align-items:center; justify-content:center; font-size:23px; }
.sec h2 { font-size:34px; font-weight:800; margin:0; color:#fff; letter-spacing:-.01em; }
.sec p { color:#a9b4cc; margin:6px 0 0; font-size:17.5px; }

/* ---------- cards ---------- */
.card { background:linear-gradient(135deg,#0e1528 0%,#0a1020 100%); border:1px solid #1d2a47; border-radius:20px; padding:22px 26px; }
.card-label { font-size:12.5px; font-weight:800; letter-spacing:.1em; color:#8b97b1; text-transform:uppercase; margin-bottom:10px; }
.kpi-val { font-size:36px; font-weight:800; color:#fff; line-height:1.1; }
.kpi-val small { font-size:14px; color:#8b97b1; font-weight:500; margin-left:6px; }
.kpi-sub { font-size:13px; color:#7d89a6; margin-top:6px; }
.badge { display:inline-flex; align-items:center; gap:8px; padding:10px 22px; border-radius:999px; font-weight:800;
    font-size:14.5px; letter-spacing:.06em; border:1px solid; }
.reco { border-radius:18px; border:1px solid; padding:20px 24px; display:flex; gap:20px; align-items:flex-start; margin:14px 0 22px; }
.reco-tag { font-weight:800; color:#fff; min-width:128px; }
.reco-body { color:#e5e9f4; font-weight:600; line-height:1.55; }
.act { border:1px solid #1d2a47; background:#0b1222; border-radius:16px; padding:16px 20px; margin:12px 0 4px; }
.act-top { display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }
.act-title { font-weight:800; color:#fff; font-size:16px; }
.act-pri { font-size:11.5px; font-weight:800; letter-spacing:.08em; padding:3px 10px; border-radius:999px; }
.act-body { color:#a9b4cc; font-size:14.5px; line-height:1.55; }
.note { color:#7d89a6; font-size:13px; margin-top:4px; }
.step { display:flex; gap:14px; margin:12px 0; align-items:flex-start; }
.step-n { width:30px; height:30px; flex:0 0 30px; border-radius:50%; background:#1a2447; color:#a5b4fc; font-weight:800;
    display:flex; align-items:center; justify-content:center; font-size:14px; }
.step b { color:#fff; }
.step span { color:#a9b4cc; font-size:14.5px; line-height:1.55; }
.footer { text-align:center; color:#7d89a6; font-size:14px; margin-top:40px; padding-top:22px; border-top:1px solid #141d30; }
.footer a { color:#818cf8; text-decoration:none; font-weight:600; }

/* ---------- streamlit widgets ---------- */
div[data-testid="stForm"] { border:none; padding:0; background:transparent; }
.stButton > button, [data-testid="stFormSubmitButton"] > button, .stDownloadButton > button {
    border-radius:14px; font-weight:700; padding:.8rem 1rem; border:1px solid #2d3b66; }
[data-testid="stFormSubmitButton"] > button, .stButton > button[kind="primary"] {
    background: linear-gradient(90deg,#6366f1,#7c83f7); border:none; color:#fff; font-size:16px; height:60px;
    box-shadow:0 10px 30px rgba(99,102,241,.35); }
[data-testid="stFormSubmitButton"] > button:hover { filter:brightness(1.1); border:none; }
[data-testid="stNumberInput"] input, [data-baseweb="select"] > div { background:#070c18 !important; border-radius:12px; }
label[data-testid="stWidgetLabel"] p { font-weight:600; color:#cdd5e6; }
[data-testid="stExpander"] { border:1px solid #1d2a47; border-radius:16px; background:#0a1020; }
[data-testid="stFileUploader"] section { background:#0a1020; border:1.5px dashed #2d3b66; border-radius:16px; }
[data-testid="stDataFrame"] { border:1px solid #1d2a47; border-radius:14px; overflow:hidden; }
[data-testid="stTabs"] button { font-weight:700; }

@media (max-width: 900px) {
  .hero { padding:28px 22px; } .hero h1 { font-size:36px; } .hero p { font-size:16px; }
  .sec { padding:22px; } .sec h2 { font-size:25px; } .sec p { font-size:15px; }
  .hero-stats { gap:20px; } .reco { flex-direction:column; gap:8px; } .block-container { padding-top:2.5rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(s: str) -> None:
    """Render HTML safely (markdown treats indented / blank-line HTML as code)."""
    st.markdown("\n".join(line.strip() for line in s.splitlines() if line.strip()), unsafe_allow_html=True)


def section(icon: str, title: str, subtitle: str) -> None:
    html(f'<div class="sec"><div class="sec-ic">{icon}</div><div><h2>{title}</h2><p>{subtitle}</p></div></div>')


def kpi(label: str, value: str, sub: str = "", unit: str = "") -> str:
    u = f"<small>{unit}</small>" if unit else ""
    s = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return f'<div class="card"><div class="card-label">{label}</div><div class="kpi-val">{value}{u}</div>{s}</div>'


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#cbd5e1", size=13),
        margin=dict(l=10, r=10, t=30, b=10), legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=C_GRID, zerolinecolor=C_GRID)
    fig.update_yaxes(gridcolor=C_GRID, zerolinecolor=C_GRID)
    return fig


# --------------------------------------------------------------------------- #
# MODEL (loaded once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def load_predictor() -> ChurnPredictor:
    return ChurnPredictor()


P = load_predictor()
M = P.metrics


@st.cache_data(show_spinner=False)
def score_csv(file_bytes: bytes) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(file_bytes))
    return P.predict_batch(raw)


# --------------------------------------------------------------------------- #
# FORM FIELD DEFINITIONS
# --------------------------------------------------------------------------- #
# kind: slider | int | float | select
FIELDS = [
    # ---- core inputs (always visible)
    dict(col="Age", label="Customer Age", kind="slider", lo=18, hi=90, step=1, typ=int, core=True),
    dict(col="Customer_Service_Calls", label="Customer Service Calls", kind="int", lo=0, hi=30, step=1, typ=int, core=True),
    dict(col="Total_Purchases", label="Total Lifetime Purchases", kind="int", lo=0, hi=150, step=1, typ=int, core=True),
    dict(col="Discount_Usage_Rate", label="Discount Usage Rate (%)", kind="slider", lo=0.0, hi=100.0, step=1.0, typ=float, core=True),
    dict(col="Days_Since_Last_Purchase", label="Days Since Last Purchase", kind="int", lo=0, hi=400, step=1, typ=int, core=True),
    # ---- advanced inputs (inside the expander)
    dict(col="Membership_Years", label="Membership Years", kind="float", lo=0.1, hi=10.0, step=0.1, typ=float),
    dict(col="Login_Frequency", label="Login Frequency", kind="int", lo=0, hi=60, step=1, typ=int),
    dict(col="Session_Duration_Avg", label="Avg Session Duration", kind="float", lo=1.0, hi=90.0, step=0.5, typ=float),
    dict(col="Pages_Per_Session", label="Pages per Session", kind="float", lo=1.0, hi=30.0, step=0.1, typ=float),
    dict(col="Cart_Abandonment_Rate", label="Cart Abandonment Rate (%)", kind="float", lo=0.0, hi=100.0, step=1.0, typ=float),
    dict(col="Wishlist_Items", label="Wishlist Items", kind="int", lo=0, hi=40, step=1, typ=int),
    dict(col="Average_Order_Value", label="Average Order Value", kind="float", lo=0.0, hi=10000.0, step=5.0, typ=float),
    dict(col="Returns_Rate", label="Returns Rate (%)", kind="float", lo=0.0, hi=100.0, step=0.5, typ=float),
    dict(col="Email_Open_Rate", label="Email Open Rate (%)", kind="float", lo=0.0, hi=100.0, step=1.0, typ=float),
    dict(col="Product_Reviews_Written", label="Product Reviews Written", kind="int", lo=0, hi=30, step=1, typ=int),
    dict(col="Social_Media_Engagement_Score", label="Social Media Engagement", kind="float", lo=0.0, hi=100.0, step=1.0, typ=float),
    dict(col="Mobile_App_Usage", label="Mobile App Usage", kind="float", lo=0.0, hi=70.0, step=0.5, typ=float),
    dict(col="Payment_Method_Diversity", label="Payment Methods Used", kind="int", lo=1, hi=5, step=1, typ=int),
    dict(col="Lifetime_Value", label="Lifetime Value", kind="float", lo=0.0, hi=10000.0, step=10.0, typ=float),
    dict(col="Credit_Balance", label="Credit Balance", kind="float", lo=0.0, hi=8000.0, step=10.0, typ=float),
    dict(col="Gender", label="Gender", kind="select", options=P.pre.categories["Gender"]),
    dict(col="Country", label="Country", kind="select", options=P.pre.categories["Country"]),
    dict(col="Signup_Quarter", label="Signup Quarter", kind="select", options=P.pre.categories["Signup_Quarter"]),
]
CAT_DEFAULTS = {"Gender": "Male", "Country": "USA", "Signup_Quarter": "Q1"}


def fkey(col: str) -> str:
    return f"f_{col}"


def default_value(f: dict):
    if f["kind"] == "select":
        d = CAT_DEFAULTS[f["col"]]
        return d if d in f["options"] else f["options"][0]
    v = P.ranges[f["col"]]["median"]
    return f["typ"](min(max(round(v) if f["typ"] is int else v, f["lo"]), f["hi"]))


def set_profile(profile: dict | None) -> None:
    """Write a profile (or the defaults) into the widgets' session state."""
    for f in FIELDS:
        if profile is not None and f["col"] in profile:
            v = profile[f["col"]]
            if f["kind"] == "select":
                st.session_state[fkey(f["col"])] = v if v in f["options"] else default_value(f)
            else:
                v = round(float(v)) if f["typ"] is int else float(v)
                st.session_state[fkey(f["col"])] = f["typ"](min(max(v, f["lo"]), f["hi"]))
        else:
            st.session_state[fkey(f["col"])] = default_value(f)


PRESETS = {
    "✏️ Custom Input": None,
    "🚨 High Risk At-Risk Customer": "high_risk",
    "⭐ VIP Loyal Customer": "vip",
    "⚠️ Frustrated Customer": "frustrated",
}


def apply_preset() -> None:
    key = PRESETS[st.session_state["preset"]]
    set_profile(P.presets[key] if key else None)
    st.session_state["auto_run"] = True        # show the new result straight away


def current_row() -> dict:
    return {f["col"]: st.session_state[fkey(f["col"])] for f in FIELDS}


# first load: initialise every widget value once
if "initialised" not in st.session_state:
    set_profile(None)
    st.session_state["initialised"] = True
    st.session_state["auto_run"] = True


# --------------------------------------------------------------------------- #
# SIDEBAR
# --------------------------------------------------------------------------- #
with st.sidebar:
    html("""
    <div class="side-brand"><div class="side-logo">⚡</div>
      <div><div class="side-title">ChurnIQ Pro</div><div class="side-sub">AI Churn Intelligence System</div></div></div>
    <div class="online-pill"><span class="online-dot"></span>Model v1.0 Online</div>
    <hr class="side-hr">
    <div class="side-label">Navigation</div>
    """)
    page = st.radio(
        "Navigation",
        ["🔮 Single Customer Audit", "📁 Batch Risk Scoring", "📊 Analytics & Model Specs"],
        label_visibility="collapsed", key="page",
    )
    if page.startswith("🔮"):
        html('<hr class="side-hr"><div class="side-label">Quick Profile Presets</div>')
        st.radio("Quick Profile Presets", list(PRESETS), label_visibility="collapsed",
                 key="preset", on_change=apply_preset)
    html(f"""
    <hr class="side-hr">
    <div class="spec-card"><div class="spec-title">Model Specifications</div>
      <div class="spec-row">Algorithm:<b>XGBoost Classifier</b></div>
      <div class="spec-row">ROC-AUC:<b class="g">{M['roc_auc']:.2f}</b></div>
      <div class="spec-row">Recall:<b class="g">{M['recall']*100:.0f}%</b></div>
      <div class="spec-row">Inference Time:<b class="i">~{P.latency_ms:.0f}ms</b></div>
    </div>
    """)


# --------------------------------------------------------------------------- #
# CHART BUILDERS
# --------------------------------------------------------------------------- #
def gauge_chart(p: float, tier: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=58, color="#fff")),
        gauge=dict(
            axis=dict(range=[0, 100], tickvals=[0, 20, 40, 60, 80, 100], tickcolor="#64748b",
                      tickfont=dict(color="#94a3b8", size=13)),
            bar=dict(color=TIER_COLOR[tier], thickness=0.3), bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, P.low_max * 100], color="rgba(16,185,129,.13)"),
                   dict(range=[P.low_max * 100, P.high_min * 100], color="rgba(245,158,11,.13)"),
                   dict(range=[P.high_min * 100, 100], color="rgba(239,68,68,.15)")],
        )))
    return style_fig(fig, 330).update_layout(margin=dict(l=30, r=30, t=30, b=0))


def drivers_chart(contribs: list) -> go.Figure:
    names = [n for n, _ in contribs][::-1]
    vals = [v for _, v in contribs][::-1]
    colors = ["#ef4444" if v > 0 else "#10b981" for v in vals]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colors,
                           hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    fig.update_layout(xaxis_title="← lowers churn risk      raises churn risk →", bargap=0.35)
    return style_fig(fig, 320).update_layout(margin=dict(l=10, r=10, t=10, b=10))


# --------------------------------------------------------------------------- #
# PAGE 1 - SINGLE CUSTOMER
# --------------------------------------------------------------------------- #
def page_single() -> None:
    html(f"""
    <div class="hero">
      <div class="hero-pill">✨ Machine Learning Customer Retention</div>
      <h1>Predict &amp; Prevent Customer <span class="grad">Churn</span></h1>
      <p>Leverage behavioral intelligence and real-time ML inference to identify at-risk customers
         and deploy high-impact retention strategies before churn occurs.</p>
      <div class="hero-stats">
        <div class="hs"><div class="hs-ic">🎯</div><div><b>{M['roc_auc']:.2f} ROC-AUC</b><small>Held-out test benchmark</small></div></div>
        <div class="hs"><div class="hs-ic">⚡</div><div><b>Real-time</b><small>Scoring Engine</small></div></div>
        <div class="hs"><div class="hs-ic">🛡️</div><div><b>Actionable</b><small>Retention Logic</small></div></div>
      </div>
    </div>
    """)
    section("🔮", "Single Customer Scoring", "Adjust customer behavioral parameters to compute instant churn probability.")

    def widget(f: dict):
        k = fkey(f["col"])
        if f["kind"] == "slider":
            return st.slider(f["label"], f["lo"], f["hi"], step=f["step"], key=k, format="%d")
        if f["kind"] == "select":
            return st.selectbox(f["label"], f["options"], key=k)
        return st.number_input(f["label"], min_value=f["lo"], max_value=f["hi"], step=f["step"], key=k)

    core = {f["col"]: f for f in FIELDS if f.get("core")}
    with st.form("single_form", border=False):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            widget(core["Age"])
            widget(core["Total_Purchases"])
            widget(core["Days_Since_Last_Purchase"])
        with c2:
            widget(core["Customer_Service_Calls"])
            widget(core["Discount_Usage_Rate"])
        submitted = st.form_submit_button("⚡ Run AI Churn Analysis", type="primary", width="stretch")

    if submitted or st.session_state.pop("auto_run", False) or "single_result" not in st.session_state:
        st.session_state["single_result"] = P.predict_one(current_row())
    res = st.session_state["single_result"]

    section("📊", "AI Diagnostic &amp; Risk Assessment", "Real-time churn risk output and retention recommendation.")
    left, right = st.columns([1, 1], gap="large")
    color = TIER_COLOR[res.tier]
    with left:
        html('<div class="card-label" style="text-align:center">Churn Probability Score</div>')
        st.plotly_chart(gauge_chart(res.probability, res.tier), width="stretch", config={"displayModeBar": False})
        icon = {"Low": "✅", "Medium": "⚠️", "High": "🚨"}[res.tier]
        html(f"""<div style="text-align:center;margin-top:-6px">
            <span class="badge" style="color:{color};border-color:{color}55;background:{color}18">{icon} {TIER_LABEL[res.tier]}</span>
            <div class="note" style="margin-top:10px">Flagged for outreach (≥ {P.threshold*100:.1f}%): <b style="color:#fff">{'Yes' if res.flagged else 'No'}</b></div></div>""")
    with right:
        html('<div class="card-label" style="text-align:center">Key Behavioral Drivers</div>')
        if res.contributions:
            st.plotly_chart(drivers_chart(res.contributions), width="stretch", config={"displayModeBar": False})
        else:
            st.info("No single behavior strongly moves this score.")
        st.caption("Red bars push the churn risk up, green bars pull it down (XGBoost SHAP contributions).")

    # recommendations
    if res.tier == "Low":
        a = res.actions[0]
        html(f"""<div class="reco" style="border-color:#10b98155;background:#10b9811a">
            <div class="reco-tag">✅ Stable Customer:</div><div class="reco-body">{a['action']}</div></div>""")
    else:
        head = "🚨 Immediate action recommended" if res.tier == "High" else "⚠️ Watch closely"
        html(f'<div class="card-label" style="margin-top:18px">{head}: retention playbook</div>')
        for a in res.actions:
            pc = "#ef4444" if a["priority"] == "High" else "#f59e0b"
            html(f"""<div class="act"><div class="act-top"><span class="act-title">{a['title']}</span>
                <span class="act-pri" style="color:{pc};background:{pc}1f">{a['priority'].upper()} PRIORITY</span></div>
                <div class="act-body">{a['action']}</div></div>""")

    st.write("")
    f = res.features
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.markdown(kpi("Frustration Score", f"{f['Frustration_Score']:.1f}", "service calls × returns"), unsafe_allow_html=True)
    k2.markdown(kpi("Recency Score", f"{f['Recency_Score']:.3f}", "1 / (days since purchase + 1)"), unsafe_allow_html=True)
    k3.markdown(kpi("Engagement Score", f"{f['Engagement_Score']:.2f}", "0 (inactive) to 1 (very active)"), unsafe_allow_html=True)
    k4.markdown(kpi("Loyalty Score", f"{f['Loyalty_Score']:.1f}", "purchases × log(membership)"), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# PAGE 2 - BATCH
# --------------------------------------------------------------------------- #
def page_batch() -> None:
    section("📂", "Batch Customer Scoring",
            "Upload your customer CSV file to generate bulk predictions and churn insights.")
    expected = RAW_NUMERIC_COLS + CATEGORICAL_COLS

    up = st.file_uploader("Upload customer CSV", type=["csv"], label_visibility="collapsed")

    if up is None:   # empty state, nothing uploaded yet
        html("""<div style="text-align:center;padding:48px 0 24px">
            <div style="font-size:44px;opacity:.85">📄</div>
            <div style="margin-top:14px;font-weight:700;font-size:18px;color:#7d89a6">Drag and drop a CSV file here</div>
            <div style="margin-top:6px;font-size:14px;color:#5f6c88">Columns will be automatically formatted and feature engineered</div></div>""")
        return
    data, source = up.getvalue(), up.name

    try:
        raw_cols = pd.read_csv(io.BytesIO(data), nrows=0).columns
        found = [c for c in expected if c in raw_cols]
        if not found:
            st.error("None of the expected customer columns were found in this file. Check the column names against data/raw/sample_customers.csv.")
            return
        with st.spinner("Scoring customers..."):
            out = score_csv(data)
    except Exception as e:  # unreadable / malformed file
        st.error(f"Could not read this file as a customer CSV: {e}")
        return

    missing = [c for c in expected if c not in raw_cols]
    if missing:
        st.warning(f"{len(missing)} of {len(expected)} expected columns are missing and were filled with typical values "
                   f"(predictions are less reliable): {', '.join(missing)}")

    n = len(out)
    counts = out["Risk_Level"].value_counts()
    hi, md, lo = (int(counts.get(t, 0)) for t in ("High", "Medium", "Low"))
    k = st.columns(4, gap="medium")
    k[0].markdown(kpi("Customers scored", f"{n:,}", f"from {source}"), unsafe_allow_html=True)
    k[1].markdown(kpi("High risk", f"{hi:,}", f"{hi / n:.1%} of customers"), unsafe_allow_html=True)
    k[2].markdown(kpi("Medium risk", f"{md:,}", f"{md / n:.1%} of customers"), unsafe_allow_html=True)
    if "Lifetime_Value" in out.columns:
        at_risk = pd.to_numeric(out.loc[out["Risk_Level"] == "High", "Lifetime_Value"], errors="coerce").sum()
        k[3].markdown(kpi("Lifetime value at risk", f"{at_risk:,.0f}", "sum of LTV of high-risk customers"), unsafe_allow_html=True)
    else:
        k[3].markdown(kpi("Average churn risk", f"{out['Churn_Probability'].mean():.1%}", "across all customers"), unsafe_allow_html=True)

    st.write("")
    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        html('<div class="card-label">Risk distribution</div>')
        fig = go.Figure(go.Pie(labels=["High", "Medium", "Low"], values=[hi, md, lo], hole=0.62, sort=False,
                               marker=dict(colors=[TIER_COLOR[t] for t in ("High", "Medium", "Low")],
                                           line=dict(color=C_BG, width=3)), textinfo="label+percent",
                               textposition="outside", textfont=dict(color="#e8ecf4", size=14)))
        st.plotly_chart(style_fig(fig, 320).update_layout(showlegend=False, margin=dict(l=40, r=40, t=30, b=30)),
                        width="stretch", config={"displayModeBar": False})
    with ch2:
        html('<div class="card-label">Churn probability histogram</div>')
        fig = go.Figure(go.Histogram(x=out["Churn_Probability"] * 100, nbinsx=25, marker_color="#6366f1"))
        fig.add_vline(x=P.threshold * 100, line_dash="dash", line_color="#f59e0b",
                      annotation_text="outreach threshold", annotation_font_color="#f59e0b")
        fig.update_layout(xaxis_title="Churn probability (%)", yaxis_title="Customers", bargap=0.05)
        st.plotly_chart(style_fig(fig, 320), width="stretch", config={"displayModeBar": False})

    html('<div class="card-label" style="margin-top:8px">Scored customers</div>')
    f1, f2 = st.columns([2, 1])
    with f1:
        tiers = st.multiselect("Show risk levels", ["High", "Medium", "Low"], default=["High", "Medium"])
    with f2:
        top_n = st.number_input("Max rows to display", 10, 5000, 500, step=50)
    view = out[out["Risk_Level"].isin(tiers)].sort_values("Churn_Probability", ascending=False)
    show = view.head(int(top_n)).copy()
    show.insert(0, "Churn Risk (%)", (show.pop("Churn_Probability") * 100).round(1))
    lead = [c for c in ["Customer_ID", "Churn Risk (%)", "Risk_Level", "Flag_For_Outreach", "Recommended_Action"] if c in show.columns]
    show = show[lead + [c for c in show.columns if c not in lead]]
    st.dataframe(show, width="stretch", height=420, hide_index=True,
                 column_config={"Churn Risk (%)": st.column_config.ProgressColumn(
                     "Churn Risk (%)", min_value=0, max_value=100, format="%.1f")})
    st.caption(f"Showing {len(show):,} of {len(view):,} matching customers.")

    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇️ Download all results", out.to_csv(index=False).encode(), "churn_predictions.csv",
                       "text/csv", width="stretch")
    d2.download_button("⬇️ Download high-risk only", out[out["Risk_Level"] == "High"].to_csv(index=False).encode(),
                       "high_risk_customers.csv", "text/csv", width="stretch")


# --------------------------------------------------------------------------- #
# PAGE 3 - ANALYTICS
# --------------------------------------------------------------------------- #
def page_analytics() -> None:
    section("📊", "Analytics &amp; Model Specs",
            "How well the model performs on unseen customers, what drives churn, and how it was built.")
    cm = M["confusion_matrix"]
    k = st.columns(5, gap="medium")
    for col, (lab, val, sub) in zip(k, [
        ("ROC-AUC", f"{M['roc_auc']:.3f}", "ranking quality"),
        ("Recall", f"{M['recall']:.1%}", "churners caught"),
        ("Precision", f"{M['precision']:.1%}", "flags that were right"),
        ("F1 score", f"{M['f1']:.3f}", "precision/recall balance"),
        ("Accuracy", f"{M['accuracy']:.1%}", "overall correct"),
    ]):
        col.markdown(kpi(lab, val, sub), unsafe_allow_html=True)
    st.write("")
    st.caption(f"All metrics are measured on {M['n_test']:,} customers the model never saw during training "
               f"(15% held-out test set), using a {M['threshold']*100:.1f}% decision threshold chosen on a separate validation set.")

    c1, c2 = st.columns([1, 1.4], gap="large")
    with c1:
        html('<div class="card-label" style="margin-top:14px">Confusion matrix (test set)</div>')
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        txt = [[f"{v:,}" for v in r] for r in z]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted stay", "Predicted churn"], y=["Actually stayed", "Actually churned"],
                                   text=txt, texttemplate="%{text}", textfont=dict(size=22, color="#fff"),
                                   colorscale=[[0, "#0f1830"], [1, "#4f46e5"]], showscale=False))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, 380), width="stretch", config={"displayModeBar": False})
    with c2:
        html('<div class="card-label" style="margin-top:14px">Top Global Feature Importances</div>')
        TOP_N = 8                                   # change this to show more / fewer bars
        imp = pd.DataFrame(M["feature_importance"]).head(TOP_N).iloc[::-1]   # biggest bar on top
        n = len(imp)
        lo, hi = (6, 182, 212), (99, 102, 241)      # cyan -> indigo gradient
        colors = [f"rgb({int(lo[0] + (hi[0] - lo[0]) * i / max(n - 1, 1))},"
                  f"{int(lo[1] + (hi[1] - lo[1]) * i / max(n - 1, 1))},"
                  f"{int(lo[2] + (hi[2] - lo[2]) * i / max(n - 1, 1))})" for i in range(n)][::-1]
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=colors,
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_layout(xaxis_title="Importance", yaxis_title="Feature", bargap=0.2)
        st.plotly_chart(style_fig(fig, 380), width="stretch", config={"displayModeBar": False})

    # ---- how it was built
    c1, c2 = st.columns(2, gap="large")
    with c1:
        html(f"""<div class="card"><div class="card-label">Model details</div>
        <div class="spec-row">Algorithm<b>XGBoost (gradient-boosted trees)</b></div>
        <div class="spec-row">Training customers<b>{M['n_train']:,}</b></div>
        <div class="spec-row">Validation customers<b>{M['n_val']:,}</b></div>
        <div class="spec-row">Test customers<b>{M['n_test']:,}</b></div>
        <div class="spec-row">Features used<b>{M['n_features']}</b></div>
        <div class="spec-row">Trees (early stopping)<b>{M['best_iteration']}</b></div>
        <div class="spec-row">Churn rate in data<b>{M['churn_rate']:.1%}</b></div>
        <div class="spec-row">Risk tiers<b>Low &lt;{P.low_max:.0%} · Medium · High ≥{P.high_min:.0%}</b></div>
        <div class="spec-row">Outreach threshold<b>{P.threshold:.1%}</b></div></div>""")
    with c2:
        html("""<div class="card"><div class="card-label">Pipeline</div>
        <div class="step"><div class="step-n">1</div><span><b>Clean</b>: impossible values (age 5 or 200, negative purchases, rates over 100%) become missing; gaps are filled with training medians; outliers are capped.</span></div>
        <div class="step"><div class="step-n">2</div><span><b>Engineer</b>: recency, loyalty, discount sensitivity, frustration, engagement, purchase frequency and total spend features are added.</span></div>
        <div class="step"><div class="step-n">3</div><span><b>Train</b>: XGBoost on 70% of customers, early-stopped on a 15% validation set.</span></div>
        <div class="step"><div class="step-n">4</div><span><b>Decide</b>: the outreach threshold is tuned on validation so at least 85% of churners are caught.</span></div>
        <div class="step"><div class="step-n">5</div><span><b>Explain &amp; act</b>: SHAP contributions show why each customer is at risk, and rules turn them into retention actions.</span></div></div>""")


# --------------------------------------------------------------------------- #
# ROUTER + FOOTER
# --------------------------------------------------------------------------- #
if page.startswith("🔮"):
    page_single()
elif page.startswith("📁"):
    page_batch()
else:
    page_analytics()

html(f"""<div class="footer"><span style="color:#10b981">●</span> <b style="color:#fff">ChurnIQ Pro v1.0</b> &nbsp;·&nbsp;
    Built by <a href="{GITHUB_URL}">{AUTHOR_NAME}</a> &nbsp;·&nbsp; Contact: <a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a>
    <div style="margin-top:8px;font-size:12.5px">© 2026 ChurnIQ Pro. Machine Learning Customer Retention Platform.</div></div>""")
