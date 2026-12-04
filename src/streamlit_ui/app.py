"""WealthWise AI Streamlit web app.

A polished browser chat UI for the financial advisor agent, with a full
dashboard showing KPIs, budgets, and charts.

    streamlit run src/streamlit_ui/app.py
"""

import io
import uuid

import pandas as pd
import streamlit as st

from src.backend.wealthwise.agent import chat
from src.backend.wealthwise.data import generate_transactions
from src.backend.wealthwise.dashboard import dashboard_snapshot, snapshot_summary
from src.backend.wealthwise.ingest import normalize, strip_preamble, detect_currency, read_statement_csv, CURRENCY_SYMBOLS
from src.backend.wealthwise.tools.calculators import calculate_investment_growth
from src.backend.wealthwise.tools.transaction_tools import set_active_transactions
from src.streamlit_ui.charts import spending_chart, cashflow_chart, investment_growth_chart

st.set_page_config(page_title="WealthWise AI", page_icon="💰", layout="wide")

# --- Theme / custom styling ---------------------------------------------
ACCENT = "#10b981"        # emerald
ACCENT_DARK = "#059669"
BG_CARD = "#161b22"
BORDER = "#262d3a"

st.markdown(
    f"""
    <style>
    /* Base */
    .stApp {{ background: #0d1117; }}
    #MainMenu, header[data-testid="stHeader"], footer {{ visibility: hidden; }}
    .block-container {{ padding-top: 2.2rem; max-width: 1100px; }}

    /* Hero header */
    .fg-hero {{ margin-bottom: 1.4rem; }}
    .fg-title {{
        font-size: 2.4rem; font-weight: 800; letter-spacing: -0.02em;
        background: linear-gradient(90deg, {ACCENT}, #38bdf8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin: 0;
    }}
    .fg-sub {{ color: #8b949e; font-size: 0.95rem; margin-top: 0.2rem; }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{ background: #0b0e14; border-right: 1px solid {BORDER}; }}
    section[data-testid="stSidebar"] h2 {{ font-size: 1.05rem; color: #e6edf3; }}

    /* Metric cards */
    div[data-testid="stMetric"] {{
        background: {BG_CARD}; border: 1px solid {BORDER};
        border-radius: 14px; padding: 14px 16px;
    }}
    div[data-testid="stMetricValue"] {{ font-size: 1.5rem; font-weight: 700; }}
    div[data-testid="stMetricLabel"] {{ color: #8b949e; }}

    /* Chat bubbles */
    div[data-testid="stChatMessage"] {{
        background: {BG_CARD}; border: 1px solid {BORDER};
        border-radius: 16px; padding: 6px 14px; margin-bottom: 8px;
    }}

    /* Example-question chips */
    div[data-testid="stButton"] > button {{
        background: {BG_CARD}; color: #c9d1d9;
        border: 1px solid {BORDER}; border-radius: 12px;
        padding: 12px 14px; text-align: left; font-size: 0.9rem;
        transition: all 0.15s ease; width: 100%;
    }}
    div[data-testid="stButton"] > button:hover {{
        border-color: {ACCENT}; color: #fff;
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(16,185,129,0.15);
    }}

    /* Chat input */
    div[data-testid="stChatInput"] textarea {{ font-size: 0.95rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def _sample_data() -> pd.DataFrame:
    return generate_transactions()


EXAMPLES = [
    "How should I budget my $5000 monthly income?",
    "How much emergency fund do I need if my expenses are $3000?",
    "Should I pay off debt or invest first?",
    "Monthly payment on a $300,000 mortgage at 4.5% for 30 years?",
]

# --- State ---------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id =
