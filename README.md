# refund-copilot_New

import streamlit as st
import pandas as pd
import numpy as np

from services.insight_engine import generate_auto_insights
from services.query_engine import answer_query, get_suggested_questions
from services.dashboard_builder import render_full_dashboard


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Refund Analytics Copilot",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# GLOBAL STYLING
# ============================================================

def inject_app_css():
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(180deg, #0b1220 0%, #111827 100%);
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    .app-banner {
        padding: 18px 22px;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(59,130,246,0.22), rgba(139,92,246,0.18));
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 16px;
    }

    .app-title {
        font-size: 32px;
        font-weight: 800;
        color: white;
        margin-bottom: 6px;
        letter-spacing: -0.3px;
    }

    .app-subtitle {
        font-size: 14px;
        color: #cbd5e1;
        margin-bottom: 0px;
    }

    .small-chip {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        margin-right: 6px;
        margin-top: 10px;
        background: rgba(96,165,250,0.15);
        color: #bfdbfe;
        border: 1px solid rgba(96,165,250,0.25);
    }

    .side-card {
        background: rgba(17,24,39,0.8);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 14px;
        margin-bottom: 14px;
    }

    .side-title {
        color: white;
        font-size: 16px;
        font-weight: 800;
        margin-bottom: 10px;
    }

    .helper-box {
        background: rgba(17,24,39,0.78);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 16px;
        margin-top: 10px;
    }

    .helper-title {
        color: white;
        font-size: 18px;
        font-weight: 800;
        margin-bottom: 10px;
    }

    .helper-text {
        color: #cbd5e1;
        font-size: 14px;
        line-height: 1.6;
    }

    .query-box {
        background: rgba(17,24,39,0.72);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 16px;
        margin-bottom: 14px;
    }

    .insight-item {
        background: rgba(17,24,39,0.78);
        border-left: 4px solid #60a5fa;
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
        color: #dbeafe;
    }

    .footer-note {
        color: #94a3b8;
        font-size: 12px;
        margin-top: 16px;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================
# COLUMN STANDARDIZATION / PREPROCESSING
# ============================================================

COLUMN_ALIASES = {
    "requested refund amount": "requested_refund_amount",
    "requested_refund_amount": "requested_refund_amount",
    "refund amount": "requested_refund_amount",
    "refund_amount": "requested_refund_amount",
    "amount": "requested_refund_amount",

    "approved amount": "approved_amount",
    "approved_amount": "approved_amount",

    "seller": "seller_name",
    "seller name": "seller_name",
    "seller_name": "seller_name",
    "merchant": "seller_name",

    "category": "category",

    "refund reason": "refund_reason",
    "reason": "refund_reason",
    "refund_reason": "refund_reason",

    "resolution": "resolution",
    "status": "resolution",

    "city": "city",

    "finance status": "finance_team_status",
    "finance team status": "finance_team_status",
    "finance_team_status": "finance_team_status",

    "order date": "order_date",
    "order_date": "order_date",
    "customer raised date": "customer_raised_date",
    "customer_raised_date": "customer_raised_date",
    "delivery date": "delivery_date",
    "delivery_date": "delivery_date",
    "date": "date",

    "brand": "brand",
    "zone": "zone",
    "state": "state",
    "courier": "courier",
    "payment mode": "payment_mode",
    "payment_mode": "payment_mode"
}


DATE_CANDIDATES = [
    "order_date",
    "customer_raised_date",
    "delivery_date",
    "date",
    "created_at"
]

NUMERIC_CANDIDATES = [
    "requested_refund_amount",
    "approved_amount"
]


def normalize_col_name(col):
    return (
        str(col)
        .strip()
        .lower()
        .replace("\n", " ")
        .replace("-", " ")
        .replace("/", " ")
        .replace("__", "_")
    )


def standardize_columns(df):
    rename_map = {}
    for col in df.columns:
        norm = normalize_col_name(col)
        norm = " ".join(norm.split())
        if norm in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[norm]
        else:
            rename_map[col] = norm.replace(" ", "_")

    df = df.rename(columns=rename_map)
    return df


def preprocess_dataframe(df):
    df = df.copy()

    # standardize columns
    df = standardize_columns(df)

    # trim string columns
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    # convert dates
    for col in DATE_CANDIDATES:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # convert numeric cols
    for col in NUMERIC_CANDIDATES:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("₹", "", regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # if approved_amount missing but there is a generic amount column mapped
    if "approved_amount" in df.columns:
        df["approved_amount"] = pd.to_numeric(df["approved_amount"], errors="coerce")

    # if resolution exists, standardize casing
    if "resolution" in df.columns:
        df["resolution"] = df["resolution"].astype(str).str.strip()

    # optional date features
    best_date = get_best_date_column(df)
    if best_date is not None:
        df["year"] = df[best_date].dt.year
        df["month"] = df[best_date].dt.month
        df["month_name"] = df[best_date].dt.strftime("%b")
        df["year_month"] = df[best_date].dt.to_period("M").astype(str)

    return df


def get_best_date_column(df):
    for c in DATE_CANDIDATES:
        if c in df.columns:
            return c
    return None


# ============================================================
# FILTER HELPERS
# ============================================================

def apply_sidebar_filters(df):
    """
    Returns filtered_df + filter selections
    """
    st.sidebar.markdown("## 🎛 Filters")

    if df is None or df.empty:
        return df, {}

    temp = df.copy()
    filters_used = {}

    # date column
    date_col = get_best_date_column(temp)

    # YEAR FILTER
    if "year" in temp.columns and temp["year"].notna().any():
        years = sorted([int(y) for y in temp["year"].dropna().unique()])
        if years:
            selected_years = st.sidebar.multiselect(
                "Select Year",
                options=years,
                default=years
            )
            if selected_years:
                temp = temp[temp["year"].isin(selected_years)]
                filters_used["year"] = selected_years

    # seller filter
    if "seller_name" in temp.columns:
        sellers = sorted(temp["seller_name"].dropna().astype(str).unique().tolist())
        if len(sellers) > 0:
            selected_sellers = st.sidebar.multiselect(
                "Seller",
                options=sellers,
                default=[]
            )
            if selected_sellers:
                temp = temp[temp["seller_name"].astype(str).isin(selected_sellers)]
                filters_used["seller_name"] = selected_sellers

    # category filter
    if "category" in temp.columns:
        categories = sorted(temp["category"].dropna().astype(str).unique().tolist())
        if len(categories) > 0:
            selected_categories = st.sidebar.multiselect(
                "Category",
                options=categories,
                default=[]
            )
            if selected_categories:
                temp = temp[temp["category"].astype(str).isin(selected_categories)]
                filters_used["category"] = selected_categories

    # resolution filter
    if "resolution" in temp.columns:
        resolutions = sorted(temp["resolution"].dropna().astype(str).unique().tolist())
        if len(resolutions) > 0:
            selected_resolutions = st.sidebar.multiselect(
                "Resolution",
                options=resolutions,
                default=[]
            )
            if selected_resolutions:
                temp = temp[temp["resolution"].astype(str).isin(selected_resolutions)]
                filters_used["resolution"] = selected_resolutions

    # city filter
    if "city" in temp.columns:
        cities = sorted(temp["city"].dropna().astype(str).unique().tolist())
        if len(cities) > 0:
            selected_cities = st.sidebar.multiselect(
                "City",
                options=cities,
                default=[]
            )
            if selected_cities:
                temp = temp[temp["city"].astype(str).isin(selected_cities)]
                filters_used["city"] = selected_cities

    # top_n selector
    top_n = st.sidebar.slider("Top N for charts", min_value=5, max_value=25, value=10, step=1)
    filters_used["top_n"] = top_n

    # reset note
    st.sidebar.caption("Tip: Clear filters from the multi-select boxes to return to full data.")

    return temp, filters_used


# ============================================================
# LANDING / HEADER
# ============================================================

def render_top_banner(df):
    total_rows = len(df) if df is not None else 0

    st.markdown(f"""
    <div class="app-banner">
        <div class="app-title">📊 Refund Analytics Copilot</div>
        <div class="app-subtitle">
            Upload refund data → auto-generate insights → visualize trends → ask natural language questions.
            Built for hackathon demo with dashboard + AI insight engine + chat analytics.
        </div>
        <div>
            <span class="small-chip">Rows Loaded: {total_rows:,}</span>
            <span class="small-chip">CSV Analytics</span>
            <span class="small-chip">Interactive Dashboard</span>
            <span class="small-chip">AI Query Engine</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar_info(df):
    st.sidebar.markdown(
        """
        <div class="side-card">
            <div class="side-title">📁 Upload Instructions</div>
            <div style="color:#cbd5e1; font-size:13px; line-height:1.6;">
                Upload a CSV file with refund data. Best results if your file contains columns like:
                <ul>
                    <li>requested_refund_amount</li>
                    <li>approved_amount</li>
                    <li>seller_name</li>
                    <li>category</li>
                    <li>refund_reason</li>
                    <li>resolution</li>
                    <li>city</li>
                    <li>order_date / customer_raised_date / delivery_date</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if df is not None and not df.empty:
        st.sidebar.markdown(
            f"""
            <div class="side-card">
                <div class="side-title">📌 Dataset Summary</div>
                <div style="color:#cbd5e1; font-size:13px; line-height:1.8;">
                    Rows: <b>{len(df):,}</b><br>
                    Columns: <b>{len(df.columns)}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# TAB 2: AUTO INSIGHTS
# ============================================================

def render_auto_insights_tab(df):
    st.subheader("🔎 Auto Insights Engine")

    st.markdown("""
    <div class="helper-box">
        <div class="helper-title">How this works</div>
        <div class="helper-text">
            This engine scans the uploaded refund data and automatically highlights
            patterns such as refund concentration, approval trends, seller/category hotspots,
            and potential risk areas.
        </div>
    </div>
    """, unsafe_allow_html=True)

    try:
        insights = generate_auto_insights(df)
    except Exception as e:
        insights = []
        st.error(f"Auto insight generation failed: {e}")

    if insights:
        st.markdown("### Generated Insights")
        for idx, ins in enumerate(insights, 1):
            st.markdown(f"""
            <div class="insight-item">
                <b>Insight {idx}:</b> {ins}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No insights generated from the uploaded data.")


# ============================================================
# TAB 3: CHAT / ASK THE DATA
# ============================================================

def render_chat_tab(df, top_n=10):
    st.subheader("💬 Ask the Refund Data")

    st.markdown("""
    <div class="helper-box">
        <div class="helper-title">Ask natural language questions</div>
        <div class="helper-text">
            Ask questions like:
            <ul>
                <li>Top 10 sellers by refund amount</li>
                <li>Monthly refund trend</li>
                <li>Approved vs rejected split</li>
                <li>Refund by category</li>
                <li>Top refund reasons</li>
                <li>Top 5 sellers by approved refund in 2025</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

    suggestions = get_suggested_questions()

    st.markdown("### Suggested Questions")
    cols = st.columns(3)
    for i, q in enumerate(suggestions[:9]):
        with cols[i % 3]:
            if st.button(q, key=f"suggest_{i}"):
                st.session_state["suggested_query"] = q

    default_query = st.session_state.get("suggested_query", "")

    user_query = st.text_input(
        "Ask a question about the uploaded refund data",
        value=default_query,
        placeholder="Example: Top 10 sellers by refund amount"
    )

    if user_query:
        result = answer_query(df, user_query, default_top_n=top_n)

        st.markdown("## 📌 Summary")
        st.info(result["summary"])

        if result["figure"] is not None:
            st.plotly_chart(result["figure"], use_container_width=True)
        else:
            st.warning("No chart could be generated for this query.")

        st.markdown("## 🔍 Insights")
        for ins in result["insights"]:
            st.markdown(f"- {ins}")

        with st.expander("Debug / Query Understanding"):
            st.write({
                "metric": result["metric"],
                "dimension": result["dimension"],
                "chart_type": result["chart_type"],
                "freq": result["freq"],
                "filtered_rows": result["filtered_rows"]
            })


# ============================================================
# MAIN APP
# ============================================================

def main():
    inject_app_css()

    st.sidebar.title("⚙ Control Panel")

    uploaded_file = st.sidebar.file_uploader(
        "Upload refund CSV file",
        type=["csv"]
    )

    if uploaded_file is None:
        st.markdown("""
        <div class="app-banner">
            <div class="app-title">📊 Refund Analytics Copilot</div>
            <div class="app-subtitle">
                Upload a CSV file from the left sidebar to start generating dashboard insights,
                AI summaries, and visual analytics.
            </div>
            <div>
                <span class="small-chip">Executive Dashboard</span>
                <span class="small-chip">Auto Insights</span>
                <span class="small-chip">Ask the Data</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        ## What this app can do
        - Upload refund CSV data
        - Auto-generate insights
        - Build interactive visualizations
        - Ask questions in plain English
        - Highlight top sellers, categories, reasons, and trends

        ### Recommended columns
        - `requested_refund_amount`
        - `approved_amount`
        - `seller_name`
        - `category`
        - `refund_reason`
        - `resolution`
        - `city`
        - `order_date` / `customer_raised_date` / `delivery_date`
        """)
        return

    # Read file
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read the CSV file: {e}")
        return

    if raw_df.empty:
        st.error("Uploaded CSV is empty.")
        return

    # preprocess
    df = preprocess_dataframe(raw_df)

    # sidebar dataset info
    render_sidebar_info(df)

    # sidebar filters
    filtered_df, filters_used = apply_sidebar_filters(df)
    top_n = filters_used.get("top_n", 10)

    # top banner
    render_top_banner(filtered_df)

    # if filters remove all rows
    if filtered_df.empty:
        st.warning("No rows available after applying filters. Please change the filter selections.")
        return

    # tabs
    tab1, tab2, tab3 = st.tabs([
        "📊 Executive Dashboard",
        "🔎 Auto Insights",
        "💬 Ask the Data"
    ])

    # TAB 1: dashboard
    with tab1:
        render_full_dashboard(
            filtered_df,
            top_n=top_n,
            title="Refund Analytics Copilot",
            subtitle="AI-powered refund intelligence dashboard for hackathon demo",
            show_snapshot=True,
            show_ai_insights=True
        )

    # TAB 2: auto insights
    with tab2:
        render_auto_insights_tab(filtered_df)

    # TAB 3: chatbot / ask the data
    with tab3:
        render_chat_tab(filtered_df, top_n=top_n)

    # footer
    st.markdown("""
    <div class="footer-note">
        Built with Streamlit • Refund Analytics Copilot • Hackathon Demo App
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main(). can run this 
