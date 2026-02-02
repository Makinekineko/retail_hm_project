import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# =========================
# Page config
# =========================
st.set_page_config(
    page_title="Retail Analytics – H&M",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "data"
TX_FP = os.path.join(DATA_DIR, "transactions_train.csv")
ART_FP = os.path.join(DATA_DIR, "articles.csv")
CUST_FP = os.path.join(DATA_DIR, "customers.csv")

# =========================
# Minimal styling
# =========================
st.markdown("""
<style>
.hero {
  padding: 1.6rem 1.4rem;
  border-radius: 16px;
  background: linear-gradient(120deg, #111111, #D50032);
  color: white;
  margin-bottom: 1rem;
}
.hero h1 { margin: 0; font-size: 2.2rem; line-height: 1.15; }
.hero p  { margin: .45rem 0 0; opacity: .92; font-size: 1.05rem; }
.small { opacity:.75; font-size:.9rem; }
</style>
<div class="hero">
  <h1>Retail Transactions Analytics</h1>
  <p>Omnichannel insights • Physical vs Online • Interactive visuals (Plotly)</p>
</div>
""", unsafe_allow_html=True)

# =========================
# Safety checks
# =========================
def require_file(path: str):
    if not os.path.exists(path):
        st.error(f"No encuentro el archivo: {path}")
        st.stop()

require_file(TX_FP)
require_file(ART_FP)
require_file(CUST_FP)

# =========================
# Loaders
# =========================
@st.cache_data(show_spinner=True)
def load_small_tables():
    articles = pd.read_csv(ART_FP)
    customers = pd.read_csv(CUST_FP)
    return articles, customers

@st.cache_data(show_spinner=True)
def load_transactions(sample_n: int = 250_000):
    usecols = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]

    # dtypes para reducir RAM y acelerar
    dtypes = {
        "customer_id": "string",
        "article_id": "int32",
        "price": "float32",
        "sales_channel_id": "int8",
    }

    tx = pd.read_csv(
        TX_FP,
        usecols=usecols,
        dtype=dtypes,
        parse_dates=["t_dat"],
    )

    tx = tx.dropna(subset=["t_dat"])

    # sample silencioso (pro)
    if sample_n and len(tx) > sample_n:
        tx = tx.sample(sample_n, random_state=42)

    tx["canal"] = tx["sales_channel_id"].map({1: "Physical store", 2: "Online"}).fillna("Unknown")
    tx["date"] = tx["t_dat"].dt.date
    return tx

articles, customers = load_small_tables()
tx = load_transactions()

# =========================
# Sidebar filters
# =========================
with st.sidebar:
    st.subheader("Filters")
    min_d, max_d = tx["date"].min(), tx["date"].max()

    date_range = st.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    channels = st.multiselect("Sales channel", options=sorted(tx["canal"].unique()), default=sorted(tx["canal"].unique()))

d1, d2 = date_range
txf = tx[(tx["date"] >= d1) & (tx["date"] <= d2) & (tx["canal"].isin(channels))].copy()

# =========================
# KPIs
# =========================
k1, k2, k3, k4 = st.columns(4)
k1.metric("Transactions", f"{len(txf):,}")
k2.metric("Unique customers", f"{txf['customer_id'].nunique():,}")
k3.metric("Unique articles", f"{txf['article_id'].nunique():,}")
k4.metric("Revenue (sum price)", f"{txf['price'].sum():,.2f}")

st.caption("Scope optimized for interactive analytics.")

st.divider()

# =========================
# Plotly charts
# =========================
left, right = st.columns(2)

with left:
    st.subheader("Transactions over time")

    per_day = (
        txf.groupby("date", as_index=False)
           .size()
           .rename(columns={"size": "transactions"})
    )

    fig_line = px.line(
        per_day,
        x="date",
        y="transactions",
        markers=True,
        title=None,
        template="plotly_dark",
    )
    fig_line.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_line, use_container_width=True)

with right:
    st.subheader("Channel mix")

    mix = (
        txf["canal"]
        .value_counts()
        .rename_axis("channel")
        .reset_index(name="transactions")
    )

    fig_bar = px.bar(
        mix,
        x="channel",
        y="transactions",
        text="transactions",
        template="plotly_dark",
    )
    fig_bar.update_traces(textposition="outside", cliponaxis=False)
    fig_bar.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# =========================
# Price distribution + boxplot
# =========================
st.subheader("Price distribution by channel")

c1, c2 = st.columns([1.2, 1])

with c1:
    # Histograma por canal (overlay)
    fig_hist = px.histogram(
        txf,
        x="price",
        color="canal",
        nbins=60,
        barmode="overlay",
        opacity=0.55,
        template="plotly_dark",
    )
    fig_hist.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_hist, use_container_width=True)

with c2:
    # Boxplot limpio por canal
    fig_box = px.box(
        txf,
        x="canal",
        y="price",
        points="outliers",
        template="plotly_dark",
    )
    fig_box.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_box, use_container_width=True)

# Insight (pro, sin "demo")
medians = txf.groupby("canal")["price"].median().sort_values(ascending=False)
if len(medians) >= 2:
    top = medians.index[0]
    bottom = medians.index[-1]
    uplift = ((medians[top] - medians[bottom]) / medians[bottom] * 100) if medians[bottom] else np.nan
    st.info(
        f"Insight: Median price is higher in **{top}** vs **{bottom}** "
        f"(uplift ≈ {uplift:.1f}%). This supports omnichannel initiatives (e.g., Click & Collect) using proxy metrics."
    )

st.divider()

# =========================
# Top sellers (como antes: tabla)
# =========================
st.subheader("Top 20 articles by transaction volume")

top_articles = (
    txf["article_id"]
    .value_counts()
    .head(20)
    .rename_axis("article_id")
    .reset_index(name="transactions")
)

# Si quieres unir info de articles.csv si existe article_id
if "article_id" in articles.columns:
    top_articles = top_articles.merge(articles, on="article_id", how="left")

st.dataframe(top_articles, use_container_width=True)


st.divider()

st.subheader("Data preview (sample = 5)")
sample5 = txf.sample(min(5, len(txf)), random_state=42) if len(txf) else txf
st.dataframe(sample5, use_container_width=True)

with st.expander("Data dictionary (what each field means)"):
    st.markdown("""
**transactions_train.csv (fields used in this app)**  
- **t_dat**: transaction date (YYYY-MM-DD).  
- **customer_id**: unique customer identifier (hashed).  
- **article_id**: unique product identifier.  
- **price**: item price (numeric).  
- **sales_channel_id**: channel code (1 = physical store, 2 = online).  
- **canal**: human-readable channel label derived from `sales_channel_id`.  
- **date**: simplified date derived from `t_dat` (used for grouping).

**How to read the KPIs**  
- **Transactions**: number of rows (items sold) in the filtered data.  
- **Unique customers**: distinct customers in the filtered data.  
- **Unique articles**: distinct articles in the filtered data.  
- **Revenue (sum price)**: sum of `price` in the filtered data (proxy revenue).

⚠️ Note: This dataset has no `order_id`, so “ticket” is approximated using price distributions per item line.
""")
