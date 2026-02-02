import os
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import mannwhitneyu

# =========================
# Page + Branding
# =========================
st.set_page_config(
    page_title="Retail H&M • Analytics Demo",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "data"
TX_FP = os.path.join(DATA_DIR, "transactions_train.csv")
ART_FP = os.path.join(DATA_DIR, "articles.csv")
CUST_FP = os.path.join(DATA_DIR, "customers.csv")

# =========================
# Styles (Hero + small UI)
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
.hero h1 { margin: 0; font-size: 2.2rem; line-height: 1.1; }
.hero p { margin: 0.4rem 0 0; opacity: 0.92; font-size: 1.05rem; }
.badge {
  display:inline-block;
  padding: 0.25rem 0.55rem;
  border-radius: 999px;
  background: rgba(255,255,255,0.16);
  margin-right: 0.5rem;
  font-size: 0.85rem;
}
.small-note { opacity: 0.8; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div>
    <span class="badge">Streamlit</span>
    <span class="badge">Retail / Omnicanal</span>
    <span class="badge">H&M Kaggle</span>
  </div>
  <h1>Retail Transactions Dashboard</h1>
  <p>Executive demo: volumen, ticket y comparación de canal (tienda vs online).</p>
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
def load_articles_customers():
    articles = pd.read_csv(ART_FP)
    customers = pd.read_csv(CUST_FP)
    return articles, customers

@st.cache_data(show_spinner=True)
def load_transactions(sample_n: int | None, seed: int = 42):
    # Reduce RAM: usecols + dtype + parse_dates
    usecols = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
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
    if sample_n and len(tx) > sample_n:
        tx = tx.sample(sample_n, random_state=seed)

    tx["canal"] = tx["sales_channel_id"].map({1: "Tienda física", 2: "Online"}).fillna("Desconocido")
    tx["date"] = tx["t_dat"].dt.date
    return tx

articles, customers = load_articles_customers()

# =========================
# Sidebar Controls
# =========================
with st.sidebar:
    st.subheader("Controles de demo")

    demo_mode = st.toggle("Modo Demo (recomendado)", value=True)
    if demo_mode:
        sample_n = 250_000
        st.caption("✅ Rápido y estable para Render/entrevista.")
    else:
        sample_n = st.number_input(
            "Muestra (# filas, 0 = todo)",
            min_value=0,
            max_value=2_000_000,
            value=300_000,
            step=50_000
        )
        sample_n = None if sample_n == 0 else int(sample_n)

    st.divider()
    st.markdown("**Filtros**")

tx = load_transactions(sample_n=sample_n)

min_d, max_d = tx["date"].min(), tx["date"].max()

with st.sidebar:
    date_range = st.date_input("Rango de fechas", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    canales = st.multiselect("Canal", options=sorted(tx["canal"].unique()), default=sorted(tx["canal"].unique()))
    st.caption(f"Rango dataset: {min_d} → {max_d}")

if isinstance(date_range, tuple) and len(date_range) == 2:
    d1, d2 = date_range
else:
    d1, d2 = min_d, max_d

txf = tx[(tx["date"] >= d1) & (tx["date"] <= d2) & (tx["canal"].isin(canales))].copy()

# =========================
# KPI Row
# =========================
def safe_median(x):
    x = pd.to_numeric(x, errors="coerce")
    return float(np.nanmedian(x)) if len(x) else np.nan

k1, k2, k3, k4 = st.columns(4)
k1.metric("Transacciones", f"{len(txf):,}")
k2.metric("Clientes únicos", f"{txf['customer_id'].nunique():,}")
k3.metric("Artículos únicos", f"{txf['article_id'].nunique():,}")
k4.metric("Ingreso (Σ price)", f"{txf['price'].sum():,.2f}")

st.caption("Nota: dataset muestreado para performance (modo demo).")  # ok para demo

st.divider()

# =========================
# Tabs
# =========================
tab1, tab2, tab3 = st.tabs(["📌 Overview", "🛒 Canales", "🏷️ Top artículos"])

with tab1:
    st.subheader("Volumen en el tiempo")
    per_day = (
        txf.groupby("date", as_index=False)
           .size()
           .rename(columns={"size": "transacciones"})
    )
    st.line_chart(per_day.set_index("date")["transacciones"])

    st.markdown("**Insight rápido:** En retail suelen existir picos por campañas/fin de semana; este gráfico permite detectar patrones y evaluar impacto omnicanal.")

with tab2:
    st.subheader("Comparación Tienda física vs Online")

    # Ticket por transacción (aquí price es por item; para ticket real necesitarías order_id, no existe)
    # Aun así, sirve como proxy: "valor por línea / artículo"
    fis = txf.loc[txf["canal"] == "Tienda física", "price"].dropna()
    onl = txf.loc[txf["canal"] == "Online", "price"].dropna()

    c1, c2, c3 = st.columns(3)
    med_f = safe_median(fis)
    med_o = safe_median(onl)
    uplift = ((med_o - med_f) / med_f * 100) if med_f and not np.isnan(med_f) else np.nan

    c1.metric("Mediana (Tienda)", f"{med_f:,.2f}" if not np.isnan(med_f) else "—")
    c2.metric("Mediana (Online)", f"{med_o:,.2f}" if not np.isnan(med_o) else "—")
    c3.metric("Uplift Online vs Tienda", f"{uplift:,.1f}%" if not np.isnan(uplift) else "—")

    st.markdown("### Distribución (proxy de ticket)")
    # Streamlit no tiene boxplot nativo; usamos histogramas simples
    left, right = st.columns(2)
    with left:
        st.write("Tienda física")
        st.bar_chart(pd.Series(fis).value_counts(bins=30, sort=False))
    with right:
        st.write("Online")
        st.bar_chart(pd.Series(onl).value_counts(bins=30, sort=False))

    st.markdown("### Test estadístico (Mann–Whitney U)")
    if len(fis) > 30 and len(onl) > 30:
        # Sample para que el test sea rápido
        fis_s = fis.sample(min(len(fis), 50_000), random_state=42)
        onl_s = onl.sample(min(len(onl), 50_000), random_state=42)
        stat, p = mannwhitneyu(fis_s, onl_s, alternative="two-sided")
        st.write(f"U = {stat:,.0f} | p-value = {p:.3e}")

        if p < 0.05:
            st.success("Conclusión: se rechaza H₀. Hay diferencia estadísticamente significativa entre canales.")
            st.markdown("- Implicación: base cuantitativa para decisiones omnicanal (ej. Click & Collect) usando proxies.")
        else:
            st.warning("Conclusión: no se rechaza H₀. No hay evidencia suficiente de diferencia entre canales en esta muestra.")
    else:
        st.info("No hay suficientes datos en los filtros actuales para correr el test.")

with tab3:
    st.subheader("Top 20 artículos por # transacciones")
    top = (
        txf["article_id"]
        .value_counts()
        .head(20)
        .rename_axis("article_id")
        .reset_index(name="transacciones")
    )

    if "article_id" in articles.columns:
        top = top.merge(articles, on="article_id", how="left")

    st.dataframe(top, use_container_width=True)

    st.caption("Tip: para una demo de negocio, agrega filtros por categoría/department si existen columnas en articles.csv.")
