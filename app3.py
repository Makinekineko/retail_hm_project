import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# =========================
# Configuración de página
# =========================
st.set_page_config(
    page_title="Retail Analytics – H&M",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Plotly: estilo consistente tipo plotly.com (dark)
px.defaults.template = "plotly_dark"

DATA_DIR = "data"
TX_FULL = os.path.join(DATA_DIR, "transactions_train.csv")
TX_SAMPLE = os.path.join(DATA_DIR, "transactions_sample.csv")
ART_FP = os.path.join(DATA_DIR, "articles.csv")
CUST_FP = os.path.join(DATA_DIR, "customers.csv")

# =========================
# Selección inteligente del archivo de transacciones
# =========================
def pick_transactions_file():
    if os.path.exists(TX_FULL):
        return TX_FULL
    if os.path.exists(TX_SAMPLE):
        return TX_SAMPLE
    st.error("No se encontró transactions_train.csv ni transactions_sample.csv dentro de /data.")
    st.info("Solución: genera el sample con: python scripts/make_sample.py")
    st.stop()

TX_FP = pick_transactions_file()

# =========================
# Header visual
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
  <h1>Analítica de Transacciones Retail</h1>
  <p>Insights omnicanal • Tienda física vs Online • Dataset H&M</p>
</div>
""", unsafe_allow_html=True)

# =========================
# Carga de datos
# =========================
@st.cache_data(show_spinner=True)
def load_small_tables():
    articles = pd.read_csv(ART_FP)
    customers = pd.read_csv(CUST_FP)
    return articles, customers

@st.cache_data(show_spinner=True)
def load_transactions(sample_n: int = 250_000):
    """
    Carga optimizada:
    - usecols: menos columnas = menos RAM
    - dtype: reduce memoria
    - parse_dates: convierte fecha al cargar
    - sample silencioso: fluido sin "modo demo"
    """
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

    # sample silencioso para performance (sobre todo con el full)
    if sample_n and len(tx) > sample_n:
        tx = tx.sample(sample_n, random_state=42)

    tx["canal"] = tx["sales_channel_id"].map({1: "Tienda física", 2: "Online"}).fillna("Desconocido")
    tx["date"] = tx["t_dat"].dt.date
    return tx

# =========================
# ✅ Carga real (antes de usar tx)
# =========================
articles, customers = load_small_tables()
tx = load_transactions()

# =========================
# Sidebar – filtros
# =========================
with st.sidebar:
    st.subheader("Filtros")

    min_d, max_d = tx["date"].min(), tx["date"].max()

    date_range = st.date_input(
        "Rango de fechas",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
    )

    canales = st.multiselect(
        "Canal de venta",
        options=sorted(tx["canal"].unique()),
        default=sorted(tx["canal"].unique()),
    )

d1, d2 = date_range

txf = tx[
    (tx["date"] >= d1) &
    (tx["date"] <= d2) &
    (tx["canal"].isin(canales))
].copy()

# =========================
# KPIs
# =========================
k1, k2, k3, k4 = st.columns(4)
k1.metric("Transacciones", f"{len(txf):,}")
k2.metric("Clientes únicos", f"{txf['customer_id'].nunique():,}")
k3.metric("Artículos únicos", f"{txf['article_id'].nunique():,}")
k4.metric("Ingresos (suma de precios)", f"{txf['price'].sum():,.2f}")

st.caption("Alcance optimizado para analítica interactiva (visualización + performance).")

st.divider()

# =========================
# Gráficos
# =========================
left, right = st.columns(2)

with left:
    st.subheader("Transacciones a lo largo del tiempo")

    per_day = (
        txf.groupby("date", as_index=False)
           .size()
           .rename(columns={"size": "transacciones"})
    )

    fig_line = px.line(per_day, x="date", y="transacciones", markers=True)
    fig_line.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_line, use_container_width=True)

with right:
    st.subheader("Mix por canal")

    mix = (
        txf["canal"]
        .value_counts()
        .rename_axis("canal")
        .reset_index(name="transacciones")
    )

    fig_bar = px.bar(mix, x="canal", y="transacciones", text="transacciones")
    fig_bar.update_traces(textposition="outside", cliponaxis=False)
    fig_bar.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# =========================
# Distribución de precios
# =========================
st.subheader("Distribución de precios por canal")

c1, c2 = st.columns([1.2, 1])

with c1:
    fig_hist = px.histogram(
        txf,
        x="price",
        color="canal",
        nbins=60,
        barmode="overlay",
        opacity=0.55,
    )
    fig_hist.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_hist, use_container_width=True)

with c2:
    fig_box = px.box(txf, x="canal", y="price", points="outliers")
    fig_box.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_box, use_container_width=True)

# Insight automático (pro, breve)
medianas = txf.groupby("canal")["price"].median().sort_values(ascending=False)
if len(medianas) >= 2:
    top = medianas.index[0]
    bottom = medianas.index[-1]
    uplift = ((medianas[top] - medianas[bottom]) / medianas[bottom] * 100) if medianas[bottom] else np.nan
    st.info(
        f"Insight: la **mediana de precio** es mayor en **{top}** vs **{bottom}** "
        f"(uplift ≈ {uplift:.1f}%). Esto apoya decisiones omnicanal usando métricas proxy."
    )

st.divider()

# =========================
# Más vendidos (tabla)
# =========================
st.subheader("Top 20 artículos más vendidos")

top_articles = (
    txf["article_id"]
    .value_counts()
    .head(20)
    .rename_axis("article_id")
    .reset_index(name="transacciones")
)

if "article_id" in articles.columns:
    top_articles = top_articles.merge(articles, on="article_id", how="left")

st.dataframe(top_articles, use_container_width=True)

# =========================
# Sample de 5 filas
# =========================
st.divider()
st.subheader("Vista previa de datos (muestra = 5)")

if len(txf) > 0:
    sample5 = txf.sample(min(5, len(txf)), random_state=42)
    st.dataframe(sample5, use_container_width=True)
else:
    st.warning("No hay datos para mostrar con los filtros actuales.")

# =========================
# Diccionario de datos (COMPLETO)
# =========================
with st.expander("Diccionario de datos"):
    st.markdown(
        """
### Tablas utilizadas

**1) transactions_train.csv / transactions_sample.csv** *(transacciones)*  
Campos usados en esta app:

- **t_dat**: fecha de la transacción (YYYY-MM-DD).  
- **customer_id**: identificador único del cliente (anonimizado).  
- **article_id**: identificador único del producto.  
- **price**: precio por línea de artículo (proxy de valor por transacción).  
- **sales_channel_id**: código del canal  
  - **1** = tienda física  
  - **2** = online  

Campos derivados en la app:

- **canal**: etiqueta legible del canal (a partir de `sales_channel_id`).  
- **date**: fecha simplificada (a partir de `t_dat`) usada para agregaciones.

**2) articles.csv** *(productos)*  
- Contiene atributos del producto (depende de tu versión del dataset).  
- Se usa para enriquecer la tabla de “más vendidos” mediante `article_id`.

**3) customers.csv** *(clientes)*  
- Contiene atributos del cliente (anonimizado) (depende del dataset).  
- En esta versión se carga para futuras extensiones (RFM/LTV, segmentación, etc.).

---

### Cómo interpretar los KPIs

- **Transacciones**: número de registros en el dataset filtrado (**cada fila suele representar una línea de artículo**).  
- **Clientes únicos**: cantidad de `customer_id` distintos en el periodo seleccionado.  
- **Artículos únicos**: cantidad de `article_id` distintos vendidos en el periodo.  
- **Ingresos (suma de precios)**: suma de `price` en el periodo (proxy de ingresos).

---

### Nota metodológica importante (ticket / órdenes)

⚠️ Este dataset **no incluye `order_id`**.  
Por eso el “ticket” no puede calcularse como *orden completa*, y se analiza como **proxy** usando la distribución de `price` por línea de artículo y comparaciones por canal.
"""
    )
