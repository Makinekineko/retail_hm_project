import os
import pandas as pd
import streamlit as st
import plotly.express as px

# -----------------------------
# Config general
# -----------------------------
st.set_page_config(
    page_title="Retail H&M | Dashboard (Sample)",
    page_icon="🛍️",
    layout="wide",
)

DATA_DIR = "data"

# Archivos (en Render solo existe transactions_sample.csv según tu repo)
TX_SAMPLE = os.path.join(DATA_DIR, "transactions_sample.csv")

# Opcionales (si en el futuro subes samples, la app los usa automáticamente)
ART_SAMPLE = os.path.join(DATA_DIR, "articles_sample.csv")
CUST_SAMPLE = os.path.join(DATA_DIR, "customers_sample.csv")


def _file_exists(fp: str) -> bool:
    return os.path.exists(fp) and os.path.isfile(fp)


# -----------------------------
# Carga de datos
# -----------------------------
@st.cache_data(show_spinner=True)
def load_transactions(tx_fp: str) -> pd.DataFrame:
    # Cargar solo columnas necesarias para que vuele
    usecols = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
    tx = pd.read_csv(tx_fp, usecols=usecols)

    tx["t_dat"] = pd.to_datetime(tx["t_dat"], errors="coerce")
    tx = tx.dropna(subset=["t_dat"])

    tx["canal"] = tx["sales_channel_id"].map({1: "Tienda física", 2: "Online"}).fillna("Desconocido")
    tx["fecha"] = tx["t_dat"].dt.date

    # Asegurar numérico
    tx["price"] = pd.to_numeric(tx["price"], errors="coerce")

    return tx


@st.cache_data(show_spinner=False)
def load_optional_catalogs():
    """
    Carga catálogos si existen.
    Si no existen, regresa None y la app sigue sin romper.
    """
    articles = None
    customers = None

    if _file_exists(ART_SAMPLE):
        articles = pd.read_csv(ART_SAMPLE)

    if _file_exists(CUST_SAMPLE):
        customers = pd.read_csv(CUST_SAMPLE)

    return articles, customers


# -----------------------------
# Helpers de análisis
# -----------------------------
def compute_tickets(tx: pd.DataFrame) -> pd.DataFrame:
    """
    Ticket aproximado por cliente y fecha.
    (En este dataset cada fila es una compra de un artículo).
    """
    ticket = (
        tx.groupby(["customer_id", "fecha", "canal"], as_index=False)
        .agg(
            ticket_value=("price", "sum"),
            items=("article_id", "count"),
        )
    )
    return ticket


def safe_top_articles(tx: pd.DataFrame, top_n: int, articles: pd.DataFrame | None) -> pd.DataFrame:
    top = tx["article_id"].value_counts().head(top_n).reset_index()
    top.columns = ["article_id", "compras"]

    # Si hay catálogo, intenta enriquecer
    if articles is not None and "article_id" in articles.columns:
        # Detectar columna nombre posible
        name_col = None
        for c in ["prod_name", "product_name", "detail_desc"]:
            if c in articles.columns:
                name_col = c
                break

        if name_col:
            top = top.merge(articles[["article_id", name_col]], on="article_id", how="left")
            top[name_col] = top[name_col].fillna("(sin nombre)")
            # Reordenar columnas
            top = top[[ "article_id", name_col, "compras" ]]
        # si no hay name_col, se queda como IDs (sin romper)

    return top


def pct_uplift(a: float, b: float) -> float | None:
    # uplift de b sobre a: (b-a)/a
    if a is None or pd.isna(a) or a == 0 or b is None or pd.isna(b):
        return None
    return (b - a) / a


# -----------------------------
# UI - Header
# -----------------------------
st.title("🛍️ Retail H&M — Dashboard interactivo (Sample)")
st.caption("Comparación de comportamiento por canal usando un sample del dataset H&M (Kaggle).")

# Validar archivo de transacciones
if not _file_exists(TX_SAMPLE):
    st.error(
        "No se encontró el archivo required: `data/transactions_sample.csv`.\n\n"
        "Verifica que exista en tu repo y que Render lo haya desplegado."
    )
    st.stop()

# Cargar datos
tx = load_transactions(TX_SAMPLE)
articles, customers = load_optional_catalogs()

# -----------------------------
# Sidebar - Controles
# -----------------------------
st.sidebar.header("⚙️ Controles")

min_date = pd.to_datetime(tx["t_dat"].min()).date()
max_date = pd.to_datetime(tx["t_dat"].max()).date()

date_range = st.sidebar.date_input(
    "Rango de fechas",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

canales_sel = st.sidebar.multiselect(
    "Canales",
    options=sorted(tx["canal"].unique().tolist()),
    default=sorted(tx["canal"].unique().tolist()),
)

top_n = st.sidebar.slider("Top artículos (más vendidos)", min_value=5, max_value=30, value=10, step=1)

st.sidebar.divider()
st.sidebar.write("📌 **Nota**: El catálogo (`articles/customers`) es opcional. Si no está, el dashboard funciona con IDs.")

# Filtrar
mask = (tx["fecha"] >= start_date) & (tx["fecha"] <= end_date) & (tx["canal"].isin(canales_sel))
tx_f = tx.loc[mask].copy()

if tx_f.empty:
    st.warning("No hay datos en el rango/selección actual. Ajusta fechas o canales.")
    st.stop()

# -----------------------------
# KPIs
# -----------------------------
ticket = compute_tickets(tx_f)

med_store = ticket.loc[ticket["canal"] == "Tienda física", "ticket_value"].median()
med_online = ticket.loc[ticket["canal"] == "Online", "ticket_value"].median()
upl = pct_uplift(med_store, med_online)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Compras (filas)", f"{len(tx_f):,}".replace(",", " "))

with c2:
    st.metric("Clientes únicos", f"{tx_f['customer_id'].nunique():,}".replace(",", " "))

with c3:
    if not pd.isna(med_store):
        st.metric("Ticket mediano — Tienda", f"{med_store:,.2f}".replace(",", " "))
    else:
        st.metric("Ticket mediano — Tienda", "N/A")

with c4:
    if not pd.isna(med_online):
        label = "Ticket mediano — Online"
        value = f"{med_online:,.2f}".replace(",", " ")
        delta = None
        if upl is not None:
            delta = f"{upl*100:.1f}% vs tienda"
        st.metric(label, value, delta=delta)
    else:
        st.metric("Ticket mediano — Online", "N/A")

st.divider()

# -----------------------------
# Layout: Gráficas principales
# -----------------------------
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("📈 Ventas por día (suma de price)")
    ventas_dia = (
        tx_f.groupby(["fecha", "canal"], as_index=False)
        .agg(ventas=("price", "sum"), compras=("article_id", "count"))
    )

    fig1 = px.line(
        ventas_dia,
        x="fecha",
        y="ventas",
        color="canal",
        markers=True,
        hover_data={"compras": True},
    )
    fig1.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=10),
        legend_title_text="Canal",
        xaxis_title="Fecha",
        yaxis_title="Ventas (suma de price)",
    )
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("📦 Distribución del ticket por canal (boxplot)")
    fig2 = px.box(
        ticket,
        x="canal",
        y="ticket_value",
        points="outliers",
    )
    fig2.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Canal",
        yaxis_title="Ticket (suma price por cliente y día)",
    )
    st.plotly_chart(fig2, use_container_width=True)

with right:
    st.subheader("🔥 Artículos más vendidos")
    top = safe_top_articles(tx_f, top_n=top_n, articles=articles)

    # Para gráfica, siempre usar x=ID o nombre si existe
    if top.shape[1] == 3:
        # article_id, nombre, compras
        name_col = top.columns[1]
        top_plot = top.copy()
        top_plot["Etiqueta"] = top_plot[name_col].astype(str).str.slice(0, 35)
        fig3 = px.bar(
            top_plot.sort_values("compras", ascending=True),
            x="compras",
            y="Etiqueta",
            orientation="h",
        )
        fig3.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Compras (conteo)",
            yaxis_title="Producto",
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.caption("Tabla (Top) con ID + nombre + compras")
        st.dataframe(top, use_container_width=True, height=220)

    else:
        # Solo IDs
        fig3 = px.bar(
            top.sort_values("compras", ascending=True),
            x="compras",
            y=top["article_id"].astype(str),
            orientation="h",
        )
        fig3.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Compras (conteo)",
            yaxis_title="article_id",
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.caption("Tabla (Top) con article_id + compras")
        st.dataframe(top, use_container_width=True, height=220)

    if articles is None:
        st.info("No se encontró catálogo de artículos (articles_sample.csv). Se muestran IDs de producto.")

st.divider()

# -----------------------------
# Sample de 5 filas + diccionario de datos
# -----------------------------
st.subheader("🔎 Muestra rápida (5 filas)")
st.dataframe(tx_f.head(5), use_container_width=True)

with st.expander("📚 ¿Qué significa cada columna? (diccionario rápido)", expanded=True):
    st.markdown(
        """
**transactions_sample.csv (principal)**

- **t_dat**: fecha/hora de la compra (transacción).
- **fecha**: solo la fecha (derivada de `t_dat`).
- **customer_id**: identificador del cliente.
- **article_id**: identificador del producto/artículo.
- **price**: precio del artículo (en la escala del dataset).
- **sales_channel_id**: canal numérico (1=tienda física, 2=online).
- **canal**: canal en texto (derivado de `sales_channel_id`).

**Cómo calculamos “ticket” aquí (aprox.)**
- Agrupamos por **cliente + fecha + canal** y sumamos `price`.  
  Eso te da un **ticket por cliente por día**.
        """
    )

st.caption("✅ Listo para Render con solo `transactions_sample.csv`. Si después subes `articles_sample.csv`, se enriquece automáticamente.")
