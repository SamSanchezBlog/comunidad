import os
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

# ---------- CONFIG ----------
st.set_page_config(page_title="Fashion-MNIST Dashboard", page_icon="🧥", layout="wide")

# ---------- ESTILOS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.2rem; }
div[data-testid="stMetricValue"] { font-size: 1.6rem; }
[data-testid="stDataFrame"] table { font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)

# ---------- MAPEOS ----------
CLASS_NAMES = {
    0:"T-shirt/top",1:"Trouser",2:"Pullover",3:"Dress",4:"Coat",
    5:"Sandal",6:"Shirt",7:"Sneaker",8:"Bag",9:"Ankle boot",
}

# ---------- UTILIDADES DE CARGA ----------
def find_csv_candidates() -> list[Path]:
    """
    Busca CSVs en ./data y en la carpeta actual.
    Devuelve una lista ordenada por fecha de modificación (reciente primero).
    """
    candidates = []
    for base in [Path("data"), Path(".")]:
        if base.exists():
            candidates += list(base.glob("*.csv"))
    # únicos y ordenados por mtime desc
    uniq = sorted({p.resolve() for p in candidates}, key=lambda p: p.stat().st_mtime, reverse=True)
    return uniq

@st.cache_data(show_spinner=False)
def load_csv(any_file) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(any_file)  # acepta ruta (str/Path) o file-like
    pixel_cols = [c for c in df.columns if str(c).lower().startswith("pixel")]
    pixel_cols = sorted(pixel_cols, key=lambda x: int(str(x).lower().replace("pixel","")))
    return df, pixel_cols

def row_to_image(row_values: np.ndarray) -> np.ndarray:
    img = row_values.reshape(28, 28)
    return np.clip(img, 0, 255).astype(np.uint8)

# ---------- FUENTE DE DATOS ----------
st.sidebar.header("📁 Datos")

data_source = st.sidebar.radio(
    "Fuente de datos",
    options=["Autodetectar (./data o carpeta actual)", "Ruta local", "Subir archivo"],
    index=0
)

df = None
pixel_cols = []

# 1) Autodetectar
if data_source.startswith("Autodetectar"):
    # Prioridad: variable de entorno > ./data/*.csv > ./*.csv
    env_path = os.getenv("FASHION_CSV")
    if env_path and Path(env_path).exists():
        df, pixel_cols = load_csv(env_path)
        st.sidebar.success(f"Cargado (env): {env_path}")
    else:
        found = find_csv_candidates()
        if found:
            choice = st.sidebar.selectbox("CSV detectado:", [str(p) for p in found], index=0)
            df, pixel_cols = load_csv(choice)
            st.sidebar.success(f"Cargado: {choice}")
        else:
            st.sidebar.warning("No encontré CSV en ./data ni en esta carpeta.")

# 2) Ruta local
if df is None and data_source == "Ruta local":
    path_input = st.sidebar.text_input("Ruta absoluta o relativa al CSV", value=str(Path("data")/ "fashion-mnist.csv"))
    if path_input and Path(path_input).exists():
        df, pixel_cols = load_csv(path_input)
        st.sidebar.success(f"Cargado: {path_input}")
    else:
        st.sidebar.info("Escribe una ruta válida (ej.: data/mi_archivo.csv).")

# 3) Subir archivo
if df is None and data_source == "Subir archivo":
    uploaded = st.sidebar.file_uploader("Sube tu CSV de Fashion-MNIST", type=["csv"])
    if uploaded is not None:
        df, pixel_cols = load_csv(uploaded)
        st.sidebar.success("CSV subido correctamente.")

# Mensaje si aún no hay datos
if df is None:
    st.title("🧥 Fashion-MNIST Dashboard")
    st.caption("Pon tu CSV en **./data/** (o en esta carpeta) y el dashboard lo cargará automáticamente. "
               "También puedes elegir **Ruta local** o **Subir archivo** en la barra lateral.")
    st.stop()

# ---------- ENCABEZADO ----------
st.title("🧥 Fashion-MNIST Dashboard")
st.caption("Explora el dataset: métricas, distribución por clase, tabla e **imágenes** reconstruidas.")

# ---------- MÉTRICAS ----------
col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("Filas", f"{len(df):,}")
with col2: st.metric("Columnas", f"{df.shape[1]}")
with col3: st.metric("Clases distintas", df["label"].nunique() if "label" in df.columns else "—")
with col4: st.metric("Valores faltantes", f"{int(df.isna().sum().sum()):,}")
st.markdown("---")

# ---------- DISTRIBUCIÓN ----------
if "label" in df.columns:
    counts = df["label"].value_counts().sort_index().rename_axis("label").reset_index(name="count")
    counts["class_name"] = counts["label"].map(CLASS_NAMES)
    st.subheader("📊 Distribución de clases")
    c1, c2 = st.columns([1,2], vertical_alignment="center")
    with c1:
    # st.dataframe(counts[["label","class_name","count"]], use_container_width=True, hide_index=True)
     st.dataframe(counts[["label","class_name","count"]])

    with c2:
        import altair as alt
        chart = alt.Chart(counts).mark_bar().encode(
            x=alt.X("class_name:N", sort="-y", title="Clase"),
            y=alt.Y("count:Q", title="Cantidad"),
            tooltip=["label","class_name","count"]
        ).properties(height=300)
        st.altair_chart(chart, use_container_width=True)
else:
    st.warning("No se encontró la columna **label**.")

st.markdown("---")

# ---------- TABLA ----------
st.subheader("🧾 Vista previa")
st.dataframe(df.head(50))
st.markdown("---")

# ---------- GALERÍA ----------
st.subheader("🖼️ Galería 28×28")
if len(pixel_cols) < 784:
    st.error("No se detectaron 784 columnas de pixeles (pixel1..pixel784).")
else:
    left, right = st.columns([1,3])
    with left:
        label_filter = st.multiselect(
            "Filtrar por clase:",
            options=sorted(df["label"].unique()) if "label" in df.columns else [],
            format_func=lambda x: f"{x} – {CLASS_NAMES.get(int(x), 'Unknown')}",
            default=sorted(df["label"].unique()) if "label" in df.columns else []
        )
        n_imgs = st.slider("Cantidad de imágenes", 4, 40, 12, step=4)
        random_seed = st.number_input("Semilla", 0, 9999, 42)
    dff = df[df["label"].isin(label_filter)].copy() if "label" in df.columns and label_filter else df.copy()
    dff = dff.sample(min(n_imgs, len(dff)), random_state=int(random_seed))

    cols_per_row = 6
    rows = (len(dff) + cols_per_row - 1) // cols_per_row
    idx = 0
    for _ in range(rows):
        cols = st.columns(cols_per_row)
        for c in cols:
            if idx >= len(dff): break
            row = dff.iloc[idx]
            pixels = row[pixel_cols].to_numpy(dtype=np.uint8)
            img = row_to_image(pixels)
            cap = f"Idx {row.name}"
            if "label" in dff.columns:
                cap += f" • {row['label']} – {CLASS_NAMES.get(int(row['label']), 'Unknown')}"
            c.image(img, caption=cap, clamp=True)
            idx += 1

st.markdown("---")

# ---------- VISOR ----------
st.subheader("🔎 Visor individual")
if len(pixel_cols) >= 784:
    i = st.slider("Fila (index)", 0, len(df)-1, 0)
    row = df.iloc[i]
    img = row_to_image(row[pixel_cols].to_numpy(dtype=np.uint8))
    cc1, cc2 = st.columns([1,1])
    with cc1:
        st.image(img, caption=f"Fila {i} • Label: {row.get('label','—')} – {CLASS_NAMES.get(int(row.get('label',-1)), 'Unknown')}", clamp=True)
    with cc2:
        st.write("**Vector de pixeles (primeras 50 columnas):**")
        st.dataframe(row[pixel_cols[:50]].to_frame("valor").T)

# ---------- EXPORT ----------
st.markdown("---")
st.subheader("⬇️ Descargar subconjunto")
if "label" in df.columns:
    sel = st.multiselect(
        "Clases a exportar:",
        options=sorted(df["label"].unique()),
        format_func=lambda x: f"{x} – {CLASS_NAMES.get(int(x), 'Unknown')}",
    )
    if sel:
        dfx = df[df["label"].isin(sel)]
        st.download_button(
            "Descargar CSV filtrado",
            data=dfx.to_csv(index=False).encode("utf-8"),
            file_name="fashion_mnist_filtrado.csv",
            mime="text/csv"
        )

