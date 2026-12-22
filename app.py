import pandas as pd
import streamlit as st

st.set_page_config(page_title="Holidays & Events Explorer", layout="wide")
st.title("Explorador de Holidays & Events")

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df

df = load_data("data/holidays_clean.csv")

# Filtros laterales
years = sorted(df["year"].dropna().unique().tolist())
locales = ["Todos"] + sorted(df["locale"].dropna().unique().tolist())
types = ["Todos"] + sorted(df["type"].dropna().unique().tolist())

selected_years = st.sidebar.multiselect("Años", years, default=years)
selected_locale = st.sidebar.selectbox("Ámbito (locale)", locales)
selected_type = st.sidebar.selectbox("Tipo", types)
only_transferred = st.sidebar.checkbox("Solo transferidos", value=False)

filtered = df[df["year"].isin(selected_years)]
if selected_locale != "Todos":
    filtered = filtered[filtered["locale"] == selected_locale]
if selected_type != "Todos":
    filtered = filtered[filtered["type"] == selected_type]
if only_transferred:
    filtered = filtered[filtered["transferred"] == True]

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Registros", len(filtered))
c2.metric("Fechas únicas", filtered["date"].nunique())
c3.metric("Localidades", filtered["locale_name"].nunique())
c4.metric("Transferidos", int(filtered["transferred"].sum()))

# Gráfico temporal por año y tipo
chart_df = (
    filtered.groupby(["year", "type"])
    .size()
    .unstack(fill_value=0)
)
st.subheader("Eventos por año y tipo")
st.bar_chart(chart_df)

# Tabla filtrada y descarga
st.subheader("Detalle de registros")
st.dataframe(filtered.sort_values("date", ascending=False), use_container_width=True)

st.download_button(
    "Descargar CSV filtrado",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="holidays_filtered.csv",
    mime="text/csv",
)
