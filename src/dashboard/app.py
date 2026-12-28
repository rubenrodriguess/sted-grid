import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="STED-GRID | Monitorização", layout="wide")
st.title("STED-GRID — Análise Espaço-Temporal de Anomalias (D-1 / D / D+1)")

@st.cache_data
def carregar_dados():
    return pd.read_parquet("data/processed/sted_grid_resultados.parquet")

df = carregar_dados()

col1, col2 = st.columns(2)
dico_sel = col1.selectbox("Concelho (Código DICO)", sorted(df["DICO"].unique()))
dia_evento = col2.date_input("Dia do Acontecimento (D)", value=pd.to_datetime("2025-01-25").date())

inicio = pd.Timestamp(dia_evento) - pd.Timedelta(days=1)
fim = pd.Timestamp(dia_evento) + pd.Timedelta(days=2) - pd.Timedelta(seconds=1)

sub = df[(df["DICO"] == dico_sel) & (df["ds"].between(inicio, fim))]
anomalias = sub[sub["anomalia"]]

fig = go.Figure()
fig.add_trace(go.Scatter(x=sub["ds"], y=sub["baseline_yhat"], name="Baseline (Prophet)", line=dict(dash="dash")))
fig.add_trace(go.Scatter(x=sub["ds"], y=sub["consumo_kwh"], name="Consumo Real", mode="lines"))
fig.add_trace(
    go.Scatter(
        x=anomalias["ds"],
        y=anomalias["consumo_kwh"],
        mode="markers",
        name="Anomalia Detetada",
        marker=dict(color="red", size=10),
        text=anomalias["estado_contexto"],
    )
)
fig.update_layout(title=f"Janela [D-1 a D+1] — DICO {dico_sel}", xaxis_title="Data/Hora", yaxis_title="Consumo (kWh)")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Eventos e Anomalias na Janela Selecionada")
st.dataframe(anomalias[["ds", "consumo_kwh", "baseline_yhat", "anomaly_score", "estado_contexto"]], use_container_width=True)
