from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="STED-GRID | Monitorização", layout="wide")
st.title("STED-GRID — Análise Espaço-Temporal de Anomalias (D-1 / D / D+1)")

PROC_DIR = Path("data/processed")
PATH_REAL_1H = PROC_DIR / "consumo_total_nacional_1h.parquet"
PATH_SINTETICO = PROC_DIR / "sted_grid_resultados_sintetico.parquet"
PATH_DEFAULT = PROC_DIR / "sted_grid_resultados.parquet"
FIG_RESUMO = Path("outputs/figuras/03_resumo_diario_comparativo.png")

DISTRITO_PILOTO = {
    "Guarda (Piloto — SIMULADO)": "0907",
    "Coimbra (Piloto — SIMULADO)": "0603",
}


@st.cache_data
def carregar_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


modo = st.sidebar.radio(
    "Fonte de Dados",
    ["REAL — Consumo Nacional (1h)", "SIMULADO — Piloto (0907 / 0603)"],
    key="modo_fonte",
)

if modo.startswith("REAL"):
    if not PATH_REAL_1H.exists():
        st.error("Não encontrei `data/processed/consumo_total_nacional_1h.parquet`.")
        st.stop()

    df_real = carregar_parquet(PATH_REAL_1H).copy()
    df_real["ds"] = pd.to_datetime(df_real["timestamp_local"])
    if getattr(df_real["ds"].dt, "tz", None) is not None:
        df_real["ds"] = df_real["ds"].dt.tz_localize(None)
    df_real = df_real.sort_values("ds").reset_index(drop=True)

    st.caption(f"Ficheiro ativo: `{PATH_REAL_1H.name}` | Linhas: {len(df_real):,} | Sem desagregação DICO")
    st.success("Dados **REAIS** (consumo nacional agregado — sem modelo de anomalias/Prophet ligado neste modo).")

    min_dt = df_real["ds"].min().date()
    max_dt = df_real["ds"].max().date()
    default_date = pd.to_datetime("2025-01-25").date()
    if not (min_dt <= default_date <= max_dt):
        default_date = max_dt

    dia_evento = st.date_input(
        "Dia do Acontecimento (D)",
        value=default_date,
        min_value=min_dt,
        max_value=max_dt,
        key="data_real",
    )

    inicio = pd.Timestamp(dia_evento) - pd.Timedelta(days=1)
    fim = pd.Timestamp(dia_evento) + pd.Timedelta(days=2) - pd.Timedelta(seconds=1)
    sub = df_real[df_real["ds"].between(inicio, fim)]

    k1, k2, k3 = st.columns(3)
    k1.metric("Registos na Janela", len(sub))
    k2.metric("Média (kWh)", f"{sub['total_kwh'].mean():.1f}" if not sub.empty else "—")
    k3.metric("Pico (kWh)", f"{sub['total_kwh'].max():.1f}" if not sub.empty else "—")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub["ds"], y=sub["total_kwh"], name="Consumo Nacional Real (total_kwh)", mode="lines"))
    fig.update_layout(title=f"Consumo Real Nacional [D-1 a D+1] — D={dia_evento}", xaxis_title="Data/Hora", yaxis_title="kWh")
    st.plotly_chart(fig, use_container_width=True)

    cols_tensao = [
        ("baixa_tensao_kwh", "Baixa Tensão"),
        ("media_tensao_kwh", "Média Tensão"),
        ("alta_tensao_kwh", "Alta Tensão"),
        ("muito_alta_tensao_kwh", "Muito Alta Tensão"),
    ]
    cols_presentes = [(c, label) for c, label in cols_tensao if c in sub.columns]
    if cols_presentes and not sub.empty:
        with st.expander("Decomposição por Classe de Tensão (Dados Reais)"):
            fig_t = go.Figure()
            for col, label in cols_presentes:
                fig_t.add_trace(
                    go.Scatter(
                        x=sub["ds"],
                        y=sub[col],
                        name=label,
                        mode="lines",
                        stackgroup="tensoes",
                    )
                )
            fig_t.update_layout(
                title=f"Classes de Tensão [D-1 a D+1] — D={dia_evento}",
                xaxis_title="Data/Hora",
                yaxis_title="kWh",
            )
            st.plotly_chart(fig_t, use_container_width=True)

    p_uni = PROC_DIR / "lstm_ae_nacional.parquet"
    p_multi = PROC_DIR / "lstm_ae_multi_nacional.parquet"
    if p_uni.exists() or p_multi.exists():
        with st.expander("Benchmark Experimental ? LSTM Autoencoder (Uni / Multi)"):
            if p_uni.exists():
                u = carregar_parquet(p_uni).copy()
                u["ds"] = pd.to_datetime(u["ds"])
                if getattr(u["ds"].dt, "tz", None) is not None:
                    u["ds"] = u["ds"].dt.tz_localize(None)
                u_sub = u[u["ds"].between(inicio, fim)]
                st.caption(f"Univariado na janela: {int(u_sub['anomalia_lstm_ae'].sum())} alertas")
            if p_multi.exists():
                m = carregar_parquet(p_multi).copy()
                m["ds"] = pd.to_datetime(m["ds"])
                if getattr(m["ds"].dt, "tz", None) is not None:
                    m["ds"] = m["ds"].dt.tz_localize(None)
                m_sub = m[m["ds"].between(inicio, fim)]
                st.caption(f"Multivariado (4 tens?es) na janela: {int(m_sub['anomalia_lstm_ae_multi'].sum())} alertas")
    st.stop()

# Modo SIMULADO / PILOTO
path_piloto = PATH_SINTETICO if PATH_SINTETICO.exists() else PATH_DEFAULT
if not path_piloto.exists():
    st.error("Não encontrei parquet do piloto em `data/processed/`.")
    st.stop()

df = carregar_parquet(path_piloto).copy()
df["ds"] = pd.to_datetime(df["ds"])
if getattr(df["ds"].dt, "tz", None) is not None:
    df["ds"] = df["ds"].dt.tz_localize(None)
df["anomalia"] = df["anomalia"].astype(bool)
df["DICO"] = df["DICO"].astype(str).str.strip()

dicos_disp = sorted(df["DICO"].unique().tolist())
st.caption(f"Ficheiro ativo: `{path_piloto.name}` | Linhas: {len(df):,} | DICOs: {dicos_disp}")
st.warning("Dados **SIMULADOS / PILOTO** — apenas para validar o motor de anomalias e a janela `[D-1, D+1]`.")

opcoes_distrito = [k for k, v in DISTRITO_PILOTO.items() if v in dicos_disp]
col_d, col_dt = st.columns([2.0, 1.0])
distrito_sel = col_d.selectbox("Distrito (Piloto)", opcoes_distrito, key="distrito_piloto")
dico_sel = DISTRITO_PILOTO[distrito_sel]

sub_dico = df[df["DICO"] == dico_sel]
min_dt = sub_dico["ds"].min().date()
max_dt = sub_dico["ds"].max().date()
default_date = pd.to_datetime("2025-01-25").date()
if not (min_dt <= default_date <= max_dt):
    anom_dico = sub_dico[sub_dico["anomalia"]]
    default_date = anom_dico["ds"].iloc[0].date() if not anom_dico.empty else min_dt

dia_evento = col_dt.date_input(
    "Dia do Acontecimento (D)",
    value=default_date,
    min_value=min_dt,
    max_value=max_dt,
    key="data_piloto",
)

inicio = pd.Timestamp(dia_evento) - pd.Timedelta(days=1)
fim = pd.Timestamp(dia_evento) + pd.Timedelta(days=2) - pd.Timedelta(seconds=1)
sub = sub_dico[sub_dico["ds"].between(inicio, fim)]
anomalias = sub[sub["anomalia"]]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Registos na Janela", len(sub))
k2.metric("Anomalias Detetadas", len(anomalias))
taxa = (len(anomalias) / len(sub) * 100) if len(sub) else 0.0
k3.metric("Taxa de Anomalia (%)", f"{taxa:.2f}%")
score_max = f"{anomalias['anomaly_score'].max():.3f}" if not anomalias.empty else "—"
k4.metric("Score Máximo (IF)", score_max)

fig = go.Figure()
fig.add_trace(go.Scatter(x=sub["ds"], y=sub["baseline_yhat"], name="Baseline (Prophet)", line=dict(dash="dash")))
fig.add_trace(go.Scatter(x=sub["ds"], y=sub["consumo_kwh"], name="Consumo Simulado", mode="lines"))
if not anomalias.empty:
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
fig.update_layout(title=f"Janela [D-1 a D+1] — {distrito_sel} ({dico_sel})", xaxis_title="Data/Hora", yaxis_title="Consumo (kWh)")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Eventos e Anomalias na Janela Selecionada")
if anomalias.empty:
    st.caption("Nenhuma anomalia registada nesta janela.")
else:
    st.dataframe(
        anomalias[["ds", "DICO", "consumo_kwh", "baseline_yhat", "anomaly_score", "estado_contexto"]],
        use_container_width=True,
    )

if FIG_RESUMO.exists():
    with st.expander("Resumo Diário Comparativo (Piloto / Simulação)"):
        st.image(str(FIG_RESUMO), use_container_width=True)

