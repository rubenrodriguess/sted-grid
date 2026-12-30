import json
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
@st.cache_data
def carregar_ensemble_parquet(path_str: str) -> pd.DataFrame:
    return pd.read_parquet(path_str)


def render_ensemble_contexto_section() -> None:
    st.divider()
    st.subheader("Ensemble & Contexto Calendário (PT)")

    ens_path = Path("outputs/ensemble_resumo.json")
    ctx_path = Path("outputs/contexto_resumo.json")
    pq_path = Path("data/processed/sted_grid_ensemble_nacional.parquet")

    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        prios = ens.get("prioridades", {})
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Registos", f"{ens.get('registos_total', 0):,}")
        c2.metric("ALTA", prios.get("ALTA", 0))
        c3.metric("MÉDIA", prios.get("MEDIA", 0))
        c4.metric("BAIXA", prios.get("BAIXA", 0))
        c5.metric("FRONTEIRA", prios.get("FRONTEIRA", ens.get("border_artifacts", 0)))
        c6.metric("Consenso MVP+Multi", ens.get("consenso_mvp_e_multi_sem_fronteira", 0))
        st.caption(f"Alertas persistentes multi (>=3h): {ens.get('alertas_persistentes_multi_3h', 0)}")
    else:
        st.info("Resumo do ensemble ainda n?o encontrado em `outputs/ensemble_resumo.json`.")

    if ctx_path.exists():
        ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
        with st.expander("Contexto Externo (Fins de semana / Feriados PT)"):
            k1, k2, k3 = st.columns(3)
            k1.metric("Alertas s/ fronteira", ctx.get("alertas_total_sem_fronteira", 0))
            k2.metric("Em fim de semana", ctx.get("alertas_em_fim_de_semana", 0))
            k3.metric("Em feriado PT", ctx.get("alertas_em_feriado_pt", 0))

            altas_ctx = ctx.get("altas_por_contexto", {})
            if altas_ctx:
                st.dataframe(
                    pd.DataFrame([{"Contexto": k, "Alertas ALTA": v} for k, v in altas_ctx.items()]),
                    use_container_width=True,
                    hide_index=True,
                )

            feriados = ctx.get("feriados_com_alerta_alta", [])
            if feriados:
                st.caption("Feriados com alerta ALTA: " + ", ".join(feriados))

    if pq_path.exists():
        df_ens = carregar_ensemble_parquet(str(pq_path))
        f1, f2, f3 = st.columns(3)
        prio_opts = sorted(df_ens["prioridade"].dropna().astype(str).unique().tolist())
        sel_prio = f1.multiselect(
            "Prioridade",
            prio_opts,
            default=[p for p in ["ALTA", "FRONTEIRA"] if p in prio_opts],
            key="ens_prio_sel",
        )
        ctx_opts = sorted(df_ens["estado_contexto"].dropna().astype(str).unique().tolist())
        sel_ctx = f2.multiselect("Estado de contexto PT", ctx_opts, default=[], key="ens_ctx_sel")
        so_persistentes = f3.checkbox(
            "Apenas persistentes multi (>=3h)",
            value=False,
            key="ens_persist_chk",
        )

        filtrado = df_ens.copy()
        if sel_prio:
            filtrado = filtrado[filtrado["prioridade"].astype(str).isin(sel_prio)]
        if sel_ctx:
            filtrado = filtrado[filtrado["estado_contexto"].astype(str).isin(sel_ctx)]
        if so_persistentes and "alerta_persistente_multi" in filtrado.columns:
            filtrado = filtrado[filtrado["alerta_persistente_multi"] == True]

        cols_visiveis = [
            c for c in [
                "ds", "prioridade", "estado_contexto", "feriado_pt", "dia_semana_pt",
                "persistencia_multi_h", "anomalia_mvp", "anomalia_uni", "anomalia_multi",
                "total_kwh", "recon_mse", "recon_mse_multi",
            ] if c in filtrado.columns
        ]
        st.caption(f"Registos filtrados: {len(filtrado)}")
        st.dataframe(filtrado[cols_visiveis].head(200), use_container_width=True, hide_index=True)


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
        with st.expander("Benchmark Experimental - LSTM Autoencoder (Uni / Multi)"):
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
                st.caption(f"Multivariado (4 tensões) na janela: {int(m_sub['anomalia_lstm_ae_multi'].sum())} alertas")
    render_ensemble_contexto_section()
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

