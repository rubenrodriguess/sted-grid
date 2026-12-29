from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

in_path = Path("data/processed/resultados_anomalias.csv")
out_dir = Path("outputs/figuras")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(in_path)
df["ds"] = pd.to_datetime(df["ds"])
df = df.sort_values(["caso_id", "ds"]).reset_index(drop=True)

casos_ordem = ["caso_1_pico_inverno", "caso_2_vale_pascoa", "caso_3_baseline"]
janelas_ordem = ["D-1", "D", "D+1"]
nomes_curtos = {
    "caso_1_pico_inverno": "Caso 1 · Inverno",
    "caso_2_vale_pascoa": "Caso 2 · Páscoa",
    "caso_3_baseline": "Caso 3 · Baseline",
}
titulos_casos = {
    "caso_1_pico_inverno": "Caso 1 — Pico de Inverno (D = 2023-01-31)",
    "caso_2_vale_pascoa": "Caso 2 — Vale da Páscoa (D = 2023-04-09)",
    "caso_3_baseline": "Caso 3 — Baseline (D = 2023-05-11)",
}
datas_d = {
    "caso_1_pico_inverno": pd.Timestamp("2023-01-31"),
    "caso_2_vale_pascoa": pd.Timestamp("2023-04-09"),
    "caso_3_baseline": pd.Timestamp("2023-05-11"),
}

# 1. Consumo real (kwh) vs previsao Prophet (yhat) + anomalias Isolation Forest
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
for ax, cid in zip(axes, casos_ordem):
    sub = df[df["caso_id"] == cid]
    d_start = datas_d[cid]
    d_end = d_start + pd.Timedelta(days=1)

    ax.axvspan(d_start, d_end, color="#E2E8F0", alpha=0.55, label="Dia D")
    ax.plot(sub["ds"], sub["kwh"], label="Consumo real (kWh)", linewidth=1.8, color="#1B365D")
    ax.plot(sub["ds"], sub["yhat"], label="Previsão Prophet (yhat)", linewidth=1.6, linestyle="--", color="#2B6CB0")

    anom = sub[sub["anomalia_if"] == 1]
    if not anom.empty:
        ax.scatter(
            anom["ds"], anom["kwh"],
            color="#C53030", zorder=5, s=42, label="Anomalia Isolation Forest"
        )

    ax.set_title(titulos_casos[cid], fontsize=11, fontweight="bold", loc="left")
    ax.set_ylabel("Energia (kWh)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %Hh"))
    ax.tick_params(axis="x", rotation=25)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

fig.suptitle("STED-GRID (Piloto DICO 0907 / 0603) — Consumo Real vs. Previsão Prophet nas Janelas [D-1, D, D+1]", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(out_dir / "01_kwh_vs_yhat_janelas.png", dpi=160)
plt.close(fig)

# 2. Residuo relativo ao longo das janelas
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=False)
for ax, cid in zip(axes, casos_ordem):
    sub = df[df["caso_id"] == cid]
    d_start = datas_d[cid]
    d_end = d_start + pd.Timedelta(days=1)

    ax.axvspan(d_start, d_end, color="#E2E8F0", alpha=0.55, label="Dia D")
    ax.axhline(0.0, color="#475569", linewidth=1.0, linestyle="-")
    ax.plot(sub["ds"], sub["residuo_rel"] * 100, label="Resíduo relativo (%)", linewidth=1.7, color="#0F766E")

    anom = sub[sub["anomalia_if"] == 1]
    if not anom.empty:
        ax.scatter(
            anom["ds"], anom["residuo_rel"] * 100,
            color="#C53030", zorder=5, s=40, label="Anomalia IF"
        )

    ax.set_title(titulos_casos[cid], fontsize=11, fontweight="bold", loc="left")
    ax.set_ylabel("Resíduo Rel. (%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %Hh"))
    ax.tick_params(axis="x", rotation=25)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

fig.suptitle("STED-GRID (Piloto DICO 0907 / 0603) — Resíduo Relativo ((kwh - yhat) / |yhat|) por Janela", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(out_dir / "02_residuo_relativo_janelas.png", dpi=160)
plt.close(fig)

# 3. Resumo diario comparativo (ordenacao cronologica explicita por caso e janela)
res_dia = (
    df.groupby(["caso_id", "janela", "data"], as_index=False)
    .agg(kwh_med=("kwh", "mean"), yhat_med=("yhat", "mean"), res_rel_med=("residuo_rel", "mean"))
)
res_dia["caso_ord"] = res_dia["caso_id"].map({k: i for i, k in enumerate(casos_ordem)})
res_dia["jan_ord"] = res_dia["janela"].map({k: i for i, k in enumerate(janelas_ordem)})
res_dia = res_dia.sort_values(["caso_ord", "jan_ord", "data"]).reset_index(drop=True)
res_dia["rotulo"] = res_dia["data"] + "\n(" + res_dia["janela"] + ")"

fig, ax = plt.subplots(figsize=(13, 6))
x = list(range(len(res_dia)))
largura = 0.38

ax.bar([i - largura / 2 for i in x], res_dia["kwh_med"], width=largura, label="Consumo médio real (kWh)", color="#1B365D")
ax.bar([i + largura / 2 for i in x], res_dia["yhat_med"], width=largura, label="Previsão média Prophet (kWh)", color="#63B3ED")

max_val = float(res_dia[["kwh_med", "yhat_med"]].values.max()) if not res_dia.empty else 1.0
offset = max_val * 0.02

for i, row in res_dia.iterrows():
    pct = row["res_rel_med"] * 100
    topo = max(row["kwh_med"], row["yhat_med"])
    ax.text(i, topo + offset, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

# Separadores verticais e etiquetas de grupo por caso
for idx_caso, cid in enumerate(casos_ordem):
    mask = res_dia["caso_id"] == cid
    if mask.any():
        pos = res_dia.index[mask].tolist()
        centro = (pos[0] + pos[-1]) / 2
        ax.text(centro, max_val * 1.24, nomes_curtos[cid], ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0F172A")
        if idx_caso < len(casos_ordem) - 1:
            ax.axvline(pos[-1] + 0.5, color="#94A3B8", linestyle="--", linewidth=1.0)

ax.set_xticks(x)
ax.set_xticklabels(res_dia["rotulo"], fontsize=8.5)
ax.set_ylabel("Energia Média Horária (kWh)")
ax.set_ylim(0, max_val * 1.34)
ax.set_title("STED-GRID (Piloto DICO 0907 / 0603) — Consumo Médio Real vs. Previsão Prophet por Dia [D-1, D, D+1]", fontsize=12, fontweight="bold")
ax.grid(True, axis="y", linestyle=":", alpha=0.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, frameon=True)

fig.tight_layout()
fig.savefig(out_dir / "03_resumo_diario_comparativo.png", dpi=160)
plt.close(fig)

print("Gráficos gerados com sucesso em:", out_dir.resolve())

