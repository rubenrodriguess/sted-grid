from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(".")
AE_PATH = BASE / "data/processed/lstm_ae_nacional.parquet"
MVP_PATH = BASE / "data/processed/sted_grid_resultados_nacional.parquet"
METRICAS_PATH = BASE / "outputs/lstm_ae_metricas.txt"
OUT_DIR = BASE / "outputs/figuras"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ae = pd.read_parquet(AE_PATH).copy()
ae["ds"] = pd.to_datetime(ae["ds"])
ae = ae.sort_values("ds").reset_index(drop=True)

mvp = pd.read_parquet(MVP_PATH).copy()
mvp["ds"] = pd.to_datetime(mvp["ds"])
mvp_anom_col = "anomalia" if "anomalia" in mvp.columns else [c for c in mvp.columns if "anom" in c.lower()][0]

df = ae.merge(mvp[["ds", mvp_anom_col]].rename(columns={mvp_anom_col: "anomalia_mvp"}), on="ds", how="inner")
df["anomalia_lstm_ae"] = df["anomalia_lstm_ae"].astype(bool)
df["anomalia_mvp"] = df["anomalia_mvp"].astype(bool)

threshold = None
if METRICAS_PATH.exists():
    txt = METRICAS_PATH.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"(?:threshold|limiar|p99)[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", txt, re.IGNORECASE)
    if m:
        threshold = float(m.group(1))

# Figura 04: total_kwh + alertas sobrepostos + destaques 2026-11-02 e 2026-12-01
fig, ax = plt.subplots(figsize=(12, 4.8))
ax.plot(df["ds"], df["total_kwh"] / 1e6, color="#374151", lw=0.9, label="total_kwh (M kWh)")
mvp_pts = df[df["anomalia_mvp"]]
ae_pts = df[df["anomalia_lstm_ae"]]
ax.scatter(mvp_pts["ds"], mvp_pts["total_kwh"] / 1e6, s=12, color="#f59e0b", alpha=0.65, label="MVP (Isolation Forest)")
ax.scatter(ae_pts["ds"], ae_pts["total_kwh"] / 1e6, s=14, color="#dc2626", alpha=0.75, label="LSTM Autoencoder")
ax.axvspan(pd.Timestamp("2026-11-02 00:00:00"), pd.Timestamp("2026-11-02 23:00:00"), color="#ef4444", alpha=0.14, label="2026-11-02 (24/24 AE)")
ax.axvline(pd.Timestamp("2026-12-01 00:00:00"), color="#1d4ed8", ls="--", lw=1.2, label="2026-12-01 (fronteira)")
ax.set_title("Consumo Nacional (total_kwh) e Alertas: MVP vs. LSTM Autoencoder")
ax.set_ylabel("M kWh")
ax.legend(loc="upper left", fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(OUT_DIR / "04_benchmark_kwh_alertas.png", dpi=150)
plt.close(fig)

# Figura 05: recon_mse + limiar
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.plot(df["ds"], df["recon_mse"], color="#0f766e", lw=0.9, label="recon_mse")
if threshold is not None:
    ax.axhline(threshold, color="#dc2626", ls="--", lw=1.3, label=f"Limiar treino p99 ({threshold:.4f})")
ax.set_title("Erro de Reconstrucao (LSTM Autoencoder) ao Longo do Tempo")
ax.set_ylabel("MSE")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "05_lstm_ae_recon_mse.png", dpi=150)
plt.close(fig)

# Figura 06: matriz de contingencia 2x2
tn = int((~df["anomalia_mvp"] & ~df["anomalia_lstm_ae"]).sum())
fp = int((~df["anomalia_mvp"] &  df["anomalia_lstm_ae"]).sum())
fn = int(( df["anomalia_mvp"] & ~df["anomalia_lstm_ae"]).sum())
tp = int(( df["anomalia_mvp"] &  df["anomalia_lstm_ae"]).sum())
mat = np.array([[tn, fp], [fn, tp]])

fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(mat, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_xticklabels(["AE Normal", "AE Anomalia"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["MVP Normal", "MVP Anomalia"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{mat[i, j]}", ha="center", va="center", color="#111827", fontsize=12, fontweight="bold")
ax.set_title(f"Contingencia (N={len(df)}): TP={tp}, FP={fp}, FN={fn}, TN={tn}")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(OUT_DIR / "06_contingencia_mvp_vs_lstm_ae.png", dpi=150)
plt.close(fig)

print("OK ->", sorted(p.name for p in OUT_DIR.glob("0[456]_*.png")))
