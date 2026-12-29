import json
from pathlib import Path
import pandas as pd

PROC = Path("data/processed")
OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)

mvp = pd.read_parquet(PROC / "sted_grid_resultados_nacional.parquet")[["ds", "anomalia", "anomaly_score"]].copy()
uni = pd.read_parquet(PROC / "lstm_ae_nacional.parquet")[["ds", "recon_mse", "anomalia_lstm_ae"]].copy()
multi = pd.read_parquet(PROC / "lstm_ae_multi_nacional.parquet")[["ds", "total_kwh", "recon_mse_multi", "anomalia_lstm_ae_multi"]].copy()

for df in (mvp, uni, multi):
    df["ds"] = pd.to_datetime(df["ds"])

df = mvp.merge(uni, on="ds", how="inner").merge(multi, on="ds", how="inner").sort_values("ds").reset_index(drop=True)

df["anomalia_mvp"] = df["anomalia"].astype(bool)
df["anomalia_uni"] = df["anomalia_lstm_ae"].astype(bool)
df["anomalia_multi"] = df["anomalia_lstm_ae_multi"].astype(bool)

# Regra de fronteira: ultimo timestamp com queda abrupta de consumo (>70% vs hora anterior)
ratio_prev = df["total_kwh"] / df["total_kwh"].shift(1)
df["is_border_artifact"] = False
df.loc[df.index[-1], "is_border_artifact"] = bool(
    df.loc[df.index[-1], "anomalia_multi"] and (pd.isna(ratio_prev.iloc[-1]) or ratio_prev.iloc[-1] < 0.35)
)

# Persistencia (>= 3h consecutivas) no modelo multivariado
g = (df["anomalia_multi"] != df["anomalia_multi"].shift(1)).cumsum()
run_len = df.groupby(g)["anomalia_multi"].transform("size")
df["persistencia_multi_h"] = run_len.where(df["anomalia_multi"], 0)
df["alerta_persistente_multi"] = df["anomalia_multi"] & (df["persistencia_multi_h"] >= 3)

# Consenso / prioridade operacional
def classificar_prioridade(row):
    if row["is_border_artifact"]:
        return "FRONTEIRA"
    votos = int(row["anomalia_mvp"]) + int(row["anomalia_uni"]) + int(row["anomalia_multi"])
    if (row["anomalia_mvp"] and row["anomalia_multi"]) or (votos >= 2 and row["alerta_persistente_multi"]):
        return "ALTA"
    if row["alerta_persistente_multi"] or votos >= 2:
        return "MEDIA"
    if votos == 1:
        return "BAIXA"
    return "NORMAL"

df["prioridade"] = df.apply(classificar_prioridade, axis=1)

out_parquet = PROC / "sted_grid_ensemble_nacional.parquet"
df.to_parquet(out_parquet, index=False)

resumo = {
    "registos_total": int(len(df)),
    "border_artifacts": int(df["is_border_artifact"].sum()),
    "prioridades": {k: int(v) for k, v in df["prioridade"].value_counts().to_dict().items()},
    "alertas_persistentes_multi_3h": int(df["alerta_persistente_multi"].sum()),
    "consenso_mvp_e_multi_sem_fronteira": int(((~df["is_border_artifact"]) & df["anomalia_mvp"] & df["anomalia_multi"]).sum()),
}
(OUT / "ensemble_resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(resumo, indent=2, ensure_ascii=False))