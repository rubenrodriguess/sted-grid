from pathlib import Path
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import IsolationForest

hist_path = Path("data/processed/serie_historica_2840.csv")
casos_path = Path("data/processed/dataset_casos_estudo.csv")
out_path = Path("data/processed/resultados_anomalias.csv")

df_hist = pd.read_csv(hist_path)
df_hist["ds"] = pd.to_datetime(df_hist["ds"])

df_casos = pd.read_csv(casos_path)
df_casos["ds"] = pd.to_datetime(df_casos["ds"])

feriados_pt = pd.DataFrame({
    "holiday": [
        "ano_novo", "sexta_feira_santa", "domingo_pascoa", "liberdade",
        "trabalhador", "corpo_de_deus", "portugal", "assuncao",
        "implantacao_republica", "todos_santos", "restauracao", "imaculada_conceicao",
        "ano_novo_2023", "sexta_feira_santa_2023", "domingo_pascoa_2023"
    ],
    "ds": pd.to_datetime([
        "2022-01-01", "2022-04-15", "2022-04-17", "2022-04-25",
        "2022-05-01", "2022-06-16", "2022-06-10", "2022-08-15",
        "2022-10-05", "2022-11-01", "2022-12-01", "2022-12-08",
        "2023-01-01", "2023-04-07", "2023-04-09"
    ]),
    "lower_window": -1,
    "upper_window": 1,
})

resultados = []

for caso_id, grp in df_casos.groupby("caso_id"):
    grp = grp.sort_values("ds").copy()
    start_win = grp["ds"].min()
    train_start = start_win - pd.Timedelta(days=60)

    train_df = (
        df_hist[(df_hist["ds"] >= train_start) & (df_hist["ds"] < start_win)][["ds", "kwh"]]
        .rename(columns={"kwh": "y"})
    )

    m = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
        holidays=feriados_pt,
        changepoint_prior_scale=0.05,
    )
    m.fit(train_df)

    future = grp[["ds"]].copy()
    fcst = m.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    merged = grp.merge(fcst, on="ds", how="left")

    merged["residuo"] = merged["kwh"] - merged["yhat"]
    merged["residuo_abs"] = merged["residuo"].abs()
    merged["residuo_rel"] = np.where(
        merged["yhat"].abs() > 1e-6,
        merged["residuo"] / merged["yhat"].abs(),
        0.0,
    )
    merged["hora"] = merged["ds"].dt.hour
    merged["dia_semana"] = merged["ds"].dt.day_of_week

    features = [
        "kwh",
        "residuo",
        "residuo_rel",
        "temperature_2m",
        "precipitation",
        "wind_speed_10m",
        "hora",
        "dia_semana",
    ]
    X = merged[features].fillna(0.0)

    iso = IsolationForest(contamination=0.05, random_state=42)
    merged["iso_pred"] = iso.fit_predict(X)
    merged["iso_score"] = iso.decision_function(X)
    merged["anomalia_if"] = (merged["iso_pred"] == -1).astype(int)

    resultados.append(merged)

df_res = pd.concat(resultados, ignore_index=True)
df_res["residuo_rel_abs"] = df_res["residuo_rel"].abs()
df_res.to_csv(out_path, index=False, encoding="utf-8-sig")

print("\nTop 10 horas com maior residuo relativo absoluto:")
top_rel = df_res.sort_values("residuo_rel_abs", ascending=False)[
    ["caso_id", "janela", "ds", "kwh", "yhat", "residuo", "residuo_rel", "temperature_2m", "anomalia_if"]
]
print(top_rel.head(10).round(3).to_string(index=False))
