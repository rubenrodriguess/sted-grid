import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import IsolationForest


def executar_prophet_isolation_forest(df_consumo: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    resultados = []
    for dico, grupo in df_consumo.groupby("DICO"):
        g = grupo.sort_values("ds").copy()
        modelo = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
        modelo.fit(g[["ds", "consumo_kwh"]].rename(columns={"consumo_kwh": "y"}))

        prev = modelo.predict(g[["ds"]])
        g["baseline_yhat"] = prev["yhat"].to_numpy()
        g["residuo"] = g["consumo_kwh"] - g["baseline_yhat"]

        iso = IsolationForest(contamination=contamination, random_state=42)
        g["anomalia"] = iso.fit_predict(g[["residuo"]]) == -1
        g["anomaly_score"] = -iso.decision_function(g[["residuo"]])
        resultados.append(g)
    return pd.concat(resultados, ignore_index=True)


def cruzar_contexto(df_resultados: pd.DataFrame, eventos_agg: pd.DataFrame) -> pd.DataFrame:
    if eventos_agg.empty:
        df_final = df_resultados.copy()
        df_final["evento"] = np.nan
    else:
        df_final = df_resultados.merge(eventos_agg, on=["DICO", "ds"], how="left")

    df_final["estado_contexto"] = np.where(
        ~df_final["anomalia"],
        "Normal",
        np.where(df_final["evento"].notna(), "Contextualizada (" + df_final["evento"].astype(str) + ")", "Não Contextualizada"),
    )
    return df_final
