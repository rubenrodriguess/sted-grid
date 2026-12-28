import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestion.consumo_nacional import carregar_consumo_nacional_1h
from src.spatial_etl.dico_join import malha_dico_padrao, eventos_exemplo_gps, associar_eventos_dico
from src.models.detecao_anomalias import executar_prophet_isolation_forest, cruzar_contexto

import geopandas as gpd
import numpy as np
import pandas as pd


def gerar_consumo_sintetico(dicos: list[str]) -> pd.DataFrame:
    timestamps = pd.date_range("2025-01-01", periods=24 * 30, freq="h")
    horas = timestamps.hour.to_numpy()
    rng = np.random.default_rng(42)

    records = []
    for dico in dicos:
        base = 120.0 if dico == "0907" else 210.0
        sazonalidade = 25.0 * np.sin(2.0 * np.pi * horas / 24.0)
        ruido = rng.normal(0.0, 4.0, len(timestamps))
        consumo = np.asarray(base + sazonalidade + ruido, dtype=float)

        if dico == "0907":
            mask_evento = (timestamps >= "2025-01-25 14:00") & (timestamps <= "2025-01-25 21:00")
            consumo[mask_evento] -= 55.0

        for ts, val in zip(timestamps, consumo):
            records.append({"ds": ts, "DICO": dico, "consumo_kwh": float(max(val, 10.0))})
    return pd.DataFrame(records)


def main(modo: str = "sintetico") -> None:
    os.makedirs("data/processed", exist_ok=True)
    dico_gdf = malha_dico_padrao()

    if modo == "nacional":
        df_nac = carregar_consumo_nacional_1h(Path("data/processed/consumo_total_nacional_1h.parquet"))
        df_consumo = pd.DataFrame({
            "ds": pd.to_datetime(df_nac["timestamp_local"]),
            "DICO": "PT00",
            "consumo_kwh": df_nac["total_kwh"].astype(float),
        })
        dico_gdf = gpd.GeoDataFrame(
            {"DICO": ["PT00"], "Concelho": ["Nacional"], "geometry": [dico_gdf.geometry.union_all()]},
            crs="EPSG:4326",
        )
        eventos_agg = pd.DataFrame(columns=["DICO", "ds", "evento"])
    else:
        df_consumo = gerar_consumo_sintetico(["0907", "0603"])
        eventos_gps = eventos_exemplo_gps()
        eventos_agg = associar_eventos_dico(eventos_gps, dico_gdf)

    df_resultados = executar_prophet_isolation_forest(df_consumo)
    df_final = cruzar_contexto(df_resultados, eventos_agg)

    out_path = Path("data/processed/sted_grid_resultados.parquet")
    df_final.to_parquet(out_path, index=False)
    print(f"Pipeline concluído ({modo}) -> {out_path}")
    print(df_final[df_final["anomalia"]][["ds", "DICO", "consumo_kwh", "baseline_yhat", "estado_contexto"]].head(15))


if __name__ == "__main__":
    modo_cli = sys.argv[1] if len(sys.argv) > 1 else "sintetico"
    main(modo_cli)
