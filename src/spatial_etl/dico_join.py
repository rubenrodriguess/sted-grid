import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon


def malha_dico_padrao() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "DICO": ["0907", "0603"],
            "Concelho": ["Guarda", "Coimbra"],
            "geometry": [
                Polygon([(-7.35, 40.48), (-7.15, 40.48), (-7.15, 40.60), (-7.35, 40.60)]),
                Polygon([(-8.50, 40.15), (-8.35, 40.15), (-8.35, 40.28), (-8.50, 40.28)]),
            ],
        },
        crs="EPSG:4326",
    )


def eventos_exemplo_gps() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "ds": pd.to_datetime(["2025-01-25 14:00", "2025-01-25 15:00", "2025-01-25 16:00"]),
            "fonte": ["IPMA", "ANEPC", "ANEPC"],
            "evento": ["Aviso Laranja Vento/Neve", "Queda de Árvore / Linha", "Corte de Energia"],
            "geometry": [Point(-7.26, 40.53), Point(-7.25, 40.54), Point(-7.27, 40.52)],
        },
        crs="EPSG:4326",
    )


def associar_eventos_dico(eventos_gps: gpd.GeoDataFrame, dico_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    eventos_dico = gpd.sjoin(eventos_gps, dico_gdf[["DICO", "geometry"]], how="inner", predicate="within")
    if eventos_dico.empty:
        return pd.DataFrame(columns=["DICO", "ds", "evento"])
    return (
        eventos_dico.groupby(["DICO", "ds"])["evento"]
        .apply(lambda x: " | ".join(x))
        .reset_index()
    )
