from pathlib import Path
import pandas as pd


def carregar_consumo_nacional_1h(parquet_path: Path) -> pd.DataFrame:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Ficheiro não encontrado: {parquet_path}. Corre primeiro preparar_consumo_nacional.py.")
    df = pd.read_parquet(parquet_path)
    df["timestamp_local"] = pd.to_datetime(df["timestamp_local"])
    if df["timestamp_local"].isna().any() or df["timestamp_local"].duplicated().any():
        raise ValueError("Dataset nacional contém nulos ou duplicados em timestamp_local.")
    return df.sort_values("timestamp_local").reset_index(drop=True)
