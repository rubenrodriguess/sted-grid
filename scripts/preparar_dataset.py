from pathlib import Path
import pandas as pd

eredes_path = Path("data/raw/eredes/consumos_horario_codigo_postal.csv")
meteo_path = Path("data/raw/ipma/meteo_2840_casos.csv")
casos_path = Path("config/casos_estudo.csv")
out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)

df_e = pd.read_csv(eredes_path, sep=";", low_memory=False)
cp_col = [c for c in df_e.columns if "postal" in c.lower()][0]
kwh_col = [c for c in df_e.columns if "energia" in c.lower() or "kwh" in c.lower()][0]

df_e[cp_col] = df_e[cp_col].astype(str).str.strip()
df_e = df_e[df_e[cp_col] == "2840"].copy()

df_e["kwh"] = pd.to_numeric(df_e[kwh_col], errors="coerce")
dt_parsed = pd.to_datetime(df_e["Data/Hora"], utc=True, errors="coerce").dt.tz_convert("Europe/Lisbon").dt.tz_localize(None)
df_e["ds"] = dt_parsed
df_e = df_e.dropna(subset=["ds", "kwh"]).sort_values("ds")

# Agregar por hora caso haja duplicados
df_hist = df_e.groupby("ds", as_index=False)["kwh"].sum()
df_hist["data"] = df_hist["ds"].dt.strftime("%Y-%m-%d")
df_hist.to_csv(out_dir / "serie_historica_2840.csv", index=False, encoding="utf-8-sig")
print("Guardado serie_historica_2840.csv | Linhas:", len(df_hist), "| De:", df_hist["ds"].min(), "a:", df_hist["ds"].max())

df_meteo = pd.read_csv(meteo_path)
df_meteo["ds"] = pd.to_datetime(df_meteo["time"], errors="coerce")
df_meteo["data"] = df_meteo["ds"].dt.strftime("%Y-%m-%d")

df_casos = df_meteo.merge(
    df_hist[["ds", "kwh"]],
    on="ds",
    how="left"
).sort_values(["caso_id", "ds"])

cols_keep = [
    "ds", "data", "caso_id", "tipo_evento", "janela", "codigo_postal",
    "kwh", "temperature_2m", "precipitation", "wind_speed_10m"
]
df_casos = df_casos[cols_keep]
df_casos.to_csv(out_dir / "dataset_casos_estudo.csv", index=False, encoding="utf-8-sig")
print("Guardado dataset_casos_estudo.csv | Linhas:", len(df_casos), "| Nulos kwh:", df_casos["kwh"].isna().sum())
print(df_casos.groupby(["caso_id", "janela", "data"])[["kwh", "temperature_2m"]].mean().round(2))
