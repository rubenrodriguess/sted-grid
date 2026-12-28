from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


VOLTAGE_CANDIDATES = [
    "baixa_tensao_kwh",
    "media_tensao_kwh",
    "alta_tensao_kwh",
    "muito_alta_tensao_kwh",
]


def detectar_separador(csv_path: Path) -> str:
    primeira_linha = csv_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[0]
    return ";" if primeira_linha.count(";") > primeira_linha.count(",") else ","


def localizar_coluna_data(df: pd.DataFrame) -> str:
    for col in df.columns:
        normalizada = col.strip().lower().replace(" ", "_")
        if normalizada in {"data/hora", "data_hora", "datetime", "timestamp", "date_time"}:
            return col
    raise ValueError(f"Não foi encontrada coluna temporal em: {list(df.columns)}")


def normalizar_nomes_colunas(df: pd.DataFrame) -> pd.DataFrame:
    mapa = {}
    for col in df.columns:
        limpa = (
            col.strip()
            .lower()
            .replace("á", "a")
            .replace("à", "a")
            .replace("ã", "a")
            .replace("â", "a")
            .replace("é", "e")
            .replace("ê", "e")
            .replace("í", "i")
            .replace("ó", "o")
            .replace("ô", "o")
            .replace("õ", "o")
            .replace("ú", "u")
            .replace("ç", "c")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "_")
            .replace("-", "_")
            .replace(" ", "_")
        )
        mapa[col] = limpa
    return df.rename(columns=mapa)


def preparar_consumo_nacional(input_path: Path, output_dir: Path, tz_alvo: str = "Europe/Lisbon") -> Path:
    sep = detectar_separador(input_path)
    df = pd.read_csv(input_path, sep=sep)

    col_data_original = localizar_coluna_data(df)
    df = normalizar_nomes_colunas(df)
    col_data = normalizar_nomes_colunas(pd.DataFrame(columns=[col_data_original])).columns[0]

    # Remove colunas duplicadas de nome logo na origem, se existirem
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()

    ts_utc = pd.to_datetime(df[col_data], utc=True, errors="coerce")
    nulos_data = int(ts_utc.isna().sum())
    df = df.loc[ts_utc.notna()].copy()
    ts_local = ts_utc.loc[ts_utc.notna()].dt.tz_convert(tz_alvo)

    df["timestamp_utc"] = ts_utc.loc[ts_utc.notna()].values
    df["timestamp_local"] = ts_local.dt.tz_localize(None)
    df = df.drop(columns=[col_data], errors="ignore")

    cols_numericas = [c for c in df.columns if c not in {"timestamp_utc", "timestamp_local"}]
    for col in cols_numericas:
        if df[col].dtype == object:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("\u00a0", "", regex=False)
                .str.replace(" ", "", regex=False)
                .str.replace(",", ".", regex=False)
            )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    linhas_antes_dedup = len(df)
    duplicados_utc = int(df.duplicated(subset=["timestamp_utc"]).sum())
    df = df.drop_duplicates(subset=["timestamp_utc"], keep="first").copy()

    # Agregação horária (1h) sobre o timestamp local normalizado
    df_1h = (
        df.set_index("timestamp_local")
        .drop(columns=["timestamp_utc"], errors="ignore")
        .sort_index()
        .resample("1h")
        .sum(min_count=1)
    )

    cols_tensao = [c for c in VOLTAGE_CANDIDATES if c in df_1h.columns]
    if "total_kwh" not in df_1h.columns and cols_tensao:
        df_1h["total_kwh"] = df_1h[cols_tensao].sum(axis=1, min_count=1)

    df_1h = df_1h.reset_index()
    df_1h["ano"] = df_1h["timestamp_local"].dt.year

    output_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = output_dir / "consumo_total_nacional_1h.parquet"
    out_csv = output_dir / "consumo_total_nacional_1h.csv"

    try:
        df_1h.to_parquet(out_parquet, index=False)
        out_final = out_parquet
    except Exception:
        df_1h.to_csv(out_csv, index=False)
        out_final = out_csv

    anos = sorted(df_1h["ano"].dropna().unique().tolist())
    print("=== DIAGNÓSTICO · CONSUMO NACIONAL (1H) ===")
    print(f"Ficheiro origem    : {input_path}")
    print(f"Saída gerada       : {out_final}")
    print(f"Intervalo local    : {df_1h['timestamp_local'].min()} -> {df_1h['timestamp_local'].max()}")
    print(f"Anos presentes     : {anos}")
    print(f"Linhas 1h          : {len(df_1h)}")
    print(f"Datas inválidas    : {nulos_data}")
    print(f"Duplicados UTC rem.: {duplicados_utc} (de {linhas_antes_dedup} linhas válidas)")
    print(f"Colunas finais     : {list(df_1h.columns)}")

    resumo_cols = [c for c in [*cols_tensao, "total_kwh"] if c in df_1h.columns]
    if resumo_cols:
        resumo = df_1h.groupby("ano")[resumo_cols].sum(min_count=1)
        print("\n=== TOTAIS POR ANO (kWh) ===")
        print(resumo.round(2).to_string())

    return out_final


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara e agrega consumo-total-nacional.csv para 1h.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/eredes/consumo-total-nacional.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument("--tz", default="Europe/Lisbon")
    args = parser.parse_args()
    preparar_consumo_nacional(args.input, args.output_dir, args.tz)


if __name__ == "__main__":
    main()
