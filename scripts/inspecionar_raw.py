from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw")

print("=== FICHEIROS EM data/raw ===")
for p in sorted(raw_dir.rglob("*")):
    if p.is_file():
        print(f"{p} ({p.stat().st_size:,} bytes)")

print("\n=== INSPECAO CSVs / EXCEL ===")
for p in sorted(raw_dir.rglob("*")):
    if p.suffix.lower() in {".csv", ".xlsx", ".xls"}:
        print(f"\n--- {p} ---")
        try:
            if p.suffix.lower() == ".csv":
                for sep in [";", ",", "\t"]:
                    df_try = pd.read_csv(p, sep=sep, nrows=5, encoding="utf-8-sig")
                    if df_try.shape[1] > 1:
                        df = pd.read_csv(p, sep=sep, low_memory=False, encoding="utf-8-sig")
                        break
                else:
                    df = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
            else:
                df = pd.read_excel(p)
            print("Colunas:", list(df.columns))
            print("Linhas:", len(df))
            for col in df.columns:
                if any(k in col.lower() for k in ["data", "date", "hora", "time", "mes", "ano", "periodo"]):
                    print(f"Amostra [{col}]:", df[col].dropna().astype(str).unique()[:5])
            for col in df.columns:
                if any(k in col.lower() for k in ["postal", "cp", "concelho", "municipio", "distrito"]):
                    print(f"Valores unicos [{col}] (total {df[col].nunique()}):", df[col].dropna().astype(str).unique()[:10])
        except Exception as e:
            print("Erro a ler:", e)
