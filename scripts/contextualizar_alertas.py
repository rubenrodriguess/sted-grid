import datetime as dt
import json
from pathlib import Path
import pandas as pd

PROC = Path("data/processed")
OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)

def pascoa_gregoriana(ano: int) -> dt.date:
    a = ano % 19
    b = ano // 100
    c = ano % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(ano, mes, dia)

def feriados_pt(anos: list[int]) -> dict[dt.date, str]:
    fixos = {
        (1, 1): "Ano Novo",
        (4, 25): "Dia da Liberdade",
        (5, 1): "Dia do Trabalhador",
        (6, 10): "Dia de Portugal",
        (8, 15): "Assuncao de Nossa Senhora",
        (10, 5): "Implantacao da Republica",
        (11, 1): "Todos os Santos",
        (12, 1): "Restauracao da Independencia",
        (12, 8): "Imaculada Conceicao",
        (12, 25): "Natal",
    }
    mapa: dict[dt.date, str] = {}
    for ano in anos:
        for (m, d), nome in fixos.items():
            mapa[dt.date(ano, m, d)] = nome
        pascoa = pascoa_gregoriana(ano)
        mapa[pascoa - dt.timedelta(days=2)] = "Sexta-Feira Santa"
        mapa[pascoa] = "Pascoa"
        mapa[pascoa + dt.timedelta(days=60)] = "Corpo de Deus"
    return mapa

df = pd.read_parquet(PROC / "sted_grid_ensemble_nacional.parquet")
df["ds"] = pd.to_datetime(df["ds"])
datas = df["ds"].dt.date

anos = sorted(set(datas.apply(lambda d: d.year)))
feriados = feriados_pt(anos)

df["dia_semana_pt"] = df["ds"].dt.day_of_week.map({
    0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sab", 6: "Dom"
})
df["is_fim_de_semana"] = df["ds"].dt.day_of_week >= 5
df["feriado_pt"] = datas.map(feriados).fillna("")
df["is_feriado_pt"] = df["feriado_pt"] != ""

def estado_contexto(row):
    if row["prioridade"] == "NORMAL":
        return "Sem Alerta"
    if row["prioridade"] == "FRONTEIRA":
        return "Fronteira / Truncagem"
    partes = []
    if row["is_feriado_pt"]:
        partes.append(f"Feriado ({row['feriado_pt']})")
    if row["is_fim_de_semana"]:
        partes.append("Fim de Semana")
    return " + ".join(partes) if partes else "Dia Util (Sem Contexto Externo)"

df["estado_contexto"] = df.apply(estado_contexto, axis=1)
df.to_parquet(PROC / "sted_grid_ensemble_nacional.parquet", index=False)

alertas = df[df["prioridade"].isin(["ALTA", "MEDIA", "BAIXA"])]
altas = df[df["prioridade"] == "ALTA"]

resumo = {
    "alertas_total_sem_fronteira": int(len(alertas)),
    "alertas_em_fim_de_semana": int(alertas["is_fim_de_semana"].sum()),
    "alertas_em_feriado_pt": int(alertas["is_feriado_pt"].sum()),
    "altas_por_contexto": {k: int(v) for k, v in altas["estado_contexto"].value_counts().to_dict().items()},
    "feriados_com_alerta_alta": sorted(altas.loc[altas["is_feriado_pt"], "feriado_pt"].unique().tolist()),
}
(OUT / "contexto_resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(resumo, indent=2, ensure_ascii=False))