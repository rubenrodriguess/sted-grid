# STED-GRID

Sistema de monitorizacao de consumo eletrico nacional (1h), detecao de anomalias (baseline MVP com Isolation Forest) e benchmark experimental com **LSTM Autoencoder** (univariado e multivariado em 4 classes de tensao), com interface interativa em **Streamlit**.

## Estrutura principal

- `dashboard/app.py` - Aplicacao Streamlit (modo REAL com decomposicao por tensao e expander experimental de benchmark, mais modo SIMULADO / PILOTO).
- `models/lstm_autoencoder_multi.py` - Treino e avaliacao isolada do LSTM Autoencoder multivariado.
- `scripts/gerar_figuras_benchmark.py` - Geracao das figuras de benchmark em `outputs/figuras/`.
- `outputs/relatorio_benchmark_resumo.md` - Resumo consolidado de metricas e eventos criticos.
- `outputs/figuras/` - Graficos de analise e contingencia (`04` a `06`).
- `data/` - Dados locais (`raw/` e `processed/`), fora do controlo de versoes.

## Como executar

1. Ativar o ambiente virtual (`.venv`) na raiz do projeto.
2. Arrancar o dashboard: `streamlit run dashboard\app.py`
3. Reproduzir o benchmark multivariado e as figuras: `python models\lstm_autoencoder_multi.py` e `python scripts\gerar_figuras_benchmark.py`

## Notas de benchmark

- Baseline MVP mantido inalterado (`N=34298` sobreposicoes).
- Eventos criticos a validar: `2026-11-02` (`24/24` horas marcadas) e `2026-12-01 00:00:00` (verificar fronteira/truncagem temporal).
