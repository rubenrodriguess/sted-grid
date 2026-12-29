# Relatorio Final - Benchmark STED-GRID

## 1. Objetivo e ambito
Avaliar a complementaridade de modelos sequenciais (LSTM Autoencoder univariado e multivariado) face ao baseline MVP (Isolation Forest) na serie horaria nacional.

## 2. Comparacao de modelos

| Modelo | Entrada / Limiar | vs. MVP (Jaccard) | vs. MVP (Kappa) | TP / FP / FN / TN |
| :--- | :--- | :---: | :---: | :---: |
| MVP (Isolation Forest) | Referencia baseline (N=34298) | - | - | - |
| LSTM AE Univariado | total_kwh (~0.1003) | 0.0864 | 0.1440 | 97 / 443 / 583 / 33148 |
| LSTM AE Multivariado | 4 tensoes (0.158556, 720 alertas) | 0.0370 | 0.0521 | 50 / 670 / 630 / 32948 |

Sobreposicao parcial entre autoencoders: Jaccard = 0.2192 (222 horas em comum).

## 3. Eventos criticos
- 2026-11-02: 24/24 horas marcadas no multivariado.
- 2026-12-01 00:00:00: recon_mse_multi = 1.148314 (True) - validar fronteira/truncagem temporal.

## 4. Evidencias visuais
- outputs/figuras/04_benchmark_kwh_alertas.png
- outputs/figuras/05_lstm_ae_recon_mse.png
- outputs/figuras/06_contingencia_mvp_vs_lstm_ae.png

## Pos-Processamento, Ensemble e Contextualizacao (feat/pos-benchmark)
- **Artefacto de fronteira:** `2026-12-01 00:00:00` isolado como `FRONTEIRA` (`total_kwh = 1.493543e+06`, `recon_mse_multi = 1.148314`) por truncagem no fim da serie.
- **Ensemble e persistencia (>= 3h):** 34 271 registos avaliados — **237 `ALTA`** (24/24h em `2026-11-02`; 49 de consenso direto MVP + multivariado fora da fronteira), **457 `MEDIA`**, **879 `BAIXA`**, **32 697 `NORMAL`** e **1 `FRONTEIRA`**.
- **Contexto calendario PT:** dos 1 573 alertas (sem fronteira), **276** ocorreram em fins de semana e **287** em feriados nacionais (incluindo Pascoa calculada dinamicamente, Dia do Trabalhador e Todos os Santos).
- **Nota espacial / trabalho futuro:** `data/external/pordata_municipios_*` e dados auxiliares de apoio; a componente DICO fica validada no piloto (`0907` / `0603`), ficando a desagregacao DICO real no benchmark nacional como trabalho futuro.