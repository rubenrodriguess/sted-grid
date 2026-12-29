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
