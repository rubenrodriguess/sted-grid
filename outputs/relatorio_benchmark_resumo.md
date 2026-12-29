# Resumo de Benchmark — STED-GRID

- **Baseline (MVP / Isolation Forest):** mantido sem alterações; referência de comparação (`N=34298` sobreposições).
- **LSTM Autoencoder Univariado (`total_kwh`):** `Jaccard = 0.0864`, `kappa = 0.1440` (`TP=97, FP=443, FN=583, TN=33148`).
- **LSTM Autoencoder Multivariado (4 tensões):** `threshold_p99_train = 0.158556`, `720` alertas; `Jaccard = 0.0370`, `kappa = 0.0521` vs. MVP (`TP=50, FP=670, FN=630, TN=32948`); `Jaccard = 0.2192` vs. univariado (`222` horas em comum).
- **Eventos críticos:**
  - `2026-11-02`: `24/24` horas marcadas no multivariado (consistente com regime prolongado).
  - `2026-12-01 00:00:00`: `recon_mse_multi = 1.148314` (`True`) — validar fronteira/truncagem temporal antes de tratar como anomalia de rede.
- **Figuras em `outputs/figuras/`:** `04_benchmark_kwh_alertas.png`, `05_lstm_ae_recon_mse.png`, `06_contingencia_mvp_vs_lstm_ae.png`.
