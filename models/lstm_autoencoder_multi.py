from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

FEATURES = [
    "baixa_tensao_kwh",
    "media_tensao_kwh",
    "alta_tensao_kwh",
    "muito_alta_tensao_kwh",
]


class LSTMAutoencoderMulti(nn.Module):
    def __init__(self, input_size: int = 4, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        latent = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(latent)
        return self.fc(dec_out)


def build_windows(arr: np.ndarray, seq_len: int = 24) -> np.ndarray:
    if len(arr) < seq_len:
        return np.empty((0, seq_len, arr.shape[1]), dtype=np.float32)
    return np.lib.stride_tricks.sliding_window_view(arr, seq_len, axis=0).transpose(0, 2, 1).copy()


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    base = Path(".")
    src_path = base / "data/processed/consumo_total_nacional_1h.parquet"
    mvp_path = base / "data/processed/sted_grid_resultados_nacional.parquet"
    out_parquet = base / "data/processed/lstm_ae_multi_nacional.parquet"
    out_txt = base / "outputs/lstm_ae_multi_metricas.txt"

    df = pd.read_parquet(src_path).copy()
    df["ds"] = pd.to_datetime(df["timestamp_local"])
    df = df.sort_values("ds").reset_index(drop=True)

    feat_df = df[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    feat_df = feat_df.interpolate(method="linear", limit_direction="both").bfill().ffill()

    X = feat_df.to_numpy(dtype=np.float32)
    seq_len = 24
    split_idx = int(len(df) * 0.70)

    mean = np.nanmean(X[:split_idx], axis=0, keepdims=True)
    std = np.nanstd(X[:split_idx], axis=0, keepdims=True)
    std = np.where((~np.isfinite(std)) | (std < 1e-8), 1.0, std)
    mean = np.where(~np.isfinite(mean), 0.0, mean)

    X_norm = np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    W_train = build_windows(X_norm[:split_idx], seq_len=seq_len)
    device = torch.device("cpu")
    model = LSTMAutoencoderMulti(input_size=len(FEATURES), hidden_size=64).to(device)

    loader = DataLoader(TensorDataset(torch.from_numpy(W_train)), batch_size=256, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    epochs = 12
    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total_loss += loss.item() * len(xb)
        if ep in (1, 6, epochs):
            print(f"Epoch {ep:02d}/{epochs:02d} - train_mse={total_loss / len(W_train):.6f}")

    model.eval()
    W_all = build_windows(X_norm, seq_len=seq_len)
    with torch.no_grad():
        pred_all = model(torch.from_numpy(W_all).to(device)).numpy()
    win_mse = ((pred_all - W_all) ** 2).mean(axis=(1, 2))

    train_win_mse = win_mse[: max(1, split_idx - seq_len + 1)]
    threshold = float(np.nanpercentile(train_win_mse, 99))

    recon_mse = np.full(len(df), np.nan, dtype=np.float64)
    recon_mse[seq_len - 1 :] = win_mse

    df_out = df[["ds", "total_kwh"] + FEATURES].copy()
    df_out["recon_mse_multi"] = recon_mse
    df_out["anomalia_lstm_ae_multi"] = df_out["recon_mse_multi"] > threshold
    df_out.to_parquet(out_parquet, index=False)

    lines = [
        f"rows={len(df_out)}",
        f"seq_len={seq_len}",
        f"features={','.join(FEATURES)}",
        f"threshold_p99_train={threshold:.6f}",
        f"anomalias_multi={int(df_out['anomalia_lstm_ae_multi'].sum())}",
    ]

    if mvp_path.exists():
        mvp = pd.read_parquet(mvp_path).copy()
        mvp["ds"] = pd.to_datetime(mvp["ds"])
        mvp_col = "anomalia" if "anomalia" in mvp.columns else [c for c in mvp.columns if "anom" in c.lower()][0]
        m = df_out.dropna(subset=["recon_mse_multi"]).merge(
            mvp[["ds", mvp_col]].rename(columns={mvp_col: "anomalia_mvp"}), on="ds", how="inner"
        )
        a = m["anomalia_mvp"].astype(bool)
        b = m["anomalia_lstm_ae_multi"].astype(bool)
        tp = int((a & b).sum())
        fp = int((~a & b).sum())
        fn = int((a & ~b).sum())
        tn = int((~a & ~b).sum())
        jaccard = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
        n = len(m)
        po = (tp + tn) / n if n else 0.0
        pe = (((tp + fn) * (tp + fp)) + ((fp + tn) * (fn + tn))) / (n * n) if n else 0.0
        kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) else 0.0
        lines.extend([
            f"mvp_overlap_n={n}",
            f"tp={tp} fp={fp} fn={fn} tn={tn}",
            f"jaccard_vs_mvp={jaccard:.4f}",
            f"kappa_vs_mvp={kappa:.4f}",
        ])

    uni_path = base / "data/processed/lstm_ae_nacional.parquet"
    if uni_path.exists():
        uni = pd.read_parquet(uni_path).copy()
        uni["ds"] = pd.to_datetime(uni["ds"])
        u = df_out.dropna(subset=["recon_mse_multi"]).merge(uni[["ds", "anomalia_lstm_ae"]], on="ds", how="inner")
        a = u["anomalia_lstm_ae"].astype(bool)
        b = u["anomalia_lstm_ae_multi"].astype(bool)
        tp = int((a & b).sum())
        fp = int((~a & b).sum())
        fn = int((a & ~b).sum())
        jaccard_u = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
        lines.append(f"jaccard_vs_uni={jaccard_u:.4f} (overlap_multi_uni={tp})")

    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
