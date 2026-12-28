from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

INPUT_PATH = Path("data/processed/consumo_total_nacional_1h.parquet")
OUT_PARQUET = Path("data/processed/lstm_ae_nacional.parquet")
OUT_METRICS = Path("outputs/lstm_ae_metricas.txt")

WINDOW_SIZE = 24
HIDDEN_SIZE = 32
BATCH_SIZE = 128
EPOCHS = 15
LR = 1e-3
PATIENCE = 4
SEED = 42


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 32):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.encoder(x)
        repeated = h_n[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(repeated)
        return self.fc(dec_out)


def make_windows(series_2d: np.ndarray, window_size: int) -> np.ndarray:
    windows = [series_2d[i : i + window_size] for i in range(len(series_2d) - window_size + 1)]
    return np.asarray(windows, dtype=np.float32)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Nao encontrei {INPUT_PATH}")

    df = pd.read_parquet(INPUT_PATH).copy()
    df["ds"] = pd.to_datetime(df["timestamp_local"])
    if getattr(df["ds"].dt, "tz", None) is not None:
        df["ds"] = df["ds"].dt.tz_localize(None)
    df = df.sort_values("ds").dropna(subset=["total_kwh"]).reset_index(drop=True)

    n = len(df)
    idx_train_end = int(n * 0.70)
    idx_val_end = int(n * 0.85)

    scaler = StandardScaler()
    scaler.fit(df.iloc[:idx_train_end][["total_kwh"]].to_numpy(dtype=np.float32))
    scaled = scaler.transform(df[["total_kwh"]].to_numpy(dtype=np.float32))

    x_all = make_windows(scaled, WINDOW_SIZE)
    ds_all = df["ds"].iloc[WINDOW_SIZE - 1 :].reset_index(drop=True)
    raw_all = df["total_kwh"].iloc[WINDOW_SIZE - 1 :].to_numpy(dtype=np.float32)

    total_w = len(x_all)
    w_train_end = int(total_w * 0.70)
    w_val_end = int(total_w * 0.85)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_all[:w_train_end]), torch.from_numpy(x_all[:w_train_end])),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    x_val_t = torch.from_numpy(x_all[w_train_end:w_val_end]).to(device)

    model = LSTMAutoencoder(input_size=1, hidden_size=HIDDEN_SIZE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    wait = 0
    t0 = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_recon = model(x_val_t)
            val_loss = criterion(val_recon, x_val_t).item()

        print(f"Epoch {epoch:02d}/{EPOCHS:02d} | train_mse={np.mean(train_losses):.5f} | val_mse={val_loss:.5f}")

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping na epoch {epoch}.")
                break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        x_all_t = torch.from_numpy(x_all).to(device)
        recon_all = model(x_all_t).cpu().numpy()

    # Erro medio por janela (MSE e MAE no espaco normalizado)
    mse_win = np.mean((recon_all - x_all) ** 2, axis=(1, 2))
    mae_win = np.mean(np.abs(recon_all - x_all), axis=(1, 2))

    # Limiar calibrado apenas no treino (percentil 99)
    threshold = float(np.percentile(mse_win[:w_train_end], 99))
    split_labels = np.where(
        np.arange(total_w) < w_train_end,
        "train",
        np.where(np.arange(total_w) < w_val_end, "val", "test"),
    )

    out_df = pd.DataFrame(
        {
            "ds": ds_all,
            "split": split_labels,
            "total_kwh": raw_all,
            "recon_mse": mse_win,
            "recon_mae": mae_win,
            "threshold_p99_train": threshold,
            "anomalia_lstm_ae": mse_win > threshold,
        }
    )

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_PARQUET, index=False)

    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    resumo = (
        f"tempo_treino_s={elapsed:.2f}\n"
        f"linhas_input={n}\n"
        f"janelas_total={total_w}\n"
        f"window_size={WINDOW_SIZE}\n"
        f"hidden_size={HIDDEN_SIZE}\n"
        f"best_val_mse={best_val_loss:.6f}\n"
        f"threshold_p99_train={threshold:.6f}\n"
        f"anomalia_rate_train={out_df.loc[out_df['split']=='train', 'anomalia_lstm_ae'].mean()*100:.2f}%\n"
        f"anomalia_rate_val={out_df.loc[out_df['split']=='val', 'anomalia_lstm_ae'].mean()*100:.2f}%\n"
        f"anomalia_rate_test={out_df.loc[out_df['split']=='test', 'anomalia_lstm_ae'].mean()*100:.2f}%\n"
    )
    OUT_METRICS.write_text(resumo, encoding="utf-8")
    print("\n" + resumo)
    print(f"Guardado: {OUT_PARQUET}")


if __name__ == "__main__":
    main()
