from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen


TARGET_COL = "groundwater_level"
DATE_COL = "date"
EXOG_COLS = ["rainfall_mm", "temperature_c"]


# ---------- Data loading and validation ----------

def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    for col in EXOG_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[[DATE_COL, TARGET_COL] + [c for c in EXOG_COLS if c in df.columns]].copy()
    return df


def report_dataset(df: pd.DataFrame) -> Dict[str, object]:
    missing = df.isna().sum().to_dict()
    duplicates = int(df.duplicated(subset=[DATE_COL]).sum())
    start = df[DATE_COL].min()
    end = df[DATE_COL].max()
    expected = pd.date_range(start=start, end=end, freq="D")
    actual = pd.DatetimeIndex(df[DATE_COL].dropna().sort_values())
    missing_dates = expected.difference(actual)
    frequency_ok = len(missing_dates) == 0 and duplicates == 0
    return {
        "rows": len(df),
        "missing_values": missing,
        "duplicate_dates": duplicates,
        "start_date": start,
        "end_date": end,
        "missing_dates": list(missing_dates.strftime("%Y-%m-%d")),
        "frequency_ok": frequency_ok,
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    df = df.set_index(DATE_COL).asfreq("D")
    df[TARGET_COL] = df[TARGET_COL].interpolate(limit_direction="both")
    for col in EXOG_COLS:
        if col in df.columns:
            df[col] = df[col].interpolate(limit_direction="both")
    # FIX: ffill/bfill không dùng method= (deprecated pandas >= 2.0)
    df = df.ffill().bfill()
    df = df.reset_index()
    return df


# ---------- VAR / VECM modeling ----------

def train_var(endog: pd.DataFrame, maxlags: int = 12) -> Tuple[object, int]:
    model = VAR(endog)
    order = model.select_order(maxlags=maxlags)
    # FIX: AIC có thể là float âm, lấy giá trị tuyệt đối index đúng
    aic_lags = order.selected_orders.get("aic", 1)
    lag_order = max(1, int(aic_lags))
    fitted = model.fit(lag_order)
    return fitted, lag_order


def train_vecm(endog: pd.DataFrame, k_ar_diff: int = 1, coint_rank: Optional[int] = None) -> object:
    if coint_rank is None:
        johansen = coint_johansen(endog, det_order=0, k_ar_diff=k_ar_diff)
        trace_stat = johansen.lr1
        crit = johansen.cvt[:, 1]
        rank = int(np.sum(trace_stat > crit))
        coint_rank = max(1, min(rank, endog.shape[1] - 1))
    model = VECM(endog, k_ar_diff=k_ar_diff, coint_rank=coint_rank, deterministic="co")
    return model.fit()


def var_forecast(fitted_var: object, history: np.ndarray, steps: int) -> np.ndarray:
    # FIX: đảm bảo slice đúng số lags từ 2D array
    k_ar = fitted_var.k_ar
    if history.ndim == 1:
        history = history[:, None]
    last_obs = history[-k_ar:]
    return fitted_var.forecast(last_obs, steps=steps)


def vecm_forecast(fitted_vecm: object, history: np.ndarray, steps: int) -> np.ndarray:
    # FIX: dùng API predict() đúng cách, không set y_all thủ công
    if history.ndim == 1:
        history = history[:, None]
    return fitted_vecm.predict(steps=steps, alpha=None)


# ---------- LSTM modeling ----------

class ImprovedLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


@dataclass
class LSTMModel:
    model: ImprovedLSTM
    seq_len: int
    mean: float
    std: float
    input_size: int = 1
    # Lưu exog normalization stats để dùng khi predict
    exog_mean: Optional[np.ndarray] = None
    exog_std: Optional[np.ndarray] = None


def prepare_sequences(
    series: np.ndarray,
    seq_len: int,
    exog: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    series: (N,) — target
    exog:   (N, F) — optional exogenous features
    Returns X: (N-seq_len, seq_len, F+1), y: (N-seq_len,)
    """
    if exog is not None:
        features = np.concatenate([series[:, None], exog], axis=1)  # (N, 1+F)
    else:
        features = series[:, None]  # (N, 1)

    xs, ys = [], []
    for i in range(len(series) - seq_len):
        xs.append(features[i : i + seq_len])   # (seq_len, F+1)
        ys.append(series[i + seq_len])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def plot_training_history(
    train_losses: List[float],
    val_losses: List[float],
    title: str = "Training Loss",
    save_path: Optional[str] = None,
) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def setup_output_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")

    class TeeLogger:
        def __init__(self, stream, log_file):
            self.stream = stream
            self.log_file = log_file

        def write(self, message: str) -> None:
            self.stream.write(message)
            self.log_file.write(message)

        def flush(self) -> None:
            self.stream.flush()
            self.log_file.flush()

    sys.stdout = TeeLogger(sys.stdout, log_file)
    sys.stderr = TeeLogger(sys.stderr, log_file)


def save_training_history(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "epoch": np.arange(1, len(train_losses) + 1),
            "train_loss": train_losses,
            "val_loss": val_losses,
        }
    ).to_csv(save_path, index=False)


def train_lstm(
    series: np.ndarray,
    exog: Optional[np.ndarray] = None,
    seq_len: int = 14,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 32,
    val_fraction: float = 0.2,
    patience: int = 15,
    history_dir: Optional[Path] = None,
) -> LSTMModel:
    series = series.astype(np.float32)

    # FIX: chỉ tính mean/std trên train portion để tránh data leakage
    split_idx_for_norm = max(1, int(len(series) * (1 - val_fraction)))
    train_series_for_norm = series[:split_idx_for_norm]
    mean = float(train_series_for_norm.mean())
    std = float(train_series_for_norm.std())
    if std < 1e-8:
        std = 1.0

    scaled = (series - mean) / std

    # Normalize exog cũng chỉ theo train stats
    scaled_exog = None
    if exog is not None:
        exog = exog.astype(np.float32)
        exog_mean = exog[:split_idx_for_norm].mean(axis=0)
        exog_std = exog[:split_idx_for_norm].std(axis=0)
        exog_std = np.where(exog_std < 1e-8, 1.0, exog_std)
        scaled_exog = (exog - exog_mean) / exog_std

    X, y = prepare_sequences(scaled, seq_len, exog=scaled_exog)
    input_size = X.shape[2]

    if len(X) < 2:
        raise ValueError("Not enough data for LSTM training")

    split_index = max(1, int(len(X) * (1 - val_fraction)))
    X_train, X_val = X[:split_index], X[split_index:]
    y_train, y_val = y[:split_index], y[split_index:]

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train[:, None]))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val[:, None]))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ImprovedLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    loss_fn = nn.HuberLoss()  # FIX: Huber loss ít bị outlier ảnh hưởng hơn MSE

    best_loss = float("inf")
    best_state = None
    patience_count = 0

    train_losses: List[float] = []
    val_losses: List[float] = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # FIX: gradient clipping
            optimizer.step()
            train_loss += float(loss.item()) * xb.size(0)
        train_loss /= len(train_ds)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                loss = loss_fn(pred, yb)
                val_loss += float(loss.item()) * xb.size(0)
        val_loss /= len(val_ds)
        val_losses.append(val_loss)

        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    plot_path: Optional[Path] = None
    history_path: Optional[Path] = None
    if history_dir is not None:
        history_dir.mkdir(parents=True, exist_ok=True)
        history_path = history_dir / f"lstm_seq{seq_len}_history.csv"
        plot_path = history_dir / f"lstm_seq{seq_len}_loss.png"
        save_training_history(train_losses, val_losses, history_path)

    plot_training_history(
        train_losses,
        val_losses,
        title=f"LSTM training loss (seq_len={seq_len})",
        save_path=str(plot_path) if plot_path is not None else None,
    )
    if history_path is not None:
        print(f"Saved training history to: {history_path}")
        print(f"Saved training loss plot to: {plot_path}")

    lstm = LSTMModel(
        model=model,
        seq_len=seq_len,
        mean=mean,
        std=std,
        input_size=input_size,
        exog_mean=exog_mean if exog is not None else None,
        exog_std=exog_std if exog is not None else None,
    )
    return lstm


def forecast_lstm(
    lstm: LSTMModel,
    history: np.ndarray,
    steps: int,
    exog_future: Optional[np.ndarray] = None,
) -> List[float]:
    """
    history: (N,) target history (unnormalized)
    exog_future: (steps, F) — exog values for forecast horizon (optional)
                 nếu có exog thì cần cả history exog để build window đầu tiên
    """
    history = history.astype(np.float32)
    if len(history) < lstm.seq_len:
        raise ValueError("Not enough history for LSTM prediction")

    scaled_hist = (history - lstm.mean) / lstm.std
    # FIX: chỉ dùng target trong buffer autoregressive
    seq_target = list(scaled_hist[-lstm.seq_len:])

    model = lstm.model
    model.eval()
    preds: List[float] = []

    with torch.no_grad():
        for step in range(steps):
            target_arr = np.array(seq_target, dtype=np.float32)
            if lstm.input_size == 1:
                x_input = target_arr[:, None]
            else:
                # exog_future không có cho residual LSTM — fallback to zeros
                if exog_future is not None and step < len(exog_future):
                    exog_step = exog_future[step : step + 1]
                else:
                    exog_step = np.zeros((1, lstm.input_size - 1), dtype=np.float32)
                x_input = np.concatenate(
                    [target_arr[:, None], np.tile(exog_step, (lstm.seq_len, 1))], axis=1
                )
            x = torch.tensor(x_input[None], dtype=torch.float32)  # (1, seq_len, F)
            y_scaled = model(x).item()
            y_pred = float(y_scaled * lstm.std + lstm.mean)
            preds.append(y_pred)
            seq_target.append(y_scaled)
            seq_target = seq_target[-lstm.seq_len:]

    return preds


# ---------- Hybrid model ----------

def train_hybrid(
    endog: pd.DataFrame,
    target_col: str,
    base_type: str = "var",
    history_dir: Optional[Path] = None,
) -> Tuple[object, LSTMModel, np.ndarray]:
    """
    Returns: (fitted_base, residual_lstm, residuals_train)
    FIX: trả về residuals để dùng đúng trong forecast
    """
    if base_type not in {"var", "vecm"}:
        raise ValueError("base_type must be 'var' or 'vecm'")

    if base_type == "var":
        fitted_base, _ = train_var(endog)
        fitted_values = fitted_base.fittedvalues[target_col].to_numpy()
    else:
        fitted_base = train_vecm(endog)
        fitted_values = fitted_base.fittedvalues[:, list(endog.columns).index(target_col)]

    n_fitted = len(fitted_values)
    actual = endog[target_col].iloc[-n_fitted:].to_numpy()
    residuals = actual - fitted_values  # (n_fitted,)

    # FIX: LSTM học trên residuals — không cần exog vì base model đã capture chúng
    lstm = train_lstm(residuals, exog=None, seq_len=14, history_dir=history_dir)
    return fitted_base, lstm, residuals


def forecast_hybrid(
    base_model: object,
    lstm: LSTMModel,
    residuals_train: np.ndarray,
    history: np.ndarray,
    steps: int,
    target_col_idx: int = 0,
) -> List[float]:
    """
    FIX: dùng residuals_train (phần dư training) để seed LSTM, không dùng raw series
    """
    if hasattr(base_model, "forecast"):
        base_fc = var_forecast(base_model, history, steps)
    elif hasattr(base_model, "predict"):
        base_fc = vecm_forecast(base_model, history, steps)
    else:
        raise ValueError("Unsupported base model")

    if base_fc.ndim == 2:
        base_target = base_fc[:, target_col_idx]
    else:
        base_target = base_fc

    # FIX: dùng residuals_train làm history cho LSTM, không dùng raw target
    residual_preds = forecast_lstm(lstm, residuals_train, steps)
    return (base_target + np.array(residual_preds)).tolist()


# ---------- Evaluation ----------

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_pred = np.clip(y_pred, -1e9, 1e9)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ---------- Walk-forward evaluation ----------

def walkforward_var(
    fitted_var: object,
    endog_full: np.ndarray,
    train_size: int,
    horizon: int,
) -> np.ndarray:
    """
    Với mỗi vị trí t trong test set, dùng toàn bộ data đến t-1
    để forecast h bước tới, lấy bước thứ `horizon` làm prediction.
    Trả về mảng predictions có độ dài = n_test - (horizon - 1).
    """
    k_ar = fitted_var.k_ar
    preds = []
    n_total = len(endog_full)
    # Chạy từ test[0] đến test[-horizon] để có đủ ground truth
    for t in range(train_size, n_total - horizon + 1):
        history = endog_full[:t]
        fc = fitted_var.forecast(history[-k_ar:], steps=horizon)
        preds.append(fc[horizon - 1, 0])  # cột 0 = TARGET_COL
    return np.array(preds)


def walkforward_vecm(
    fitted_vecm: object,
    endog_full: np.ndarray,
    train_size: int,
    horizon: int,
) -> np.ndarray:
    preds = []
    n_total = len(endog_full)
    for t in range(train_size, n_total - horizon + 1):
        try:
            sub = pd.DataFrame(endog_full[:t])
            m = VECM(sub, k_ar_diff=fitted_vecm.k_ar, coint_rank=fitted_vecm.coint_rank, deterministic="co")
            mf = m.fit()
            fc = mf.predict(steps=horizon)
            preds.append(fc[horizon - 1, 0])
        except Exception:
            preds.append(np.nan)
    return np.array(preds)


def walkforward_lstm(
    lstm: LSTMModel,
    target_full: np.ndarray,
    train_size: int,
    horizon: int,
    exog_full: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Mỗi bước t: lấy window seq_len kết thúc tại t-1, forecast `horizon` bước.
    Nếu model được train với exog (input_size > 1), phải truyền exog_full vào.
    """
    has_exog = lstm.input_size > 1 and exog_full is not None

    preds = []
    n_total = len(target_full)
    model = lstm.model
    model.eval()

    for t in range(train_size, n_total - horizon + 1):
        history = target_full[:t].astype(np.float32)
        scaled_target = (history - lstm.mean) / lstm.std

        if has_exog:
            # Normalize exog bằng stats đã lưu từ lúc train
            exog_hist = exog_full[:t].astype(np.float32)
            scaled_exog = (exog_hist - lstm.exog_mean) / lstm.exog_std
            # Window: (seq_len, 1 + n_exog)
            window_target = scaled_target[-lstm.seq_len:]          # (seq_len,)
            window_exog   = scaled_exog[-lstm.seq_len:]            # (seq_len, F)
            window = np.concatenate(
                [window_target[:, None], window_exog], axis=1
            )  # (seq_len, 1+F)
        else:
            window = scaled_target[-lstm.seq_len:, None]           # (seq_len, 1)

        # Autoregressive forecast h bước
        # Với exog: giả định exog tương lai = giá trị cuối (reasonable assumption)
        seq_window = window.copy()
        with torch.no_grad():
            for _ in range(horizon):
                x = torch.tensor(seq_window[None], dtype=torch.float32)  # (1, seq_len, F)
                y_s = model(x).item()
                if has_exog:
                    # Giữ nguyên exog, chỉ cập nhật target
                    new_row = np.concatenate([[y_s], seq_window[-1, 1:]])
                else:
                    new_row = np.array([y_s])
                seq_window = np.vstack([seq_window[1:], new_row])  # shift window

        # Bước cuối cùng (horizon-th) là prediction
        pred_scaled = seq_window[-1, 0]
        preds.append(float(pred_scaled * lstm.std + lstm.mean))

    return np.array(preds)


def walkforward_hybrid(
    base_model: object,
    residual_lstm: LSTMModel,
    endog_full: np.ndarray,
    residuals_train: np.ndarray,
    train_size: int,
    horizon: int,
) -> np.ndarray:
    """
    Mỗi bước t:
      1. VAR forecast h bước → lấy bước h làm base_val
      2. Tính residuals rolling: với mỗi điểm s < t, residual[s] = actual[s] - VAR_1step[s]
         (dùng residuals_train cho phần train, cập nhật thêm cho phần test đã qua)
      3. LSTM forecast h bước trên residuals rolling → resid_val
      4. pred = base_val + resid_val
    """
    k_ar = base_model.k_ar
    n_total = len(endog_full)
    model = residual_lstm.model
    model.eval()

    # Tính sẵn VAR 1-step fitted values cho toàn bộ test (để build residuals rolling)
    # residuals_train: phần dư VAR trong train, shape (n_train_fitted,)
    # Với test: residual[t] = actual[t] - VAR.forecast(history[:t], 1)[0, 0]
    rolling_residuals = list(residuals_train.astype(np.float32))  # seed từ train

    preds = []
    for t in range(train_size, n_total - horizon + 1):
        history = endog_full[:t]

        # ── Bước 1: VAR forecast h bước ──────────────────────────────────
        fc_var = base_model.forecast(history[-k_ar:], steps=horizon)
        base_val = float(fc_var[horizon - 1, 0])

        # ── Bước 2: LSTM residual forecast h bước ────────────────────────
        resid_hist = np.array(rolling_residuals, dtype=np.float32)
        scaled = (resid_hist - residual_lstm.mean) / residual_lstm.std
        seq = list(scaled[-residual_lstm.seq_len:])

        with torch.no_grad():
            for _ in range(horizon):
                x = torch.tensor(
                    np.array(seq, dtype=np.float32)[None, :, None], dtype=torch.float32
                )
                y_s = model(x).item()
                seq.append(y_s)
                seq = seq[-residual_lstm.seq_len:]

        resid_val = float(seq[-1] * residual_lstm.std + residual_lstm.mean)
        preds.append(base_val + resid_val)

        # ── Cập nhật rolling residuals với bước t (1-step actual - VAR) ──
        # Chỉ cập nhật khi t < n_total (còn actual để tính)
        if t < n_total:
            var_1step = float(base_model.forecast(history[-k_ar:], steps=1)[0, 0])
            actual_t = float(endog_full[t, 0])
            rolling_residuals.append(actual_t - var_1step)

    return np.array(preds)


def print_horizons(
    model_name: str,
    preds_by_horizon: Dict[int, np.ndarray],
    y_true_by_horizon: Dict[int, np.ndarray],
    highlight_horizon: int = 10,
) -> None:
    print(f"\n  {'Horizon':<10} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
    print("  " + "-" * 38)
    for h in sorted(preds_by_horizon):
        m = evaluate(y_true_by_horizon[h], preds_by_horizon[h])
        print(f"  {h} bước{'':<5} {m['mae']:>8.4f} {m['rmse']:>8.4f} {m['r2']:>8.4f}")


def save_forecast_results(
    model_name: str,
    test_dates: pd.Series,
    y_true_by_h: Dict[int, np.ndarray],
    preds_by_h: Dict[int, np.ndarray],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for h, preds in preds_by_h.items():
        dates = test_dates.iloc[h - 1 :].reset_index(drop=True)
        actual = pd.Series(y_true_by_h[h], name="actual")
        df_out = pd.DataFrame(
            {
                "date": dates,
                "actual": actual.round(1),
                "predicted": np.round(preds, 1),
            }
        )
        df_out["error"] = (df_out["actual"] - df_out["predicted"]).round(1)
        file_name = f"{model_name}_h{h}.csv"
        df_out.to_csv(output_dir / file_name, index=False)


def plot_model_forecasts(
    model_name: str,
    test_dates: pd.Series,
    target_test: pd.Series,
    preds_by_h: Dict[int, np.ndarray],
    output_dir: Path,
) -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(test_dates, target_test.round(1), label="Actual", color="black", linewidth=2)
    for h, preds in preds_by_h.items():
        dates = test_dates.iloc[h - 1 :].reset_index(drop=True)
        plt.plot(dates, np.round(preds, 1), label=f"Horizon {h}", linewidth=1.5)
    plt.xlabel("Date")
    plt.ylabel("Groundwater Level")
    plt.title(f"{model_name} predictions vs actual")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"{model_name}_predictions.png", bbox_inches="tight")
    plt.close()


# ---------- Main experiment pipeline ----------

def main() -> None:
    root = Path(__file__).parent
    results_dir = root / "forecast_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    setup_output_logging(results_dir / "run_output.log")

    history_dir = results_dir / "training_history"
    history_dir.mkdir(parents=True, exist_ok=True)

    data_path = root / "data" / "real" / "groundwater_weather_real.csv"
    df = load_dataset(data_path)

    print("\n1) Kiểm tra dữ liệu ban đầu")
    report = report_dataset(df)
    for key, value in report.items():
        print(f"- {key}: {value}")

    print("\n2) Làm sạch dữ liệu và chuẩn hóa bước thời gian")
    df_clean = clean_dataset(df)
    report_clean = report_dataset(df_clean)
    for key, value in report_clean.items():
        print(f"- {key}: {value}")

    avail_exog = [c for c in EXOG_COLS if c in df_clean.columns]
    endog = df_clean[[TARGET_COL] + avail_exog]
    train_size = int(len(endog) * 0.8)
    train_endog = endog.iloc[:train_size]

    endog_np = endog.to_numpy()
    target_np = endog[TARGET_COL].to_numpy()
    HORIZONS = [1, 3, 7, 14]

    print(f"\nTrain: {train_size} rows | Test: {len(endog) - train_size} rows")
    print(f"Đánh giá walk-forward với horizon = {HORIZONS} bước\n")

    # Ground truth cho từng horizon (dịch h bước so với test start)
    y_true_by_h: Dict[int, np.ndarray] = {}
    for h in HORIZONS:
        y_true_by_h[h] = target_np[train_size + h - 1 : len(endog_np)]

    # ── VAR ──────────────────────────────────────────────────────────────
    print("3) Huấn luyện VAR (maxlags=24 để bắt pattern dài hơn)")
    fitted_var, var_lag = train_var(train_endog, maxlags=24)
    print(f"- VAR lag order: {var_lag}")
    var_preds = {h: walkforward_var(fitted_var, endog_np, train_size, h) for h in HORIZONS}
    print_horizons("VAR", var_preds, y_true_by_h)

    # ── VECM ─────────────────────────────────────────────────────────────
    print("\n4) Huấn luyện VECM")
    try:
        fitted_vecm = train_vecm(train_endog)
        # VECM walk-forward tốn thời gian — chỉ chạy nếu test set không quá lớn
        if len(endog) - train_size <= 200:
            vecm_preds = {h: walkforward_vecm(fitted_vecm, endog_np, train_size, h) for h in HORIZONS}
            print_horizons("VECM", vecm_preds, y_true_by_h)
        else:
            # Fallback: dùng fitted_vecm.predict() cho nhanh (chỉ đúng với h bước từ cuối train)
            vecm_fc = fitted_vecm.predict(steps=max(HORIZONS))
            for h in HORIZONS:
                val = vecm_fc[h - 1, 0]
                print(f"  {h} bước → predict (single-shot): {val:.4f}")
            print("  (Để walk-forward VECM, giảm test set xuống ≤200 rows)")
    except Exception as exc:
        print(f"- VECM failed: {exc}")

    # ── LSTM ─────────────────────────────────────────────────────────────
    train_target = train_endog[TARGET_COL].to_numpy()
    train_exog = train_endog[avail_exog].to_numpy() if avail_exog else None
    # exog_full: toàn bộ exog (train + test) để walk-forward dùng giá trị thực
    exog_full = endog[avail_exog].to_numpy() if avail_exog else None

    print("\n5) Huấn luyện LSTM (seq_len=14)")
    lstm14 = train_lstm(train_target, exog=train_exog, seq_len=14, history_dir=history_dir)
    lstm14_preds = {h: walkforward_lstm(lstm14, target_np, train_size, h, exog_full) for h in HORIZONS}
    print_horizons("LSTM-14", lstm14_preds, y_true_by_h)

    print("\n6) Huấn luyện LSTM (seq_len=30)")
    lstm30 = train_lstm(train_target, exog=train_exog, seq_len=30, history_dir=history_dir)
    lstm30_preds = {h: walkforward_lstm(lstm30, target_np, train_size, h, exog_full) for h in HORIZONS}
    print_horizons("LSTM-30", lstm30_preds, y_true_by_h)

    # ── Hybrid ───────────────────────────────────────────────────────────
    # Hybrid dùng train_var nội bộ với maxlags=12 (mặc định) — độc lập với VAR ở trên
    print("\n7) Huấn luyện Hybrid (VAR maxlags=12 + LSTM residuals)")
    base_model, residual_lstm, residuals_train = train_hybrid(
        train_endog,
        TARGET_COL,
        base_type="var",
        history_dir=history_dir,
    )
    hybrid_preds = {
        h: walkforward_hybrid(
            base_model, residual_lstm, endog_np, residuals_train, train_size, h
        )
        for h in HORIZONS
    }
    print_horizons("Hybrid", hybrid_preds, y_true_by_h)

    # ── Tổng kết ─────────────────────────────────────────────────────────
    print("\n8) Tổng kết")
    print(f"- Dataset rows: {len(df_clean)}")
    print(f"- Train rows:   {train_size}")
    print(f"- Test rows:    {len(endog) - train_size}")

    # Save CSV results and plots for all models
    test_dates = df_clean[DATE_COL].iloc[train_size :].reset_index(drop=True)
    target_test = df_clean[TARGET_COL].iloc[train_size :].reset_index(drop=True)

    save_forecast_results("VAR", test_dates, y_true_by_h, var_preds, results_dir)
    plot_model_forecasts("VAR", test_dates, target_test, var_preds, results_dir)

    if "vecm_preds" in locals():
        save_forecast_results("VECM", test_dates, y_true_by_h, vecm_preds, results_dir)
        plot_model_forecasts("VECM", test_dates, target_test, vecm_preds, results_dir)

    save_forecast_results("LSTM-14", test_dates, y_true_by_h, lstm14_preds, results_dir)
    plot_model_forecasts("LSTM-14", test_dates, target_test, lstm14_preds, results_dir)

    save_forecast_results("LSTM-30", test_dates, y_true_by_h, lstm30_preds, results_dir)
    plot_model_forecasts("LSTM-30", test_dates, target_test, lstm30_preds, results_dir)

    save_forecast_results("Hybrid", test_dates, y_true_by_h, hybrid_preds, results_dir)
    plot_model_forecasts("Hybrid", test_dates, target_test, hybrid_preds, results_dir)

    print(f"\nSaved forecast CSV files and plots to: {results_dir.resolve()}")

    # ── Forecast tại bước cuối cùng trong HORIZONS từ cuối toàn bộ dataset ──
    FUTURE_HORIZON = max(HORIZONS)
    last_date = df_clean[DATE_COL].iloc[-1]
    future_date = last_date + pd.Timedelta(days=FUTURE_HORIZON)

    print(f"\n9) Forecast tại ngày thứ {FUTURE_HORIZON} trong tương lai ({future_date.date()})")
    print(f"   (Dùng toàn bộ {len(endog_np)} rows làm history)\n")
    print(f"   {'Model':<12} {'Dự báo':>12}")
    print("   " + "-" * 26)

    # VAR: forecast 10 bước, lấy bước thứ 10
    fc_var10 = fitted_var.forecast(endog_np[-fitted_var.k_ar:], steps=FUTURE_HORIZON)
    print(f"   {'VAR':<12} {fc_var10[FUTURE_HORIZON-1, 0]:>12.4f}")

    # VECM
    try:
        fc_vecm10 = fitted_vecm.predict(steps=FUTURE_HORIZON)
        print(f"   {'VECM':<12} {fc_vecm10[FUTURE_HORIZON-1, 0]:>12.4f}")
    except Exception:
        print(f"   {'VECM':<12} {'N/A':>12}")

    # LSTM-14: autoregressive 10 bước từ cuối dataset
    def lstm_future(lstm: LSTMModel, target_hist: np.ndarray, exog_hist: Optional[np.ndarray], steps: int) -> float:
        scaled = (target_hist.astype(np.float32) - lstm.mean) / lstm.std
        seq_window: np.ndarray
        if lstm.input_size > 1 and exog_hist is not None:
            scaled_exog = (exog_hist.astype(np.float32) - lstm.exog_mean) / lstm.exog_std
            window_t = scaled[-lstm.seq_len:, None]
            window_e = scaled_exog[-lstm.seq_len:]
            seq_window = np.concatenate([window_t, window_e], axis=1)
        else:
            seq_window = scaled[-lstm.seq_len:, None]
        lstm.model.eval()
        with torch.no_grad():
            for _ in range(steps):
                x = torch.tensor(seq_window[None], dtype=torch.float32)
                y_s = lstm.model(x).item()
                if lstm.input_size > 1:
                    new_row = np.concatenate([[y_s], seq_window[-1, 1:]])
                else:
                    new_row = np.array([y_s])
                seq_window = np.vstack([seq_window[1:], new_row])
        return float(seq_window[-1, 0] * lstm.std + lstm.mean)

    exog_hist_full = endog[avail_exog].to_numpy() if avail_exog else None
    print(f"   {'LSTM-14':<12} {lstm_future(lstm14, target_np, exog_hist_full, FUTURE_HORIZON):>12.4f}")
    print(f"   {'LSTM-30':<12} {lstm_future(lstm30, target_np, exog_hist_full, FUTURE_HORIZON):>12.4f}")

    # Hybrid: VAR bước 10 + LSTM residual bước 10
    resid_hist_full = np.array(
        list(residuals_train) +
        [float(endog_np[t, 0]) - float(fitted_var.forecast(endog_np[t-fitted_var.k_ar:t], steps=1)[0, 0])
         for t in range(train_size, len(endog_np))],
        dtype=np.float32,
    )
    resid_future = lstm_future(residual_lstm, resid_hist_full, None, FUTURE_HORIZON)
    hybrid_future = fc_var10[FUTURE_HORIZON-1, 0] + resid_future
    print(f"   {'Hybrid':<12} {hybrid_future:>12.4f}")


if __name__ == "__main__":
    main()