import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def mape(y_true, y_pred, eps=1e-8):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ape = np.abs(y_pred - y_true) / np.maximum(np.abs(y_true), eps)
    return 100.0 * np.median(ape)


def pinball_loss_np(y_true, y_pred, q: float):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    e = y_true - y_pred
    return float(np.mean(np.maximum(q * e, (q - 1.0) * e)))


def AQCR_metric_percent(y_pred):
    """
    Average Quantile Crossing Rate (AQCR) in percent: 0-100

    y_pred: shape (N, Q) or (N, D, Q)
    """
    y_pred = np.asarray(y_pred)
    if y_pred.shape[-1] < 2:
        return 0.0
    crossed = (y_pred[..., :-1] > y_pred[..., 1:])
    return float(crossed.mean() * 100.0)


def AQCE_metric_percent(y_true, y_pred, quantiles):
    """
    Average Quantile Coverage Error (AQCE) in percentage points: 0-100

    Uses absolute coverage error for each symmetric pair:
      coverage = mean( y_pred_low <= y_true <= y_pred_high )
      target   = q_high - q_low
      error    = abs(coverage - target)

    Returns mean absolute coverage error across symmetric pairs, in % points.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    qs = np.asarray(quantiles, dtype=np.float64)
    if qs.max() > 1.0:
        qs = qs / 100.0

    order = np.argsort(qs)
    qs = qs[order]
    y_pred = y_pred[..., order]

    Q = len(qs)
    if Q < 2:
        return 0.0

    errs = []
    for i in range(Q // 2):
        q_low = qs[i]
        q_high = qs[-(i + 1)]

        if not np.isclose(q_low + q_high, 1.0, atol=1e-6):
            raise ValueError(f"Quantiles not symmetric: {q_low}, {q_high}")

        low = y_pred[..., i]
        high = y_pred[..., -(i + 1)]

        covered = (y_true >= low) & (y_true <= high)
        coverage = float(covered.mean())
        target = float(q_high - q_low)

        err = abs(coverage - target)
        errs.append(err)

    return float(np.mean(errs) * 100.0)


def AIW_metric(y_pred, quantiles):
    """
    Average Interval Width (AIW) over symmetric quantile pairs.

    y_pred: shape (N, Q) or (N, D, Q)
    quantiles: list like [0.1, 0.25, 0.5, 0.75, 0.9]
    """
    y_pred = np.asarray(y_pred)

    qs = np.asarray(quantiles, dtype=np.float64)
    if qs.max() > 1.0:
        qs = qs / 100.0

    order = np.argsort(qs)
    qs = qs[order]
    y_pred = y_pred[..., order]

    Q = len(qs)
    if Q < 2:
        return 0.0

    widths = []
    for i in range(Q // 2):
        q_low = qs[i]
        q_high = qs[-(i + 1)]

        if not np.isclose(q_low + q_high, 1.0, atol=1e-6):
            raise ValueError(f"Quantiles not symmetric: {q_low}, {q_high}")

        w = y_pred[..., -(i + 1)] - y_pred[..., i]
        widths.append(np.mean(w))

    return float(np.mean(widths))


def evaluate_performance(y_true, yqs, quantiles, y_scaler, verbose=True):
    """
    y_true: scaled target, shape (B,) or (B,1)
    yqs: list of scaled predictions, each shape (B,) or (B,1), same order as quantiles
    quantiles: list like [0.1,0.25,0.5,0.75,0.9]
    y_scaler: scaler fit on y
    """
    y_true = np.asarray(y_true).ravel()

    # inverse-transform to original scale
    y_true_orig = y_scaler.inverse_transform(y_true.reshape(-1, 1)).ravel()
    yqs_orig = [
        y_scaler.inverse_transform(np.asarray(yq).reshape(-1, 1)).ravel()
        for yq in yqs
    ]

    # stack to (N, Q)
    y_pred_matrix = np.column_stack(yqs_orig) if len(yqs_orig) > 0 else np.empty((len(y_true_orig), 0))

    results = {}

    # point metrics from median
    if 0.5 in quantiles:
        mid_idx = quantiles.index(0.5)
        y50 = yqs_orig[mid_idx]
        results["RMSE"] = float(root_mean_squared_error(y_true_orig, y50))
        results["MAE"] = float(mean_absolute_error(y_true_orig, y50))
        results["R2"] = float(r2_score(y_true_orig, y50))
    else:
        results["RMSE"] = np.nan
        results["MAE"] = np.nan
        results["R2"] = np.nan

    # quantile losses
    q_losses = []
    for q, yq_orig in zip(quantiles, yqs_orig):
        ql = pinball_loss_np(y_true_orig, yq_orig, q)
        key = f"QL{int(round(q * 100))}%"
        results[key] = ql
        q_losses.append(ql)

    results["AQL"] = float(np.mean(q_losses)) if q_losses else np.nan

    # added metrics
    if len(quantiles) >= 2:
        results["AQCE"] = AQCE_metric_percent(y_true_orig, y_pred_matrix, quantiles)  # 0-100
        results["AQCR"] = AQCR_metric_percent(y_pred_matrix)                           # 0-100
        results["AIW"] = AIW_metric(y_pred_matrix, quantiles)
    else:
        results["AQCE"] = np.nan
        results["AQCR"] = np.nan
        results["AIW"] = np.nan

    if verbose:
        def _fmt(v):
            return "nan" if (isinstance(v, float) and np.isnan(v)) else f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)

        print("RMSE:", _fmt(results["RMSE"]))
        print("MAE :", _fmt(results["MAE"]))
        print("R2  :", _fmt(results["R2"]))

        for q in quantiles:
            key = f"QL{int(round(q * 100))}%"
            print(f"{key}:", _fmt(results[key]))

        print("AQL :", _fmt(results["AQL"]))
        print("AQCE:", _fmt(results["AQCE"]))
        print("AQCR:", _fmt(results["AQCR"]))
        print("AIW :", _fmt(results["AIW"]))

    return results


def naive_baseline(df_test, target_col, quantiles, y_scaler=None, lag=1):
    """
    Probabilistic naive baseline (persistence + quantile of Δy):
      y_{t} ≈ y_{t-lag} + Quantile_q(Δy), where Δy = y_t - y_{t-lag}
    """

    y_true_raw = np.asarray(df_test[target_col]).ravel()
    y_true = y_scaler.transform(y_true_raw.reshape(-1, 1)).ravel()

    # compute lagged differences
    dy = y_true[lag:] - y_true[:-lag]
    q_deltas = np.quantile(dy, quantiles)

    # align lengths
    y_prev = y_true[:-lag]
    y_true_next = y_true[lag:]

    # probabilistic naive predictions: y_hat_q = y_{t-lag} + quantile(Δy)
    yqs = [y_prev + qd for qd in q_deltas]

    # compute metrics on original scale
    metrics = evaluate_performance(y_true_next, yqs, quantiles,
                                   y_scaler if y_scaler is not None else None)
    return metrics, yqs, y_true_next


def naive_reference_baseline(df_test, target_col, reference_col, quantiles, y_scaler=None, lag=0):
    """
    Probabilistic naive baseline using a reference price column:
      y_t ~= x_{t-lag} + Quantile_q(y_t - x_{t-lag})

    target_col: target to evaluate, e.g. imbalance_price
    reference_col: external reference series, e.g. P_ID15_nemo or P_ID60_nemo
    lag: optional positive lag applied to the reference column
    """

    if lag < 0:
        raise ValueError("lag must be >= 0")

    y_true_raw = np.asarray(df_test[target_col]).ravel()
    y_ref_raw = np.asarray(df_test[reference_col]).ravel()

    y_true = y_scaler.transform(y_true_raw.reshape(-1, 1)).ravel()
    y_ref = y_scaler.transform(y_ref_raw.reshape(-1, 1)).ravel()

    if lag == 0:
        y_ref_base = y_ref
        y_true_aligned = y_true
    else:
        y_ref_base = y_ref[:-lag]
        y_true_aligned = y_true[lag:]

    residual = y_true_aligned - y_ref_base
    q_residuals = np.quantile(residual, quantiles)
    yqs = [y_ref_base + qr for qr in q_residuals]

    metrics = evaluate_performance(
        y_true_aligned,
        yqs,
        quantiles,
        y_scaler if y_scaler is not None else None
    )
    return metrics, yqs, y_true_aligned


def _to_numpy(x):
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def _inverse_scale_any(arr, scaler):
    arr = _to_numpy(arr)
    original_shape = arr.shape
    arr_2d = arr.reshape(-1, 1)
    arr_inv = scaler.inverse_transform(arr_2d)
    return arr_inv.reshape(original_shape)


def _prepare_y_true(y_test, y_scaler, horizon_idx):
    y_true = _inverse_scale_any(y_test, y_scaler)

    if y_true.ndim == 1:
        return y_true

    if y_true.ndim == 2:
        if y_true.shape[1] == 1:
            return y_true[:, 0]
        return y_true[:, horizon_idx]

    raise ValueError(f"Unexpected y_test shape: {y_true.shape}")


def _prepare_y_pred(y_pred_scaled, y_scaler, quantiles, horizon_idx):
    y_pred = _inverse_scale_any(y_pred_scaled, y_scaler)
    q_count = len(quantiles)

    if y_pred.ndim == 2:
        if y_pred.shape[1] == q_count:
            return y_pred
        if y_pred.shape[0] == q_count:
            return y_pred.T
        raise ValueError(f"Unexpected y_pred shape: {y_pred.shape}")

    if y_pred.ndim == 3:
        if y_pred.shape[-1] == q_count:
            return y_pred[:, horizon_idx, :]
        if y_pred.shape[1] == q_count:
            return y_pred[:, :, horizon_idx]
        if y_pred.shape[0] == q_count:
            return y_pred[:, :, horizon_idx].T
        raise ValueError(f"Unexpected y_pred shape: {y_pred.shape}")

    raise ValueError(f"Unexpected y_pred shape: {y_pred.shape}")


def _quantile_index(quantiles, q):
    quantiles = np.asarray(quantiles, dtype=float)
    return int(np.argmin(np.abs(quantiles - q)))


def prepare_prediction_arrays(y_test, y_pred_scaled, quantiles, y_scaler, horizon_idx=0):
    """
    Descale and align true values and quantile predictions.

    Returns:
        y_true: shape (N,)
        y_pred: shape (N, Q)
    """
    quantiles = list(quantiles)
    y_true = _prepare_y_true(y_test, y_scaler, horizon_idx)
    y_pred = _prepare_y_pred(y_pred_scaled, y_scaler, quantiles, horizon_idx)
    n = min(len(y_true), y_pred.shape[0])
    return y_true[:n], y_pred[:n, :]


def _save_figure(fig, save_path, dpi):
    if save_path is None:
        return None

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return save_path


def _plot_prediction_arrays(
    y_true,
    y_pred,
    quantiles,
    sample_start=0,
    sample_end=300,
    figsize=(5.52, 1.9),
    plot_all_quantiles=False,
    save_path=None,
    dpi=200,
    show=True,
    close=False,
):
    quantiles = list(quantiles)
    n = min(len(y_true), y_pred.shape[0])

    sample_start = max(0, int(sample_start))
    sample_end = min(int(sample_end), n)

    if sample_start >= sample_end:
        raise ValueError(
            f"Invalid sample range: sample_start={sample_start}, sample_end={sample_end}, available length={n}"
        )

    y_true_plot = y_true[sample_start:sample_end]
    y_pred_plot = y_pred[sample_start:sample_end, :]
    x = np.arange(sample_start, sample_end)

    q50_idx = _quantile_index(quantiles, 0.50)
    q10_idx = _quantile_index(quantiles, 0.10)
    q90_idx = _quantile_index(quantiles, 0.90)
    q45_idx = _quantile_index(quantiles, 0.45)
    q55_idx = _quantile_index(quantiles, 0.55)
    q25_idx = _quantile_index(quantiles, 0.25)
    q75_idx = _quantile_index(quantiles, 0.75)

    with plt.rc_context({"font.family": "Times New Roman", "font.size": 12}):
        fig, ax = plt.subplots(figsize=figsize)
        ax.tick_params(axis="both", direction="out", width=1.1)

        ax.fill_between(
            x,
            y_pred_plot[:, q10_idx],
            y_pred_plot[:, q90_idx],
            alpha=0.80,
            label="[10%, 90%] interval",
            color="#475065",
        )

        ax.fill_between(
            x,
            y_pred_plot[:, q25_idx],
            y_pred_plot[:, q75_idx],
            alpha=0.80,
            label="[25%, 75%] interval",
            color="#919BAD",
        )

        ax.fill_between(
            x,
            y_pred_plot[:, q45_idx],
            y_pred_plot[:, q55_idx],
            alpha=0.80,
            label="[45%, 55%] interval",
            color="#ECF2FF",
        )

        if plot_all_quantiles:
            for i, q in enumerate(quantiles):
                if i == q50_idx:
                    continue
                ax.plot(x, y_pred_plot[:, i], linewidth=0.8, label=f"q={q:.2f}")

        ax.plot(
            x,
            y_pred_plot[:, q50_idx],
            linewidth=1.1,
            label="Predicted median",
            color="#E6E6E6",
        )

        ax.plot(
            x,
            y_true_plot,
            linewidth=1.1,
            linestyle="--",
            label="True price",
            color="black",
        )

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=5,
            frameon=False,
            fontsize=12,
            handlelength=1.6,
            columnspacing=1.2,
        )

        for sp in ["left", "right", "top", "bottom"]:
            ax.spines[sp].set_visible(False)

        fig.tight_layout()
        _save_figure(fig, save_path, dpi)

        if show:
            plt.show()
        if close:
            plt.close(fig)

    return fig, ax, y_true_plot, y_pred_plot


def plot_prediction_vs_true(
    y_test,
    y_pred_scaled,
    quantiles,
    y_scaler,
    sample_start=0,
    sample_end=300,
    horizon_idx=0,
    figsize=(5.52, 1.9),
    plot_all_quantiles=False,
    save_path=None,
    dpi=200,
    show=True,
    close=False,
):
    """
    Descale quantile predictions and true values, then plot prediction vs true price.

    Supports y_pred_scaled shapes:
    - (N, Q)
    - (Q, N)
    - (N, H, Q)
    - (N, Q, H)
    - (Q, N, H)

    Supports y_test shapes:
    - (N,)
    - (N, 1)
    - (N, H)
    """
    y_true, y_pred = prepare_prediction_arrays(
        y_test=y_test,
        y_pred_scaled=y_pred_scaled,
        quantiles=quantiles,
        y_scaler=y_scaler,
        horizon_idx=horizon_idx,
    )

    return _plot_prediction_arrays(
        y_true=y_true,
        y_pred=y_pred,
        quantiles=quantiles,
        sample_start=sample_start,
        sample_end=sample_end,
        figsize=figsize,
        plot_all_quantiles=plot_all_quantiles,
        save_path=save_path,
        dpi=dpi,
        show=show,
        close=close,
    )


def save_inference_figures(
    y_test,
    y_pred_scaled,
    quantiles,
    y_scaler,
    output_dir="Figure/Inference",
    window_size=336,
    sample_start=0,
    sample_end=None,
    step=1,
    horizon_idx=0,
    figsize=(12, 2.3),
    plot_all_quantiles=False,
    prefix="inference",
    max_frames=None,
    clear_existing=True,
    dpi=200,
):
    """
    Save rolling fixed-window prediction-vs-true figures for the test set.

    Each frame has window_end - window_start == window_size. sample_start and
    sample_end restrict the testing-index range used for visualization. If
    max_frames is set, fixed windows are sampled evenly inside that range.
    Otherwise, windows are shifted by step.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_pred = prepare_prediction_arrays(
        y_test=y_test,
        y_pred_scaled=y_pred_scaled,
        quantiles=quantiles,
        y_scaler=y_scaler,
        horizon_idx=horizon_idx,
    )

    n = len(y_true)
    if n == 0:
        raise ValueError("No test samples available to plot.")

    sample_start = max(0, int(sample_start))
    sample_end = n if sample_end is None else min(int(sample_end), n)

    if sample_start >= sample_end:
        raise ValueError(
            f"Invalid sample range: sample_start={sample_start}, sample_end={sample_end}, available length={n}"
        )

    if window_size is None:
        window_size = sample_end - sample_start

    window_size = max(1, int(window_size))
    step = max(1, int(step))

    available = sample_end - sample_start
    if window_size > available:
        raise ValueError(
            f"window_size={window_size} exceeds selected sample length={available}"
        )

    last_start = sample_end - window_size
    total_windows = last_start - sample_start + 1

    if max_frames is not None:
        max_frames = max(1, int(max_frames))
        frame_count = min(max_frames, total_windows)
        frame_starts = np.linspace(sample_start, last_start, frame_count)
        frame_starts = np.rint(frame_starts).astype(int).tolist()
        frame_starts = sorted(set(frame_starts))
    else:
        frame_starts = list(range(sample_start, last_start + 1, step))
        if frame_starts[-1] != last_start:
            frame_starts.append(last_start)

    if clear_existing:
        for old_path in output_dir.glob(f"{prefix}_*.png"):
            old_path.unlink()

    paths = []
    for frame_start in frame_starts:
        frame_end = frame_start + window_size
        save_path = output_dir / f"{prefix}_{frame_start:06d}_{frame_end:06d}.png"

        _plot_prediction_arrays(
            y_true=y_true,
            y_pred=y_pred,
            quantiles=quantiles,
            sample_start=frame_start,
            sample_end=frame_end,
            figsize=figsize,
            plot_all_quantiles=plot_all_quantiles,
            save_path=save_path,
            dpi=dpi,
            show=False,
            close=True,
        )
        paths.append(save_path)

    return paths


def _natural_sort_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", Path(path).name)
    ]


def create_gif_from_figures(
    figures,
    output_path="Figure/Inference/inference.gif",
    pattern="*.png",
    duration_ms=80,
    target_duration_s=None,
    loop=0,
):
    """
    Build a GIF from inference figures.

    Args:
        figures: either an iterable of image paths or a directory containing images.
        output_path: GIF path to write.
        pattern: glob pattern used when figures is a directory.
        duration_ms: frame duration in milliseconds.
        target_duration_s: if set, overrides duration_ms so the GIF lasts
            approximately this many seconds.
        loop: GIF loop count; 0 means loop forever.
    """
    if isinstance(figures, (str, Path)) and Path(figures).is_dir():
        paths = sorted(Path(figures).glob(pattern), key=_natural_sort_key)
    else:
        paths = [Path(path) for path in figures]
        paths = sorted(paths, key=_natural_sort_key)

    if not paths:
        raise ValueError("No figures found for GIF creation.")

    if target_duration_s is not None:
        duration_ms = max(20, int(round(float(target_duration_s) * 1000 / len(paths))))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import imageio.v2 as imageio

        with imageio.get_writer(output_path, mode="I", duration=duration_ms / 1000.0, loop=loop) as writer:
            for path in paths:
                writer.append_data(imageio.imread(path))
    except ImportError:
        from PIL import Image

        frames = [Image.open(path).convert("RGB") for path in paths]
        try:
            frames[0].save(
                output_path,
                save_all=True,
                append_images=frames[1:],
                duration=duration_ms,
                loop=loop,
            )
        finally:
            for frame in frames:
                frame.close()

    return output_path


def plot_train_val_loss(history, y_min=0.265, y_max=0.4, save_path=None):
    """
    Plot training/validation loss curves from a Keras History object.

    Args:
        history: keras.callbacks.History returned by model.fit(...)
        y_min, y_max: y-axis limits
        save_path: if not None, saves the figure to this path
    Returns:
        loss_df: DataFrame with epoch, train_loss, val_loss
    """
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [None] * len(loss))

    loss_df = pd.DataFrame({
        "epoch": range(1, len(loss) + 1),
        "train_loss": loss,
        "val_loss": val_loss,
    })

    plt.figure()
    plt.plot(loss_df["epoch"], loss_df["train_loss"], label="train_loss")
    plt.plot(loss_df["epoch"], loss_df["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.ylim(y_min, y_max)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200)

    plt.show()
    return loss_df
