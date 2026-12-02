"""
Hospital bed occupancy forecasting research prototype (Enhanced).
IMPORTANT: Included CSV is synthetic simulation data, not clinical observations.

Enhancements over initial prototype:
- Fixes off-by-one lag bug so origin-day (lag 0) occupancy, admissions, and
  discharges are included alongside lags and origin-aligned rolling windows
  (matching the Persistence baseline information set with zero future leakage).
- Adds net-flow (admissions - discharges) and turnover features, plus cyclical
  sin/cos calendar encodings required for Linear and SVM models.
- Adds scaled Linear baselines (Ridge, ElasticNet, HuberRegressor) and SVM
  models (LinearSVR, RBF SVR) with hyperparameter selection on the 15%
  chronological validation split (previously unused).
- Adds a residual/delta-target HistGradientBoosting model (predicting
  B(t+h) - B(t)) for level-shift extrapolation, and a 90th-percentile
  quantile HistGradientBoosting model to address the 0.000 peak-recall failure.
- Adds bias, MAPE, R2, peak precision/F1, optional burn-in trimming, and
  optional rolling-origin expanding-window evaluation.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR


def load_daily(path, burnin_days=0):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    required = {"date", "admissions", "discharges", "occupancy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")
    if not df["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Daily series has gaps; resolve before modeling.")
    if burnin_days > 0:
        if burnin_days >= len(df):
            raise ValueError("burnin_days must be smaller than dataset length.")
        df = df.iloc[burnin_days:].reset_index(drop=True)
    return df


def _add_cyclical_calendar(f, dt_series, prefix):
    dow = dt_series.dt.dayofweek
    month = dt_series.dt.month
    doy = dt_series.dt.dayofyear
    f[f"{prefix}_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    f[f"{prefix}_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    f[f"{prefix}_month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
    f[f"{prefix}_month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0)
    f[f"{prefix}_doy_sin"] = np.sin(2.0 * np.pi * (doy - 1) / 365.25)
    f[f"{prefix}_doy_cos"] = np.cos(2.0 * np.pi * (doy - 1) / 365.25)


def make_supervised(df, horizon, event_features=True):
    """Build strictly leakage-free supervised features at forecast origin t.

    At origin t, all quantities up to and including day t (lag 0) are observed
    before predicting midnight occupancy at t + horizon.
    """
    d = df.copy().reset_index(drop=True)
    f = {}

    # Occupancy history available at origin t (lag 0 = today's origin census)
    for lag in [0, 1, 2, 3, 7, 14, 21, 28]:
        f[f"occupancy_lag{lag}"] = d["occupancy"].shift(lag)
    for w in [7, 14, 28]:
        f[f"occupancy_rollmean{w}"] = d["occupancy"].rolling(w).mean()
        f[f"occupancy_rollstd{w}"] = d["occupancy"].rolling(w).std()
    f["occupancy_diff1"] = d["occupancy"] - d["occupancy"].shift(1)
    f["occupancy_diff7"] = d["occupancy"] - d["occupancy"].shift(7)

    if event_features:
        d_net = d["admissions"] - d["discharges"]
        d_turn = d["admissions"] + d["discharges"]
        for col in ["admissions", "discharges"]:
            for lag in [0, 1, 2, 3, 7, 14]:
                f[f"{col}_lag{lag}"] = d[col].shift(lag)
            for w in [7, 14]:
                f[f"{col}_rollmean{w}"] = d[col].rolling(w).mean()
        for lag in [0, 1, 2, 7]:
            f[f"net_flow_lag{lag}"] = d_net.shift(lag)
        for w in [7, 14]:
            f[f"net_flow_rollmean{w}"] = d_net.rolling(w).mean()
            f[f"turnover_rollmean{w}"] = d_turn.rolling(w).mean()

    _add_cyclical_calendar(f, d["date"], "origin")
    target_date = d["date"].shift(-horizon)
    _add_cyclical_calendar(f, target_date, "target")

    out = pd.DataFrame(f)
    out["target"] = d["occupancy"].shift(-horizon)
    out["origin_occupancy"] = d["occupancy"]
    out["origin_date"] = d["date"]
    out["target_date"] = target_date
    return out.dropna().reset_index(drop=True)


def evaluate(y, pred, peak_threshold):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    peak = y >= peak_threshold
    pred_peak = pred >= peak_threshold
    tp = int(np.sum(peak & pred_peak))
    n_actual_peak = int(np.sum(peak))
    n_pred_peak = int(np.sum(pred_peak))
    recall = (tp / n_actual_peak) if n_actual_peak > 0 else np.nan
    precision = (tp / n_pred_peak) if n_pred_peak > 0 else (0.0 if n_actual_peak > 0 else np.nan)
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0)
        else 0.0
    )
    nonzero = np.abs(y) > 0
    mape = float(np.mean(np.abs(err[nonzero] / y[nonzero])) * 100.0) if np.any(nonzero) else np.nan
    return {
        "MAE_beds": float(mean_absolute_error(y, pred)),
        "RMSE_beds": float(mean_squared_error(y, pred) ** 0.5),
        "WAPE_percent": float(np.abs(err).sum() / np.abs(y).sum() * 100.0),
        "MAPE_percent": mape,
        "Bias_beds": float(np.mean(err)),
        "R2": float(r2_score(y, pred)) if len(y) > 1 else np.nan,
        "peak_recall_at_train_p90": recall,
        "peak_precision_at_train_p90": precision,
        "peak_f1_at_train_p90": f1,
        "n_actual_peaks": n_actual_peak,
        "n_pred_peaks": n_pred_peak,
    }


def _candidate_specs():
    """Return model families and small validation grids (no test-set tuning)."""
    return {
        "Ridge": [
            make_pipeline(StandardScaler(), Ridge(alpha=a))
            for a in [0.1, 1.0, 10.0, 50.0, 100.0, 300.0]
        ],
        "ElasticNet": [
            make_pipeline(StandardScaler(), ElasticNet(alpha=a, l1_ratio=r, max_iter=5000, random_state=42))
            for a in [0.05, 0.2, 1.0]
            for r in [0.2, 0.5, 0.8]
        ],
        "HuberLinear": [
            make_pipeline(StandardScaler(), HuberRegressor(alpha=a, max_iter=5000))
            for a in [0.1, 1.0, 10.0, 50.0]
        ],
        "LinearSVR": [
            make_pipeline(StandardScaler(), LinearSVR(C=c, epsilon=eps, max_iter=10000, random_state=42))
            for c in [0.5, 2.0, 10.0]
            for eps in [0.5, 2.0]
        ],
        "SVR_RBF": [
            make_pipeline(StandardScaler(), SVR(kernel="rbf", C=c, epsilon=eps, gamma="scale"))
            for c in [10.0, 50.0, 150.0]
            for eps in [0.5, 2.0]
        ],
        "RandomForest": [
            RandomForestRegressor(
                n_estimators=250, max_depth=d, min_samples_leaf=3, random_state=42, n_jobs=-1
            )
            for d in [8, 12]
        ],
        "HistGradientBoosting": [
            HistGradientBoostingRegressor(
                max_iter=200, learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=1.0, random_state=42
            )
            for lr in [0.03, 0.06]
            for leaves in [15, 31]
        ],
    }


def _select_and_fit(candidates, Xtr, ytr, Xva, yva, Xtrva, ytrva, delta_origin=None):
    """Select best hyperparameters on validation set, then refit on train+val."""
    best_model = None
    best_mae = np.inf
    ytr_fit = (ytr - delta_origin["tr"]) if delta_origin is not None else ytr
    ytrva_fit = (ytrva - delta_origin["trva"]) if delta_origin is not None else ytrva

    for est in candidates:
        m = clone(est)
        m.fit(Xtr, ytr_fit)
        pred_va = m.predict(Xva)
        if delta_origin is not None:
            pred_va = pred_va + delta_origin["va"]
        mae = mean_absolute_error(yva, pred_va)
        if mae < best_mae:
            best_mae = mae
            best_model = est

    final_model = clone(best_model)
    final_model.fit(Xtrva, ytrva_fit)
    return final_model


def _evaluate_split(s, tr_end, va_end, horizon, feature_set, fold_name="holdout"):
    meta_cols = {"target", "origin_occupancy", "origin_date", "target_date"}
    cols = [c for c in s.columns if c not in meta_cols]

    Xtr, ytr = s.loc[: tr_end - 1, cols], s.loc[: tr_end - 1, "target"]
    Xva, yva = s.loc[tr_end : va_end - 1, cols], s.loc[tr_end : va_end - 1, "target"]
    Xtrva, ytrva = s.loc[: va_end - 1, cols], s.loc[: va_end - 1, "target"]
    Xte, yte = s.loc[va_end:, cols], s.loc[va_end:, "target"]

    orig_tr = s.loc[: tr_end - 1, "origin_occupancy"].to_numpy()
    orig_va = s.loc[tr_end : va_end - 1, "origin_occupancy"].to_numpy()
    orig_trva = s.loc[: va_end - 1, "origin_occupancy"].to_numpy()
    orig_te = s.loc[va_end:, "origin_occupancy"].to_numpy()

    # Peak threshold computed strictly before the test window (no test leakage)
    thr = float(ytrva.quantile(0.90))

    rows = []
    pred_rows = []

    def record(model_name, preds):
        rows.append(
            {
                "fold": fold_name,
                "horizon_days": horizon,
                "feature_set": feature_set,
                "model": model_name,
                **evaluate(yte, preds, thr),
                "train_p90_threshold": thr,
                "n_train_val": len(ytrva),
                "n_test": len(yte),
            }
        )
        for dt, a, b in zip(s.loc[va_end:, "target_date"], yte, preds):
            pred_rows.append(
                {
                    "fold": fold_name,
                    "horizon_days": horizon,
                    "feature_set": feature_set,
                    "model": model_name,
                    "target_date": dt,
                    "actual": float(a),
                    "prediction": float(b),
                }
            )

    # 1. Persistence baseline
    record("Persistence", orig_te)

    # 2. Point models tuned on chronological validation slice, refit on train+val
    for name, cands in _candidate_specs().items():
        m = _select_and_fit(cands, Xtr, ytr, Xva, yva, Xtrva, ytrva)
        record(name, m.predict(Xte))

    # 3. Delta-target HistGradientBoosting: predicts B(t+h) - B(t) to aid extrapolation
    delta_cands = [
        HistGradientBoostingRegressor(
            max_iter=200, learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=1.0, random_state=42
        )
        for lr in [0.03, 0.06]
        for leaves in [15, 31]
    ]
    m_delta = _select_and_fit(
        delta_cands,
        Xtr,
        ytr,
        Xva,
        yva,
        Xtrva,
        ytrva,
        delta_origin={"tr": orig_tr, "va": orig_va, "trva": orig_trva},
    )
    record("HistGradientBoosting_Delta", orig_te + m_delta.predict(Xte))

    # 4. Upper-quantile (90th percentile) model for peak-occupancy early warning
    m_q90 = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.90,
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42,
    )
    m_q90.fit(Xtrva, ytrva)
    record("HistGradientBoosting_Q90", m_q90.predict(Xte))

    return rows, pred_rows


def run(path, output_dir, burnin_days=0, cv_folds=0):
    df = load_daily(path, burnin_days=burnin_days)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pred_rows = []

    for h in [1, 3, 7]:
        for variant, use_events in [("occupancy_only", False), ("event_augmented", True)]:
            s = make_supervised(df, h, use_events)
            n = len(s)
            tr = int(0.70 * n)
            va = int(0.85 * n)
            r, pr = _evaluate_split(s, tr, va, h, variant, fold_name="holdout_70_15_15")
            rows.extend(r)
            pred_rows.extend(pr)

            if cv_folds > 1:
                # Expanding-window rolling-origin folds over the final 45% of data
                start_eval = int(0.55 * n)
                edges = np.linspace(start_eval, n, cv_folds + 1, dtype=int)
                for k in range(cv_folds):
                    te_start, te_end = int(edges[k]), int(edges[k + 1])
                    if te_end - te_start < 15 or te_start < 60:
                        continue
                    tr_end = int(0.82 * te_start)
                    s_fold = s.iloc[:te_end].reset_index(drop=True)
                    rf, _ = _evaluate_split(
                        s_fold, tr_end, te_start, h, variant, fold_name=f"rolling_fold_{k + 1}"
                    )
                    rows.extend(rf)

    res_df = pd.DataFrame(rows)
    pred_df = pd.DataFrame(pred_rows)
    res_df.to_csv(output_dir / "model_comparison_enhanced.csv", index=False)
    pred_df.to_csv(output_dir / "test_predictions_enhanced.csv", index=False)
    return res_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic_daily_occupancy.csv")
    ap.add_argument("--output", default="results")
    ap.add_argument("--burnin-days", type=int, default=0, help="Initial ramp-up days to trim (e.g., 30)")
    ap.add_argument("--cv-folds", type=int, default=0, help="Optional expanding-window rolling folds (e.g., 4)")
    args = ap.parse_args()
    summary = run(args.data, args.output, burnin_days=args.burnin_days, cv_folds=args.cv_folds)
    holdout = summary[summary["fold"] == "holdout_70_15_15"]
    cols = [
        "horizon_days",
        "feature_set",
        "model",
        "MAE_beds",
        "RMSE_beds",
        "WAPE_percent",
        "Bias_beds",
        "R2",
        "peak_recall_at_train_p90",
        "peak_precision_at_train_p90",
    ]
    print(holdout[cols].to_string(index=False))
