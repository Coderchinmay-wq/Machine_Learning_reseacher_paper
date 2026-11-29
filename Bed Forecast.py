#!/usr/bin/env python
"""
Hospital bed occupancy forecasting from admission / discharge events.

Pipeline: load events -> validate -> reconstruct midnight census -> EDA ->
baselines, SARIMA, ETS, survival "flow" model, Ridge, GBM -> rolling-origin
evaluation -> ablations -> conformal uncertainty -> peak-capacity tests.

Usage:
  python bed_forecast.py --data synthetic
  python bed_forecast.py --data csv --events my_events.csv --admit-col admit_time --disch-col disch_time
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

warnings.filterwarnings("ignore")
HORIZONS = [1, 3, 7, 14]
DAY = pd.Timedelta("1D")


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def make_synthetic(seed=0, years=4, start="2019-01-01", burn=60):
    """Synthetic event log with weekly/annual seasonality, trend, surges,
    mixture LOS and weekend-discharge suppression."""
    rng = np.random.default_rng(seed)
    n = int(365 * years) + burn
    t = np.arange(n) - burn
    d0 = pd.Timestamp(start) - burn * DAY
    dates = pd.date_range(d0, periods=n)
    dow, doy = dates.dayofweek.values, dates.dayofyear.values
    lam = 55 * (1 + 0.12 * np.sin(2 * np.pi * (doy - 30) / 365.25)) * (1 + 0.00012 * t)
    lam *= np.where(dow >= 5, 0.75, 1.0)
    surge = np.zeros(n)
    for c in (0.30, 0.62, 0.88):
        c = int(n * c); w = rng.integers(12, 25)
        surge += 0.30 * np.exp(-0.5 * ((np.arange(n) - c) / w) ** 2)
    lam *= 1 + surge
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.6 * noise[i - 1] + rng.normal(0, 0.05)
    lam *= np.exp(noise)
    counts = rng.poisson(lam)
    admit_day = np.repeat(np.arange(n), counts)
    admit_f = admit_day + rng.beta(2.0, 2.0, size=len(admit_day))      # fractional day
    long_stay = rng.random(len(admit_f)) < 0.30
    los = np.where(long_stay, rng.lognormal(1.9, 0.7, len(admit_f)), rng.lognormal(0.9, 0.8, len(admit_f)))
    disch_f = admit_f + los
    dday = np.floor(disch_f).astype(int)
    ddow = (dday + dow[0]) % 7
    shift = np.where((ddow == 5) & (rng.random(len(dday)) < 0.6), 2, 0) + \
            np.where((ddow == 6) & (rng.random(len(dday)) < 0.6), 1, 0)
    dday = dday + shift
    frac = np.clip(rng.normal(0.6, 0.1, len(dday)), 0.3, 0.95)
    disch_f = np.maximum(dday + frac, admit_f + 0.05)
    ev = pd.DataFrame({"admit": d0 + pd.to_timedelta(admit_f, unit="D"),
                       "disch": d0 + pd.to_timedelta(disch_f, unit="D")})
    end = d0 + n * DAY
    ev.loc[ev.disch >= end, "disch"] = pd.NaT                         # right-censor
    return ev, pd.Timestamp(start), end - DAY


def load_events(args):
    if args.data == "synthetic":
        return make_synthetic(args.seed)
    ev = pd.read_csv(args.events, usecols=[args.admit_col, args.disch_col])
    ev.columns = ["admit", "disch"]
    ev["admit"] = pd.to_datetime(ev["admit"]); ev["disch"] = pd.to_datetime(ev["disch"])
    start = ev.admit.min().normalize() + args.warmup_days * DAY
    end = ev.disch.max().normalize()
    return ev, start, end


def validate_events(ev, log):
    rep = {"n_raw": int(len(ev))}
    rep["missing_admit"] = int(ev.admit.isna().sum())
    rep["missing_disch(still in-house/censored)"] = int(ev.disch.isna().sum())
    rep["discharge_before_admit"] = int((ev.disch < ev.admit).sum())
    rep["zero_los"] = int((ev.disch == ev.admit).sum())
    rep["exact_duplicates"] = int(ev.duplicated().sum())
    ev = ev.dropna(subset=["admit"])
    ev = ev[~(ev.disch < ev.admit)].drop_duplicates().sort_values("admit").reset_index(drop=True)
    rep["n_clean"] = int(len(ev))
    los = (ev.disch - ev.admit).dt.total_seconds() / 86400
    rep["los_mean_days"] = round(float(los.mean()), 3)
    rep["los_median_days"] = round(float(los.median()), 3)
    rep["los_p95_days"] = round(float(los.quantile(0.95)), 3)
    log["validation"] = rep
    return ev


def reconstruct(ev, start, end, log):
    """Midnight census + daily flows. Flow identity: occ[i] = occ[i-1] + adm[i] - dis[i]
    where adm[i]/dis[i] count events in (T_{i-1}, T_i]."""
    T = pd.date_range(start, end, freq="D")
    a = np.sort(ev.admit.values)
    d = np.sort(ev.disch.dropna().values)
    Tv = T.values
    cum_a = np.searchsorted(a, Tv, side="right")
    cum_d = np.searchsorted(d, Tv, side="right")
    occ = cum_a - cum_d
    daily = pd.DataFrame({"occ": occ.astype(float)}, index=T)
    daily["adm"] = np.r_[np.nan, np.diff(cum_a)]
    daily["dis"] = np.r_[np.nan, np.diff(cum_d)]
    chk = (daily.occ.diff() - (daily.adm - daily.dis)).abs().max()
    log["validation"]["flow_identity_max_violation"] = float(chk)
    log["validation"]["min_occupancy"] = float(daily.occ.min())
    assert chk < 1e-9 and daily.occ.min() >= 0, "event logic failed"
    # independent brute-force check on random days
    rng = np.random.default_rng(0)
    bad = 0
    for i in rng.choice(len(T), 25, replace=False):
        bf = ((ev.admit <= T[i]) & ((ev.disch > T[i]) | ev.disch.isna())).sum()
        bad += int(bf != occ[i])
    log["validation"]["bruteforce_census_mismatches_of_25"] = bad
    assert bad == 0
    return daily.iloc[1:]


# ----------------------------------------------------------------------------
# 2. Survival / flow model
# ----------------------------------------------------------------------------
def km_survival(ev, T0, train_end_f, grid):
    a = (ev.admit - T0).dt.total_seconds().values / 86400
    d = (ev.disch - T0).dt.total_seconds().values / 86400
    m = a < train_end_f
    a, d = a[m], d[m]
    known = np.isfinite(d) & (d <= train_end_f)
    dur = np.where(known, d - a, train_end_f - a)
    o = np.argsort(dur); dur, e = dur[o], known[o].astype(float)
    at_risk = len(dur) - np.arange(len(dur))
    surv = np.cumprod(1 - e / at_risk)
    return np.interp(grid, dur, surv, left=1.0)


def flow_forecasts(daily, ev, T0, S, grid, horizons):
    """E[occ(t+h)] = sum over current inpatients S(age+h)/S(age)
                    + sum_k lambda_{t+k} * S(h-k+0.5)."""
    N = len(daily)
    a = ((ev.admit - T0).dt.total_seconds() / 86400).values
    d = ((ev.disch - T0).dt.total_seconds() / 86400).fillna(np.inf).values
    Sf = lambda x: np.interp(x, grid, S)
    # expected arrivals by arrival-weekday (arrivals counted in adm[i] occurred on date i-1)
    arr_dow = (daily.index.dayofweek.values - 1) % 7
    lam = np.zeros((N, 7))
    for g in range(7):
        s = daily.adm.where(arr_dow == g)
        vals = s.dropna()
        rm = vals.rolling(6, min_periods=3).mean().reindex(daily.index).ffill()
        lam[:, g] = rm.values
    out = {h: np.full(N, np.nan) for h in horizons}
    for i in range(N):
        t = float(i)
        m = (a <= t) & (d > t)
        age = t - a[m]
        S0 = np.maximum(Sf(age), 1e-6)
        for h in horizons:
            cur = np.minimum(Sf(age + h) / S0, 1.0).sum()
            fut = 0.0
            for k in range(1, h + 1):
                fut += lam[i, (daily.index[i].dayofweek - 1 + k) % 7] * Sf(h - k + 0.5)
            out[h][i] = cur + fut
    return {h: pd.Series(v, index=daily.index) for h, v in out.items()}


# ----------------------------------------------------------------------------
# 3. Features and ML models
# ----------------------------------------------------------------------------
def feature_frame(daily, flow_h, h):
    occ, adm, dis = daily.occ, daily.adm, daily.dis
    F, G = {}, {}
    def add(n, s, g): F[n] = s; G[n] = g
    add("occ0", occ, "occ")
    for l in (1, 2, 3, 6, 7, 13, 14): add(f"occ_d{l}", occ - occ.shift(l), "occ")
    for l in range(7): add(f"adm_l{l}", adm.shift(l), "adm")
    add("adm_m7", adm.rolling(7).mean(), "adm"); add("adm_m28", adm.rolling(28).mean(), "adm")
    for l in range(7): add(f"dis_l{l}", dis.shift(l), "dis")
    add("dis_m7", dis.rolling(7).mean(), "dis"); add("dis_m28", dis.rolling(28).mean(), "dis")
    tgt = daily.index + h * DAY
    for k in range(7): add(f"tdow{k}", pd.Series((tgt.dayofweek == k).astype(float), index=daily.index), "cal")
    add("tsin", pd.Series(np.sin(2 * np.pi * tgt.dayofyear / 365.25), index=daily.index), "cal")
    add("tcos", pd.Series(np.cos(2 * np.pi * tgt.dayofyear / 365.25), index=daily.index), "cal")
    add("flow", flow_h, "flow"); add("flow_minus_occ", flow_h - occ, "flow")
    return pd.DataFrame(F), G


def make_model(kind, seed):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=seed)


def run_ml(daily, flows, h, kind, first_origin, drop_groups=(), refit=30, seed=0, min_row=28):
    X, G = feature_frame(daily, flows[h], h)
    cols = [c for c in X.columns if G[c] not in drop_groups]
    X = X[cols]
    y = daily.occ.shift(-h) - daily.occ
    N = len(daily); pred = pd.Series(np.nan, index=daily.index)
    for s in range(first_origin, N - h, refit):
        e = min(s + refit, N - h)
        tr = np.arange(min_row, s - h + 1)
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        ok = Xtr.notna().all(axis=1) & ytr.notna()
        m = make_model(kind, seed).fit(Xtr[ok].values, ytr[ok].values)
        pred.iloc[s:e] = daily.occ.iloc[s:e].values + m.predict(X.iloc[s:e].values)
    return pred


# ----------------------------------------------------------------------------
# 4. Baselines / statistical models
# ----------------------------------------------------------------------------
def naive_preds(daily, h, first_origin):
    p = daily.occ.copy(); p.iloc[:first_origin] = np.nan
    return p

def snaive_preds(daily, h, first_origin):
    m = int(np.ceil(h / 7)); p = daily.occ.shift(7 * m - h)       # value at t+h-7m, known at t
    p.iloc[:first_origin] = np.nan
    return p

def run_statistical(daily, kind, first_origin, refit=60, maxh=14):
    y = daily.occ.values; N = len(y)
    out = {h: pd.Series(np.nan, index=daily.index) for h in HORIZONS}
    base = None
    for i in range(first_origin, N - 1):
        if base is None or (i - first_origin) % refit == 0:
            if kind == "sarima":
                mod = SARIMAX(y[:i + 1], order=(2, 1, 1), seasonal_order=(1, 0, 1, 7),
                              enforce_stationarity=False, enforce_invertibility=False)
            else:
                mod = ETSModel(y[:i + 1], error="add", trend="add", damped_trend=True,
                               seasonal="add", seasonal_periods=7)
            base = mod.fit(disp=False, maxiter=200)
        if kind == "sarima":
            res = base.apply(y[:i + 1])
        else:   # ETS: keep fitted parameters, re-filter on the data available at origin i
            res = ETSModel(y[:i + 1], error="add", trend="add", damped_trend=True,
                           seasonal="add", seasonal_periods=7).smooth(base.params)
        fc = np.asarray(res.forecast(maxh))
        for h in HORIZONS:
            if i < N - h: out[h].iloc[i] = fc[h - 1]
    return out


# ----------------------------------------------------------------------------
# 5. Evaluation: accuracy, DM test, conformal uncertainty, peak capacity
# ----------------------------------------------------------------------------
def dm_test(e1, e2, h):
    d = np.abs(e1) - np.abs(e2); n = len(d); dbar = d.mean(); dc = d - dbar
    g = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    var = (g[0] + 2 * sum(g[1:])) / n
    if var <= 0: return np.nan, np.nan
    s = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * (1 - stats.t.cdf(abs(s), n - 1))


def conformal(actual, pred, h, test_idx, W=120, alphas=(0.2, 0.05)):
    """Rolling split-conformal on signed residuals available at origin time."""
    err = (actual - pred).values; n = len(err)
    rows = {a: [] for a in alphas}; lo_hi = {}
    resid_sets = {}
    for i in test_idx:
        lo = max(0, i - h - W + 1); hi = i - h + 1
        r = err[lo:hi]; r = r[np.isfinite(r)]
        resid_sets[i] = r
    return resid_sets


def interval_metrics(actual, pred, resid_sets, test_idx, alphas=(0.2, 0.05)):
    res = {}
    for a in alphas:
        cover, width, score = [], [], []
        for i in test_idx:
            r = resid_sets[i]
            lo = pred.iloc[i] + np.quantile(r, a / 2); hi = pred.iloc[i] + np.quantile(r, 1 - a / 2)
            y = actual.iloc[i]
            cover.append(lo <= y <= hi); width.append(hi - lo)
            score.append((hi - lo) + (2 / a) * max(lo - y, 0) + (2 / a) * max(y - hi, 0))
        res[a] = (np.mean(cover), np.mean(width), np.mean(score))
    return res


def peak_metrics(actual, pred, resid_sets, test_idx, C):
    yt = np.array([actual.iloc[i] > C for i in test_idx]).astype(int)
    p = np.array([np.mean(pred.iloc[i] + resid_sets[i] > C) for i in test_idx])
    out = {"prevalence": yt.mean()}
    if 0 < yt.sum() < len(yt):
        out["AUROC"] = roc_auc_score(yt, p); out["AP"] = average_precision_score(yt, p)
        for tau in (0.5, 0.3):
            al = p >= tau; tp = (al & (yt == 1)).sum()
            out[f"prec@{tau}"] = tp / al.sum() if al.sum() else np.nan
            out[f"rec@{tau}"] = tp / yt.sum()
    pk = actual.iloc[test_idx].values > C
    err = (pred.iloc[test_idx].values - actual.iloc[test_idx].values)
    out["MAE_peak_days"] = np.abs(err[pk]).mean() if pk.any() else np.nan
    out["bias_peak_days"] = err[pk].mean() if pk.any() else np.nan
    return out, yt, p


# ----------------------------------------------------------------------------
# 6. Figures
# ----------------------------------------------------------------------------
def eda_figures(daily, ev, outdir):
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(daily.occ, lw=.8); ax[0].set_ylabel("Occupied beds (midnight)")
    ax[1].plot(daily.adm, lw=.5, c="tab:green"); ax[1].set_ylabel("Admissions/day")
    ax[2].plot(daily.dis, lw=.5, c="tab:red"); ax[2].set_ylabel("Discharges/day")
    plt.tight_layout(); plt.savefig(f"{outdir}/fig1_series.png", dpi=150); plt.close()
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    dd = daily.copy(); dd["dow"] = dd.index.dayofweek; dd["m"] = dd.index.month
    dd.groupby("dow")[["adm", "dis"]].mean().plot.bar(ax=ax[0, 0], title="Mean flow by weekday")
    dd.groupby("m")["occ"].mean().plot.bar(ax=ax[0, 1], title="Mean occupancy by month")
    los = ((ev.disch - ev.admit).dt.total_seconds() / 86400).dropna()
    ax[1, 0].hist(los.clip(upper=40), bins=60); ax[1, 0].set_title("Length of stay (days, clipped 40)")
    ax[1, 1].hist(ev.disch.dropna().dt.hour, bins=24); ax[1, 1].set_title("Discharge hour of day")
    plt.tight_layout(); plt.savefig(f"{outdir}/fig2_eda.png", dpi=150); plt.close()
    from pandas.plotting import autocorrelation_plot
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ac = [daily.occ.autocorr(l) for l in range(1, 61)]
    ax.bar(range(1, 61), ac); ax.set_title("ACF of occupancy"); ax.set_xlabel("lag (days)")
    plt.tight_layout(); plt.savefig(f"{outdir}/fig3_acf.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------
def md(df, floatfmt=2):
    df = df.copy()
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, r in df.iterrows():
        vals = [f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic", choices=["synthetic", "csv"])
    ap.add_argument("--events"); ap.add_argument("--admit-col", default="admit_time")
    ap.add_argument("--disch-col", default="disch_time"); ap.add_argument("--warmup-days", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--test-days", type=int, default=365)
    ap.add_argument("--cal-days", type=int, default=150); ap.add_argument("--capacity-quantile", type=float, default=0.90)
    ap.add_argument("--out", default="results"); ap.add_argument("--skip-stat", action="store_true")
    args = ap.parse_args()
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log = {"args": vars(args)}

    ev, start, end = load_events(args)
    ev = validate_events(ev, log)
    daily = reconstruct(ev, start, end, log)
    N = len(daily); test0 = N - args.test_days; cal0 = test0 - args.cal_days
    T0 = daily.index[0] - DAY                                   # so that daily.index[i] == T0 + (i+1) d
    T0 = daily.index[0]                                          # re-anchor: index i <-> time i days
    eda_figures(daily, ev, args.out)
    daily.describe().T.to_csv(f"{args.out}/eda_summary.csv")
    print(f"days={N}, test origins start idx {test0}, calibration starts {cal0}")

    # capacity from training period only
    C = float(daily.occ.iloc[:cal0].quantile(args.capacity_quantile))
    log["capacity_threshold"] = C

    # flow model (survival estimated on training data only)
    grid = np.arange(0, 200, 0.05)
    S = km_survival(ev, T0, float(cal0), grid)
    flows = flow_forecasts(daily, ev, T0, S, grid, HORIZONS)

    preds = {}   # model -> h -> Series of forecasts of occ[t+h] indexed by origin
    for h in HORIZONS:
        preds.setdefault("Naive", {})[h] = naive_preds(daily, h, cal0)
        preds.setdefault("SeasonalNaive", {})[h] = snaive_preds(daily, h, cal0)
        preds.setdefault("Flow(survival)", {})[h] = flows[h].where(np.arange(N) >= cal0)
        preds.setdefault("Ridge", {})[h] = run_ml(daily, flows, h, "ridge", cal0, seed=args.seed)
        preds.setdefault("GBM", {})[h] = run_ml(daily, flows, h, "gbm", cal0, seed=args.seed)
        print("ML done h =", h, flush=True)
    if not args.skip_stat:
        for kind, name in (("sarima", "SARIMA"), ("ets", "ETS")):
            r = run_statistical(daily, kind, cal0)
            preds[name] = r; print("done", name, flush=True)

    # ablations (GBM)
    abl = {"GBM (full)": (), "- admission features": ("adm",), "- discharge features": ("dis",),
           "- calendar features": ("cal",), "- flow/survival feature": ("flow",),
           "- adm & dis (occupancy+cal+flow only)": ("adm", "dis")}
    abl_preds = {}
    for name, drop in abl.items():
        for h in HORIZONS:
            abl_preds.setdefault(name, {})[h] = preds["GBM"][h] if not drop else \
                run_ml(daily, flows, h, "gbm", cal0, drop_groups=drop, seed=args.seed)
    abl_preds["- occupancy lags/diffs (keep occ0)"] = {h: run_ml(daily, flows, h, "gbm", cal0, drop_groups=("occ",), seed=args.seed) for h in HORIZONS}

    # evaluation
    rows, dm_rows, int_rows, pk_rows, abl_rows = [], [], [], [], []
    store = {}
    for h in HORIZONS:
        actual = daily.occ.shift(-h)
        test_idx = np.arange(test0, N - h)
        naive_mae = np.abs((daily.occ - daily.occ.shift(h)).iloc[:cal0]).mean()
        for m, d in preds.items():
            p = d[h]; e = (p - actual).iloc[test_idx].values
            rows.append(dict(model=m, h=h, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
                             MASE=np.mean(np.abs(e)) / naive_mae,
                             MAPE=100 * np.mean(np.abs(e) / actual.iloc[test_idx].values), bias=e.mean()))
            es = (preds["SeasonalNaive"][h] - actual).iloc[test_idx].values
            if m != "SeasonalNaive":
                s, pv = dm_test(e, es, h); dm_rows.append(dict(model=m, h=h, DM_vs_SNaive=s, p=pv))
            rs = conformal(actual, p, h, test_idx)
            im = interval_metrics(actual, p, rs, test_idx)
            for a, (cv, w, sc) in im.items():
                int_rows.append(dict(model=m, h=h, nominal=1 - a, coverage=cv, width=w, interval_score=sc))
            pm, yt, pr = peak_metrics(actual, p, rs, test_idx, C); pm.update(model=m, h=h); pk_rows.append(pm)
            store[(m, h)] = (p, rs, yt, pr)
        for name, d in abl_preds.items():
            e = (d[h] - actual).iloc[test_idx].values
            abl_rows.append(dict(variant=name, h=h, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2))))

    acc = pd.DataFrame(rows); dm = pd.DataFrame(dm_rows); itv = pd.DataFrame(int_rows)
    pk = pd.DataFrame(pk_rows); ab = pd.DataFrame(abl_rows)
    for n, d in (("accuracy", acc), ("dm_tests", dm), ("intervals", itv), ("peaks", pk), ("ablation", ab)):
        d.to_csv(f"{args.out}/{n}.csv", index=False)

    # tables.md
    with open(f"{args.out}/tables.md", "w") as f:
        f.write(f"Capacity threshold C = {C:.1f} beds (train {args.capacity_quantile:.0%} quantile)\n\n")
        f.write("### Validation\n" + json.dumps(log["validation"], indent=1) + "\n\n")
        f.write("### MAE by model and horizon\n" + md(acc.pivot(index="model", columns="h", values="MAE")) + "\n\n")
        f.write("### RMSE\n" + md(acc.pivot(index="model", columns="h", values="RMSE")) + "\n\n")
        f.write("### MASE\n" + md(acc.pivot(index="model", columns="h", values="MASE"), 3) + "\n\n")
        f.write("### Bias (pred - actual)\n" + md(acc.pivot(index="model", columns="h", values="bias")) + "\n\n")
        f.write("### DM p-values vs SeasonalNaive\n" + md(dm.pivot(index="model", columns="h", values="p"), 3) + "\n\n")
        f.write("### Ablation MAE (GBM)\n" + md(ab.pivot(index="variant", columns="h", values="MAE")) + "\n\n")
        f.write("### 80% interval coverage\n" + md(itv[itv.nominal.round(2) == 0.8].pivot(index="model", columns="h", values="coverage"), 3) + "\n\n")
        f.write("### 95% interval coverage\n" + md(itv[itv.nominal.round(2) == 0.95].pivot(index="model", columns="h", values="coverage"), 3) + "\n\n")
        f.write("### 80% interval width\n" + md(itv[itv.nominal.round(2) == 0.8].pivot(index="model", columns="h", values="width")) + "\n\n")
        f.write("### Peak-capacity (AUROC)\n" + md(pk.pivot(index="model", columns="h", values="AUROC"), 3) + "\n\n")
        f.write("### Peak-capacity (recall@0.3)\n" + md(pk.pivot(index="model", columns="h", values="rec@0.3"), 3) + "\n\n")
        f.write("### Peak-capacity (precision@0.3)\n" + md(pk.pivot(index="model", columns="h", values="prec@0.3"), 3) + "\n\n")
        f.write("### Peak-day bias (pred - actual)\n" + md(pk.pivot(index="model", columns="h", values="bias_peak_days")) + "\n\n")
        f.write("### Test prevalence of exceeding C\n" + md(pk[pk.model == "GBM"].set_index("h")[["prevalence"]], 3) + "\n")

    # figures
    best = "GBM"
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    for k, h in enumerate((1, 7)):
        actual = daily.occ.shift(-h); p, rs, _, _ = store[(best, h)]
        ti = np.arange(test0, N - h)
        lo = [p.iloc[i] + np.quantile(rs[i], .1) for i in ti]; hi = [p.iloc[i] + np.quantile(rs[i], .9) for i in ti]
        x = daily.index[ti] + h * DAY
        ax[k].plot(x, actual.iloc[ti], c="k", lw=1, label="actual"); ax[k].plot(x, p.iloc[ti], c="tab:blue", lw=1, label=f"{best} forecast")
        ax[k].fill_between(x, lo, hi, alpha=.25, label="80% conformal"); ax[k].axhline(C, c="r", ls="--", label="capacity C")
        ax[k].set_title(f"h = {h} day(s)"); ax[k].legend(ncol=4, fontsize=8)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig4_forecast.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4))
    for m in preds: plt.plot(HORIZONS, [acc[(acc.model == m) & (acc.h == h)].MAE.values[0] for h in HORIZONS], marker="o", label=m)
    plt.xlabel("horizon (days)"); plt.ylabel("MAE (beds)"); plt.legend(fontsize=8); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig5_mae_horizon.png", dpi=150); plt.close()
    pv = ab.pivot(index="variant", columns="h", values="MAE")
    pv.plot.barh(figsize=(8, 5)); plt.xlabel("MAE (beds)"); plt.tight_layout(); plt.savefig(f"{args.out}/fig6_ablation.png", dpi=150); plt.close()
    plt.figure(figsize=(6, 4.5))
    for m in ("SeasonalNaive", "SARIMA", "GBM", "Flow(survival)"):
        if (m, 7) in store:
            _, _, yt, pr = store[(m, 7)]
            if 0 < yt.sum() < len(yt):
                P, R, _ = precision_recall_curve(yt, pr); plt.plot(R, P, label=m)
    plt.xlabel("recall"); plt.ylabel("precision"); plt.title("Exceeding capacity, h=7"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig7_peak_pr.png", dpi=150); plt.close()
    plt.figure(figsize=(6, 4))
    for m in ("SARIMA", "GBM", "Ridge"):
        sub = itv[(itv.model == m)]
        if len(sub): plt.plot(sub.nominal.unique(), [sub[(sub.nominal == n)].coverage.mean() for n in sub.nominal.unique()], "o", label=m)
    plt.plot([.7, 1], [.7, 1], "k--"); plt.xlabel("nominal"); plt.ylabel("empirical coverage (avg over h)"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{args.out}/fig8_calibration.png", dpi=150); plt.close()

    json.dump(log, open(f"{args.out}/run_log.json", "w"), indent=1, default=str)
    print(open(f"{args.out}/tables.md").read())


if __name__ == "__main__":
    main()
