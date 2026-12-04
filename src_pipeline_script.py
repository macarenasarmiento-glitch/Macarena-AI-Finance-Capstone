# %% [markdown]
# # AI for Finance: Capstone Project (Type A)
# ## Forward-looking risk targeting: can machine-learning volatility forecasts beat the rule that volatility-control funds use?
#
# **Course:** AI for Finance, MiF AG-1  |  **Author:** NAME SURNAME (replace)
#
# **Business problem.** Volatility-control and risk-parity funds hold risk constant by sizing positions with *trailing* realized volatility. That rule reacts late when the regime changes. This notebook asks whether forecasting volatility with HAR, GARCH, regularized regression, gradient boosting and an LSTM lets a multi-asset portfolio (SPY, TLT, GLD, EEM) manage risk better, once transaction costs are paid.
#
# **How to run.** Run all cells top to bottom (`Runtime > Restart session and run all` in Colab). The default configuration uses a frozen snapshot of the Yahoo Finance data in `data/`; if the folder is missing, the data are downloaded from Yahoo Finance (results may then differ slightly, because Yahoo revises adjusted prices). Expected run time: about 7 minutes on a CPU, almost all of it the LSTM. Set `RUN_LSTM = False` in the configuration cell for a 2-minute run without the LSTM. Every table and figure of the manuscript is written to `results/` and `figures/`.
#
# **Design in one paragraph.** Targets, features and the walk-forward scheme are defined once; all models are refit every January on data that were fully known at that date (the last 5 training days are purged because the target looks 5 days ahead). Every forecast is then turned into portfolio weights by the same engine, so differences in results come only from the volatility forecast.
#
# **Generative AI.** AI assistance (Claude, Anthropic) was used for code drafting and debugging; the author reviewed and takes responsibility for all code and results. See the manuscript for the full statement.
#
# **Starting point.** The use of the Parkinson range estimator, the EWMA benchmark and the LSTM follows the Session 8 lab (Bitcoin volatility). Everything else (the problem, the multi-asset risk-parity engine, walk-forward validation with purging, GARCH/HAR/boosting benchmarks, transaction costs, stress analysis and statistical tests) is new.

# %%
import os, sys, subprocess, warnings, time, json, pickle, hashlib
import numpy as np, pandas as pd
import matplotlib, matplotlib.ticker
matplotlib.use("Agg") if os.environ.get("CAPSTONE_HEADLESS") == "1" else None
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

def _need(pkg, pip=None):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip or pkg])
_need("arch"); _need("yfinance"); _need("statsmodels"); _need("sklearn", "scikit-learn")

from arch import arch_model
from arch.bootstrap import StationaryBootstrap
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
print("python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## 0. Configuration
# Every choice that affects results is set here, once.

# %%
SEED = 42
ASSETS = ["SPY", "TLT", "GLD", "EEM"]          # equities, long Treasuries, gold, emerging markets
START, END = "2003-01-01", "2026-12-04"         # END is fixed so that the snapshot is reproducible
TEST_START = "2013-01-01"                       # first walk-forward block; training uses only earlier data
H = 5                                           # forecast horizon: mean daily volatility over the next 5 trading days
WINDOW = 30                                     # days read by the LSTM
TARGET_VOL = 0.10                               # annualized volatility target of the strategies
LMAX_MULTI, LMAX_SINGLE = 1.5, 1.0              # maximum gross exposure (multi-asset portfolio / single asset)
COST_BPS = {"SPY": 5, "TLT": 5, "GLD": 10, "EEM": 10}   # one-way cost per unit of turnover, basis points
FIN_SPREAD = 0.005                              # annual spread over the T-bill rate paid on borrowed money
GAMMA = 5                                       # risk aversion for the certainty-equivalent return
N_SEEDS = 3                                     # LSTM ensemble size
RUN_LSTM = True
USE_CACHE = os.environ.get("CAPSTONE_CACHE", "0") == "1"   # only for development; keep False to recompute everything
np.random.seed(SEED)

def cached(name, fn):
    path = f"results/cache_{name}.pkl"
    if USE_CACHE and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    out = fn()
    if USE_CACHE:
        pickle.dump(out, open(path, "wb"))
    return out

# %% [markdown]
# ## 1. Data
# Daily prices from Yahoo Finance for four ETFs, the VIX (implied volatility of the S&P 500, known at the close) and the 13-week T-bill yield (`^IRX`, the risk-free rate). Returns use adjusted closes (total return). Volatility is measured with the Parkinson (1980) range estimator, as in the Session 8 lab: $\sigma_t = \ln(H_t/L_t)/\sqrt{4\ln 2}$, where $H_t$ and $L_t$ are the high and low of day $t$.

# %%
TICKERS_YF = {"SPY": "SPY", "TLT": "TLT", "GLD": "GLD", "EEM": "EEM", "VIX": "^VIX", "IRX": "^IRX"}

def load_raw(refresh=False):
    files = {k: f"data/{k}.csv" for k in TICKERS_YF}
    if refresh or not all(os.path.exists(f) for f in files.values()):
        import yfinance as yf
        os.makedirs("data", exist_ok=True)
        d = yf.download(list(TICKERS_YF.values()), start=START, end=str(pd.Timestamp(END) + pd.Timedelta(days=1))[:10],
                        progress=False, auto_adjust=False, group_by="ticker")
        for k, y in TICKERS_YF.items():
            d[y].dropna(how="all").to_csv(files[k])
    return {k: pd.read_csv(f, index_col=0, parse_dates=True) for k, f in files.items()}

raw = load_raw()
idx = raw["SPY"].index
for a in ASSETS:
    idx = idx.intersection(raw[a].index)           # common trading days; GLD starts in November 2004
idx = idx[(idx <= pd.Timestamp(END))][1:]          # drop the first day (no return)
adj = pd.DataFrame({a: raw[a]["Adj Close"] for a in ASSETS}).reindex(idx)
hi  = pd.DataFrame({a: raw[a]["High"] for a in ASSETS}).reindex(idx)
lo  = pd.DataFrame({a: raw[a]["Low"] for a in ASSETS}).reindex(idx)
prev = pd.DataFrame({a: raw[a]["Adj Close"] for a in ASSETS}).reindex(idx).shift(1)
ret = pd.DataFrame({a: raw[a]["Adj Close"].pct_change() for a in ASSETS}).reindex(idx)
pk = np.log(hi / lo) / np.sqrt(4 * np.log(2))
pk = pk.where(pk > 0).ffill()                       # one EEM day with high == low is a data glitch
vix = (raw["VIX"]["Close"].reindex(idx).ffill() / 100) / np.sqrt(252)   # VIX expressed as a daily volatility
rf_d = (raw["IRX"]["Close"].reindex(idx).ffill() / 100 / 252).clip(lower=0)   # daily risk-free rate known at the close
dates = pd.DatetimeIndex(idx); n = len(dates); nA = len(ASSETS)
print(f"{n:,} common trading days, {dates[0].date()} to {dates[-1].date()}")
summary = pd.DataFrame({"ann. return": ret.mean() * 252, "ann. volatility": ret.std() * np.sqrt(252),
                        "mean Parkinson vol (daily)": pk.mean(), "worst day": ret.min(), "best day": ret.max()}).round(4)
summary.to_csv("results/table_data_summary.csv"); summary

# %% [markdown]
# ## 2. Target, features and the leakage test
# **Target.** For each asset and each day $t$ (information up to the close of $t$): the logarithm of the mean Parkinson volatility over days $t+1, \dots, t+5$. We forecast the logarithm because volatility is positive and right-skewed.
#
# **Features (all known at the close of day $t$).** The HAR terms of Corsi (2009): log volatility of today, of the last 5 days, of the last 22 days and of the last 63 days; the log VIX and its 5-day change (leverage and fear effect); today's negative return, 5-day and 22-day returns; and the weekly log volatility of the other three assets (cross-asset spillovers).

# %%
def build_features(pk, ret, vix):
    lvix = np.log(vix)
    out = {}
    for a in ASSETS:
        others = [b for b in ASSETS if b != a]
        lr = np.log1p(ret[a])
        f = pd.DataFrame(index=pk.index)
        f["d"] = np.log(pk[a])
        f["w"] = np.log(pk[a].rolling(5).mean())
        f["m"] = np.log(pk[a].rolling(22).mean())
        f["q"] = np.log(pk[a].rolling(63).mean())
        f["lvix"] = lvix
        f["dvix5"] = lvix - lvix.shift(5)
        f["rneg1"] = ret[a].clip(upper=0)
        f["r5"] = lr.rolling(5).sum()
        f["r22"] = lr.rolling(22).sum()
        for j, b in enumerate(others, 1):
            f[f"x{j}"] = np.log(pk[b].rolling(5).mean())
        out[a] = f
    return out

FEAT = build_features(pk, ret, vix)
y_level = pk.rolling(H).mean().shift(-H)           # mean volatility of days t+1..t+H
y_log = np.log(y_level)
BURN = 63                                           # first day with all features defined
print("features:", list(FEAT["SPY"].columns))

# ---- leakage test: changing the future must not change features known today ----
def leakage_test(p=3000, seed=0):
    rng = np.random.default_rng(seed)
    pk2, ret2, vix2 = pk.copy(), ret.copy(), vix.copy()
    pk2.iloc[p + 1:] = rng.uniform(0.001, 0.1, pk2.iloc[p + 1:].shape)
    ret2.iloc[p + 1:] = rng.normal(0, 0.05, ret2.iloc[p + 1:].shape)
    vix2.iloc[p + 1:] = rng.uniform(0.005, 0.05, vix2.iloc[p + 1:].shape)
    f2 = build_features(pk2, ret2, vix2)
    for a in ASSETS:
        assert np.allclose(FEAT[a].iloc[:p + 1].values, f2[a].iloc[:p + 1].values, equal_nan=True), f"leak in features of {a}"
    # the target, by contrast, must depend on the future (sanity check that the test can detect a leak)
    y2 = np.log(pk2.rolling(H).mean().shift(-H))
    assert not np.allclose(y_log.iloc[p - 2:p + 1].values, y2.iloc[p - 2:p + 1].values, equal_nan=True)
    return True
print("Leakage test passed:", leakage_test(), "(features at day t do not change when data after t are altered)")

# %% [markdown]
# ## 3. Walk-forward scheme
# The first 10 years are the initial training window; from 2013 on, every model is **refit each January** on all data known at that date. A forecast made at the close of day $t$ uses only the model fitted at the start of the current block. Because the target at day $p$ looks $H=5$ days ahead, training samples are restricted to $p \le s - H$ for a block starting at $s$ (the *purge*: no training target overlaps the test period). Inside each training window the last 15% of days are a chronological validation set used to estimate the forecast-error variance (needed to convert a log forecast into a volatility level) and, for the LSTM, for early stopping.

# %%
test_start = int(np.searchsorted(dates, pd.Timestamp(TEST_START)))
yrs = dates.year
block_starts = [test_start] + [p for p in range(test_start + 1, n) if yrs[p] != yrs[p - 1]]
block_ends = block_starts[1:] + [n]
print(f"{len(block_starts)} blocks; first test origin {dates[test_start].date()}; last origin {dates[-1].date()}")
print("training sample at the first refit:", test_start - H - BURN + 1, "days per asset")

MODELS_FITTED = ["HAR", "HAR-X", "Ridge", "GBM"] + (["LSTM"] if RUN_LSTM else [])
MODELS_RULES = ["Naive", "MA20", "EWMA", "Trailing 20d", "Trailing 60d", "GARCH"]
LOGF = {m: np.full((n, nA), np.nan) for m in MODELS_FITTED + MODELS_RULES}   # log forecast of the 5-day mean Parkinson volatility
S2 = {m: np.full((n, nA), np.nan) for m in MODELS_FITTED + MODELS_RULES}     # variance of the log forecast error (for the level)

# ---- rule-based forecasters (no fitting): level forecasts of volatility ----
rule_level = {
    "Naive": pk,                                   # tomorrow equals today
    "MA20": pk.rolling(20).mean(),                 # average of the last 20 days
    "EWMA": pk.ewm(alpha=0.06, adjust=False).mean(),   # RiskMetrics, weight 0.94 on the past
    "Trailing 20d": ret.rolling(20).std(),         # the rule volatility-control funds use: realized volatility, 20 days
    "Trailing 60d": ret.rolling(60).std(),         # and 60 days
}

def calibrate_rules():
    """Scale of each rule is calibrated on the training window only (mean log ratio to the target),
    so that models are compared on forecasting skill, not on the unit of the volatility estimator."""
    for m, lv in rule_level.items():
        for s, e in zip(block_starts, block_ends):
            P = np.arange(BURN, s - H + 1)
            for j, a in enumerate(ASSETS):
                lf = np.log(lv[a].values)
                res = y_log[a].values[P] - lf[P]
                c = np.nanmean(res)
                k = int(0.85 * len(P))
                LOGF[m][s:e, j] = lf[s:e] + c
                S2[m][s:e, j] = np.nanmean((res[k:] - c) ** 2)
calibrate_rules()

# ---- GARCH(1,1) with Student-t errors, refit each block, multi-step forecasts of the next 5 days ----
def garch_path(r_pct, par, Hh):
    mu, om, al, be = par["mu"], par["omega"], par["alpha[1]"], par["beta[1]"]
    pers = min(al + be, 0.9999); sbar = om / (1 - pers)
    h = np.empty(len(r_pct) + 1); h[0] = sbar
    for t in range(len(r_pct)):
        e = r_pct[t] - mu
        h[t + 1] = om + al * e * e + be * h[t]
    k = np.arange(Hh)
    F = sbar + (pers ** k)[None, :] * (h[1:, None] - sbar)          # variance forecasts for horizons 1..H from every origin
    return np.sqrt(F).mean(axis=1) / 100                             # mean daily volatility, decimal

def run_garch():
    for s, e in zip(block_starts, block_ends):
        for j, a in enumerate(ASSETS):
            r = ret[a].values * 100
            res = arch_model(r[1:s + 1], mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
            path = garch_path(np.nan_to_num(r), res.params, H)
            P = np.arange(BURN, s - H + 1)
            lf = np.log(path)
            resid = y_log[a].values[P] - lf[P]; c = np.nanmean(resid); k = int(0.85 * len(P))
            LOGF["GARCH"][s:e, j] = lf[s:e] + c
            S2["GARCH"][s:e, j] = np.nanmean((resid[k:] - c) ** 2)
    return LOGF["GARCH"].copy(), S2["GARCH"].copy()
t0 = time.time()
LOGF["GARCH"], S2["GARCH"] = cached("garch", run_garch)
print(f"GARCH done in {time.time() - t0:.0f}s")

# %% [markdown]
# ## 4. Fitted models
# * **HAR**: OLS on the three HAR terms (Corsi 2009), one model per asset.
# * **HAR-X**: HAR plus log VIX and the day's negative return.
# * **Ridge**: all 12 features, penalty chosen by time-series cross-validation inside the training window.
# * **GBM**: gradient-boosted trees (depth 3, 200 shallow trees, strong shrinkage), pooled across the four assets with asset dummies.
# * **LSTM**: reads the last 30 days (log volatility, return, log VIX) with 16 memory units, trained on the four assets pooled with per-asset standardization; ensemble of three seeds; after the first fit it is fine-tuned each January for a few epochs.

# %%
HAR_COLS = ["d", "w", "m"]
HARX_COLS = ["d", "w", "m", "lvix", "rneg1"]
ALL_COLS = list(FEAT["SPY"].columns)

def fit_linear(cols, ridge=False):
    def make():
        if ridge:
            return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12), cv=TimeSeriesSplit(5)))
        return LinearRegression()
    def fn(Xtr, ytr, Xte):
        k = int(0.85 * len(Xtr))
        m1 = make().fit(Xtr[cols].iloc[:k], ytr.iloc[:k])
        s2 = np.mean((ytr.iloc[k:].values - m1.predict(Xtr[cols].iloc[k:])) ** 2)
        m = make().fit(Xtr[cols], ytr)
        return m.predict(Xte[cols]), s2, m
    return fn

def run_linear():
    models = {"HAR": fit_linear(HAR_COLS), "HAR-X": fit_linear(HARX_COLS), "Ridge": fit_linear(ALL_COLS, ridge=True)}
    coefs = {k: [] for k in models}
    for s, e in zip(block_starts, block_ends):
        P = np.arange(BURN, s - H + 1)
        for j, a in enumerate(ASSETS):
            Xtr, ytr, Xte = FEAT[a].iloc[P], y_log[a].iloc[P], FEAT[a].iloc[s:e]
            for name, fn in models.items():
                pred, s2, m = fn(Xtr, ytr, Xte)
                LOGF[name][s:e, j] = pred; S2[name][s:e, j] = s2
                if name == "HAR" and a == "SPY":
                    coefs["HAR"].append((dates[s].year, *m.coef_, m.intercept_))
    return {k: LOGF[k].copy() for k in models}, {k: S2[k].copy() for k in models}, coefs["HAR"]
t0 = time.time()
(lf_, s2_, har_coefs) = cached("linear", run_linear)
for k in lf_: LOGF[k], S2[k] = lf_[k], s2_[k]
print(f"HAR, HAR-X, Ridge done in {time.time() - t0:.0f}s")

def pooled_matrix(P):
    Xs, ys, ids = [], [], []
    for j, a in enumerate(ASSETS):
        X = FEAT[a].iloc[P].copy()
        for b in ASSETS: X["is_" + b] = float(a == b)
        Xs.append(X); ys.append(y_log[a].iloc[P]); ids.append(np.full(len(P), j))
    return pd.concat(Xs), pd.concat(ys), np.concatenate(ids)

def gbm_make():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                         min_samples_leaf=50, random_state=SEED)

def run_gbm():
    last_model = None
    for s, e in zip(block_starts, block_ends):
        P = np.arange(BURN, s - H + 1); k = int(0.85 * len(P))
        Xp, yp, ids = pooled_matrix(P)
        # chronological validation: the last 15% of the days of every asset
        val = np.concatenate([np.arange(len(P))[k:] + j * len(P) for j in range(nA)])
        trn = np.setdiff1d(np.arange(len(Xp)), val)
        m1 = gbm_make().fit(Xp.iloc[trn], yp.iloc[trn])
        resid_val = yp.iloc[val].values - m1.predict(Xp.iloc[val])
        m = gbm_make().fit(Xp, yp)
        for j, a in enumerate(ASSETS):
            Xte = FEAT[a].iloc[s:e].copy()
            for b in ASSETS: Xte["is_" + b] = float(a == b)
            LOGF["GBM"][s:e, j] = m.predict(Xte)
            S2["GBM"][s:e, j] = np.mean(resid_val[ids[val] == j] ** 2)
        last_model = (m, Xp, yp)
    return LOGF["GBM"].copy(), S2["GBM"].copy(), last_model
t0 = time.time()
LOGF["GBM"], S2["GBM"], gbm_last = cached("gbm", run_gbm)
print(f"GBM done in {time.time() - t0:.0f}s")

# %%
def run_lstm():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import Sequential, Input
    from tensorflow.keras.layers import LSTM, Dense
    from numpy.lib.stride_tricks import sliding_window_view
    lr_all = np.log1p(ret.fillna(0.0))
    lpk_all = np.log(pk)
    lvix_all = np.log(vix)
    chains = [None] * N_SEEDS                                   # one model per seed, fine-tuned from block to block
    out_log = np.full((n, nA), np.nan); out_s2 = np.full((n, nA), np.nan)
    for b, (s, e) in enumerate(zip(block_starts, block_ends)):
        P = np.arange(BURN, s - H + 1)
        pc = BURN + int(0.85 * len(P))                          # chronological split of the training window
        mu = {a: lpk_all[a].iloc[BURN:s - H + 1].mean() for a in ASSETS}
        sd = {a: lpk_all[a].iloc[BURN:s - H + 1].std() for a in ASSETS}
        sdr = {a: lr_all[a].iloc[BURN:s - H + 1].std() for a in ASSETS}
        mv, sv = lvix_all.iloc[BURN:s - H + 1].mean(), lvix_all.iloc[BURN:s - H + 1].std()
        seqs = {}
        for a in ASSETS:
            z = np.column_stack([(lpk_all[a].values - mu[a]) / sd[a], lr_all[a].values / sdr[a], (lvix_all.values - mv) / sv])
            w = sliding_window_view(z, (WINDOW, 3))[:, 0]       # (n-W+1, W, 3); row i ends at day i+W-1
            seqs[a] = np.concatenate([np.full((WINDOW - 1, WINDOW, 3), np.nan), w])   # row t = window ending at day t
        def assemble(pos):
            X = np.concatenate([seqs[a][pos] for a in ASSETS]).astype("float32")
            y = np.concatenate([(y_log[a].values[pos] - mu[a]) / sd[a] for a in ASSETS]).astype("float32")
            return X, y
        trn_pos = np.arange(BURN, pc - H + 1); val_pos = np.arange(pc, s - H + 1)
        Xtr, ytr = assemble(trn_pos); Xva, yva = assemble(val_pos)
        Xall, yall = assemble(P)
        Xte = {a: seqs[a][s:e].astype("float32") for a in ASSETS}
        preds_te = []; preds_va = []
        for k in range(N_SEEDS):
            if chains[k] is None:
                keras.utils.set_random_seed(SEED + k)
                m = Sequential([Input((WINDOW, 3)), LSTM(16), Dense(1)])
                m.compile(optimizer=keras.optimizers.Adam(0.003), loss="mse")
                epochs = 40
            else:
                m = chains[k]; epochs = 12
            stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss")
            m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=128, verbose=0, callbacks=[stop])
            chains[k] = m
            preds_va.append(m.predict(Xva, verbose=0).ravel())
            preds_te.append({a: m.predict(Xte[a], verbose=0).ravel() for a in ASSETS})
        pv = np.mean(preds_va, axis=0)
        nv = len(val_pos)
        for j, a in enumerate(ASSETS):
            pt = np.mean([p[a] for p in preds_te], axis=0)
            out_log[s:e, j] = pt * sd[a] + mu[a]
            out_s2[s:e, j] = np.mean(((pv[j * nv:(j + 1) * nv] - yva[j * nv:(j + 1) * nv]) * sd[a]) ** 2)
        print(f"  LSTM block {dates[s].year} done ({time.time() - t0:.0f}s)", flush=True)
    return out_log, out_s2

if RUN_LSTM:
    t0 = time.time()
    LOGF["LSTM"], S2["LSTM"] = cached("lstm", run_lstm)
    print(f"LSTM done in {time.time() - t0:.0f}s")

# %% [markdown]
# ## 5. Forecast accuracy (out of sample, 2013 to 2026)
# Three measures, all on the same target (mean Parkinson volatility over the next 5 days):
# * **R² of the log forecast** (share of the variation of log volatility explained);
# * **QLIKE**, the loss that is robust to noise in the volatility proxy and penalizes under-prediction more than over-prediction (Patton 2011): $\text{QLIKE} = \sigma^2/\hat\sigma^2 - \ln(\sigma^2/\hat\sigma^2) - 1$;
# * **MAE** in percentage points of daily volatility.
#
# A model is only useful if it beats the **trailing 20-day realized volatility**, the rule used by volatility-control funds. Differences are tested with the Diebold-Mariano test, with a Newey-West correction for the overlap of 5-day targets.

# %%
ENS_PARTS = ["HAR-X", "Ridge", "GBM"] + (["LSTM"] if RUN_LSTM else [])
LOGF["Ensemble"] = np.mean([LOGF[m] for m in ENS_PARTS], axis=0)          # pre-specified equal-weight combination
S2["Ensemble"] = np.mean([S2[m] for m in ENS_PARTS], axis=0)
ORDER = ["Naive", "MA20", "EWMA", "Trailing 20d", "Trailing 60d", "GARCH", "HAR", "HAR-X", "Ridge", "GBM"] + \
        (["LSTM"] if RUN_LSTM else []) + ["Ensemble"]
LV = {m: np.exp(LOGF[m] + 0.5 * S2[m]) for m in ORDER}                      # volatility level (mean of a log-normal)
Y, YL = y_level.values, y_log.values
O = np.arange(test_start, n - H)                                            # origins whose target is already realized
print(f"{len(O):,} out-of-sample forecast days per asset; {dates[O[0]].date()} to {dates[O[-1]].date()}")

def qlike(f, y):
    r = (y / f) ** 2
    return r - np.log(r) - 1

rows = []
for m in ORDER:
    sse = ((YL[O] - LOGF[m][O]) ** 2).sum(0); sst = ((YL[O] - YL[O].mean(0)) ** 2).sum(0)
    ql = qlike(LV[m][O], Y[O]).mean(0); mae = np.abs(LV[m][O] - Y[O]).mean(0) * 100
    rows.append({"Model": m, "R2 (log), mean of 4 assets": (1 - sse / sst).mean(), "R2 (log), SPY": (1 - sse / sst)[0],
                 "QLIKE, mean of 4 assets": ql.mean(), "QLIKE, SPY": ql[0], "MAE (pp of daily vol), mean": mae.mean()})
acc = pd.DataFrame(rows).set_index("Model")
acc.round(4).to_csv("results/table_forecast_accuracy.csv"); acc.round(4)

# %%
# Per-asset QLIKE and Diebold-Mariano tests against the industry rule and against HAR
per_asset = pd.DataFrame({m: qlike(LV[m][O], Y[O]).mean(0) for m in ORDER}, index=ASSETS).T.round(4)
per_asset.to_csv("results/table_qlike_by_asset.csv")

def dm(l1, l2, lags=H):
    d = l1 - l2
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params[0], r.tvalues[0], r.pvalues[0]
loss = {m: qlike(LV[m][O], Y[O]).mean(1) for m in ORDER}                   # loss per day, averaged over the four assets
rows = []
for m in ORDER:
    d1, t1, p1 = dm(loss[m], loss["Trailing 20d"]) if m != "Trailing 20d" else (np.nan,) * 3
    d2, t2, p2 = dm(loss[m], loss["HAR"]) if m != "HAR" else (np.nan,) * 3
    rows.append({"Model": m, "QLIKE": loss[m].mean(),
                 "vs Trailing 20d (%)": 100 * d1 / loss["Trailing 20d"].mean(), "DM t-stat (vs 20d)": t1, "p-value (vs 20d)": p1,
                 "vs HAR (%)": 100 * d2 / loss["HAR"].mean(), "DM t-stat (vs HAR)": t2, "p-value (vs HAR)": p2})
dm_table = pd.DataFrame(rows).set_index("Model").round(4)
dm_table.to_csv("results/table_diebold_mariano.csv"); dm_table

# %%
# Where do forecasts fail? Calm vs stress days (VIX > 25 at the close of the origin day) and volatility spikes
vix_level = (vix * 100 * np.sqrt(252)).values
stress = vix_level[O] > 25
spike = np.column_stack([Y[O][:, j] > np.nanquantile(Y[O][:, j], 0.95) for j in range(nA)])
rows = []
for m in ORDER:
    q = qlike(LV[m][O], Y[O])
    ratio = LV[m][O] / Y[O]
    rows.append({"Model": m, "QLIKE calm days": q[~stress].mean(), "QLIKE stress days (VIX>25)": q[stress].mean(),
                 "forecast / realized in top-5% spikes": ratio[spike].mean()})
regime = pd.DataFrame(rows).set_index("Model").round(4)
regime.to_csv("results/table_forecast_regimes.csv")
print(f"stress days (VIX>25): {stress.mean():.1%} of the sample"); regime

# %% [markdown]
# ## 6. From forecasts to a portfolio: the risk-targeting engine
# All strategies share one engine, so any difference in results comes from the volatility forecast.
# 1. **Volatility per asset**: forecast of the next 5 days, converted from Parkinson units to return-volatility units with a constant $\kappa$ (ratio of the standard deviation of returns to the mean Parkinson volatility, estimated on data up to the decision day) and annualized.
# 2. **Risk-parity weights**: $w_i \propto 1/\hat\sigma_i$, normalized to sum to 1.
# 3. **Covariance**: forecast volatilities combined with the 60-day rolling correlation matrix (the same for every model).
# 4. **Scaling to the target**: the portfolio is scaled so that its forecast volatility equals 10% a year, with gross exposure capped at 1.5 (borrowing pays the T-bill rate plus 0.5%); the rest is held in T-bills.
# 5. **Timing**: weights are set at the close of day $t$ and earn the return of day $t+1$. Trading costs are 5 bp (SPY, TLT) and 10 bp (GLD, EEM) per unit of turnover.
#
# The **single-asset strategy** applies the same idea to SPY alone: weight $= \min(1, 10\%/\hat\sigma)$, the rest in T-bills.
# **Benchmarks**: buy and hold SPY, 60/40 (SPY/TLT), equal weight; and the *industry rule*: the same engine driven by trailing 20-day (or 60-day) realized volatility. The **oracle** uses the true future volatility; it is not implementable and shows the ceiling of what a perfect forecast would give.

# %%
kappa = (ret.expanding(60).std() / pk.expanding(60).mean()).values            # known at the close of each day
R_arr = np.full((n, nA, nA), np.nan)
for t in range(60, n):
    R_arr[t] = np.corrcoef(ret.values[t - 59:t + 1].T)

def sizing_vol(lv):                                                          # annualized return volatility, shape (n, nA)
    return lv * kappa * np.sqrt(252)

def weights_multi(sig, lmax=LMAX_MULTI, target=TARGET_VOL):
    W = np.full((n, nA), np.nan)
    for t in range(test_start, n):
        s = sig[t]
        w = (1 / s) / np.sum(1 / s)
        sp = np.sqrt(w @ (np.outer(s, s) * R_arr[t]) @ w)
        W[t] = w * min(lmax, target / sp)
    return W

def weights_single(sig, lmax=LMAX_SINGLE, target=TARGET_VOL):
    W = np.zeros((n, nA)); W[:, 0] = np.minimum(lmax, target / sig[:, 0])
    W[:test_start] = np.nan
    return W

def weights_fixed(wv):
    W = np.tile(np.array(wv, float), (n, 1)); W[:test_start] = np.nan
    return W

cost_vec = np.array([COST_BPS[a] for a in ASSETS]) / 1e4
def engine(W, cost_mult=1.0, uniform_bps=None, rebalance_every=1):
    Wd = pd.DataFrame(W, index=dates, columns=ASSETS)
    if rebalance_every > 1:                                                   # trade only every k days, hold in between
        keep = (np.arange(n) - test_start) % rebalance_every == 0
        Wd = Wd.loc[keep].reindex(Wd.index).ffill()
    Weff = Wd.shift(1).iloc[test_start + 1:]                                  # weights held on day t, set at the close of t-1
    r = ret.iloc[test_start + 1:]; rfp = rf_d.shift(1).iloc[test_start + 1:]
    gross = Weff.sum(axis=1)
    port = (Weff * r).sum(axis=1) + (1 - gross) * rfp - FIN_SPREAD / 252 * (gross - 1).clip(lower=0)
    turn = Weff.diff().abs(); turn.iloc[0] = Weff.iloc[0].abs()
    cv = (np.full(nA, uniform_bps / 1e4) if uniform_bps is not None else cost_vec) * cost_mult
    net = port - (turn * cv).sum(axis=1)
    return net, turn.sum(axis=1), gross

RF_T = rf_d.shift(1).iloc[test_start + 1:]
def perf(net, tn=None, gross=None):
    ex = net - RF_T.reindex(net.index)
    nav = (1 + net).cumprod()
    yrs_ = len(net) / 252
    geo = nav.iloc[-1] ** (1 / yrs_) - 1
    mdd = (nav / nav.cummax() - 1).min()
    out = {"Return (geom., %)": 100 * geo, "Volatility (%)": 100 * net.std() * np.sqrt(252),
           "Sharpe": ex.mean() / ex.std() * np.sqrt(252), "Max drawdown (%)": 100 * mdd, "Calmar": geo / abs(mdd),
           "CVaR 5% (daily, %)": -100 * net[net <= net.quantile(0.05)].mean(),
           "CER (%)": 100 * (ex.mean() * 252 - 0.5 * GAMMA * (ex.std() * np.sqrt(252)) ** 2)}
    if tn is not None: out["Turnover (x per year)"] = tn.sum() / yrs_
    if gross is not None: out["Avg gross exposure"] = gross.mean()
    return out

SIG = {m: sizing_vol(LV[m]) for m in ORDER}
ORACLE_LV = pd.DataFrame(Y).ffill().values
SIG["Oracle"] = sizing_vol(ORACLE_LV)
STRAT_MODELS = ["Trailing 20d", "Trailing 60d", "Naive", "MA20", "EWMA", "GARCH", "HAR", "HAR-X", "Ridge", "GBM"] + \
               (["LSTM"] if RUN_LSTM else []) + ["Ensemble", "Oracle"]

multi = {m: engine(weights_multi(SIG[m])) for m in STRAT_MODELS}
single = {m: engine(weights_single(SIG[m])) for m in STRAT_MODELS}
static = {"Buy & hold SPY": engine(weights_fixed([1, 0, 0, 0])),
          "60/40 (SPY/TLT)": engine(weights_fixed([.6, .4, 0, 0])),
          "Equal weight (4 assets)": engine(weights_fixed([.25] * 4))}
print(f"evaluation period: {dates[test_start + 1].date()} to {dates[-1].date()} ({len(RF_T):,} days)")

def table_from(d):
    return pd.DataFrame({k: perf(*v) for k, v in d.items()}).T
tab_multi = table_from({**static, **multi}); tab_single = table_from({"Buy & hold SPY": static["Buy & hold SPY"], **single})
tab_multi.round(3).to_csv("results/table_multiasset_performance.csv"); tab_single.round(3).to_csv("results/table_spy_performance.csv")
tab_multi.round(2)

# %%
tab_single.round(2)

# %% [markdown]
# ### Statistical significance of the Sharpe-ratio gains
# Sharpe ratios computed on 13 years are noisy. For each strategy we test whether its Sharpe ratio exceeds that of the industry rule (trailing 20 days) with a stationary block bootstrap (mean block of 20 days, 2,000 draws), which respects the autocorrelation of returns.

# %%
def sharpe_arr(x):
    return x.mean() / x.std() * np.sqrt(252)

def sharpe_diff_test(strats, bench="Trailing 20d", reps=2000):
    exb = (strats[bench][0] - RF_T).values
    rows = []
    for m in STRAT_MODELS:
        if m == bench: continue
        exm = (strats[m][0] - RF_T).values
        f = lambda a, b: sharpe_arr(a) - sharpe_arr(b)
        obs = f(exm, exb)
        bs = StationaryBootstrap(20, exm, exb, seed=SEED)
        draws = np.asarray(bs.apply(f, reps)).ravel()
        lo_, hi_ = np.percentile(draws, [2.5, 97.5])
        p = np.mean((draws - draws.mean()) >= obs)                          # one-sided: H0 = no gain over the industry rule
        rows.append({"Strategy": m, "Sharpe": sharpe_arr(exm), "Sharpe - Sharpe(20d)": obs, "95% CI low": lo_, "95% CI high": hi_, "p-value (one-sided)": p,
                     "Delta CER vs 20d (bp/yr)": 1e4 * (perf(strats[m][0])["CER (%)"] - perf(strats[bench][0])["CER (%)"]) / 100})
    return pd.DataFrame(rows).set_index("Strategy")
sig_multi = sharpe_diff_test(multi); sig_single = sharpe_diff_test(single)
sig_multi.round(3).to_csv("results/table_multiasset_sharpe_tests.csv"); sig_single.round(3).to_csv("results/table_spy_sharpe_tests.csv")
sig_multi.round(3)

# %%
sig_single.round(3)

# %% [markdown]
# ## 7. Robustness and economic value beyond the Sharpe ratio
# Risk managers do not only care about the Sharpe ratio: they care about **hitting the risk target**, **drawdowns** and **costs**. This section checks (a) how well each strategy keeps its realized volatility near the 10% target, (b) sub-periods and stress episodes, (c) transaction costs, (d) the rebalancing rule, (e) the leverage cap.
#
# *Note on the order of the analysis:* sections 5 and 6 were specified before looking at results. The implementation variants in part (d) (weekly rebalancing and a no-trade band) were added after seeing that turnover was high, and are reported as such.

# %%
def risk_control(net, target=TARGET_VOL):
    rv = net.rolling(21).std() * np.sqrt(252)                       # realized volatility of the strategy over 21 days
    rv = rv.dropna()
    return {"Mean 21d vol (%)": 100 * rv.mean(), "Std of 21d vol (pp)": 100 * rv.std(),
            "95th pct 21d vol (%)": 100 * rv.quantile(0.95), "Days with 21d vol > 1.5x target (%)": 100 * (rv > 1.5 * target).mean()}
rc_multi = pd.DataFrame({k: risk_control(v[0]) for k, v in {**{"Buy & hold SPY": static["Buy & hold SPY"], "60/40 (SPY/TLT)": static["60/40 (SPY/TLT)"]}, **multi}.items()}).T
rc_single = pd.DataFrame({k: risk_control(v[0]) for k, v in {"Buy & hold SPY": static["Buy & hold SPY"], **single}.items()}).T
rc_multi.round(2).to_csv("results/table_multiasset_risk_control.csv"); rc_single.round(2).to_csv("results/table_spy_risk_control.csv")
rc_multi.round(2)

# %%
rc_single.round(2)

# %%
# Sub-periods and stress episodes
SUBP = {"2013-2019": ("2013-01-01", "2019-12-31"), "2020": ("2020-01-01", "2020-12-31"), "2021": ("2021-01-01", "2021-12-31"),
        "2022": ("2022-01-01", "2022-12-31"), "2023-2026": ("2023-01-01", "2026-12-04")}
SHOW = ["Trailing 20d", "EWMA", "GARCH", "HAR", "GBM"] + (["LSTM"] if RUN_LSTM else []) + ["Ensemble"]
def mdd_of(x):
    nav = (1 + x).cumprod(); return 100 * (nav / nav.cummax() - 1).min()
def sh_of(x):
    ex = x - RF_T.reindex(x.index); return ex.mean() / ex.std() * np.sqrt(252)
def subperiod_table(strats, base, fn):
    d = {"Buy & hold SPY": base, **{m: strats[m][0] for m in SHOW}}
    return pd.DataFrame({m: {p: fn(x.loc[a:b]) for p, (a, b) in SUBP.items()} for m, x in d.items()}).T
sp_sharpe_multi = subperiod_table(multi, static["Buy & hold SPY"][0], sh_of); sp_mdd_multi = subperiod_table(multi, static["Buy & hold SPY"][0], mdd_of)
sp_sharpe_single = subperiod_table(single, static["Buy & hold SPY"][0], sh_of); sp_mdd_single = subperiod_table(single, static["Buy & hold SPY"][0], mdd_of)
for nm, t in [("multiasset_sharpe", sp_sharpe_multi), ("multiasset_maxdd", sp_mdd_multi), ("spy_sharpe", sp_sharpe_single), ("spy_maxdd", sp_mdd_single)]:
    t.round(2).to_csv(f"results/table_subperiod_{nm}.csv")
print("Sharpe by sub-period, multi-asset"); print(sp_sharpe_multi.round(2)); print("\nMax drawdown (%) by sub-period, SPY strategies"); sp_mdd_single.round(1)

# %%
# The three deepest drawdowns of buy-and-hold SPY in the evaluation period, found from the data
nav_spy = (1 + static["Buy & hold SPY"][0]).cumprod()
dd = nav_spy / nav_spy.cummax() - 1
episodes = []; mask = pd.Series(True, index=dd.index)
for _ in range(3):
    tr = dd[mask].idxmin(); pe = nav_spy.loc[:tr].idxmax()
    episodes.append((pe, tr)); mask.loc[pe:tr] = False
rows = {}
for pe, tr in sorted(episodes):
    label = f"{pe.date()} to {tr.date()}"
    row = {"Buy & hold SPY": nav_spy.loc[tr] / nav_spy.loc[pe] - 1}
    for m in ["Trailing 20d", "EWMA", "HAR", "GBM"] + (["LSTM"] if RUN_LSTM else []) + ["Ensemble"]:
        nv = (1 + single[m][0]).cumprod(); row[m] = nv.loc[tr] / nv.loc[pe] - 1
    rows[label] = row
episode_table = (100 * pd.DataFrame(rows).T).round(1)
episode_table.to_csv("results/table_spy_drawdown_episodes.csv")
print("Return (%) of the SPY volatility-managed strategies inside the three deepest SPY drawdowns"); episode_table

# %%
# Transaction costs: from zero to four times the base costs (multi-asset and SPY)
rows = []
for mult in [0, 1, 2, 4]:
    row = {"cost multiple": mult}
    for m in ["Trailing 20d", "EWMA", "HAR", "GBM"] + (["LSTM"] if RUN_LSTM else []) + ["Ensemble"]:
        row[m + " (multi)"] = perf(engine(weights_multi(SIG[m]), cost_mult=mult)[0])["Sharpe"]
        row[m + " (SPY)"] = perf(engine(weights_single(SIG[m]), cost_mult=mult)[0])["Sharpe"]
    rows.append(row)
cost_table = pd.DataFrame(rows).set_index("cost multiple").T.round(3)
cost_table.to_csv("results/table_cost_sensitivity.csv"); cost_table

# %%
# Implementation: weekly rebalancing and a no-trade band (added after seeing the turnover of the baseline)
def apply_band(W, band):
    Wb = np.full_like(W, np.nan); cur = None
    for t in range(test_start, n):
        if cur is None or np.max(np.abs(W[t] - cur) / np.maximum(np.abs(cur), 0.05)) > band:
            cur = W[t].copy()
        Wb[t] = cur
    return Wb
variants = {"Daily (baseline)": lambda W: engine(W), "Weekly": lambda W: engine(W, rebalance_every=5),
            "No-trade band 10%": lambda W: engine(apply_band(W, 0.10)), "No-trade band 20%": lambda W: engine(apply_band(W, 0.20))}
rows = []
for vn, fn in variants.items():
    for m in ["Trailing 20d", "EWMA", "HAR", "GBM"] + (["LSTM"] if RUN_LSTM else []) + ["Ensemble"]:
        r_ = fn(weights_multi(SIG[m])); p_ = perf(*r_)
        rows.append({"Rebalancing": vn, "Strategy": m, "Sharpe": p_["Sharpe"], "Max drawdown (%)": p_["Max drawdown (%)"], "Turnover (x/yr)": p_["Turnover (x per year)"]})
impl = pd.DataFrame(rows)
impl_pivot = impl.pivot(index="Strategy", columns="Rebalancing", values=["Sharpe", "Turnover (x/yr)"]).round(2)
impl.round(3).to_csv("results/table_implementation_variants.csv"); impl_pivot

# %%
# Leverage cap and target volatility (multi-asset): does the conclusion depend on them?
rows = []
for lmax in [1.0, 1.5, 2.0]:
    for m in ["Trailing 20d", "EWMA", "HAR", "GBM"] + (["LSTM"] if RUN_LSTM else []) + ["Ensemble"]:
        p_ = perf(*engine(weights_multi(SIG[m], lmax=lmax)))
        rows.append({"Max gross exposure": lmax, "Strategy": m, "Sharpe": p_["Sharpe"], "Max drawdown (%)": p_["Max drawdown (%)"], "Return (%)": p_["Return (geom., %)"]})
lev = pd.DataFrame(rows); lev.round(3).to_csv("results/table_leverage_cap.csv")
lev.pivot(index="Strategy", columns="Max gross exposure", values="Sharpe").round(2)

# %% [markdown]
# ## 8. What did the models learn? Errors and interpretability

# %%
# HAR coefficients for SPY by refit year, and permutation importance of the last GBM (on the 2026 out-of-sample days)
har_df = pd.DataFrame(har_coefs, columns=["Refit year", "daily", "weekly", "monthly", "intercept"]).set_index("Refit year")
har_df.round(3).to_csv("results/table_har_coefficients_spy.csv")
m_last, Xp_last, yp_last = gbm_last
s_last = block_starts[-1]
rows_ = []
for j, a in enumerate(ASSETS):
    Xte = FEAT[a].iloc[s_last:n - H].copy()
    for b in ASSETS: Xte["is_" + b] = float(a == b)
    rows_.append((Xte, y_log[a].iloc[s_last:n - H]))
Xi = pd.concat([r[0] for r in rows_]); yi = pd.concat([r[1] for r in rows_])
pi = permutation_importance(m_last, Xi, yi, n_repeats=15, random_state=SEED, scoring="neg_mean_squared_error")
imp = pd.Series(pi.importances_mean, index=Xi.columns).sort_values(ascending=False)
imp.round(4).to_csv("results/table_gbm_permutation_importance.csv")
print("HAR coefficients on SPY (daily, weekly, monthly log volatility):"); print(har_df.round(3).iloc[[0, 4, 9, -1]])
print("\nGBM permutation importance (increase in squared error when the feature is shuffled):"); imp.round(4).head(8)

# %%
# Largest under-predictions of SPY volatility: the days on which every model was surprised
err = pd.DataFrame({m: (YL[:, 0] - LOGF[m][:, 0]) for m in ["Trailing 20d", "HAR", "Ensemble"]}, index=dates).iloc[O]
worst = err["Ensemble"].nlargest(8)
rows = []
for d_ in worst.index:
    p_ = dates.get_loc(d_)
    rows.append({"Origin day": d_.date(), "Realized next-5d vol (ann. %)": 100 * Y[p_, 0] * kappa[p_, 0] * np.sqrt(252),
                 "Ensemble forecast (ann. %)": 100 * LV["Ensemble"][p_, 0] * kappa[p_, 0] * np.sqrt(252),
                 "Trailing 20d (ann. %)": 100 * LV["Trailing 20d"][p_, 0] * kappa[p_, 0] * np.sqrt(252), "VIX at origin": vix_level[p_]})
worst_tab = pd.DataFrame(rows).set_index("Origin day").round(1)
worst_tab.to_csv("results/table_worst_underpredictions_spy.csv"); worst_tab

# %% [markdown]
# ## 9. Figures

# %%
os.makedirs("figures", exist_ok=True)
C = {"Buy & hold SPY": "#666666", "60/40 (SPY/TLT)": "#f2a600", "Trailing 20d": "#f47230", "HAR": "#00b894", "LSTM": "#6a4ce2", "Ensemble": "#257de0"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.grid": True, "grid.color": "#efefef", "axes.axisbelow": True})

# Figure 1: forecast accuracy (QLIKE, lower is better) with the industry rule highlighted
fa = pd.read_csv("results/table_forecast_accuracy.csv", index_col=0)["QLIKE, mean of 4 assets"].drop("Naive").sort_values()
fig, ax = plt.subplots(figsize=(6.4, 3.0))
cols = ["#f47230" if m == "Trailing 20d" else "#257de0" if m in ("Ensemble",) else "#9dc8f7" for m in fa.index]
ax.barh(fa.index, fa.values, color=cols, height=0.65); ax.invert_yaxis()
for i, v in enumerate(fa.values): ax.text(v + 0.003, i, f"{v:.3f}", va="center", color="#191919", fontsize=8)
ax.set_xlabel("QLIKE loss, 2013-2026, mean of 4 assets (lower is better)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig("figures/fig1_forecast_qlike.png", dpi=200); plt.close(fig)

# Figure 2/3: cumulative growth and drawdown, SPY-only and multi-asset engines
def nav_fig(strats, title_, fname, show):
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for m in show:
        x = static[m][0] if m in static else strats[m][0]
        nav = (1 + x).cumprod(); axs[0].plot(nav.index, nav, label=m, color=C[m], lw=1.6 if m != "Buy & hold SPY" else 1.2)
        axs[1].plot(nav.index, 100 * (nav / nav.cummax() - 1), color=C[m], lw=1.2)
    axs[0].set_yscale("log"); axs[0].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axs[0].set_yticks([1,2,3,4,6]); axs[0].set_ylabel("Growth of 1 (log scale)"); axs[1].set_ylabel("Drawdown (%)")
    axs[0].legend(frameon=False, ncol=3, fontsize=8, loc="upper left"); axs[0].set_title(title_, loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(fname, dpi=200); plt.close(fig)
nav_fig(single, "SPY only (max exposure 1.0x, net of costs)", "figures/fig2_spy_nav.png", ["Buy & hold SPY", "Trailing 20d", "HAR", "LSTM", "Ensemble"])
nav_fig(multi, "Multi-asset risk parity (SPY, TLT, GLD, EEM; target vol 10%, net of costs)", "figures/fig3_multiasset_nav.png", ["Buy & hold SPY", "60/40 (SPY/TLT)", "Trailing 20d", "HAR", "LSTM", "Ensemble"])
print("figures saved:", os.listdir("figures"))
