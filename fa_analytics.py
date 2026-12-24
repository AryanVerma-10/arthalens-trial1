"""
fa_analytics.py  -  all the maths behind the app.

There is no Streamlit code in this file, so every function can be tested on its own
or reused in a notebook.  Sections:

    1. Data download and helpers
    2. Descriptive statistics and risk
    3. Portfolio optimisation (Markowitz) and event study
    4. Algorithmic trading back-tests
    5. ARDL model and bounds test
    6. Distributed lag model (class method) and Koyck model
    7. VAR, Johansen cointegration test, VECM
    8. GARCH family volatility models
    9. Scorecard used for the recommendation
"""
from __future__ import annotations

import re
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller

# statsmodels announces a future change to the return type of some test functions; the app is pinned below that version
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

TRADING_DAYS = 252
HORIZONS = ["1 Year", "5 Years", "Since Jan 2021", "Custom range"]


# =============================================================================
# 1. DATA
# =============================================================================
def _clean_index(df: pd.DataFrame) -> pd.DataFrame:
    """Make the index a sorted, timezone-free, de-duplicated daily DatetimeIndex."""
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = df.copy()
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _field(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    """Pull one field ('Close', 'Volume') out of a yfinance download, one column per ticker."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    cols = raw.columns
    if isinstance(cols, pd.MultiIndex):
        if field in cols.get_level_values(0):
            out = raw[field]
        elif field in cols.get_level_values(1):
            out = raw.xs(field, axis=1, level=1)
        else:
            return pd.DataFrame()
    else:
        if field not in cols:
            return pd.DataFrame()
        out = raw[[field]].copy()
        out.columns = [tickers[0]]
    if isinstance(out, pd.Series):
        out = out.to_frame(tickers[0])
    return out


def download_market_data(tickers, start, end=None, retries: int = 3):
    """
    Download adjusted daily prices and volumes from Yahoo Finance.
    Returns (close, volume, missing_tickers).  Raises RuntimeError if nothing comes back.
    """
    import yfinance as yf

    tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    if not tickers:
        raise ValueError("No tickers supplied.")
    if end is None:
        end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    close_cols, vol_cols, last_err = {}, {}, None
    for attempt in range(retries):
        try:
            raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                              progress=False, group_by="column")
            c, v = _field(raw, "Close", tickers), _field(raw, "Volume", tickers)
            for t in c.columns:
                if t in tickers and c[t].dropna().size > 0:
                    close_cols[t] = c[t]
                    if t in v.columns:
                        vol_cols[t] = v[t]
            if close_cols:
                break
        except Exception as exc:  # network error, rate limit, ...
            last_err = exc
        time.sleep(1.5 * (attempt + 1))

    # one-by-one retry for anything still missing (handles partial rate limiting)
    for t in [t for t in tickers if t not in close_cols]:
        try:
            h = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
            if len(h) > 0 and "Close" in h:
                h = _clean_index(h)
                close_cols[t] = h["Close"]
                if "Volume" in h:
                    vol_cols[t] = h["Volume"]
        except Exception as exc:
            last_err = exc

    if not close_cols:
        raise RuntimeError(f"Yahoo Finance returned no data ({last_err}).")

    close = _clean_index(pd.concat(close_cols, axis=1)).dropna(how="all")
    volume = _clean_index(pd.concat(vol_cols, axis=1)).reindex(close.index) if vol_cols else pd.DataFrame(index=close.index)
    close = close[[t for t in tickers if t in close.columns]]
    missing = [t for t in tickers if t not in close.columns]
    return close, volume, missing


SNAPSHOT_FILE = "snapshot_prices.csv"


def make_snapshot(close: pd.DataFrame, volume: pd.DataFrame) -> bytes:
    """CSV backup of the data currently loaded (upload it to GitHub as snapshot_prices.csv)."""
    out = close.copy()
    for c in volume.columns:
        out[f"{c}__vol"] = volume[c]
    return out.to_csv().encode()


def read_snapshot(path: str | None = None):
    """Return (close, volume) from the backup file in the repo, or None if it does not exist."""
    import os
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), SNAPSHOT_FILE)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    vol_cols = [c for c in df.columns if str(c).endswith("__vol")]
    close = _clean_index(df[[c for c in df.columns if c not in vol_cols]])
    volume = _clean_index(df[vol_cols].rename(columns=lambda c: str(c)[:-5]))
    return close, volume


def read_price_file(file, filename: str = "") -> pd.DataFrame:
    """Read an uploaded CSV / Excel file: first column = date, other columns = prices."""
    name = (filename or getattr(file, "name", "")).lower()
    df = pd.read_excel(file) if name.endswith((".xlsx", ".xls")) else pd.read_csv(file)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    df = df.dropna(subset=[date_col]).set_index(date_col)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    df = _clean_index(df).dropna(how="all")
    if df.empty:
        raise ValueError("The file has no usable price columns (first column must be the date).")
    return df


def slice_horizon(df: pd.DataFrame, horizon: str, custom=None) -> pd.DataFrame:
    """Keep the last 1 year / 5 years of data, everything since 1 Jan 2021, or a custom (start, end) date pair."""
    if df is None or len(df) == 0:
        return df
    if horizon == "Custom range":
        if not custom:
            raise ValueError("Pick a custom date range in the sidebar.")
        lo, hi = pd.Timestamp(custom[0]), pd.Timestamp(custom[1])
        return df.loc[(df.index >= lo) & (df.index <= hi)]
    end = df.index.max()
    if horizon == "1 Year":
        start = end - pd.DateOffset(years=1)
    elif horizon == "5 Years":
        start = end - pd.DateOffset(years=5)
    else:
        start = pd.Timestamp("2021-01-01")
    return df.loc[df.index >= start]


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().dropna(how="all")


def daily_rf(rf: float) -> float:
    """Daily risk-free rate from an annual rate."""
    return (1.0 + rf) ** (1.0 / TRADING_DAYS) - 1.0


# =============================================================================
# 2. DESCRIPTIVE STATISTICS AND RISK
# =============================================================================
def drawdown_series(wealth: pd.Series) -> pd.Series:
    return wealth / wealth.cummax() - 1.0


def perf_metrics(ret, rf: float) -> dict:
    """Class formulas: geometric annual return, annual volatility, Sharpe from excess returns."""
    r = pd.Series(ret).dropna()
    n = len(r)
    blank = dict(total_return=np.nan, ann_return=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan)
    if n < 2:
        return blank
    wealth = (1.0 + r).cumprod()
    excess = r - daily_rf(rf)
    sd = excess.std()
    return dict(
        total_return=float(wealth.iloc[-1] - 1.0),
        ann_return=float(wealth.iloc[-1] ** (TRADING_DAYS / n) - 1.0),
        ann_vol=float(r.std() * np.sqrt(TRADING_DAYS)),
        sharpe=float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan,
        max_dd=float(drawdown_series(wealth).min()),
    )


def risk_return_table(prices: pd.DataFrame, rf: float, bench: pd.Series | None = None) -> pd.DataFrame:
    """One row per company: return, risk, Sharpe, drawdown and (optionally) beta."""
    b = bench.pct_change().dropna() if bench is not None else None
    rows = {}
    for c in prices.columns:
        s = prices[c].dropna()
        r = s.pct_change().dropna()
        m = perf_metrics(r, rf)
        row = {
            "Start price": s.iloc[0], "End price": s.iloc[-1],
            "Total return": m["total_return"], "Annualised return": m["ann_return"],
            "Annualised volatility": m["ann_vol"], "Sharpe ratio": m["sharpe"],
            "Max drawdown": m["max_dd"],
        }
        if b is not None:
            j = pd.concat([r, b], axis=1, join="inner").dropna()
            if len(j) > 20 and j.iloc[:, 1].var() > 0:
                row["Beta vs benchmark"] = float(np.cov(j.iloc[:, 0], j.iloc[:, 1])[0, 1] / j.iloc[:, 1].var())
        rows[c] = row
    return pd.DataFrame(rows).T


def distribution_table(rets: pd.DataFrame) -> pd.DataFrame:
    """Same statistics as table.Distributions in the class R script (daily returns)."""
    out = {}
    for c in rets.columns:
        r = rets[c].dropna()
        out[c] = {
            "Mean": r.mean(), "Std dev": r.std(), "Variance": r.var(),
            "Skewness": stats.skew(r), "Excess kurtosis": stats.kurtosis(r),
            "Jarque-Bera p-value": stats.jarque_bera(r)[1],
        }
    return pd.DataFrame(out).T


def downside_table(rets: pd.DataFrame, p: float = 0.95) -> pd.DataFrame:
    """semi-deviation, historical VaR and CVaR."""
    a, lab = 1.0 - p, int(round(p * 100))
    out = {}
    for c in rets.columns:
        r = rets[c].dropna()
        var = r.quantile(a)
        out[c] = {
            "Semi-deviation": r[r < 0].std(),
            f"Historical VaR ({lab}%)": var,
            f"Historical CVaR ({lab}%)": r[r <= var].mean(),
            "Max drawdown": drawdown_series((1 + r).cumprod()).min(),
        }
    return pd.DataFrame(out).T


# =============================================================================
# 3. PORTFOLIO OPTIMISATION
# =============================================================================
def _cap_weights(w, cap: float) -> np.ndarray:
    """Scale weights to sum to 1 with no weight above `cap` (water-filling)."""
    w = np.asarray(w, dtype=float).copy()
    w = w / w.sum()
    if cap >= 1.0:
        return w
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = (~over) & (w < cap - 1e-12)
        if not under.any():
            break
        base = w[under].sum()
        w[under] += excess * (w[under] / base if base > 0 else 1.0 / under.sum())
    return w / w.sum()


def _solve(objective, n, cap, starts, extra_cons=()):
    bounds = [(0.0, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra_cons]
    results = []
    for x0 in starts:
        try:
            res = optimize.minimize(objective, x0, method="SLSQP", bounds=bounds,
                                    constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
            results.append(res)
        except Exception:
            continue
    if not results:
        raise RuntimeError("Optimiser failed.")
    ok = [r for r in results if r.success] or results
    return min(ok, key=lambda r: r.fun)


def _pstats(w, mu, cov, rf):
    ret = float(w @ mu)
    vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
    return ret, vol, (ret - rf) / vol if vol > 0 else np.nan


def mean_reversion_weights(prices: pd.DataFrame, lookback: int = 60, cap: float = 1.0) -> np.ndarray:
    """Contrarian tilt: overweight stocks trading below their own moving average (negative z-score)."""
    lb = min(lookback, max(len(prices) // 2, 5))
    ma, sd = prices.rolling(lb).mean().iloc[-1], prices.rolling(lb).std().iloc[-1]
    z = ((prices.iloc[-1] - ma) / sd.replace(0, np.nan)).fillna(0.0).values
    raw = np.clip(-z, 0.0, None)
    if raw.sum() <= 0:
        raw = np.ones(len(raw))
    return _cap_weights(raw, cap)


def portfolio_analysis(prices: pd.DataFrame, rf: float, max_weight: float = 1.0, n_random: int = 3000,
                       n_frontier: int = 40, vol_cap: float | None = None, mr_lookback: int = 60,
                       seed: int = 42) -> dict:
    """
    Markowitz analysis on one horizon (long-only, fully invested).
    Portfolios: Min risk, Max Sharpe, Max return (risk cap), Equal weight, Mean reversion.
    """
    prices = prices.dropna(how="any")
    rets = prices.pct_change().dropna()
    names = list(prices.columns)
    n = len(names)
    if n < 2:
        raise ValueError("Select at least two companies to build a portfolio.")
    if len(rets) < 30:
        raise ValueError("Not enough overlapping data (need at least 30 daily returns).")

    mu = rets.mean().values * TRADING_DAYS
    cov = rets.cov().values * TRADING_DAYS
    cap = max(float(max_weight), 1.0 / n + 1e-9)
    rng = np.random.default_rng(seed)
    w_eq = np.full(n, 1.0 / n)
    starts = [w_eq] + [_cap_weights(rng.dirichlet(np.ones(n)), cap) for _ in range(3)]

    w_min = _solve(lambda w: w @ cov @ w, n, cap, starts).x
    w_sh = _solve(lambda w: -((w @ mu - rf) / np.sqrt(w @ cov @ w + 1e-16)), n, cap, starts).x
    vol_min = np.sqrt(w_min @ cov @ w_min)
    eq_vol = np.sqrt(w_eq @ cov @ w_eq)
    cap_vol = max(float(vol_cap) if vol_cap else eq_vol, vol_min * 1.001)
    risk_con = {"type": "ineq", "fun": lambda w: cap_vol ** 2 - w @ cov @ w}
    w_mr = _solve(lambda w: -(w @ mu), n, cap, [w_min, w_eq, w_sh], extra_cons=[risk_con]).x
    w_rev = mean_reversion_weights(prices, mr_lookback, cap)

    portfolios = {
        "Min risk": _cap_weights(np.clip(w_min, 0, None), cap),
        "Max Sharpe": _cap_weights(np.clip(w_sh, 0, None), cap),
        "Max return (risk cap)": _cap_weights(np.clip(w_mr, 0, None), cap),
        "Equal weight": w_eq,
        "Mean reversion": w_rev,
    }

    # efficient frontier: minimum variance for each target return
    lp = optimize.linprog(-mu, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(0, cap)] * n, method="highs")
    r_hi = float(-lp.fun) if lp.success else float(mu.max())
    r_lo = float(portfolios["Min risk"] @ mu)
    rows, x0 = [], portfolios["Min risk"]
    for t in np.linspace(r_lo, max(r_hi, r_lo + 1e-9), n_frontier):
        con = {"type": "eq", "fun": lambda w, t=t: w @ mu - t}
        try:
            res = _solve(lambda w: w @ cov @ w, n, cap, [x0, w_eq], extra_cons=[con])
        except RuntimeError:
            continue
        if abs(res.x @ mu - t) < 1e-5:
            x0 = res.x
            ret, vol, sh = _pstats(res.x, mu, cov, rf)
            rows.append({"Return": ret, "Volatility": vol, "Sharpe": sh, **dict(zip(names, res.x))})
    frontier = pd.DataFrame(rows)

    # random portfolios (like optimize_method = "random" in the class R script)
    W = rng.dirichlet(np.ones(n), size=n_random)
    if cap < 1.0:
        W = np.array([_cap_weights(w, cap) for w in W])
    c_ret = W @ mu
    c_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    cloud = pd.DataFrame({"Return": c_ret, "Volatility": c_vol, "Sharpe": (c_ret - rf) / c_vol,
                          "Concentration (HHI)": (W ** 2).sum(axis=1)})

    # summary tables
    exp = {k: _pstats(w, mu, cov, rf) for k, w in portfolios.items()}
    daily = {k: pd.Series(rets.values @ w, index=rets.index) for k, w in portfolios.items()}
    real = {k: perf_metrics(s, rf) for k, s in daily.items()}
    summary = pd.DataFrame({
        k: {
            "Expected return": exp[k][0], "Volatility": exp[k][1], "Sharpe ratio": exp[k][2],
            "Realised annual return": real[k]["ann_return"], "Max drawdown": real[k]["max_dd"],
            "Historical VaR (95%, daily)": daily[k].quantile(0.05),
            "Concentration (HHI)": float((portfolios[k] ** 2).sum()),
        } for k in portfolios
    }).T
    weights = pd.DataFrame(portfolios, index=names)
    wealth = pd.DataFrame({k: 100 * (1 + s).cumprod() for k, s in daily.items()})
    assets = pd.DataFrame({"Return": mu, "Volatility": np.sqrt(np.diag(cov))}, index=names)
    return dict(names=names, mu=mu, cov=cov, summary=summary, weights=weights, frontier=frontier,
                cloud=cloud, assets=assets, wealth=wealth, rf=rf, n_obs=len(rets),
                cap_vol=float(cap_vol), corr=rets.corr())


def custom_portfolio(weights, mu, cov, rf) -> dict:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    ret, vol, sh = _pstats(w, np.asarray(mu), np.asarray(cov), rf)
    return {"Expected return": ret, "Volatility": vol, "Sharpe ratio": sh}


def event_study(prices: pd.DataFrame, events, window: int = 5):
    """Return on the event day and over `window` trading days, per company and for an equal-weight portfolio."""
    prices = prices.dropna(how="any")
    rets = prices.pct_change().dropna()
    ew = rets.mean(axis=1)
    idx = prices.index
    day0, win = [], []
    for date, label in events:
        i = idx.searchsorted(pd.Timestamp(date))
        if i <= 0 or i + window >= len(idx):
            continue
        meta = {"Event": label, "Date": idx[i].date()}
        d0 = prices.iloc[i] / prices.iloc[i - 1] - 1
        w = prices.iloc[i + window] / prices.iloc[i - 1] - 1
        ew0 = ew.loc[idx[i]]
        ew_w = (1 + ew.loc[idx[i]:idx[i + window]]).prod() - 1
        day0.append({**meta, **d0.to_dict(), "Equal-weight portfolio": ew0})
        win.append({**meta, **w.to_dict(), "Equal-weight portfolio": ew_w})
    return pd.DataFrame(day0), pd.DataFrame(win)


# =============================================================================
# 4. ALGORITHMIC TRADING
# =============================================================================
STRATEGIES = {
    "sma": "SMA crossover (fast above slow = bullish)",
    "triple": "Triple SMA trend (7 above 14 above 21)",
    "macd": "MACD signal-line crossover (12, 26, 9)",
    "rsi": "RSI mean reversion (14 days: buy below 30, exit above 70)",
    "filtered": "SMA crossover confirmed by MACD, RSI and volume",
}
MODES = {
    "long_short": "Long-short (buy when bullish, sell short otherwise)",
    "long_only": "Long-only (buy when bullish, cash otherwise)",
    "short_only": "Short-only (sell short when bearish, cash otherwise)",
}


def compute_indicators(close: pd.Series, volume: pd.Series | None = None, fast: int = 12,
                       slow: int = 26, rsi_n: int = 14) -> pd.DataFrame:
    df = pd.DataFrame({"price": close})
    df["ret"] = close.pct_change()
    df["sma_fast"] = close.rolling(fast).mean()
    df["sma_slow"] = close.rolling(slow).mean()
    for w in (7, 14, 21):
        df[f"sma{w}"] = close.rolling(w).mean()
    ema_f, ema_s = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema_f - ema_s
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(com=rsi_n - 1, min_periods=rsi_n).mean()
    avg_loss = loss.ewm(com=rsi_n - 1, min_periods=rsi_n).mean()
    df["rsi"] = 100 - 100 / (1 + avg_gain / avg_loss)
    if volume is not None:
        df["volume"] = volume.reindex(close.index)
        df["vol_ma20"] = df["volume"].rolling(20).mean()
    return df


def base_signal(df: pd.DataFrame, strategy: str, rsi_low: float = 30, rsi_high: float = 70) -> pd.Series:
    """1.0 when the strategy is bullish at the close, else 0.0."""
    if strategy == "sma":
        bull = df["sma_fast"] >= df["sma_slow"]
    elif strategy == "triple":
        bull = (df["sma7"] > df["sma14"]) & (df["sma14"] > df["sma21"])
    elif strategy == "macd":
        bull = df["macd"] > df["macd_signal"]
    elif strategy == "rsi":
        s = pd.Series(np.nan, index=df.index)
        s[df["rsi"] < rsi_low] = 1.0
        s[df["rsi"] > rsi_high] = 0.0
        bull = s.ffill().fillna(0.0) == 1.0
    elif strategy == "filtered":
        has_vol = "volume" in df and df["volume"].fillna(0).sum() > 0
        vol_ok = (df["volume"] > df["vol_ma20"] * 0.7) if has_vol else pd.Series(True, index=df.index)
        down_up = (df["sma_fast"].shift(1) <= df["sma_slow"].shift(1)) & (df["sma_fast"] > df["sma_slow"])
        up_down = (df["sma_fast"].shift(1) >= df["sma_slow"].shift(1)) & (df["sma_fast"] < df["sma_slow"])
        bull_c = (df["macd"] > df["macd_signal"]) & (df["rsi"] < 70) & vol_ok
        bear_c = (df["macd"] < df["macd_signal"]) & (df["rsi"] > 30) & vol_ok
        sig = pd.Series(0.0, index=df.index)
        sig[down_up & bull_c] = 1.0
        sig[up_down & bear_c] = -1.0
        bull = sig.replace(0.0, np.nan).ffill().fillna(0.0) == 1.0
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return bull.astype(float)


def desired_position(df: pd.DataFrame, strategy: str, mode: str = "long_only") -> pd.Series:
    """Position wanted at the close of each day (+1 long, 0 flat, -1 short). The trade happens next day."""
    base = base_signal(df, strategy)
    if mode == "long_short":
        return 2.0 * base - 1.0
    if mode == "short_only":
        return base - 1.0
    return base


def _apply_stop(pos: np.ndarray, price: np.ndarray, stop: float) -> np.ndarray:
    """Exit a trade once its loss at the previous close exceeds `stop`; re-enter only on a fresh signal."""
    out, cur, entry, blocked = pos.copy(), 0.0, np.nan, 0.0
    for t in range(len(pos)):
        want = pos[t]
        prev = price[t - 1] if t > 0 else price[0]
        if blocked and want != blocked:
            blocked = 0.0
        if blocked and want == blocked:
            want = 0.0
        elif cur != 0 and want == cur and (prev / entry - 1.0) * cur <= -stop:
            blocked, want = cur, 0.0
        if want != cur:
            if want != 0:
                entry = prev
            cur = want
        out[t] = want
    return out


def _trades(pos: pd.Series, strat_ret: pd.Series) -> pd.DataFrame:
    grp = (pos != pos.shift()).cumsum()
    rows = []
    for _, sub in strat_ret.groupby(grp):
        p = pos.loc[sub.index[0]]
        if p == 0:
            continue
        rows.append({"Entry": sub.index[0].date(), "Exit": sub.index[-1].date(),
                     "Side": "Long" if p > 0 else "Short", "Days": len(sub),
                     "Return": float((1 + sub).prod() - 1)})
    return pd.DataFrame(rows, columns=["Entry", "Exit", "Side", "Days", "Return"])


def run_strategy(close: pd.Series, volume: pd.Series | None, strategy: str, mode: str, rf: float,
                 fast: int = 12, slow: int = 26, cost_bps: float = 0.0, stop_loss: float = 0.0) -> dict:
    """Back-test one strategy on one stock. Indicators are computed on the selected window (as in class)."""
    close = close.dropna()
    ind = compute_indicators(close, volume, fast, slow).dropna(subset=["sma_slow", "ret"])
    if len(ind) < 40:
        raise ValueError("Not enough data for this strategy (need at least 40 trading days after warm-up).")
    desired = desired_position(ind, strategy, mode)
    pos = desired.shift(1)
    keep = pos.notna()
    df, desired, pos = ind[keep].copy(), desired[keep], pos[keep]
    if stop_loss > 0:
        pos = pd.Series(_apply_stop(pos.values, df["price"].values, stop_loss), index=pos.index)
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    df["position"] = pos
    df["strategy_ret"] = pos * df["ret"] - turnover * cost_bps / 10_000.0
    df["wealth_strategy"] = (1 + df["strategy_ret"]).cumprod()
    df["wealth_buyhold"] = (1 + df["ret"]).cumprod()
    df["dd_strategy"] = drawdown_series(df["wealth_strategy"])
    df["dd_buyhold"] = drawdown_series(df["wealth_buyhold"])
    chg = desired.diff().fillna(0.0)
    df["buy"], df["sell"] = chg > 0, chg < 0

    trades = _trades(df["position"], df["strategy_ret"])
    m = perf_metrics(df["strategy_ret"], rf)
    m.update(trades=len(trades), win_rate=float((trades["Return"] > 0).mean()) if len(trades) else np.nan,
             exposure=float((df["position"] != 0).mean()))
    bh = perf_metrics(df["ret"], rf)
    last = float(desired.iloc[-1])
    signal = "Buy (long)" if last > 0 else ("Sell (short)" if last < 0 else "Stay out (cash)")
    return dict(frame=df, metrics=m, buyhold=bh, trades=trades, signal=signal, last_position=last)


def strategy_table(results: dict[str, dict]) -> pd.DataFrame:
    """Turn {label: run_strategy result} into a comparison table."""
    rows = {}
    for label, r in results.items():
        m, b = r["metrics"], r["buyhold"]
        rows[label] = {
            "Strategy return": m["total_return"], "Buy & hold return": b["total_return"],
            "Outperformance": m["total_return"] - b["total_return"],
            "Annualised return": m["ann_return"], "Annualised volatility": m["ann_vol"],
            "Sharpe ratio": m["sharpe"], "Buy & hold Sharpe": b["sharpe"],
            "Max drawdown": m["max_dd"], "Trades": m["trades"], "Win rate": m["win_rate"],
            "Time in market": m["exposure"], "Latest signal": r["signal"],
        }
    return pd.DataFrame(rows).T


# =============================================================================
# 5. ARDL MODEL AND BOUNDS TEST
# =============================================================================
def adf_table(df: pd.DataFrame) -> pd.DataFrame:
    """Augmented Dickey-Fuller tests on levels and first differences."""
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        lv = adfuller(s, regression="c", autolag="AIC")
        d1 = adfuller(s.diff().dropna(), regression="c", autolag="AIC")
        order = "I(0)" if lv[1] < 0.05 else ("I(1)" if d1[1] < 0.05 else "I(2) or higher")
        rows.append({"Variable": c, "ADF stat (level)": lv[0], "p-value (level)": lv[1],
                     "ADF stat (1st diff)": d1[0], "p-value (1st diff)": d1[1], "Order": order})
    return pd.DataFrame(rows).set_index("Variable")


def _lag_label(term: str, labels: dict) -> str:
    m = re.fullmatch(r"(Y|X\d+)\.L(\d+)", term)
    if not m:
        return term
    base, lag = m.group(1), int(m.group(2))
    return f"{labels[base]} (t)" if lag == 0 else f"{labels[base]} (t-{lag})"


def run_ardl(y: pd.Series, X: pd.DataFrame, max_p: int = 4, max_q: int = 4, ic: str = "aic") -> dict:
    """
    ARDL(p, q): p lags of Y and lags 0..q of every X.  All (p, q) up to the maximum are compared on the
    same sample by AIC or BIC, so every explanatory variable you choose stays in the model.
    Also returns long-run multipliers, the bounds test and residual diagnostics.
    """
    from statsmodels.tsa.ardl import ARDL, UECM

    data = pd.concat([y, X], axis=1).dropna()
    if len(data) < 60:
        raise ValueError("Need at least 60 overlapping observations for an ARDL model.")
    names = list(data.columns)
    for c in names[1:]:
        if abs(np.corrcoef(data[names[0]], data[c])[0, 1]) > 0.99999:
            raise ValueError(f"{c} and {names[0]} are essentially the same series, so the model cannot separate them.")
    labels = {"Y": names[0], **{f"X{i}": n for i, n in enumerate(names[1:], 1)}}
    d = data.copy()
    d.columns = ["Y"] + [f"X{i}" for i in range(1, len(names))]
    yy, XX = d["Y"], d[[c for c in d.columns if c != "Y"]]

    hold = max(max_p, max_q)               # same estimation sample for every candidate
    rows, fits = [], {}
    for p in range(1, max_p + 1):
        for q in range(1, max_q + 1):
            try:
                mod = ARDL(yy, p, XX, order=q, trend="c", hold_back=hold)
                rs = mod.fit()
            except Exception:
                continue
            rows.append({"Lags of Y": p, "Lags of each X": q, "AIC": float(rs.aic), "BIC": float(rs.bic)})
            fits[(p, q)] = (mod, rs)
    if not rows:
        raise ValueError("No ARDL specification could be estimated with this data.")
    grid = pd.DataFrame(rows).sort_values(ic.upper()).reset_index(drop=True)
    p_sel, q_sel = int(grid.loc[0, "Lags of Y"]), int(grid.loc[0, "Lags of each X"])
    model, res = fits[(p_sel, q_sel)]
    order = (p_sel, q_sel)
    top_models = grid.head(6).copy()
    top_models.insert(0, "Model", [f"ARDL({a}, {b})" for a, b in zip(top_models["Lags of Y"], top_models["Lags of each X"])])
    top_models = top_models[["Model", "AIC", "BIC"]]

    params = pd.DataFrame({"Coefficient": res.params, "Std error": res.bse, "t-stat": res.tvalues,
                           "p-value": res.pvalues})
    params.index = [_lag_label(i, labels) for i in params.index]

    # long-run multipliers (delta method)
    pidx = list(res.params.index)
    cov = np.asarray(res.cov_params())
    phi_i = [k for k, t in enumerate(pidx) if re.fullmatch(r"Y\.L\d+", t)]
    one_minus = 1.0 - float(res.params.iloc[phi_i].sum()) if phi_i else 1.0
    lr_rows = {}
    for xi in range(1, len(names)):
        b_i = [k for k, t in enumerate(pidx) if re.fullmatch(rf"X{xi}\.L\d+", t)]
        sb = float(res.params.iloc[b_i].sum())
        g = sb / one_minus
        grad = np.zeros(len(pidx))
        grad[b_i] = 1.0 / one_minus
        grad[phi_i] = sb / one_minus ** 2
        se = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
        t = g / se if se > 0 else np.nan
        lr_rows[labels[f"X{xi}"]] = {"Long-run coefficient": g, "Std error": se, "t-stat": t,
                                     "p-value": 2 * (1 - stats.norm.cdf(abs(t))) if np.isfinite(t) else np.nan}
    longrun = pd.DataFrame(lr_rows).T

    # bounds test (Pesaran, Shin and Smith) on the unrestricted error-correction form
    bounds, ect = None, None
    try:
        ures = UECM.from_ardl(model).fit()
        bt = ures.bounds_test(case=3)
        crit = bt.critical_values.iloc[:3].copy()
        crit.index = [f"{int(i)}%" for i in crit.index]
        crit.columns = ["Lower bound I(0)", "Upper bound I(1)"]
        f_stat, lo, up = float(bt.statistic), float(crit.loc["95%"].iloc[0]), float(crit.loc["95%"].iloc[1])
        verdict = ("Cointegration: a long-run relationship exists" if f_stat > up
                   else "No cointegration" if f_stat < lo else "Inconclusive (between the bounds)")
        bounds = dict(f_stat=f_stat, critical=crit, verdict=verdict, level="5%")
        speed = float(ures.params["Y.L1"])
        ect = dict(coef=speed, p=float(ures.pvalues["Y.L1"]),
                   half_life=float(np.log(0.5) / np.log(1 + speed)) if -1 < speed < 0 else np.nan)
    except Exception as exc:  # bounds test not available for this specification
        bounds = dict(error=str(exc))

    resid = res.resid
    diag = {
        "Ljung-Box (10 lags) p-value": float(acorr_ljungbox(resid, lags=[10], return_df=True)["lb_pvalue"].iloc[0]),
        "ARCH-LM (4 lags) p-value": float(het_arch(resid, nlags=4)[1]),
        "Jarque-Bera p-value": float(stats.jarque_bera(resid)[1]),
    }
    n_obs, k = int(res.nobs), len(res.params)
    fitted = pd.DataFrame({"Actual": yy.loc[res.fittedvalues.index], "Fitted": res.fittedvalues})
    return dict(order=order, labels=labels, params=params, longrun=longrun, bounds=bounds, ect=ect,
                diag=diag, fitted=fitted, top_models=top_models, r2=float(res.rsquared),
                adj_r2=float(1 - (1 - res.rsquared) * (n_obs - 1) / max(n_obs - k, 1)),
                aic=float(res.aic), bic=float(res.bic), nobs=n_obs, ic=ic)


# =============================================================================

# =============================================================================
def _ols_table(m, rename=None) -> pd.DataFrame:
    t = pd.DataFrame({"Coefficient": m.params, "Std error": m.bse, "t-stat": m.tvalues, "p-value": m.pvalues})
    if rename:
        t.index = [rename.get(i, i) for i in t.index]
    return t


def run_distributed_lag(y: pd.Series, x: pd.Series, y_name: str, x_name: str, p: int = 2, q: int = 2,
                        include_x0: bool = False, alpha: float = 0.05, test_share: float = 0.3) -> dict:
    """
    Steps:
      unrestricted  Y_t = a + sum phi_i Y(t-i) + sum gamma_j X(t-j) + e
      restricted    Y_t = a + sum phi_i Y(t-i) + e            (all gamma = 0)
      F-test on the restriction, lambda = gamma2/gamma1, mean lag = lambda/(1-lambda),
      weighted mean lag = sum(j * gamma_j) / sum(gamma_j).
    Extras: Koyck geometric-lag model, model comparison, out-of-sample check.
    """
    d = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(d) > 5 and abs(np.corrcoef(d["y"], d["x"])[0, 1]) > 0.99999:
        raise ValueError(f"{x_name} and {y_name} are essentially the same series, so the model cannot separate them.")
    maxlag = max(p, q, 1)
    cols = {"y": d["y"]}
    for i in range(1, maxlag + 1):
        cols[f"y_l{i}"] = d["y"].shift(i)
    for j in range(0, maxlag + 1):
        cols[f"x_l{j}"] = d["x"].shift(j)
    base = pd.DataFrame(cols).dropna()
    if len(base) < 25:
        raise ValueError("Not enough overlapping observations for this lag structure (need at least 25).")

    y_cols = [f"y_l{i}" for i in range(1, p + 1)]
    x_idx = list(range(0 if include_x0 else 1, q + 1))
    x_cols = [f"x_l{j}" for j in x_idx]
    Xu = sm.add_constant(base[y_cols + x_cols], has_constant="add")
    Xr = sm.add_constant(base[y_cols], has_constant="add") if y_cols else pd.DataFrame({"const": 1.0}, index=base.index)
    mu_, mr_ = sm.OLS(base["y"], Xu).fit(), sm.OLS(base["y"], Xr).fit()

    n, k_u, q_res = len(base), Xu.shape[1], len(x_cols)
    df2 = n - k_u
    F = ((mr_.ssr - mu_.ssr) / q_res) / (mu_.ssr / df2)
    pval, fcrit = float(stats.f.sf(F, q_res, df2)), float(stats.f.ppf(1 - alpha, q_res, df2))

    gam = mu_.params[x_cols]
    gam_se = mu_.bse[x_cols]
    lags = np.array(x_idx, dtype=float)
    sum_g = float(gam.sum())
    lam = float(gam.iloc[1] / gam.iloc[0]) if len(gam) >= 2 and gam.iloc[0] != 0 else np.nan
    mean_lag_lambda = lam / (1 - lam) if np.isfinite(lam) and lam != 1 else np.nan
    weighted_lag = float((lags * gam.values).sum() / sum_g) if sum_g != 0 else np.nan
    sum_phi = float(mu_.params[y_cols].sum()) if y_cols else 0.0
    lag_weights = pd.DataFrame({
        "Lag": x_idx, "Coefficient": gam.values, "Std error": gam_se.values,
        "p-value": mu_.pvalues[x_cols].values,
        "CI low": gam.values - 1.96 * gam_se.values, "CI high": gam.values + 1.96 * gam_se.values,
    })

    # Koyck geometric-lag model:  Y_t = a + b X_t + lambda Y(t-1) + u
    mk = sm.OLS(base["y"], sm.add_constant(base[["x_l0", "y_l1"]])).fit()
    k_lam, k_b = float(mk.params["y_l1"]), float(mk.params["x_l0"])
    valid = 0 < k_lam < 1
    koyck = dict(lam=k_lam, b=k_b, lam_p=float(mk.pvalues["y_l1"]), b_p=float(mk.pvalues["x_l0"]),
                 mean_lag=k_lam / (1 - k_lam) if valid else np.nan,
                 median_lag=float(np.log(0.5) / np.log(k_lam)) if valid else np.nan,
                 long_run=k_b / (1 - k_lam) if k_lam != 1 else np.nan, valid=valid)

    def _row(m, label):
        return {"Model": label, "R-squared": m.rsquared, "Adj. R-squared": m.rsquared_adj,
                "AIC": m.aic, "BIC": m.bic, "Observations": int(m.nobs)}
    comparison = pd.DataFrame([_row(mu_, "Distributed lag"), _row(mk, "Koyck geometric lag"),
                               _row(mr_, "Restricted (no X lags)")]).set_index("Model")

    # out-of-sample check: fit on the first part, predict the last `test_share`
    s = int(n * (1 - test_share))
    oos, oos_obs = None, 0
    if s > k_u + 10 and n - s > 10:
        tr_u = sm.OLS(base["y"].iloc[:s], Xu.iloc[:s]).fit()
        tr_r = sm.OLS(base["y"].iloc[:s], Xr.iloc[:s]).fit()
        act = base["y"].iloc[s:]
        pu, pr = Xu.iloc[s:] @ tr_u.params, Xr.iloc[s:] @ tr_r.params
        naive = pd.Series(base["y"].iloc[:s].mean(), index=act.index)
        rm = lambda e: float(np.sqrt(np.mean((act - e) ** 2)))
        hit = lambda e: float((np.sign(e) == np.sign(act)).mean())
        oos = pd.DataFrame({
            "RMSE": [rm(pu), rm(pr), rm(naive)],
            "Direction hit-rate": [hit(pu), hit(pr), hit(naive)],
        }, index=["With lagged X (unrestricted)", "Without X (restricted)", "Naive (training mean)"])
        oos_obs = len(act)

    rename = {"const": "Intercept", **{f"y_l{i}": f"{y_name} (t-{i})" for i in range(1, maxlag + 1)},
              **{f"x_l{j}": (f"{x_name} (t)" if j == 0 else f"{x_name} (t-{j})") for j in range(0, maxlag + 1)}}
    bg = acorr_breusch_godfrey(mu_, nlags=2)
    return dict(
        unrestricted=_ols_table(mu_, rename), restricted=_ols_table(mr_, rename), koyck_table=_ols_table(mk, rename),
        f=dict(stat=float(F), crit=fcrit, p=pval, df1=q_res, df2=int(df2), alpha=alpha, sse_u=float(mu_.ssr),
               sse_r=float(mr_.ssr), reject=bool(F > fcrit)),
        gammas=lag_weights, lam=lam, mean_lag_lambda=float(mean_lag_lambda), weighted_mean_lag=weighted_lag,
        long_run=float(sum_g / (1 - sum_phi)) if sum_phi != 1 else np.nan, sum_gamma=sum_g,
        koyck=koyck, comparison=comparison, oos=oos, oos_obs=oos_obs, n=n, r2=float(mu_.rsquared), adj_r2=float(mu_.rsquared_adj),
        dw=float(sm.stats.durbin_watson(mu_.resid)), bg_p=float(bg[1]),
        fitted=pd.DataFrame({"Actual": base["y"], "Fitted": mu_.fittedvalues}),
    )


# =============================================================================
# 7. VAR, JOHANSEN TEST, VECM
# =============================================================================
def _safe_cols(df: pd.DataFrame):
    mapping = {c: f"v{i}" for i, c in enumerate(df.columns)}
    return df.rename(columns=mapping), {v: k for k, v in mapping.items()}


def run_var(returns: pd.DataFrame, maxlags: int = 5, ic: str = "aic", irf_h: int = 10, mc_reps: int = 200) -> dict:
    """VAR on stationary returns: lag selection, Granger causality, impulse responses, variance decomposition."""
    from statsmodels.tsa.api import VAR

    d, inv = _safe_cols(returns.dropna())
    if len(d) < 60:
        raise ValueError("Need at least 60 overlapping observations for a VAR.")
    model = VAR(d)
    so = model.select_order(maxlags)
    lag_table = pd.DataFrame({k.upper(): v for k, v in so.ics.items()})
    lag_table.index.name = "Lags"
    p = max(int(so.selected_orders[ic]), 1)
    res = model.fit(p)
    cols = list(d.columns)

    granger = pd.DataFrame(np.nan, index=cols, columns=cols)       # row = caused, column = cause
    for a in cols:
        for b in cols:
            if a != b:
                granger.loc[a, b] = float(res.test_causality(a, [b], kind="f").pvalue)
    granger.index = [inv[c] for c in cols]
    granger.columns = [inv[c] for c in cols]

    irf = res.irf(irf_h)
    orth = np.asarray(irf.orth_irfs)
    lo = up = None
    try:
        lo, up = irf.errband_mc(orth=True, repl=mc_reps, signif=0.05, seed=123)
    except Exception:
        pass
    fe = pd.DataFrame(res.fevd(irf_h).decomp[:, -1, :] * 100, index=[inv[c] for c in cols],
                      columns=[f"Shock to {inv[c]}" for c in cols])

    coef = res.params.copy()
    rn = {}
    for t in coef.index:
        m = re.fullmatch(r"L(\d+)\.(v\d+)", t)
        rn[t] = f"{inv[m.group(2)]} (t-{m.group(1)})" if m else "Intercept"
    coef.index = [rn[t] for t in coef.index]
    pv = res.pvalues.copy()
    pv.index = coef.index
    coef.columns = pv.columns = [inv[c] for c in coef.columns]
    return dict(lag_table=lag_table, selected=p, ic=ic, granger=granger, irf=orth, irf_lo=lo, irf_hi=up,
                names=[inv[c] for c in cols], fevd=fe, coef=coef, pvalues=pv,
                min_root=float(np.abs(res.roots).min()), stable=bool(res.is_stable()), nobs=int(res.nobs),
                aic=float(res.aic), bic=float(res.bic))


def run_johansen(levels: pd.DataFrame, k_ar_diff: int, det_order: int = 0) -> dict:
    """Johansen trace and maximum-eigenvalue tests on log prices."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    jo = coint_johansen(levels.values.astype(float), det_order, k_ar_diff)
    k = levels.shape[1]
    rows, rank = [], k
    for r in range(k):
        rej = bool(jo.lr1[r] > jo.cvt[r, 1])
        rows.append({"Null hypothesis": "r = 0 (no cointegration)" if r == 0 else f"r <= {r}",
                     "Trace statistic": jo.lr1[r], "Trace 5% critical": jo.cvt[r, 1],
                     "Max-eigen statistic": jo.lr2[r], "Max-eigen 5% critical": jo.cvm[r, 1],
                     "Trace test (5%)": "Reject" if rej else "Cannot reject"})
        if not rej and rank == k:
            rank = r
    return dict(table=pd.DataFrame(rows).set_index("Null hypothesis"), rank=int(rank), k_ar_diff=k_ar_diff)


def select_vecm_lag(levels: pd.DataFrame, maxlags: int = 5, ic: str = "aic") -> int:
    from statsmodels.tsa.vector_ar.vecm import select_order
    so = select_order(levels.values.astype(float), maxlags=maxlags, deterministic="co")
    return int(so.selected_orders[ic])


def run_vecm(levels: pd.DataFrame, k_ar_diff: int, rank: int, steps: int = 10) -> dict:
    """Vector error-correction model on log prices (constant outside the cointegrating relation)."""
    from statsmodels.tsa.vector_ar.vecm import VECM

    d, inv = _safe_cols(levels)
    names = [inv[c] for c in d.columns]
    res = VECM(d, k_ar_diff=k_ar_diff, coint_rank=rank, deterministic="co").fit()
    ect_cols = [f"ECT{i + 1}" for i in range(rank)]
    alpha = pd.DataFrame({"Adjustment (alpha)": res.alpha[:, 0], "Std error": res.stderr_alpha[:, 0],
                          "p-value": res.pvalues_alpha[:, 0]}, index=names)
    beta = pd.DataFrame(res.beta, index=names, columns=ect_cols)
    ect = pd.DataFrame(d.values @ res.beta, index=d.index, columns=ect_cols)
    fc, lo, up = res.predict(steps=steps, alpha=0.05)
    future = pd.bdate_range(d.index[-1] + pd.Timedelta(days=1), periods=steps)
    mk = lambda a: pd.DataFrame(np.exp(a), index=future, columns=names)
    return dict(alpha=alpha, beta=beta, ect=ect, forecast=mk(fc), lower=mk(lo), upper=mk(up),
                names=names, rank=rank, k_ar_diff=k_ar_diff, nobs=int(res.nobs))


# =============================================================================
# 8. GARCH FAMILY
# =============================================================================
GARCH_SPECS = {
    "ARCH(1)": dict(vol="ARCH", p=1),
    "GARCH(1,1)": dict(vol="GARCH", p=1, q=1),
    "GJR-GARCH(1,1)": dict(vol="GARCH", p=1, o=1, q=1),
    "EGARCH(1,1)": dict(vol="EGARCH", p=1, o=1, q=1),
}
GARCH_DISTS = {"Normal": "normal", "Student-t": "t", "Skewed Student-t": "skewt"}
_GARCH_LABELS = {"mu": "Mean (mu)", "omega": "omega (constant)", "alpha[1]": "alpha (ARCH effect)",
                 "beta[1]": "beta (GARCH effect)", "gamma[1]": "gamma (leverage / asymmetry)",
                 "nu": "nu (t degrees of freedom)", "lambda": "lambda (skewness)"}


def arch_lm_test(returns: pd.Series, nlags: int = 5):
    r = returns.dropna()
    stat, p, _, _ = het_arch(r - r.mean(), nlags=nlags)
    return float(stat), float(p)


def fit_garch(returns: pd.Series, spec: str = "GARCH(1,1)", dist: str = "t", horizon: int = 10) -> dict:
    """Fit one volatility model on daily returns (scaled to %) and forecast volatility."""
    from arch import arch_model

    r = returns.dropna() * 100.0
    if len(r) < 120:
        raise ValueError("GARCH needs at least ~120 daily returns; choose a longer horizon.")
    am = arch_model(r, mean="Constant", dist=dist, rescale=False, **GARCH_SPECS[spec])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off")
        try:
            fv = res.forecast(horizon=horizon, reindex=False).variance.values[-1]
        except Exception:
            fv = res.forecast(horizon=horizon, method="simulation", simulations=500, reindex=False).variance.values[-1]

    pr = res.params
    a, b, g = pr.get("alpha[1]", 0.0), pr.get("beta[1]", 0.0), pr.get("gamma[1]", 0.0)
    persistence = b if spec.startswith("EGARCH") else (a + b + g / 2 if spec.startswith("GJR") else a + b)
    long_run = np.nan
    if not spec.startswith("EGARCH") and persistence < 1:
        long_run = float(np.sqrt(pr["omega"] / (1 - persistence) * TRADING_DAYS))
    half_life = float(np.log(0.5) / np.log(persistence)) if 0 < persistence < 1 else np.nan
    table = pd.DataFrame({"Estimate": res.params, "Std error": res.std_err, "t-stat": res.tvalues,
                          "p-value": res.pvalues})
    table.index = [_GARCH_LABELS.get(i, i) for i in table.index]
    sr = res.std_resid.dropna()
    diag = {"Ljung-Box on squared std. residuals (10 lags) p-value":
            float(acorr_ljungbox(sr ** 2, lags=[10], return_df=True)["lb_pvalue"].iloc[0]),
            "ARCH-LM on std. residuals (5 lags) p-value": float(het_arch(sr, nlags=5)[1])}
    return dict(spec=spec, dist=dist, table=table, aic=float(res.aic), bic=float(res.bic),
                loglik=float(res.loglikelihood), persistence=float(persistence), half_life=half_life,
                long_run_vol=long_run, cond_vol=res.conditional_volatility * np.sqrt(TRADING_DAYS),
                forecast_vol=np.sqrt(np.asarray(fv)) * np.sqrt(TRADING_DAYS), diag=diag, nobs=int(res.nobs))


def garch_compare(returns: pd.Series, dist: str = "t") -> pd.DataFrame:
    """Fit every specification and rank by BIC (lower is better)."""
    rows = {}
    for spec in GARCH_SPECS:
        try:
            f = fit_garch(returns, spec, dist, horizon=5)
            rows[spec] = {"Log-likelihood": f["loglik"], "AIC": f["aic"], "BIC": f["bic"],
                          "Persistence": f["persistence"], "Long-run volatility (annual)": f["long_run_vol"],
                          "Current volatility (annual)": float(f["cond_vol"].iloc[-1])}
        except Exception:
            rows[spec] = {k: np.nan for k in ["Log-likelihood", "AIC", "BIC", "Persistence",
                                              "Long-run volatility (annual)", "Current volatility (annual)"]}
    return pd.DataFrame(rows).T


def garch_panel(returns: pd.DataFrame, spec: str = "GARCH(1,1)", dist: str = "t"):
    """Conditional volatility of every selected company from the same model."""
    vols, rows = {}, {}
    for c in returns.columns:
        try:
            f = fit_garch(returns[c], spec, dist, horizon=5)
            vols[c] = f["cond_vol"]
            rows[c] = {"Current volatility (annual)": float(f["cond_vol"].iloc[-1]),
                       "Long-run volatility (annual)": f["long_run_vol"], "Persistence": f["persistence"],
                       "Forecast, 5 days ahead (annual)": float(f["forecast_vol"][-1])}
        except Exception:
            rows[c] = {"Current volatility (annual)": np.nan, "Long-run volatility (annual)": np.nan,
                       "Persistence": np.nan, "Forecast, 5 days ahead (annual)": np.nan}
    return pd.DataFrame(vols), pd.DataFrame(rows).T


# =============================================================================
# 9. SCORECARD
# =============================================================================
def rank_scorecard(rr: pd.DataFrame, best_sharpe: pd.Series | None = None, vol_ratio: pd.Series | None = None) -> pd.DataFrame:
    """Average rank across Sharpe, return, volatility and drawdown (1 = best). Transparent, rule-based."""
    ranks = pd.DataFrame({
        "Sharpe ratio": rr["Sharpe ratio"].rank(ascending=False),
        "Annualised return": rr["Annualised return"].rank(ascending=False),
        "Annualised volatility": rr["Annualised volatility"].rank(ascending=True),
        "Max drawdown": rr["Max drawdown"].rank(ascending=False),
    })
    out = rr[["Annualised return", "Annualised volatility", "Sharpe ratio", "Max drawdown"]].copy()
    if best_sharpe is not None:
        out["Best algo Sharpe"] = best_sharpe
    if vol_ratio is not None:
        out["Volatility now vs long run"] = vol_ratio
    out["Average rank"] = ranks.mean(axis=1)
    out["Overall rank"] = out["Average rank"].rank(method="min").astype(int)
    return out.sort_values("Overall rank")
