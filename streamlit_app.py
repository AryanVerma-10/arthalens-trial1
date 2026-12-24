"""
streamlit_app.py  -  ArthaLens, the Streamlit front end.

Run locally:   streamlit run streamlit_app.py
Names, company lists and events live in fa_config.py; all maths lives in fa_analytics.py.
"""
from __future__ import annotations

import functools
import hashlib
import html
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import fa_analytics as fa
import fa_config as cfg
import al_extras as x

st.set_page_config(page_title=f"{cfg.APP_TITLE} | {x.TAGLINE}", page_icon="📈", layout="wide")

# =============================================================================
# Look and feel
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');
.block-container{padding-top:3.6rem;max-width:1400px}
.hero{display:flex;justify-content:space-between;align-items:flex-end;gap:2rem;flex-wrap:wrap;
      padding-bottom:1rem;margin-bottom:.9rem;border-bottom:1px solid rgba(127,127,127,.28)}
.hero h1{font-family:'Source Serif 4',Georgia,serif;font-weight:700;font-size:2.7rem;line-height:1.05;
         margin:0;padding:0;letter-spacing:-.012em}
.hero .tag{margin:.5rem 0 0;font-size:1.02rem;opacity:.8;max-width:40rem;line-height:1.45}
.credit{display:grid;grid-template-columns:auto 1fr;gap:.25rem 1.1rem;margin:0;font-size:.92rem;max-width:34rem}
.credit dt{opacity:.62}
.credit dd{margin:0;font-weight:600}
.quote-strip{display:flex;flex-wrap:wrap;gap:.5rem;margin:.1rem 0 .35rem}
.quote{border:1px solid rgba(127,127,127,.32);border-radius:6px;padding:.4rem .8rem;min-width:9rem}
.quote .qn{font-size:.78rem;opacity:.72;white-space:nowrap}
.quote .qp{font-size:1.12rem;font-weight:650;font-variant-numeric:tabular-nums}
.quote .qc{font-size:.82rem;font-weight:600;font-variant-numeric:tabular-nums}
.qc.up{color:#14946b}.qc.dn{color:#d2433a}
.foot{opacity:.72;font-size:.85rem;margin-top:2.2rem;border-top:1px solid rgba(127,127,127,.28);padding-top:.8rem}
div[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
           "#8E6BBF", "#7A8794", "#B5651D", "#1B9AAA", "#A6A63A", "#C14B7B"]
UP, DOWN = "#14946b", "#d2433a"
GRID = "rgba(127,127,127,.18)"

LABEL_TO_TICKER = {label: tk for grp in cfg.UNIVERSE.values() for label, tk in grp.items()}
TICKER_TO_LABEL = {tk: label for label, tk in LABEL_TO_TICKER.items()}
STRAT_SHORT = {"sma": "SMA crossover", "triple": "Triple SMA", "macd": "MACD", "rsi": "RSI",
               "filtered": "SMA + MACD + RSI + volume"}
MODE_SHORT = {"long_short": "long-short", "long_only": "long-only", "short_only": "short-only"}
HZ_SHORT_FIRST = ["1 Year", "5 Years", "Since Jan 2021", "Custom range"]
HZ_LONG_FIRST = ["5 Years", "1 Year", "Since Jan 2021", "Custom range"]

F_RR = {"Start price": "{:,.2f}", "End price": "{:,.2f}", "Total return": "{:.1%}", "Annualised return": "{:.1%}",
        "Annualised volatility": "{:.1%}", "Sharpe ratio": "{:.2f}", "Max drawdown": "{:.1%}",
        "Beta vs benchmark": "{:.2f}"}
F_ALGO = {"Strategy return": "{:.1%}", "Buy & hold return": "{:.1%}", "Outperformance": "{:+.1%}",
          "Annualised return": "{:.1%}", "Annualised volatility": "{:.1%}", "Sharpe ratio": "{:.2f}",
          "Buy & hold Sharpe": "{:.2f}", "Max drawdown": "{:.1%}", "Trades": "{:.0f}", "Win rate": "{:.0%}",
          "Time in market": "{:.0%}"}


# =============================================================================
# Small helpers
# =============================================================================
class Ctx:
    """Everything the tabs need: data, settings and a key helper for unique widget keys."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def k(self, name: str) -> str:
        return f"{name}_{self.sig}"


def section(fn):
    """Run a tab as an independent fragment and show a friendly error instead of crashing the app."""
    @functools.wraps(fn)
    def safe(ctx):
        try:
            x.begin(fn.__name__)
            fn(ctx)
        except ValueError as exc:  # not enough data, same series chosen twice, and similar
            st.warning(str(exc))
            with st.expander("Technical details"):
                st.exception(exc)
        except Exception as exc:  # keep the other tabs alive
            st.error(f"This section could not be computed: {exc}")
            with st.expander("Technical details"):
                st.exception(exc)
    return st.fragment(safe)


def pc(x, d=1):
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def nm(x, d=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:,.{d}f}"


def signif(p):
    return "significant at 1%" if p < .01 else "significant at 5%" if p < .05 else \
        "significant at 10%" if p < .10 else "not significant"


def show_df(df, fmt=None, **kw):
    if fmt:
        fmt = {k: v for k, v in fmt.items() if k in df.columns}
        st.dataframe(df.style.format(fmt, na_rep="n/a"), **kw)
    else:
        st.dataframe(df, **kw)
    x.table(df, fmt)


def fig_style(fig, title=None, height=430, hover="x unified"):
    has_legend = sum(1 for t in fig.data if t.showlegend is not False) > 1
    top = (112 if has_legend else 62) if title else (48 if has_legend else 18)
    layout = dict(height=height, margin=dict(l=8, r=8, t=top, b=8), hovermode=hover,
                  legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
    if title:
        layout["title"] = dict(text=title, x=0, y=0.985, yanchor="top", font=dict(size=15))
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def show(fig, ctx, name):
    st.plotly_chart(fig, key=ctx.k(name))
    x.chart(fig, name)


def lines_fig(df, title=None, height=430, ytitle=None, colors=None, widths=None, dashes=None):
    fig = go.Figure()
    colors = colors or PALETTE
    for i, c in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=str(c), mode="lines",
                                 line=dict(width=(widths or {}).get(c, 1.8), color=colors[i % len(colors)],
                                           dash=(dashes or {}).get(c, "solid"))))
    fig_style(fig, title, height)
    if ytitle:
        fig.update_yaxes(title=ytitle)
    return fig


def sl(ctx, df, hz):
    """Slice date-indexed data to a time window (1 year, 5 years, since Jan 2021 or the sidebar's custom range)."""
    return fa.slice_horizon(df, hz, ctx.custom)


def hz_label(ctx, hz):
    if hz == "Custom range":
        a, b = ctx.custom
        return f"{a:%d %b %Y} to {b:%d %b %Y}"
    return {"1 Year": "the last year", "5 Years": "the last five years",
            "Since Jan 2021": "the period since January 2021"}.get(hz, hz.lower())


def pick_window(ctx, key, options, where=None, index=0, wide=False):
    """Time-window picker. 'Custom range' uses the start and end dates chosen in the sidebar."""
    box = where if where is not None else st
    if wide:
        hz = box.radio("Time window", options, index=index, horizontal=True, key=ctx.k(key))
    else:
        hz = box.selectbox("Time window", options, index=index, key=ctx.k(key))
    if hz == "Custom range":
        a, b = ctx.custom
        box.caption(f"{a:%d %b %Y} to {b:%d %b %Y}. Change the dates in the sidebar.")
    return hz


def window(ctx, hz):
    """Prices on the dates every selected company trades, for one time window."""
    p = sl(ctx, ctx.prices, hz).dropna(how="any")
    if len(p) < 60:
        raise ValueError("Fewer than 60 common trading days in this window. Pick a longer window or other companies.")
    return p


def own_window(ctx, name, hz):
    """One company's own history (price, volume) for a window, regardless of the other companies."""
    s = sl(ctx, ctx.prices[name].dropna(), hz)
    v = ctx.volume[name].reindex(s.index) if name in getattr(ctx.volume, "columns", []) else None
    return s, v


def get_series(ctx, label):
    """A company from the sidebar selection, or an economic factor downloaded on demand."""
    if label in ctx.prices.columns:
        return ctx.prices[label].dropna()
    tk = cfg.FACTORS[label]
    close, _, missing = load_market((tk,), ctx.data_start, ctx.day_key)
    if tk not in close.columns:
        raise ValueError(f"Could not download {label} ({tk}) from Yahoo Finance.")
    return close[tk].dropna().rename(label)


def ticker_of(ctx, label):
    return ctx.tick_map.get(label) or cfg.FACTORS.get(label) or label


def duplicate_of_y(ctx, y_label, x_labels):
    """X choices that are the same Yahoo series as Y (for example Nifty 50 picked twice)."""
    ty = ticker_of(ctx, y_label)
    return [x for x in x_labels if ticker_of(ctx, x) == ty]


def x_pool(ctx):
    return list(ctx.prices.columns) + (list(cfg.FACTORS) if ctx.live else [])


# =============================================================================
# Cached wrappers (so changing one widget does not recompute everything)
# =============================================================================
_cache = st.cache_data(show_spinner=False)
c_risk = _cache(fa.risk_return_table)
c_portfolio = _cache(fa.portfolio_analysis)
c_events = _cache(fa.event_study)
c_strategy = _cache(fa.run_strategy)
c_ardl = _cache(fa.run_ardl)
c_dlm = _cache(fa.run_distributed_lag)
c_var = _cache(fa.run_var)
c_joh = _cache(fa.run_johansen)
c_vecm = _cache(fa.run_vecm)
c_vecm_lag = _cache(fa.select_vecm_lag)
c_garch = _cache(fa.fit_garch)
c_gcompare = _cache(fa.garch_compare)
c_gpanel = _cache(fa.garch_panel)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def load_market(tickers: tuple, start: str, day_key: str):
    return fa.download_market_data(list(tickers), start)


# =============================================================================
# Sidebar and data loading
# =============================================================================
def _apply_preset():
    choice = st.session_state.get("preset")
    if choice in cfg.PRESETS:
        st.session_state["companies"] = [l for l in cfg.PRESETS[choice] if l in LABEL_TO_TICKER]


def parse_tickers(raw: str):
    out = []
    for t in raw.replace(";", ",").replace("\n", ",").split(","):
        t = t.strip().upper()
        if t and t not in out:
            out.append(t)
    return out


def parse_range(val):
    """Turn the date-picker value into (start, end); copes with the moment when only the start is picked."""
    if isinstance(val, (tuple, list)):
        if len(val) == 0:
            return None
        a, b = (val[0], val[1]) if len(val) > 1 else (val[0], date.today())
    else:
        a, b = val, date.today()
    return (a, b) if a <= b else (b, a)


def data_start_for(rng):
    """Download window start: the default, or earlier if the custom range begins before it."""
    start = pd.Timestamp(cfg.DATA_START)
    if rng is not None:
        start = min(start, pd.Timestamp(rng[0]) - pd.Timedelta(days=10))
    return start.strftime("%Y-%m-%d")


def sidebar():
    if "companies" not in st.session_state:
        st.session_state["companies"] = [l for l in cfg.PRESETS[cfg.DEFAULT_PRESET] if l in LABEL_TO_TICKER]
    with st.sidebar:
        st.markdown(f"### {cfg.APP_TITLE}")
        x.search()
        source = st.radio("Data source", ["Yahoo Finance (live)", "Upload my own file"], key="source")
        labels, custom, bench_label, uploaded = [], [], cfg.DEFAULT_BENCHMARK, None
        if source.startswith("Yahoo"):
            st.selectbox("Start from a preset", list(cfg.PRESETS), key="preset", on_change=_apply_preset)
            labels = st.multiselect(
                "Companies", options=list(LABEL_TO_TICKER), key="companies",
                format_func=lambda l: f"{l} ({LABEL_TO_TICKER[l]})",
                help="Type to search. Pick as many as you like (the first 15 are used).")
            raw = st.text_input("Add any other Yahoo Finance tickers", key="custom",
                                placeholder="e.g. RELIANCE.NS, AAPL, ^NSEI",
                                help="Indian stocks end in .NS, for example PNB.NS. Any symbol on finance.yahoo.com works.")
            custom = parse_tickers(raw)
            keys = list(cfg.BENCHMARKS)
            bench_label = st.selectbox("Benchmark", keys, index=keys.index(cfg.DEFAULT_BENCHMARK), key="bench")
        else:
            uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"],
                                        help="First column = date, every other column = the price of one company.")
        today = date.today()
        rng = st.date_input("Custom date range", value=((pd.Timestamp(today) - pd.DateOffset(years=2)).date(), today),
                            min_value=date(2005, 1, 1), max_value=today, key="custom_range", format="DD/MM/YYYY",
                            help="Used whenever a tab's time window is set to 'Custom range'. A start date before "
                                 "Nov 2020 makes the app download extra history.")
        rf_pct = st.number_input("Risk-free rate (% a year)", 0.0, 25.0, float(cfg.DEFAULT_RF_PERCENT), 0.25,
                                 key="rf", help="Used for Sharpe ratios.")
        if st.button("Refresh data", help="Clear the cache and download fresh prices"):
            st.cache_data.clear()
            st.rerun()
    return source, labels, custom, bench_label, uploaded, rf_pct / 100.0, parse_range(rng)


def load_everything(source, labels, custom, bench_label, uploaded, data_start):
    """Return prices, volume, benchmark, notes, missing tickers, a live-data flag, a day key and the tickers requested."""
    day_key = date.today().isoformat()
    if source.startswith("Upload"):
        if uploaded is None:
            x.say(st.info, "Upload a CSV or Excel file in the sidebar: first column = date, other columns = prices.")
            st.stop()
        prices = fa.read_price_file(uploaded)
        return prices, pd.DataFrame(index=prices.index), None, [], [], False, day_key, [], {c: c for c in prices.columns}

    tickers = list(dict.fromkeys([LABEL_TO_TICKER[l] for l in labels] + custom))
    if not tickers:
        x.say(st.info, "Pick at least one company in the sidebar to begin.")
        st.stop()
    notes = []
    if len(tickers) > 15:
        notes.append("Only the first 15 companies are used to keep the app fast.")
        tickers = tickers[:15]
    bench_tk = cfg.BENCHMARKS.get(bench_label)
    request = tickers + ([bench_tk] if bench_tk and bench_tk not in tickers else [])

    try:
        with st.spinner("Fetching live prices from Yahoo Finance..."):
            close, volume, missing = load_market(tuple(request), data_start, day_key)
    except Exception as exc:
        close, volume, missing = pd.DataFrame(), pd.DataFrame(), list(request)
        notes.append(f"Live download failed: {exc}")
    if missing:  # fall back to the saved backup file, if the repo has one
        snap = fa.read_snapshot()
        if snap is not None:
            sc, sv = snap
            use = [t for t in missing if t in sc.columns]
            if use:
                close = pd.concat([close, sc[use]], axis=1)
                volume = pd.concat([volume, sv.reindex(columns=[t for t in use if t in sv.columns])], axis=1)
                missing = [t for t in missing if t not in use]
                notes.append(f"Used the saved backup data (last date {sc.index.max():%d %b %Y}) for: {', '.join(use)}.")
    have = [t for t in tickers if t in close.columns]
    if not have:
        st.error("Yahoo Finance returned no data for the selected companies. This usually clears in a minute or two. "
                 "Click 'Refresh data', check the ticker spelling, or upload a file with prices instead.")
        st.stop()
    lost = [t for t in tickers if t not in have]
    if lost:
        notes.append(f"No data returned for: {', '.join(lost)}. The ticker may be mistyped, delisted or temporarily unavailable on Yahoo Finance.")

    pretty = {t: TICKER_TO_LABEL.get(t, t) for t in request}
    prices = close[have].rename(columns=pretty)
    vol = volume.reindex(index=prices.index, columns=[t for t in have if t in volume.columns]).rename(columns=pretty)
    bench = None
    if bench_tk and bench_tk in close.columns:
        bench = close[bench_tk].dropna().rename(bench_label)
    elif bench_tk:
        notes.append(f"The benchmark ({bench_label}) could not be downloaded, so beta is not shown.")
    return prices, vol, bench, notes, lost, True, day_key, request, {pretty[t]: t for t in have}


# =============================================================================
# Header
# =============================================================================
def quote_strip(prices):
    px = prices.ffill()
    if len(px) < 2:
        return
    last, prev = px.iloc[-1], px.iloc[-2]
    chips = []
    for c in prices.columns:
        chg = last[c] / prev[c] - 1
        cls, sign = ("up", "+") if chg >= 0 else ("dn", "")
        chips.append(f'<div class="quote"><div class="qn">{html.escape(str(c))}</div>'
                     f'<div class="qp">{last[c]:,.2f}</div><div class="qc {cls}">{sign}{chg * 100:.2f}%</div></div>')
    st.markdown(f'<div class="quote-strip">{"".join(chips)}</div>', unsafe_allow_html=True)
    st.caption(f"Latest trading day in the data: {prices.index.max():%d %b %Y}. Prices are dividend- and split-adjusted "
               "closes from Yahoo Finance and can be delayed.")


# =============================================================================
# Tab 1: Overview
# =============================================================================
@section
def tab_overview(ctx):
    hz = pick_window(ctx, "ov_hz", fa.HORIZONS, index=1, wide=True)
    p = window(ctx, hz)
    bench = ctx.bench.loc[p.index[0]:p.index[-1]] if ctx.bench is not None else None
    rets = fa.simple_returns(p)
    rr = c_risk(p, ctx.rf, bench)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Companies", len(p.columns))
    k2.metric("Trading days", f"{len(p):,}")
    k3.metric("From", f"{p.index[0]:%d %b %Y}")
    k4.metric("To", f"{p.index[-1]:%d %b %Y}")
    best = rr["Sharpe ratio"].astype(float).idxmax()
    k5.metric("Best Sharpe ratio", f"{rr.loc[best, 'Sharpe ratio']:.2f}", best, delta_color="off")

    show_df(x.ratios(p, bench, ctx.rf), x.F_RATIO)
    o1, o2 = st.columns(2)
    show_ev = o1.toggle("Mark major economic events", value=True, key=ctx.k("ov_ev"))
    show_bm = o2.toggle("Overlay the benchmark", value=bench is not None, disabled=bench is None, key=ctx.k("ov_bm"))

    reb = p / p.iloc[0] * 100
    fig = lines_fig(reb, "Price performance, rebased to 100", 460)
    if show_bm and bench is not None:
        b = bench.dropna()
        b = b / b.iloc[0] * 100
        fig.add_trace(go.Scatter(x=b.index, y=b, name=f"{b.name} (benchmark)", mode="lines",
                                 line=dict(width=1.6, dash="dot", color="rgba(127,127,127,.95)")))
    if show_ev:
        ev = [(pd.Timestamp(d), l) for d, l in cfg.EVENTS if p.index[0] <= pd.Timestamp(d) <= p.index[-1]]
        for d, _ in ev:
            fig.add_shape(type="line", x0=d, x1=d, y0=0, y1=1, yref="paper",
                          line=dict(color="rgba(127,127,127,.5)", width=1, dash="dot"))
        if ev:
            fig.add_trace(go.Scatter(
                x=[d for d, _ in ev], y=[float(reb.max().max()) * 1.02] * len(ev), mode="markers",
                marker=dict(symbol="diamond", size=9, color="rgba(127,127,127,.95)"), text=[l for _, l in ev],
                hovertemplate="%{x|%d %b %Y}<br>%{text}<extra>Event</extra>", name="Economic events"))
    show(fig, ctx, "ov_reb")

    t = st.tabs(["Risk and return", "Distribution", "Downside risk", "Correlation", "Drawdown and spread"])
    with t[0]:
        show_df(rr, F_RR)
        sc = go.Figure(go.Scatter(
            x=rr["Annualised volatility"] * 100, y=rr["Annualised return"] * 100, mode="markers+text",
            text=list(rr.index), textposition="top center",
            marker=dict(size=13, color=[PALETTE[i % len(PALETTE)] for i in range(len(rr))])))
        fig_style(sc, "Risk and return map", 380, hover="closest")
        sc.update_xaxes(title="Annualised volatility (%)")
        sc.update_yaxes(title="Annualised return (%)")
        show(sc, ctx, "ov_map")
        st.caption("Annualised return is the geometric (compounded) rate; Sharpe ratio uses daily excess returns over the "
                   f"risk-free rate of {ctx.rf:.2%}, exactly as in the class algo-trading notebook.")
    with t[1]:
        show_df(fa.distribution_table(rets), {"Mean": "{:.5f}", "Std dev": "{:.5f}", "Variance": "{:.7f}",
                                               "Skewness": "{:.2f}", "Excess kurtosis": "{:.2f}",
                                               "Jarque-Bera p-value": "{:.4f}"})
        st.caption("Daily simple returns. A Jarque-Bera p-value below 0.05 means returns are not normally distributed "
                   "(fat tails), which is why the GARCH tab offers Student-t errors.")
    with t[2]:
        d = fa.downside_table(rets)
        show_df(d, {c: "{:.2%}" for c in d.columns})
        st.caption("Semi-deviation is the standard deviation of negative days only. VaR and CVaR are historical, 95% confidence, one day.")
    with t[3]:
        corr = rets.corr()
        hm = go.Figure(go.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
                                  colorscale="RdBu_r", texttemplate="%{z:.2f}", colorbar=dict(thickness=12)))
        fig_style(hm, "Correlation of daily returns", 420, hover="closest")
        hm.update_yaxes(autorange="reversed")
        show(hm, ctx, "ov_corr")
    with t[4]:
        wealth = (1 + rets).cumprod()
        dd = (wealth / wealth.cummax() - 1) * 100
        fd = lines_fig(dd, "Drawdown from the previous peak (%)", 360)
        show(fd, ctx, "ov_dd")
        order = rets.var().sort_values(ascending=False).index
        bx = go.Figure()
        for i, c in enumerate(order):
            bx.add_trace(go.Box(x=rets[c] * 100, name=c, orientation="h", marker_color=PALETTE[i % len(PALETTE)],
                                boxpoints="outliers"))
        fig_style(bx, "Spread of daily returns (%), sorted by variance", 80 + 46 * len(order), hover="closest")
        bx.update_layout(showlegend=False)
        show(bx, ctx, "ov_box")

    with st.expander("Data quality and downloads"):
        raw = ctx.prices
        dq = pd.DataFrame({"First date": raw.apply(lambda s: s.first_valid_index().date()),
                           "Last date": raw.apply(lambda s: s.last_valid_index().date()),
                           "Observations": raw.count()})
        st.dataframe(dq)
        if raw.dropna(how="any").index.min() > raw.index.min():
            st.caption(f"Analyses use only the dates on which all selected companies trade (from "
                       f"{raw.dropna(how='any').index.min():%d %b %Y}).")
        d1, d2 = st.columns(2)
        d1.download_button("Download prices (CSV)", p.to_csv().encode(), "prices.csv", "text/csv", key=ctx.k("ov_dl_p"))
        d2.download_button("Download daily returns (CSV)", rets.to_csv().encode(), "returns.csv", "text/csv",
                           key=ctx.k("ov_dl_r"))


# =============================================================================
# Tab 2: Portfolio
# =============================================================================
PORT_STYLE = {"Min risk": ("circle", "#0072B2"), "Max Sharpe": ("star", "#E69F00"),
              "Max return (risk cap)": ("triangle-up", "#CC79A7"), "Equal weight": ("square", "#009E73"),
              "Mean reversion": ("hexagon", "#8E6BBF")}
F_PORT = {"Expected return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe ratio": "{:.2f}",
          "Realised annual return": "{:.1%}", "Max drawdown": "{:.1%}", "Historical VaR (95%, daily)": "{:.2%}",
          "Concentration (HHI)": "{:.3f}"}


def frontier_fig(r, colour):
    cloud, fr, assets, summ = r["cloud"], r["frontier"], r["assets"], r["summary"]
    fig = go.Figure()
    cv = cloud["Sharpe"] if colour == "Sharpe ratio" else cloud["Concentration (HHI)"]
    fig.add_trace(go.Scatter(
        x=cloud["Volatility"] * 100, y=cloud["Return"] * 100, mode="markers", name="Random portfolios",
        marker=dict(size=5, opacity=.55, color=cv, colorscale="Viridis", showscale=True,
                    colorbar=dict(title=colour, thickness=12, len=.6)),
        hovertemplate="Volatility %{x:.1f}%<br>Return %{y:.1f}%<extra>Random portfolio</extra>"))
    fig.add_trace(go.Scatter(x=fr["Volatility"] * 100, y=fr["Return"] * 100, mode="lines", name="Efficient frontier",
                             line=dict(width=3, color="#D55E00")))
    sh = summ.loc["Max Sharpe"]
    slope = (sh["Expected return"] - r["rf"]) / sh["Volatility"]
    xmax = float(cloud["Volatility"].max()) * 1.1
    fig.add_trace(go.Scatter(x=[0, xmax * 100], y=[r["rf"] * 100, (r["rf"] + slope * xmax) * 100], mode="lines",
                             name="Capital market line", line=dict(width=1.5, dash="dash", color="rgba(127,127,127,.9)")))
    fig.add_trace(go.Scatter(x=assets["Volatility"] * 100, y=assets["Return"] * 100, mode="markers+text",
                             text=list(assets.index), textposition="top center", name="Individual companies",
                             marker=dict(symbol="diamond", size=11, color="#7A8794", line=dict(width=1, color="white"))))
    for k, row in summ.iterrows():
        sym, col = PORT_STYLE[k]
        fig.add_trace(go.Scatter(x=[row["Volatility"] * 100], y=[row["Expected return"] * 100], mode="markers", name=k,
                                 marker=dict(symbol=sym, size=16, color=col, line=dict(width=1.5, color="white"))))
    fig_style(fig, "Risk and expected return of every portfolio", 520, hover="closest")
    fig.update_xaxes(title="Annualised volatility (%)")
    fig.update_yaxes(title="Expected annual return (%)")
    return fig


def portfolio_text(r, hz):
    s, w = r["summary"], r["weights"]
    ms, mr = s.loc["Max Sharpe"], s.loc["Min risk"]
    top = w["Max Sharpe"].sort_values(ascending=False)
    parts = ", ".join(f"**{n}** {v:.0%}" for n, v in top.items() if v >= 0.01)
    return (f"Over {hz} the **max-Sharpe portfolio** holds {parts}. It has an expected return of "
            f"{pc(ms['Expected return'])} at {pc(ms['Volatility'])} volatility (Sharpe {nm(ms['Sharpe ratio'])}). "
            f"The **minimum-risk portfolio** has volatility of {pc(mr['Volatility'])} and expected return of "
            f"{pc(mr['Expected return'])}. Diversification works because the correlation between the companies is below 1: "
            f"the minimum-risk volatility is lower than that of "
            f"{int((r['assets']['Volatility'] > mr['Volatility']).sum())} of {len(r['assets'])} single companies.")


def portfolio_block(ctx, r, tag, hz, colour):
    x.say(st.markdown, portfolio_text(r, hz))
    st.markdown("**Portfolios compared**")
    show_df(r["summary"], F_PORT)
    st.caption("Expected return and volatility use the window's daily mean and covariance times 252, as in the class "
               "example. The realised columns replay the same fixed weights over the same window (in-sample).")
    show(frontier_fig(r, colour), ctx, f"pf_front_{tag}")

    c1, c2 = st.columns(2)
    w = r["weights"]
    bar = go.Figure()
    for i, col in enumerate(w.columns):
        bar.add_trace(go.Bar(x=list(w.index), y=w[col] * 100, name=col, marker_color=PORT_STYLE[col][1]))
    bar.update_layout(barmode="group")
    fig_style(bar, "Weights by portfolio (%)", 400, hover="closest")
    with c1:
        show(bar, ctx, f"pf_bar_{tag}")
    with c2:
        show(lines_fig(r["wealth"], "Growth of 100 invested at the start (in-sample)", 400,
                       colors=[PORT_STYLE[c][1] for c in r["wealth"].columns]), ctx, f"pf_wealth_{tag}")

    with st.expander("Weight table"):
        show_df(w, {c: "{:.1%}" for c in w.columns})
    fr = r["frontier"]
    names = r["names"]
    area = go.Figure()
    for i, n in enumerate(names):
        area.add_trace(go.Scatter(x=fr["Volatility"] * 100, y=fr[n] * 100, name=n, stackgroup="one", mode="lines",
                                  line=dict(width=0.5, color=PALETTE[i % len(PALETTE)])))
    fig_style(area, "How the weights change along the efficient frontier (%)", 380)
    area.update_xaxes(title="Volatility of the frontier portfolio (%)")
    with st.expander("Frontier weights (like chart.EF.Weights in the class R script)"):
        show(area, ctx, f"pf_area_{tag}")

    with st.expander("Build your own portfolio"):
        cols = st.columns(min(len(names), 4))
        wts = [cols[i % len(cols)].number_input(n, 0.0, 100.0, round(100 / len(names), 1), 1.0,
                                                 key=ctx.k(f"cw_{tag}_{i}")) for i, n in enumerate(names)]
        if sum(wts) <= 0:
            st.warning("Enter at least one weight above zero.")
        else:
            mine = fa.custom_portfolio(wts, r["mu"], r["cov"], r["rf"])
            show_df(pd.DataFrame(mine, index=["Your portfolio (weights rescaled to 100%)"]),
                    {"Expected return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe ratio": "{:.2f}"})


@section
def tab_portfolio(ctx):
    if ctx.prices.shape[1] < 2:
        x.say(st.info, "Select at least two companies in the sidebar to build a portfolio.")
        return
    with st.expander("Portfolio settings"):
        a, b, c = st.columns(3)
        max_w = a.slider("Largest weight in one company", 0.2, 1.0, 1.0, 0.05, key=ctx.k("pf_maxw"))
        n_rand = b.select_slider("Random portfolios", [1000, 2000, 3000, 5000, 8000], 3000, key=ctx.k("pf_n"))
        colour = c.radio("Colour random portfolios by", ["Sharpe ratio", "Concentration (HHI)"], key=ctx.k("pf_col"))
    st.caption(f"Long-only and fully invested. Risk-free rate {ctx.rf:.2%}. max return keeps risk at or below an equal-weight portfolio; "
               "mean reversion tilts towards companies trading below their 60-day average.")
    res = {hz: c_portfolio(window(ctx, hz), ctx.rf, max_w, n_rand) for hz in ("1 Year", "5 Years")}
    sub = st.tabs(["1 Year", "5 Years", "Custom range", "1 Year vs 5 Years", "Economic events"])
    with sub[0]:
        portfolio_block(ctx, res["1 Year"], "1y", hz_label(ctx, "1 Year"), colour)
    with sub[1]:
        portfolio_block(ctx, res["5 Years"], "5y", hz_label(ctx, "5 Years"), colour)
    with sub[2]:
        st.caption(f"Custom window: {hz_label(ctx, 'Custom range')}. Change the dates in the sidebar.")
        try:
            rc = c_portfolio(window(ctx, "Custom range"), ctx.rf, max_w, n_rand)
        except ValueError as exc:
            st.warning(f"{exc} Change the dates in the sidebar.")
        else:
            portfolio_block(ctx, rc, "cr", hz_label(ctx, "Custom range"), colour)
    with sub[3]:
        which = st.radio("Portfolio", list(res["1 Year"]["weights"].columns), horizontal=True, key=ctx.k("pf_cmp"))
        w = pd.DataFrame({"1 Year": res["1 Year"]["weights"][which], "5 Years": res["5 Years"]["weights"][which]})
        bar = go.Figure()
        for i, col in enumerate(w.columns):
            bar.add_trace(go.Bar(x=list(w.index), y=w[col] * 100, name=col, marker_color=PALETTE[i]))
        bar.update_layout(barmode="group")
        fig_style(bar, f"{which}: weights by horizon (%)", 380, hover="closest")
        show(bar, ctx, "pf_cmp_bar")
        met = pd.DataFrame({hz: res[hz]["summary"].loc[which] for hz in res}).T
        show_df(met, F_PORT)
        shift = (w["5 Years"] - w["1 Year"]).abs().sort_values(ascending=False)
        x.say(st.info, f"For the **{which}** portfolio the biggest change between the one-year and five-year windows is "
                f"**{shift.index[0]}** ({shift.iloc[0] * 100:.0f} percentage points). Large shifts mean the optimiser "
                "is chasing recent returns, so treat single-window weights with care.")
    with sub[4]:
        ev_hz = st.radio("Data window", ["Since Jan 2021", "Custom range"], horizontal=True, key=ctx.k("ev_hz"))
        try:
            full = window(ctx, ev_hz)
        except ValueError as exc:
            st.warning(f"{exc} Change the dates in the sidebar.")
            return
        win = st.slider("Trading days after the event", 1, 10, 5, key=ctx.k("ev_win"))
        d0, dw = c_events(full, cfg.EVENTS, win)
        if d0.empty:
            x.say(st.info, "None of the listed events fall inside the data window.")
            return
        view = st.radio("Show", ["Return on the event day", f"Return over {win} trading days"], horizontal=True,
                        key=ctx.k("ev_view"))
        tbl = d0 if view.startswith("Return on") else dw
        num_cols = [c for c in tbl.columns if c not in ("Event", "Date")]
        show_df(tbl.set_index("Event"), {c: "{:.2%}" for c in num_cols})
        ew = tbl["Equal-weight portfolio"] * 100
        bar = go.Figure(go.Bar(x=tbl["Event"], y=ew, marker_color=[UP if v >= 0 else DOWN for v in ew]))
        fig_style(bar, f"Equal-weight portfolio: {view.lower()} (%)", 380, hover="closest")
        show(bar, ctx, "ev_bar")
        worst = tbl.loc[tbl["Equal-weight portfolio"].idxmin()]
        verb = "fell most" if worst["Equal-weight portfolio"] < 0 else "gained least"
        x.say(st.info, f"The equal-weight portfolio {verb} around **{worst['Event']}** ({worst['Equal-weight portfolio']:.1%}). "
                "Events are listed in fa_config.py; the returns run from the close before the event to the close after.")


# =============================================================================
# Tab 3: Algorithmic trading
# =============================================================================
def algo_chart(res, strategy):
    f = res["frame"]
    panel = "rsi" if strategy in ("rsi", "filtered") else ("macd" if strategy == "macd" else None)
    fig = make_subplots(rows=2 if panel else 1, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.72, 0.28] if panel else [1.0])
    fig.add_trace(go.Scatter(x=f.index, y=f["price"], name="Price", line=dict(color="#7A8794", width=1.4)), row=1, col=1)
    cols = [("sma7", "SMA 7"), ("sma14", "SMA 14"), ("sma21", "SMA 21")] if strategy == "triple" else \
        [("sma_fast", "Fast SMA"), ("sma_slow", "Slow SMA")]
    for i, (c, lab) in enumerate(cols):
        fig.add_trace(go.Scatter(x=f.index, y=f[c], name=lab, line=dict(width=1.4, color=PALETTE[i])), row=1, col=1)
    b, s = f[f["buy"]], f[f["sell"]]
    fig.add_trace(go.Scatter(x=b.index, y=b["price"], mode="markers", name="Buy signal",
                             marker=dict(symbol="triangle-up", size=11, color=UP, line=dict(width=1, color="white"))),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=s.index, y=s["price"], mode="markers", name="Sell signal",
                             marker=dict(symbol="triangle-down", size=11, color=DOWN, line=dict(width=1, color="white"))),
                  row=1, col=1)
    if panel == "rsi":
        fig.add_trace(go.Scatter(x=f.index, y=f["rsi"], name="RSI (14)", line=dict(color=PALETTE[4], width=1.4)), row=2, col=1)
        for lv in (30, 70):
            fig.add_hline(y=lv, line_dash="dot", line_color="rgba(127,127,127,.7)", row=2, col=1)
    elif panel == "macd":
        hist = f["macd"] - f["macd_signal"]
        fig.add_trace(go.Bar(x=f.index, y=hist, name="MACD histogram", marker_color=[UP if v >= 0 else DOWN for v in hist],
                             opacity=.45), row=2, col=1)
        fig.add_trace(go.Scatter(x=f.index, y=f["macd"], name="MACD", line=dict(color=PALETTE[0], width=1.3)), row=2, col=1)
        fig.add_trace(go.Scatter(x=f.index, y=f["macd_signal"], name="Signal", line=dict(color=PALETTE[1], width=1.3)),
                      row=2, col=1)
    fig_style(fig, None, 560 if panel else 460)
    return fig


def algo_text(name, strat, mode, res):
    m, b = res["metrics"], res["buyhold"]
    verdict = "beat" if m["total_return"] > b["total_return"] else "lagged"
    risk = "a better" if (m["sharpe"] or -9) > (b["sharpe"] or -9) else "a worse"
    return (f"On **{name}**, the {STRAT_SHORT[strat]} strategy ({MODE_SHORT[mode]}) returned **{pc(m['total_return'])}** and "
            f"{verdict} buy and hold ({pc(b['total_return'])}). Its Sharpe ratio is {nm(m['sharpe'])} against "
            f"{nm(b['sharpe'])} for buy and hold, so it gave {risk} risk-adjusted result. It made {m['trades']} trades, "
            f"was invested {pc(m['exposure'], 0)} of the time and had a maximum drawdown of {pc(m['max_dd'])}. "
            f"The signal at the latest close is **{res['signal']}**. Results are an in-sample back-test and "
            "ignore taxes and slippage unless you set a cost below.")


@section
def tab_algo(ctx):
    a, b, c = st.columns([1, 2, 2])
    hz = pick_window(ctx, "al_hz", HZ_SHORT_FIRST, a)
    strat = b.selectbox("Strategy", list(fa.STRATEGIES), format_func=lambda s: fa.STRATEGIES[s], key=ctx.k("al_s"))
    mode = c.selectbox("Trading mode", list(fa.MODES), format_func=lambda m: fa.MODES[m], key=ctx.k("al_m"))
    with st.expander("Parameters and risk controls"):
        p1, p2, p3, p4 = st.columns(4)
        fast = p1.slider("Fast SMA (days)", 3, 50, 12, key=ctx.k("al_f"))
        slow = p2.slider("Slow SMA (days)", 10, 150, 26, key=ctx.k("al_sl"))
        cost = p3.slider("Trading cost (basis points per trade)", 0, 50, 0, key=ctx.k("al_c"),
                         help="Brokerage and market impact. 10 bps = 0.10% of the traded value.")
        stop = p4.slider("Stop-loss (%, 0 = off)", 0, 20, 0, key=ctx.k("al_st")) / 100
    if fast >= slow:
        st.warning("The fast SMA must be shorter than the slow SMA.")
        return
    st.caption("Signals are computed at each close and traded the next day (no look-ahead). Indicators are computed inside "
               "the chosen window. Defaults: SMA 12 / 26, RSI 14, MACD 12-26-9.")

    def run(name, s, m):
        close, vol = own_window(ctx, name, hz)
        return c_strategy(close, vol, s, m, ctx.rf, fast, slow, cost, stop)

    st.markdown(f"**{STRAT_SHORT[strat]}, {MODE_SHORT[mode]}: every selected company**")
    results = {}
    for n in ctx.prices.columns:
        try:
            results[n] = run(n, strat, mode)
        except Exception as exc:
            st.caption(f"{n}: skipped ({exc})")
    if not results:
        st.warning("No company has enough data for this window.")
        return
    tbl = fa.strategy_table(results)
    show_df(tbl, F_ALGO)
    beat = int((tbl["Outperformance"].astype(float) > 0).sum())
    x.say(st.info, f"The strategy beat buy and hold on **{beat} of {len(tbl)}** companies in this window. Trend-following rules "
            "tend to win in strongly trending stocks and lose in choppy, range-bound ones.")

    st.markdown("**Deep dive**")
    name = st.selectbox("Company", list(results), key=ctx.k("al_co"))
    res = results[name]
    m, bh = res["metrics"], res["buyhold"]
    k = st.columns(5)
    k[0].metric("Strategy return", pc(m["total_return"]), f"{(m['total_return'] - bh['total_return']) * 100:+.1f} pts vs buy and hold")
    k[1].metric("Sharpe ratio", nm(m["sharpe"]), f"{nm(m['sharpe'] - bh['sharpe'])} vs buy and hold")
    k[2].metric("Max drawdown", pc(m["max_dd"]), f"{(m['max_dd'] - bh['max_dd']) * 100:+.1f} pts vs buy and hold", delta_color="off")
    k[3].metric("Trades", m["trades"], f"win rate {pc(m['win_rate'], 0)}", delta_color="off")
    k[4].metric("Latest signal", res["signal"])
    show(algo_chart(res, strat), ctx, "al_price")

    f = res["frame"]
    w = (f[["wealth_strategy", "wealth_buyhold"]] * 100).rename(columns={"wealth_strategy": "Strategy",
                                                                         "wealth_buyhold": "Buy and hold"})
    d = (f[["dd_strategy", "dd_buyhold"]] * 100).rename(columns={"dd_strategy": "Strategy", "dd_buyhold": "Buy and hold"})
    g1, g2 = st.columns(2)
    with g1:
        show(lines_fig(w, "Growth of 100 invested", 360, colors=[PALETTE[0], "#7A8794"]), ctx, "al_wealth")
    with g2:
        show(lines_fig(d, "Drawdown (%)", 360, colors=[PALETTE[0], "#7A8794"]), ctx, "al_dd")
    x.say(st.info, algo_text(name, strat, mode, res))

    with st.expander("Trade list"):
        tr = res["trades"]
        if len(tr):
            show_df(tr, {"Return": "{:.2%}"}, hide_index=True)
        else:
            st.write("No completed trades in this window.")
    with st.expander("Compare every strategy and mode on this company (choose the best model)"):
        close, vol = own_window(ctx, name, hz)
        rows = {}
        for s in fa.STRATEGIES:
            for mo in fa.MODES:
                try:
                    rows[f"{STRAT_SHORT[s]}, {MODE_SHORT[mo]}"] = c_strategy(close, vol, s, mo, ctx.rf, fast, slow, cost, stop)
                except Exception:
                    continue
        cmp_ = fa.strategy_table(rows).sort_values("Sharpe ratio", ascending=False)
        show_df(cmp_, F_ALGO)
        best = cmp_.index[0]
        x.say(st.success, f"Highest Sharpe ratio for {name}: **{best}** ({nm(cmp_.iloc[0]['Sharpe ratio'])}). Picking the best of "
                   f"{len(cmp_)} rules after seeing the data flatters the result, so confirm it on a different window "
                   "(try 1 Year versus 5 Years) before trusting it.")
    st.download_button("Download this back-test (CSV)", f.to_csv().encode(), f"{name}_backtest.csv", "text/csv",
                       key=ctx.k("al_dl"))


# =============================================================================
# Tab 4: ARDL
# =============================================================================
def ardl_text(r, y):
    b, e = r["bounds"], r["ect"]
    out = [f"The information criterion ({r['ic'].upper()}) picked **ARDL({r['order'][0]}, {r['order'][1]})**: "
           f"{r['order'][0]} lag(s) of {y} and the current value plus {r['order'][1]} lag(s) of each explanatory variable. "
           f"R-squared is {r['r2']:.3f}."]
    if b and "f_stat" in b:
        crit = b["critical"].loc["95%"]
        out.append(f"**Bounds test:** F = {b['f_stat']:.2f} against the 5% bounds {crit.iloc[0]:.2f} (I(0)) and {crit.iloc[1]:.2f} "
                   f"(I(1)). Verdict: **{b['verdict']}**.")
    if e:
        hl = f" Half-life of a shock to the long-run gap: about {e['half_life']:.0f} trading days." if np.isfinite(e["half_life"]) else ""
        out.append(f"Speed of adjustment (error-correction term) is {e['coef']:.4f} per day, {signif(e['p'])}.{hl}")
    sig = r["longrun"][r["longrun"]["p-value"] < 0.05]
    if len(sig):
        out.append("Long-run effects significant at 5%: " + ", ".join(
            f"**{i}** (coefficient {row['Long-run coefficient']:.2f}, a 1% rise is linked to a {row['Long-run coefficient']:.2f}% move in {y})"
            for i, row in sig.iterrows()) + ".")
    else:
        out.append("No explanatory variable has a statistically significant long-run coefficient at 5%.")
    return "\n\n".join(out)


@section
def tab_ardl(ctx):
    st.markdown("An **ARDL model** relates a variable to its own past and to current and past values of other variables. "
                "It works with a mix of I(0) and I(1) series, and its **bounds test** checks for a long-run (cointegrating) relationship.")
    c1, c2 = st.columns([1, 2])
    hz = pick_window(ctx, "ar_hz", HZ_LONG_FIRST, c1)
    y_name = c2.selectbox("Dependent variable (Y)", list(ctx.prices.columns), key=ctx.k("ar_y"))
    opts = [x for x in x_pool(ctx) if x != y_name]
    default = [x for x in ctx.prices.columns if x != y_name][:2]
    xs = st.multiselect("Explanatory variables (X): other companies or economic factors", opts, default=default,
                        key=ctx.k(f"ar_x_{y_name}"), max_selections=4)
    d1, d2, d3 = st.columns(3)
    max_p = d1.slider("Maximum lags of Y", 1, 6, 4, key=ctx.k("ar_p"))
    max_q = d2.slider("Maximum lags of each X", 1, 6, 4, key=ctx.k("ar_q"))
    ic = d3.radio("Choose lags by", ["AIC", "BIC"], horizontal=True, key=ctx.k("ar_ic"))
    if not xs:
        x.say(st.info, "Choose at least one explanatory variable.")
        return
    dup = duplicate_of_y(ctx, y_name, xs)
    if dup:
        st.warning(f"{', '.join(dup)} is the same series as {y_name}. Remove it from the explanatory variables.")
        return

    cols = [get_series(ctx, y_name)] + [get_series(ctx, x) for x in xs]
    df = pd.concat(cols, axis=1, keys=[y_name] + xs).pipe(lambda d: sl(ctx, d, hz)).dropna()
    lp = np.log(df)
    st.markdown("**Step 1: stationarity of the log prices (ADF test)**")
    show_df(fa.adf_table(lp), {c: "{:.3f}" for c in ["ADF stat (level)", "p-value (level)", "ADF stat (1st diff)",
                                                      "p-value (1st diff)"]})
    st.caption("ARDL needs every variable to be I(0) or I(1), never I(2). Stock prices are normally I(1): not stationary in "
               "levels (p above 0.05) but stationary after one difference.")
    with st.spinner("Selecting lags and estimating the ARDL model..."):
        r = c_ardl(lp[y_name], lp[xs], max_p, max_q, ic.lower())

    st.markdown("**Step 2: the selected model**")
    m = st.columns(5)
    m[0].metric("Model", f"ARDL({r['order'][0]}, {r['order'][1]})")
    m[1].metric("R-squared", f"{r['r2']:.3f}")
    m[2].metric("Adj. R-squared", f"{r['adj_r2']:.3f}")
    m[3].metric(ic, f"{r['aic'] if ic == 'AIC' else r['bic']:.1f}")
    m[4].metric("Observations", r["nobs"])
    st.caption("R-squared is close to 1 because the model is in log price levels, which are very persistent. Judge the model by the "
               "bounds test and the diagnostics rather than by R-squared.")
    t = st.tabs(["Short-run coefficients", "Long-run multipliers", "Bounds test", "Diagnostics", "Fit"])
    with t[0]:
        show_df(r["params"], {"Coefficient": "{:.4f}", "Std error": "{:.4f}", "t-stat": "{:.2f}", "p-value": "{:.4f}"})
        with st.expander("Other lag combinations that were considered"):
            show_df(r["top_models"], {"AIC": "{:.1f}", "BIC": "{:.1f}"}, hide_index=True)
            st.caption("All combinations up to your maximum were compared on the same sample; lower is better.")
    with t[1]:
        show_df(r["longrun"], {"Long-run coefficient": "{:.4f}", "Std error": "{:.4f}", "t-stat": "{:.2f}", "p-value": "{:.4f}"})
        st.caption("Long-run coefficient = sum of the lag coefficients of X divided by (1 minus the sum of the lag coefficients "
                   "of Y). In log prices it is an elasticity. Standard errors use the delta method.")
    with t[2]:
        b = r["bounds"]
        if "f_stat" in b:
            (st.success if "exists" in b["verdict"] else st.warning)(f"F-statistic {b['f_stat']:.2f}. {b['verdict']} (5% level).")
            show_df(b["critical"], {c: "{:.2f}" for c in b["critical"].columns})
            e = r["ect"]
            if e:
                st.write(f"Error-correction speed: **{e['coef']:.4f}** (p = {e['p']:.4f}). "
                         + (f"Half-life: **{e['half_life']:.1f} trading days**." if np.isfinite(e["half_life"]) else
                            "A negative value between -1 and 0 is needed to compute a half-life."))
            st.caption("Pesaran, Shin and Smith (2001), case III (unrestricted constant). F above the upper bound means "
                       "cointegration; below the lower bound means none; in between is inconclusive.")
        else:
            st.warning(f"The bounds test could not be computed for this specification ({b.get('error', 'unknown reason')}).")
    with t[3]:
        dg = pd.DataFrame({"p-value": r["diag"]})
        dg["Result at 5%"] = np.where(dg["p-value"] > 0.05, "No problem found", "Problem")
        show_df(dg, {"p-value": "{:.4f}"})
        st.caption("Ljung-Box tests leftover autocorrelation, ARCH-LM tests changing variance, Jarque-Bera tests normality. "
                   "Daily stock data often fail the last two, which is why robust standard errors or GARCH are used in practice.")
    with t[4]:
        fit = r["fitted"]
        show(lines_fig(fit, f"{y_name}: actual and fitted log price", 380, colors=["#7A8794", PALETTE[0]]), ctx, "ar_fit")
    x.say(st.info, ardl_text(r, y_name))


# =============================================================================
# Tab 5: Distributed lag model
# =============================================================================
def dlm_text(r, y, x, q):
    f = r["f"]
    verdict = ("**reject H0**: the lags of X are jointly significant, so past values of the explanatory variable help explain "
               f"{y}" if f["reject"] else "**fail to reject H0**: the lags of X add no significant explanatory power "
               f"for {y} at the {f['alpha']:.0%} level")
    out = [f"**F-test:** F = {f['stat']:.3f}, critical value {f['crit']:.3f}, p-value {f['p']:.4f}, so we {verdict}."]
    lam = r["lam"]
    if np.isfinite(lam) and 0 < lam < 1:
        out.append(f"**Lambda** (ratio of the second to the first lag coefficient) is {lam:.3f}, so the effect fades geometrically. "
                   f"Mean lag = lambda / (1 - lambda) = **{r['mean_lag_lambda']:.2f} days**. The weighted mean lag is "
                   f"**{r['weighted_mean_lag']:.2f} days**.")
    else:
        out.append(f"**Lambda** comes out at {nm(lam, 3)}, outside the 0 to 1 range, so the geometric-lag formula "
                   f"(mean lag {nm(r['mean_lag_lambda'])}) is not meaningful here. The weighted mean lag is "
                   f"{nm(r['weighted_mean_lag'])} days, but with insignificant or mixed-sign coefficients it should not be over-read.")
    out.append(f"**Long-run effect:** a one-unit change in {x} is associated with a {nm(r['long_run'], 4)} change in {y} once all lags have worked through.")
    k = r["koyck"]
    if k["valid"]:
        out.append(f"**Koyck model:** lambda = {k['lam']:.3f} ({signif(k['lam_p'])}), mean lag {k['mean_lag']:.2f} days, "
                   f"median lag {k['median_lag']:.2f} days.")
    best = r["comparison"]["BIC"].idxmin()
    out.append(f"**Model choice:** lowest BIC is **{best}**.")
    if r["oos"] is not None:
        o = r["oos"]
        gain = 1 - o.iloc[0]["RMSE"] / o.iloc[1]["RMSE"]
        verdict_ = f"an improvement of {gain:.1%}" if gain > 0.001 else "no meaningful improvement"
        out.append(f"**Prediction:** on the last {r['oos_obs']} days the model with lagged {x} had RMSE {o.iloc[0]['RMSE']:.4f} versus "
                   f"{o.iloc[1]['RMSE']:.4f} without it, {verdict_}. "
                   "Daily stock returns are close to unpredictable, so a small gain is the realistic best case.")
    return "\n\n".join(out)


@section
def tab_dlm(ctx):
    st.markdown("The **distributed lag model** from the class (sessions 13 and 14) asks whether past values of an "
                "explanatory variable X help explain today's Y. It compares an unrestricted model (with lags of X) against a "
                "restricted one (without), tests the difference with an F-test and estimates **lambda** and the **mean lag**.")
    a, b, c = st.columns([1, 2, 2])
    hz = pick_window(ctx, "dl_hz", HZ_LONG_FIRST, a)
    y_name = b.selectbox("Dependent variable (Y)", list(ctx.prices.columns), key=ctx.k("dl_y"))
    opts = [x for x in x_pool(ctx) if x != y_name]
    x_name = c.selectbox("Explanatory variable (X): a company or an economic factor", opts, key=ctx.k(f"dl_x_{y_name}"))
    d = st.columns(5)
    form = d[0].radio("Variable form", ["Daily return (%)", "Daily price change"], key=ctx.k("dl_form"))
    p = d[1].slider("Lags of Y", 0, 5, 2, key=ctx.k("dl_p"))
    q = d[2].slider("Lags of X", 1, 5, 2, key=ctx.k("dl_q"))
    x0 = d[3].checkbox("Include X today", False, key=ctx.k("dl_x0"))
    alpha = d[4].selectbox("Significance level", [0.05, 0.01, 0.10], key=ctx.k("dl_a"))

    if duplicate_of_y(ctx, y_name, [x_name]):
        st.warning(f"{x_name} is the same series as {y_name}. Choose a different explanatory variable.")
        return
    ys, xs = get_series(ctx, y_name), get_series(ctx, x_name)
    df = sl(ctx, pd.concat([ys, xs], axis=1, keys=[y_name, x_name]), hz).dropna()
    if form.startswith("Daily return"):
        z = np.log(df).diff().dropna() * 100
        unit = "% points"
    else:
        z = df.diff().dropna()
        unit = "price units"
    r = c_dlm(z[y_name], z[x_name], y_name, x_name, p, q, x0, alpha)

    f = r["f"]
    m = st.columns(5)
    m[0].metric("F statistic", f"{f['stat']:.3f}")
    m[1].metric(f"Critical value ({alpha:.0%})", f"{f['crit']:.3f}")
    m[2].metric("p-value", f"{f['p']:.4f}")
    m[3].metric("Decision", "Reject H0" if f["reject"] else "Fail to reject H0")
    m[4].metric("Observations", r["n"])
    (st.success if f["reject"] else st.warning)(
        "Lags of X are jointly significant." if f["reject"] else "Lags of X are not jointly significant.")

    t = st.tabs(["Regressions", "Lag structure", "Koyck and model choice", "Prediction check", "F-test output"])
    fmt = {"Coefficient": "{:.5f}", "Std error": "{:.5f}", "t-stat": "{:.2f}", "p-value": "{:.4f}"}
    with t[0]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Unrestricted model** (with lags of X)")
            show_df(r["unrestricted"], fmt)
        with c2:
            st.markdown("**Restricted model** (all gamma = 0)")
            show_df(r["restricted"], fmt)
        st.caption(f"SSE restricted {r['f']['sse_r']:,.2f}, SSE unrestricted {r['f']['sse_u']:,.2f}. "
                   f"Durbin-Watson {r['dw']:.2f} (about 2 means no autocorrelation); Breusch-Godfrey p-value {r['bg_p']:.3f}.")
    with t[1]:
        g = r["gammas"]
        bar = go.Figure(go.Bar(x=[f"Lag {int(l)}" for l in g["Lag"]], y=g["Coefficient"],
                               error_y=dict(type="data", array=1.96 * g["Std error"], visible=True),
                               marker_color=[PALETTE[0] if pv < 0.05 else "#7A8794" for pv in g["p-value"]]))
        fig_style(bar, f"Effect of {x_name} on {y_name} by lag ({unit}); blue = significant at 5%", 360, hover="closest")
        show(bar, ctx, "dl_bar")
        show_df(g.set_index("Lag"), {c: "{:.5f}" for c in ["Coefficient", "Std error", "CI low", "CI high"]} | {"p-value": "{:.4f}"})
        m2 = st.columns(4)
        m2[0].metric("Lambda (gamma2 / gamma1)", nm(r["lam"], 3))
        m2[1].metric("Mean lag, lambda / (1 - lambda)", nm(r["mean_lag_lambda"], 2))
        m2[2].metric("Weighted mean lag", nm(r["weighted_mean_lag"], 2))
        m2[3].metric("Long-run multiplier", nm(r["long_run"], 4))
    with t[2]:
        k = r["koyck"]
        st.markdown("**Koyck geometric-lag model:** Y(t) = a + b X(t) + lambda Y(t-1) + u")
        show_df(r["koyck_table"], fmt)
        if k["valid"]:
            st.write(f"Lambda {k['lam']:.3f}, mean lag {k['mean_lag']:.2f} days, median lag {k['median_lag']:.2f} days, "
                     f"long-run multiplier {k['long_run']:.4f}.")
        else:
            st.write("The Koyck lambda is outside 0 to 1, so the mean-lag formulas do not apply.")
        show_df(r["comparison"], {"R-squared": "{:.4f}", "Adj. R-squared": "{:.4f}", "AIC": "{:.1f}", "BIC": "{:.1f}"})
        st.caption("Lower AIC and BIC are better. All three models use the same observations.")
    with t[3]:
        if r["oos"] is None:
            st.write("Not enough observations for a train / test split.")
        else:
            show_df(r["oos"], {"RMSE": "{:.4f}", "Direction hit-rate": "{:.1%}"})
            st.caption(f"Model fitted on the first 70% of the sample and tested on the last {r['oos_obs']} days "
                       "using actual lagged values (one-step-ahead). Hit-rate is how often the predicted sign was right.")
    with t[4]:
        txt = (f"=== F-TEST COMPARISON ===\nSSE_restricted   = {f['sse_r']:,.2f}\nSSE_unrestricted = {f['sse_u']:,.2f}\n"
               f"F = {f['stat']:.3f}, F_crit({alpha:.0%}) = {f['crit']:.3f}, p-value = {f['p']:.4f}\n"
               f"Decision: {'Reject H0 -> lags of X are jointly significant' if f['reject'] else 'Fail to reject H0 -> lags of X are not jointly significant'}\n\n"
               f"=== MEAN LAG CALCULATIONS ===\nlambda = gamma2 / gamma1 = {nm(r['lam'], 4)}\n"
               f"Mean Lag (lambda/(1-lambda)) = {nm(r['mean_lag_lambda'], 3)} periods\n"
               f"Weighted Mean Lag = {nm(r['weighted_mean_lag'], 3)} periods")
        st.code(txt, language="text")
        st.caption("Same quantities as the Python script shown in class.")
    x.say(st.info, dlm_text(r, y_name, x_name, q))


# =============================================================================
# Tab 6: VAR and VECM
# =============================================================================
def irf_fig(r, impulse, h):
    names, k = r["names"], len(r["names"])
    j = names.index(impulse)
    cols = 2 if k > 2 else k
    rows = int(np.ceil(k / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"Response of {n}" for n in names],
                        vertical_spacing=0.2 if rows > 1 else 0.1)
    x = list(range(h + 1))
    for i, n in enumerate(names):
        rr, cc = i // cols + 1, i % cols + 1
        if r["irf_lo"] is not None:
            fig.add_trace(go.Scatter(x=x + x[::-1], y=list(r["irf_hi"][:, i, j]) + list(r["irf_lo"][:, i, j])[::-1],
                                     fill="toself", fillcolor="rgba(0,114,178,.15)", line=dict(width=0),
                                     hoverinfo="skip", showlegend=False), row=rr, col=cc)
        fig.add_trace(go.Scatter(x=x, y=r["irf"][:, i, j], mode="lines", line=dict(color=PALETTE[0], width=2),
                                 showlegend=False), row=rr, col=cc)
        fig.add_hline(y=0, line_color="rgba(127,127,127,.6)", line_width=1, row=rr, col=cc)
    fig_style(fig, f"Impulse responses to a one-standard-deviation shock in {impulse}", 110 + 290 * rows, hover="x")
    for c in range(1, cols + 1):
        fig.update_xaxes(title_text="Days after the shock", row=rows, col=c)
    return fig


@section
def tab_var(ctx):
    names_all = list(ctx.prices.columns)
    if len(names_all) < 2:
        x.say(st.info, "Select at least two companies in the sidebar for VAR and VECM.")
        return
    st.markdown("**VAR** models how several return series move together and affect each other. If their log prices share a "
                "long-run trend (**cointegration**), the **VECM** adds an error-correction term that pulls them back together.")
    a, b = st.columns([1, 3])
    hz = pick_window(ctx, "va_hz", HZ_LONG_FIRST, a)
    chosen = b.multiselect("Variables (2 to 6)", names_all, default=names_all[:6], key=ctx.k("va_vars"), max_selections=6)
    d = st.columns(3)
    maxlags = d[0].slider("Maximum lags to test", 1, 10, 5, key=ctx.k("va_ml"))
    ic = d[1].radio("Choose lags by", ["AIC", "BIC", "HQIC"], horizontal=True, key=ctx.k("va_ic"))
    h = d[2].slider("Impulse response horizon (days)", 5, 30, 10, key=ctx.k("va_h"))
    if len(chosen) < 2:
        x.say(st.info, "Choose at least two variables.")
        return
    p = window(ctx, hz)[chosen]
    lp = np.log(p)
    rets = lp.diff().dropna() * 100

    t = st.tabs(["1. Unit roots", "2. VAR on returns", "3. Cointegration", "4. VECM on log prices"])
    with t[0]:
        show_df(fa.adf_table(lp), {c: "{:.3f}" for c in ["ADF stat (level)", "p-value (level)", "ADF stat (1st diff)",
                                                          "p-value (1st diff)"]})
        st.caption("Log prices are normally non-stationary, I(1). Their first differences (returns) are stationary, so the VAR "
                   "is estimated on returns, while the Johansen test and VECM use log prices in levels.")
    with t[1]:
        with st.spinner("Estimating the VAR..."):
            v = c_var(rets, maxlags, ic.lower(), h, 200)
        m = st.columns(4)
        m[0].metric(f"Lags chosen by {ic}", v["selected"])
        m[1].metric("Stable?", "Yes" if v["stable"] else "No", f"smallest root {v['min_root']:.2f}", delta_color="off")
        m[2].metric("Observations", v["nobs"])
        m[3].metric("AIC / BIC", f"{v['aic']:.2f} / {v['bic']:.2f}")
        with st.expander("Lag-selection table"):
            show_df(v["lag_table"], {c: "{:.4f}" for c in v["lag_table"].columns})
        g = v["granger"]
        txt = np.where(np.isnan(g.values), "", np.vectorize(lambda x: f"{x:.3f}")(np.nan_to_num(g.values)))
        hm = go.Figure(go.Heatmap(z=np.where(np.isnan(g.values), np.nan, (g.values < 0.05).astype(float)), x=list(g.columns),
                                  y=list(g.index), text=txt, texttemplate="%{text}", showscale=False,
                                  colorscale=[[0, "rgba(127,127,127,.18)"], [1, "rgba(0,158,115,.75)"]], zmin=0, zmax=1,
                                  hovertemplate="%{x} -> %{y}: p = %{text}<extra></extra>"))
        fig_style(hm, "Granger causality: does the column variable help predict the row variable? (p-values, green = significant at 5%)",
                  120 + 70 * len(g), hover="closest")
        hm.update_yaxes(autorange="reversed")
        show(hm, ctx, "va_gc")
        pairs = [f"{c} -> {r_}" for r_ in g.index for c in g.columns if r_ != c and g.loc[r_, c] < 0.05]
        x.say(st.info, "Significant at 5%: " + (", ".join(pairs) + "." if pairs else "none. Daily returns of these companies do not "
                "reliably predict each other, which is consistent with market efficiency.") +
                f" The VAR is {'stable' if v['stable'] else 'NOT stable, so interpret with caution'}.")
        imp = st.selectbox("Shock to", v["names"], key=ctx.k("va_imp"))
        show(irf_fig(v, imp, h), ctx, "va_irf")
        st.markdown("**Forecast error variance decomposition** (share of each variable's variance explained by each shock, at "
                    f"{h} days)")
        show_df(v["fevd"], {c: "{:.1f}%" for c in v["fevd"].columns})
        with st.expander("Coefficients of one equation"):
            eq = st.selectbox("Equation for", v["names"], key=ctx.k("va_eq"))
            ct = pd.DataFrame({"Coefficient": v["coef"][eq], "p-value": v["pvalues"][eq]})
            show_df(ct, {"Coefficient": "{:.4f}", "p-value": "{:.4f}"})
    with t[2]:
        k_diff = max(c_vecm_lag(lp, maxlags, ic.lower()), 1)
        jo = c_joh(lp, k_diff, 0)
        st.write(f"Lagged differences used: **{k_diff}** (chosen by {ic} on the levels VAR). Constant term in the model, 5% critical values.")
        show_df(jo["table"], {c: "{:.2f}" for c in ["Trace statistic", "Trace 5% critical", "Max-eigen statistic", "Max-eigen 5% critical"]})
        if jo["rank"] == 0:
            st.warning("The trace test finds **no cointegration** (rank 0). The prices do not share a stable long-run "
                       "relationship in this window, so a VAR on returns is the appropriate model rather than a VECM.")
        else:
            x.say(st.success, f"The trace test finds **{jo['rank']} cointegrating relationship(s)** at 5%. The prices are tied together "
                       "in the long run, so a VECM is appropriate.")
    with t[3]:
        k_diff = max(c_vecm_lag(lp, maxlags, ic.lower()), 1)
        jo = c_joh(lp, k_diff, 0)
        rank = jo["rank"]
        if rank == 0:
            force = st.checkbox("Estimate a VECM with one cointegrating relation anyway (for illustration only)",
                                key=ctx.k("va_force"))
            if not force:
                x.say(st.info, "No cointegration was found, so no VECM is estimated. Tick the box above to see one anyway.")
                return
            rank = 1
        steps = st.slider("Forecast horizon (trading days)", 5, 30, 10, key=ctx.k("va_steps"))
        vm = c_vecm(lp, k_diff, rank, steps)
        st.markdown("**Long-run relationship** (cointegrating vector, normalised on the first variable)"
                    + (f". The model has {rank} relations; the equation below is the first one." if rank > 1 else ""))
        beta_t = vm["beta"].round(4) + 0.0
        show_df(beta_t, {c: "{:.4f}" for c in beta_t.columns})
        b = beta_t.iloc[:, 0]
        eq = " ".join(f"{'+' if v >= 0 else '-'} {abs(v):.3f} x log({n})" for n, v in b.iloc[1:].items())
        st.code(f"ECT = log({b.index[0]}) {eq}", language="text")
        st.markdown("**Short-run adjustment** (alpha: how fast each variable corrects yesterday's gap"
                    + (", first relation)" if rank > 1 else ")"))
        show_df(vm["alpha"], {"Adjustment (alpha)": "{:.5f}", "Std error": "{:.5f}", "p-value": "{:.4f}"})
        adj = vm["alpha"][vm["alpha"]["p-value"] < 0.05]
        x.say(st.info, "Variables that significantly adjust towards the long-run relation: " +
                (", ".join(f"**{n}** (alpha {row['Adjustment (alpha)']:.4f})" for n, row in adj.iterrows()) if len(adj) else "none at 5%") +
                ". A significant alpha means that variable does the 'correcting' when the group drifts apart.")
        z = vm["ect"].iloc[:, 0]
        zf = go.Figure(go.Scatter(x=z.index, y=z, mode="lines", line=dict(color=PALETTE[0], width=1.6), name="Error-correction term"))
        zf.add_hline(y=float(z.mean()), line_dash="dash", line_color="rgba(127,127,127,.8)")
        fig_style(zf, "Deviation from the long-run relationship (error-correction term)", 340)
        show(zf, ctx, "va_ect")
        who = st.selectbox("Forecast price of", vm["names"], key=ctx.k("va_fc"))
        hist = p[who].iloc[-90:]
        ff = go.Figure()
        ff.add_trace(go.Scatter(x=hist.index, y=hist, name="History", line=dict(color="#7A8794", width=1.6)))
        fd = vm["forecast"].index
        ff.add_trace(go.Scatter(x=list(fd) + list(fd[::-1]), y=list(vm["upper"][who]) + list(vm["lower"][who])[::-1], fill="toself",
                                fillcolor="rgba(0,114,178,.15)", line=dict(width=0), name="95% interval", hoverinfo="skip"))
        ff.add_trace(go.Scatter(x=fd, y=vm["forecast"][who], name="VECM forecast", line=dict(color=PALETTE[0], width=2.2)))
        fig_style(ff, f"{who}: VECM forecast (illustrative, not investment advice)", 380)
        show(ff, ctx, "va_ff")


# =============================================================================
# Tab 7: GARCH
# =============================================================================
def garch_text(name, g, lm_p, cmp_):
    cur = float(g["cond_vol"].iloc[-1])
    out = [f"**{g['spec']}** with {g['dist']} errors: persistence is **{g['persistence']:.3f}**"
           + (f", so a volatility shock halves in about **{g['half_life']:.1f} trading days**." if np.isfinite(g["half_life"]) else ".")]
    if np.isfinite(g["long_run_vol"]):
        rel = "above" if cur > g["long_run_vol"] else "below"
        out.append(f"Current annualised volatility of {name} is **{cur:.1f}%**, {rel} its long-run level of {g['long_run_vol']:.1f}%, "
                   f"and the model expects it to drift towards that level over the next {len(g['forecast_vol'])} days "
                   f"(forecast {g['forecast_vol'][-1]:.1f}% at the end).")
    out.append("ARCH effects are " + ("**present**: volatility clusters, so a constant-variance model is inadequate."
                                      if lm_p < 0.05 else "**weak** in this sample, so GARCH adds little over constant variance."))
    if cmp_ is not None and cmp_["BIC"].notna().any():
        out.append(f"**Model choice:** lowest BIC is **{cmp_['BIC'].astype(float).idxmin()}**.")
    return "\n\n".join(out)


@section
def tab_garch(ctx):
    st.markdown("**GARCH models** capture volatility clustering: calm days tend to follow calm days and turbulent days follow "
                "turbulent ones. They give a time-varying volatility estimate and a forecast, useful for risk limits and position sizing.")
    a, b, c, d = st.columns([1, 2, 2, 2])
    hz = pick_window(ctx, "ga_hz", HZ_LONG_FIRST, a)
    name = b.selectbox("Company", list(ctx.prices.columns), key=ctx.k("ga_co"))
    spec = c.selectbox("Model", list(fa.GARCH_SPECS), index=1, key=ctx.k("ga_sp"))
    dist_l = d.selectbox("Error distribution", list(fa.GARCH_DISTS), index=1, key=ctx.k("ga_di"))
    horizon = st.slider("Forecast horizon (trading days)", 5, 60, 20, key=ctx.k("ga_h"))
    s, _ = own_window(ctx, name, hz)
    r = np.log(s).diff().dropna()
    if len(r) < 500:
        st.warning(f"This window has only {len(r)} daily returns. GARCH estimates can be unstable on so little data, "
                   "so prefer a window of about five years for conclusions.")
    dist = fa.GARCH_DISTS[dist_l]
    lm_stat, lm_p = fa.arch_lm_test(r, 5)
    g = c_garch(r, spec, dist, horizon)
    cmp_ = c_gcompare(r, dist)

    m = st.columns(5)
    m[0].metric("ARCH-LM p-value", f"{lm_p:.4f}", "ARCH effects" if lm_p < .05 else "weak", delta_color="off")
    m[1].metric("Persistence", f"{g['persistence']:.3f}")
    m[2].metric("Half-life (days)", nm(g["half_life"], 1))
    m[3].metric("Current volatility", f"{g['cond_vol'].iloc[-1]:.1f}%")
    m[4].metric("Long-run volatility", f"{g['long_run_vol']:.1f}%" if np.isfinite(g["long_run_vol"]) else "n/a")

    realised = (np.log(s).diff().rolling(21).std() * np.sqrt(252) * 100).reindex(g["cond_vol"].index)
    cv = pd.DataFrame({"GARCH conditional volatility": g["cond_vol"], "21-day realised volatility": realised})
    fig = lines_fig(cv, f"{name}: annualised volatility (%)", 400, colors=[PALETTE[0], "#7A8794"],
                    widths={"21-day realised volatility": 1.2})
    if np.isfinite(g["long_run_vol"]):
        fig.add_hline(y=g["long_run_vol"], line_dash="dash", line_color="rgba(127,127,127,.8)",
                      annotation_text="long-run level", annotation_position="top right")
    show(fig, ctx, "ga_vol")

    t = st.tabs(["Estimates", "Forecast", "Compare models", "Diagnostics", "All selected companies"])
    with t[0]:
        show_df(g["table"], {"Estimate": "{:.5f}", "Std error": "{:.5f}", "t-stat": "{:.2f}", "p-value": "{:.4f}"})
        st.caption("Returns are in percent. alpha is the reaction to yesterday's shock, beta the memory of past volatility; "
                   "a positive gamma (GJR) or negative gamma (EGARCH) means bad news raises volatility more than good news.")
    with t[1]:
        fv = pd.Series(g["forecast_vol"], index=range(1, len(g["forecast_vol"]) + 1))
        ff = go.Figure(go.Scatter(x=fv.index, y=fv, mode="lines+markers", line=dict(color=PALETTE[0], width=2.4), name="Forecast"))
        if np.isfinite(g["long_run_vol"]):
            ff.add_hline(y=g["long_run_vol"], line_dash="dash", line_color="rgba(127,127,127,.8)")
        fig_style(ff, f"Forecast annualised volatility of {name} (%)", 340)
        ff.update_xaxes(title="Trading days ahead")
        show(ff, ctx, "ga_fc")
    with t[2]:
        show_df(cmp_, {"Log-likelihood": "{:.1f}", "AIC": "{:.1f}", "BIC": "{:.1f}", "Persistence": "{:.3f}",
                       "Long-run volatility (annual)": "{:.1f}", "Current volatility (annual)": "{:.1f}"})
        st.caption("Lower AIC and BIC are better. The extra leverage terms in GJR-GARCH and EGARCH are worth keeping only if BIC improves.")
    with t[3]:
        dg = pd.DataFrame({"p-value": g["diag"]})
        dg["Result at 5%"] = np.where(dg["p-value"] > 0.05, "Adequate", "Some structure left")
        show_df(dg, {"p-value": "{:.4f}"})
    with t[4]:
        if len(ctx.prices.columns) < 1:
            return
        with st.spinner("Fitting the model for each company..."):
            lr = sl(ctx, ctx.prices, hz)
            gv, gs = c_gpanel(np.log(lr).diff().dropna(how="all"), "GARCH(1,1)", dist)
        show(lines_fig(gv, "Conditional volatility from GARCH(1,1), annualised (%)", 400), ctx, "ga_panel")
        show_df(gs, {c: "{:.2f}" for c in gs.columns})
    x.say(st.info, garch_text(name, g, lm_p, cmp_))


# =============================================================================
# Tab 8: Recommendation
# =============================================================================
@section
def tab_reco(ctx):
    st.markdown("A transparent, rule-based summary that pulls the other tabs together. It ranks the selected companies on "
                "risk-adjusted performance and shows which model and portfolio the evidence favours. It is a classroom "
                "exercise, not investment advice.")
    hz = pick_window(ctx, "rc_hz", ["5 Years", "1 Year", "Custom range"], wide=True)
    p = window(ctx, hz)
    bench = ctx.bench.loc[p.index[0]:p.index[-1]] if ctx.bench is not None else None
    rr = c_risk(p, ctx.rf, bench)

    best, best_name = {}, {}
    for n in ctx.prices.columns:
        close, vol = own_window(ctx, n, hz)
        rows = {}
        for s in fa.STRATEGIES:
            for mo in fa.MODES:
                try:
                    rows[f"{STRAT_SHORT[s]}, {MODE_SHORT[mo]}"] = c_strategy(close, vol, s, mo, ctx.rf, 12, 26, 0.0, 0.0)
                except Exception:
                    continue
        if rows:
            t_ = fa.strategy_table(rows)["Sharpe ratio"].astype(float)
            best[n], best_name[n] = t_.max(), t_.idxmax()
    ratio = None
    try:
        _, gs = c_gpanel(fa.log_returns(p), "GARCH(1,1)", "t")
        ratio = gs["Current volatility (annual)"] / gs["Long-run volatility (annual)"]
    except Exception:
        pass
    sc = fa.rank_scorecard(rr, pd.Series(best), ratio)
    st.markdown("**Scorecard** (rank 1 is best; the overall rank averages the ranks on Sharpe ratio, return, volatility and drawdown)")
    show_df(sc, {"Annualised return": "{:.1%}", "Annualised volatility": "{:.1%}", "Sharpe ratio": "{:.2f}", "Max drawdown": "{:.1%}",
                 "Best algo Sharpe": "{:.2f}", "Volatility now vs long run": "{:.2f}", "Average rank": "{:.2f}"})
    top = sc.index[0]
    lines = [f"**{top}** ranks first on risk-adjusted performance over {hz_label(ctx, hz)}: annualised return {pc(sc.loc[top, 'Annualised return'])}, "
             f"volatility {pc(sc.loc[top, 'Annualised volatility'])}, Sharpe ratio {nm(sc.loc[top, 'Sharpe ratio'])}."]
    low = rr["Annualised volatility"].astype(float).idxmin()
    lines.append(f"**{low}** is the lowest-risk holding (volatility {pc(rr.loc[low, 'Annualised volatility'])}); the smallest "
                 f"drawdown belongs to **{rr['Max drawdown'].astype(float).idxmax()}**.")
    if top in best_name:
        lines.append(f"The best-performing trading rule on {top} was **{best_name[top]}** (Sharpe {nm(best[top])}), selected in-sample.")
    if ratio is not None and np.isfinite(ratio.get(top, np.nan)):
        lines.append(f"GARCH shows {top}'s current volatility is **{ratio[top]:.2f} times** its long-run level, "
                     + ("so risk is elevated right now." if ratio[top] > 1.2 else "so risk looks normal right now." if ratio[top] > 0.8 else "so markets are calm right now."))
    if p.shape[1] >= 2:
        pa = c_portfolio(p, ctx.rf, 1.0, 2000)
        w = pa["weights"]["Max Sharpe"].sort_values(ascending=False)
        w = w[w >= 0.01]
        s_ = pa["summary"].loc["Max Sharpe"]
        lines.append("A max-Sharpe, long-only allocation over this window is " + ", ".join(f"**{n}** {v:.0%}" for n, v in w.items()) +
                     f" (expected return {pc(s_['Expected return'])}, volatility {pc(s_['Volatility'])}, Sharpe {nm(s_['Sharpe ratio'])}).")
    x.say(st.success, "\n\n".join(lines))
    st.warning("Past returns do not guarantee future results. Weights and rankings change with the window, so check that the "
               "1-year and 5-year answers agree before drawing a conclusion. Back-tested trading results are in-sample.")


# =============================================================================
# Tab 9: About
# =============================================================================
def tab_about(ctx):
    st.markdown("""**ArthaLens** turns market prices into clear answers. Search a company by name, pick a window, explore return, volatility and
multi-series models, build portfolios and test trading rules, then download any chart, table or report.

Data: Yahoo Finance adjusted closes (can be delayed). Results describe the past and are not investment advice.

**Designed and developed by Aryan Verma.**""")


# =============================================================================
# Page flow
# =============================================================================
x.brand()
source, labels, custom, bench_label, uploaded, rf, custom_rng = sidebar()
data_start = data_start_for(custom_rng)
prices, volume, bench, notes, lost, live, day_key, requested, tick_map = load_everything(source, labels, custom, bench_label, uploaded, data_start)
for n_ in notes:
    st.warning(n_)
quote_strip(prices)

with st.sidebar:
    with st.expander("Backup data for deployment"):
        st.caption("If Yahoo Finance ever blocks the app, a saved copy keeps it running. Download this file and add it to your "
                   "GitHub repository with the name snapshot_prices.csv.")
        if live:
            try:
                snap_c, snap_v, _ = load_market(tuple(requested), data_start, day_key)
                st.download_button("Download backup (CSV)", fa.make_snapshot(snap_c, snap_v), "snapshot_prices.csv",
                                   "text/csv", key="dl_snapshot")
            except Exception:
                st.caption("The backup file is available once the live download works.")

sig = hashlib.md5(("|".join(map(str, prices.columns)) + source).encode()).hexdigest()[:8]
ctx = Ctx(prices=prices, volume=volume, bench=bench, rf=rf, sig=sig, live=live, day_key=day_key, tick_map=tick_map,
          custom=custom_rng, data_start=data_start)

T = st.tabs(["About", "ARMA / ARIMA", "ARCH / GARCH", "ARDL / VAR / VECM", "Portfolio Analytics", "Algo Trading", "Reports"])
with T[0]:
    tab_about(ctx)
with T[1]:
    section(x.tab_arima)(ctx)
with T[2]:
    tab_garch(ctx)
with T[3]:
    for t_, f_ in zip(st.tabs(["ARDL", "Distributed lag", "VAR and VECM"]), (tab_ardl, tab_dlm, tab_var)):
        with t_:
            f_(ctx)
with T[4]:
    for t_, f_ in zip(st.tabs(["Market overview", "Portfolio", "Recommendation"]), (tab_overview, tab_portfolio, tab_reco)):
        with t_:
            f_(ctx)
with T[5]:
    tab_algo(ctx)
with T[6]:
    st.fragment(x.tab_report)()

st.caption("ArthaLens | Financial analytics, made clear. | Developed by Aryan Verma | Not investment advice.")
