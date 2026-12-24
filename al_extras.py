"""Brand, company search, ratios, ARIMA, downloads and reports."""
import io, textwrap
import numpy as np, pandas as pd, streamlit as st, plotly.graph_objects as go
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

TAGLINE = "Financial analytics, made clear."
F_RATIO = {"Sharpe": "{:.2f}", "Sortino": "{:.2f}", "Treynor": "{:.1%}", "Information ratio": "{:.2f}"}
NAMES = {"tab_arima": "ARMA / ARIMA", "tab_garch": "ARCH / GARCH", "tab_ardl": "ARDL", "tab_dlm": "Distributed lag", "tab_var": "VAR and VECM",
         "tab_overview": "Market overview", "tab_portfolio": "Portfolio", "tab_reco": "Recommendation", "tab_algo": "Algo trading"}
BUNDLES = {"Full report": list(NAMES), "Econometrics": list(NAMES)[:5], "Portfolio and trading": list(NAMES)[5:]}
LOGO = ('<svg width="54" height="54" viewBox="0 0 64 64"><rect width="64" height="64" rx="16" fill="#0D1B2A"/><circle cx="30" cy="30" r="19" fill="none" stroke="#1FB5A5" stroke-width="4"/>'
        '<path d="M45 45l10 10" stroke="#1FB5A5" stroke-width="5" stroke-linecap="round"/><path d="M19 37l8-8 6 4 9-12" fill="none" stroke="#F2B84B" stroke-width="4" stroke-linecap="round"/></svg>')

def brand():
    st.markdown('<style>[data-testid="stToolbarActions"],[data-testid="stAppDeployButton"],#MainMenu,footer{display:none!important}</style>'
                f'<div style="display:flex;gap:14px;align-items:center;margin-bottom:12px">{LOGO}<div><div style="font-size:2.1rem;font-weight:800;line-height:1.1">Artha<span style="color:#0E8F83">Lens</span></div>'
                f'<div style="opacity:.75">{TAGLINE}</div></div></div>', unsafe_allow_html=True)

def search():
    q = st.text_input("Find a company by name", key="al_q", placeholder="Type a name, press Enter")
    if len(q) < 2:
        return
    try:
        import yfinance as yf
        m = {f"{d.get('shortname') or d.get('longname')} ({d['symbol']}, {d.get('exchange')})": d["symbol"] for d in yf.Search(q, max_results=8).quotes}
    except Exception:
        m = {}
    if not m:
        st.caption("No match found (or search is unavailable).")
        return
    pick = st.selectbox("Matches", list(m))
    def add():
        cur = st.session_state.get("custom", "")
        st.session_state["custom"] = f"{cur}, {m[pick]}" if cur else m[pick]
    st.button("Add company", on_click=add)

def ratios(p, bench, rf):
    r = p.pct_change().dropna(); ex = r - ((1 + rf) ** (1 / 252) - 1)
    out = pd.DataFrame({"Sharpe": ex.mean() / ex.std() * 252 ** .5, "Sortino": ex.mean() / np.sqrt((ex.clip(upper=0) ** 2).mean()) * 252 ** .5})
    if bench is not None:
        b = bench.reindex(p.index).ffill().pct_change().dropna(); q = r.loc[r.index.intersection(b.index)]; b = b.loc[q.index]
        act = q.sub(b, axis=0)
        out["Treynor"] = ex.loc[q.index].mean() * 252 / (q.apply(lambda s: s.cov(b)) / b.var())
        out["Information ratio"] = act.mean() / act.std() * 252 ** .5
    return out

def save(f, fmt):
    b = io.BytesIO(); f.savefig(b, format=fmt, dpi=150, bbox_inches="tight"); plt.close(f)
    return b.getvalue()

def cfig(fig, title):
    f = plt.figure(figsize=(11, 6)); axes = {}
    bars = [t for t in fig.data if t.type == "bar"]
    for t in fig.data:
        key = (getattr(t, "xaxis", None) or "x", getattr(t, "yaxis", None) or "y")
        if key not in axes:
            xd = fig.layout["xaxis" + key[0][1:]].domain or (0, 1); yd = fig.layout["yaxis" + key[1][1:]].domain or (0, 1)
            axes[key] = f.add_axes([.07 + xd[0] * .86, .1 + yd[0] * .8, (xd[1] - xd[0]) * .86, (yd[1] - yd[0]) * .76])
        ax, n = axes[key], (t.name if t.showlegend is not False else None)
        x, y = getattr(t, "x", None), getattr(t, "y", None)
        if x is not None:
            x = np.asarray(x)
            if x.dtype.kind in "OU":
                try: x = pd.to_datetime(x, format="ISO8601")
                except Exception: pass
        if t.type == "heatmap":
            ax.imshow(np.array(t.z, float), aspect="auto", cmap="RdBu_r")
            ax.set_xticks(range(len(t.x)), list(t.x), rotation=30, ha="right"); ax.set_yticks(range(len(t.y)), list(t.y))
        elif t.type == "histogram":
            ax.hist(x, bins=50, label=n)
        elif t.type == "bar" and np.asarray(x).dtype.kind != "M":
            w = .8 / len(bars); pos = np.arange(len(x))
            ax.bar(pos + (bars.index(t) - (len(bars) - 1) / 2) * w, np.array(y, float), w, label=n)
            ax.set_xticks(pos, [str(v) for v in x], rotation=30, ha="right", fontsize=8)
        elif t.type == "bar":
            ax.bar(x, np.array(y, float), label=n)
        elif t.type == "scatter":
            (ax.plot if "lines" in (t.mode or "lines") else ax.scatter)(x, np.array(y, float), label=n)
    for ax in axes.values():
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7)
    f.suptitle(title)
    return f

def tfig(d, title):
    d = d.head(35).reset_index().astype(str)
    f, ax = plt.subplots(figsize=(11, .3 * len(d) + 1.2)); ax.axis("off"); ax.set_title(title)
    t = ax.table(cellText=d.values, colLabels=d.columns, loc="center"); t.auto_set_font_size(False); t.set_fontsize(7); t.auto_set_column_width(range(len(d.columns)))
    return f

def begin(sec):
    st.session_state.setdefault("al_reg", {})[sec] = []
    st.session_state["al_sec"] = sec

def _add(kind, title, obj):
    sec = st.session_state.get("al_sec", "other")
    items = st.session_state.setdefault("al_reg", {}).setdefault(sec, [])
    items.append((kind, title, obj))
    return f"{sec}_{len(items)}"

def say(fn, text, *a, **k):
    _add("text", "", str(text)); fn(text, *a, **k)

def chart(fig, name):
    title = fig.layout.title.text or name
    k = _add("chart", title, fig)
    with st.popover("Download chart"):
        for e in ("png", "jpeg", "pdf"):
            st.download_button(e.upper(), lambda e=e: save(cfig(fig, title), e), f"{name}.{e}", key=f"{k}_{e}", on_click="ignore")

def table(df, fmt=None):
    d = df.copy()
    for c, f in (fmt or {}).items():
        d[c] = [f.format(v) if isinstance(v, (int, float, np.number)) and pd.notna(v) else str(v) for v in d[c]]
    d.columns = d.columns.map(str)
    title = NAMES.get(st.session_state.get("al_sec"), "Table") + " table"
    k = _add("table", title, d)
    def xlsx():
        b = io.BytesIO(); df.rename(columns=str).to_excel(b); return b.getvalue()
    with st.popover("Download table"):
        for e, make in (("csv", lambda: df.to_csv().encode()), ("xlsx", xlsx), ("pdf", lambda: save(tfig(d, title), "pdf"))):
            st.download_button({"xlsx": "Excel"}.get(e, e.upper()), make, f"{k}.{e}", key=f"{k}_{e}", on_click="ignore")

@st.cache_data(show_spinner=False)
def _fit(y, d, trend):
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.stats.diagnostic import acorr_ljungbox
    fits = {(p, q): ARIMA(y, order=(p, d, q), trend=trend).fit() for p in range(3) for q in range(3)}
    p, q = min(fits, key=lambda k: fits[k].bic); r = fits[(p, q)]
    lb = float(acorr_ljungbox(r.resid[1:], lags=[10], model_df=p + q)["lb_pvalue"].iloc[0])
    return (p, d, q), pd.DataFrame({"Estimate": r.params, "p-value": r.pvalues}), r.get_forecast(20).summary_frame(), lb

def tab_arima(ctx):
    from statsmodels.tsa.stattools import adfuller
    c1, c2 = st.columns(2)
    name = c1.selectbox("Company", list(ctx.prices.columns), key=ctx.k("am_co"))
    arma = c2.radio("Model", ["ARMA (returns)", "ARIMA (price)"], horizontal=True, key=ctx.k("am_k")).startswith("ARMA")
    s = np.log(ctx.prices[name].dropna()).iloc[-1250:]
    y = s.diff().dropna() * 100 if arma else s
    order, params, fc, lb = _fit(y.reset_index(drop=True), 0 if arma else 1, "c" if arma else "t")
    fc = fc[["mean", "mean_ci_lower", "mean_ci_upper"]].set_axis(pd.bdate_range(s.index[-1] + pd.Timedelta(days=1), periods=20))
    hist = y.iloc[-120:]
    if not arma:
        hist, fc = np.exp(hist), np.exp(fc)
    fig = go.Figure([go.Scatter(x=hist.index, y=hist, name="History")] + [go.Scatter(x=fc.index, y=fc[c], name=n, line=dict(dash=dash))
                     for c, n, dash in (("mean", "Forecast", "solid"), ("mean_ci_lower", "Lower 95%", "dot"), ("mean_ci_upper", "Upper 95%", "dot"))])
    fig.update_layout(title=f"{name}: 20-day forecast ({'daily return, %' if arma else 'price'})", height=430)
    st.plotly_chart(fig, key=ctx.k("am_fig")); chart(fig, "arima_forecast")
    say(st.info, f"BIC picks order {order} from p, q up to 2. ADF p-value of the modelled series: {adfuller(y)[1]:.3f} "
        f"({'below' if adfuller(y)[1] < .05 else 'above'} 0.05; ARIMA differences it once when modelling prices). Ljung-Box p = {lb:.3f}: "
        + ("residuals look like noise." if lb > .05 else "some autocorrelation is left, so treat the forecast with caution."))
    st.dataframe(params.style.format("{:.4f}")); table(params)

def tab_report():
    reg = st.session_state.get("al_reg", {})
    pick = st.selectbox("Report", list(BUNDLES) + list(NAMES.values()), key="al_rp")
    fmt = st.radio("Format", ["PDF", "Word"], horizontal=True, key="al_rpf")
    if not st.button("Build report", type="primary"):
        return
    keys = BUNDLES.get(pick) or [k for k, v in NAMES.items() if v == pick]
    b = io.BytesIO()
    if fmt == "PDF":
        with PdfPages(b) as pdf:
            for key in keys:
                for kind, title, obj in reg.get(key, []):
                    if kind == "text":
                        f = plt.figure(figsize=(11, 3)); f.text(.02, .95, NAMES[key] + "\n\n" + textwrap.fill(obj.replace("**", ""), 120), va="top", parse_math=False)
                    else:
                        f = cfig(obj, f"{NAMES[key]}: {title}") if kind == "chart" else tfig(obj, title)
                    pdf.savefig(f, bbox_inches="tight"); plt.close(f)
    else:
        from docx import Document
        from docx.shared import Inches
        doc = Document(); doc.add_heading(f"ArthaLens: {pick}", 0); doc.add_paragraph(TAGLINE + " Not investment advice.")
        for key in keys:
            doc.add_heading(NAMES[key], 1)
            for kind, title, obj in reg.get(key, []):
                if kind == "text":
                    doc.add_paragraph(obj.replace("**", ""))
                elif kind == "chart":
                    doc.add_picture(io.BytesIO(save(cfig(obj, title), "png")), width=Inches(6.2))
                else:
                    d = obj.head(35).reset_index().astype(str)
                    t = doc.add_table(rows=len(d) + 1, cols=len(d.columns), style="Light Grid Accent 1")
                    for i, row in enumerate([list(d.columns), *d.values.tolist()]):
                        for j, v in enumerate(row):
                            t.cell(i, j).text = str(v)
        doc.save(b)
    st.download_button("Download report", b.getvalue(), f"ArthaLens_{pick.replace(' ', '_').replace('/', '-')}.{'pdf' if fmt == 'PDF' else 'docx'}", on_click="ignore")
