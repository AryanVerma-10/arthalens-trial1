"""
fa_config.py  -  the ONLY file you need to edit before you deploy.

1. Company lists, presets and defaults live here.
2. Optionally add more companies, economic factors or events (sections 2 to 4).

Yahoo Finance tickers: Indian stocks end with ".NS" (NSE), e.g. HDFCBANK.NS.
Indices start with "^", e.g. ^NSEI. Anything on finance.yahoo.com works.
"""

# ---------------------------------------------------------------------------
# 1. Details shown at the top of the app  (EDIT THESE)
# ---------------------------------------------------------------------------
APP_TITLE = "ArthaLens"
APP_SUBTITLE = (
    "A financial analytics studio: pick any listed company, pull live Yahoo Finance data and run "
    "portfolio optimisation, algorithmic trading, ARDL, distributed lag, VAR / VECM and GARCH models."
)


# ---------------------------------------------------------------------------
# 2. Companies the user can pick from  (label -> Yahoo Finance ticker)
# ---------------------------------------------------------------------------
UNIVERSE = {
    "Banks": {
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
        "State Bank of India": "SBIN.NS",
        "Kotak Mahindra Bank": "KOTAKBANK.NS",
        "Axis Bank": "AXISBANK.NS",
        "IndusInd Bank": "INDUSINDBK.NS",
        "Yes Bank": "YESBANK.NS",
        "Bank of Baroda": "BANKBARODA.NS",
        "Punjab National Bank": "PNB.NS",
        "Canara Bank": "CANBK.NS",
        "Union Bank of India": "UNIONBANK.NS",
        "Bank of India": "BANKINDIA.NS",
        "Indian Bank": "INDIANB.NS",
        "Federal Bank": "FEDERALBNK.NS",
        "IDFC First Bank": "IDFCFIRSTB.NS",
        "AU Small Finance Bank": "AUBANK.NS",
        "Bandhan Bank": "BANDHANBNK.NS",
        "RBL Bank": "RBLBANK.NS",
        "City Union Bank": "CUB.NS",
        "Karur Vysya Bank": "KARURVYSYA.NS",
        "South Indian Bank": "SOUTHBANK.NS",
        "Indian Overseas Bank": "IOB.NS",
        "UCO Bank": "UCOBANK.NS",
        "Central Bank of India": "CENTRALBK.NS",
        "Bank of Maharashtra": "MAHABANK.NS",
        "IDBI Bank": "IDBI.NS",
        "DCB Bank": "DCBBANK.NS",
        "Equitas Small Finance Bank": "EQUITASBNK.NS",
        "Ujjivan Small Finance Bank": "UJJIVANSFB.NS",
    },
    "Other financials": {
        "Bajaj Finance": "BAJFINANCE.NS",
        "Bajaj Finserv": "BAJAJFINSV.NS",
        "HDFC Life": "HDFCLIFE.NS",
        "SBI Life": "SBILIFE.NS",
        "ICICI Prudential Life": "ICICIPRULI.NS",
        "Shriram Finance": "SHRIRAMFIN.NS",
        "Muthoot Finance": "MUTHOOTFIN.NS",
        "Cholamandalam Investment": "CHOLAFIN.NS",
        "Life Insurance Corporation": "LICI.NS",
        "SBI Cards": "SBICARD.NS",
        "Jio Financial Services": "JIOFIN.NS",
        "Power Finance Corporation": "PFC.NS",
        "REC Limited": "RECLTD.NS",
        "HDFC Asset Management": "HDFCAMC.NS",
    },
    "Large caps": {
        "Reliance Industries": "RELIANCE.NS",
        "Tata Consultancy Services": "TCS.NS",
        "Infosys": "INFY.NS",
        "HCL Technologies": "HCLTECH.NS",
        "Wipro": "WIPRO.NS",
        "Tech Mahindra": "TECHM.NS",
        "Bharti Airtel": "BHARTIARTL.NS",
        "ITC": "ITC.NS",
        "Hindustan Unilever": "HINDUNILVR.NS",
        "Larsen & Toubro": "LT.NS",
        "Maruti Suzuki": "MARUTI.NS",
        "Mahindra & Mahindra": "M&M.NS",
        "Bajaj Auto": "BAJAJ-AUTO.NS",
        "Eicher Motors": "EICHERMOT.NS",
        "Hero MotoCorp": "HEROMOTOCO.NS",
        "TVS Motor": "TVSMOTOR.NS",
        "Sun Pharma": "SUNPHARMA.NS",
        "Dr. Reddy's Laboratories": "DRREDDY.NS",
        "Cipla": "CIPLA.NS",
        "Apollo Hospitals": "APOLLOHOSP.NS",
        "Titan Company": "TITAN.NS",
        "Asian Paints": "ASIANPAINT.NS",
        "UltraTech Cement": "ULTRACEMCO.NS",
        "Grasim Industries": "GRASIM.NS",
        "Tata Steel": "TATASTEEL.NS",
        "JSW Steel": "JSWSTEEL.NS",
        "Hindalco": "HINDALCO.NS",
        "Coal India": "COALINDIA.NS",
        "ONGC": "ONGC.NS",
        "NTPC": "NTPC.NS",
        "Power Grid": "POWERGRID.NS",
        "Adani Enterprises": "ADANIENT.NS",
        "Adani Ports": "ADANIPORTS.NS",
        "Nestle India": "NESTLEIND.NS",
        "Britannia": "BRITANNIA.NS",
        "Tata Consumer Products": "TATACONSUM.NS",
        "Trent": "TRENT.NS",
        "Bharat Electronics": "BEL.NS",
        "Eternal (Zomato)": "ETERNAL.NS",
        "InterGlobe Aviation (IndiGo)": "INDIGO.NS",
        "Vedanta": "VEDL.NS",
        "DLF": "DLF.NS",
        "Havells": "HAVELLS.NS",
        "Avenue Supermarts (DMart)": "DMART.NS",
        "Hindustan Aeronautics": "HAL.NS",
        "Vodafone Idea": "IDEA.NS",
        "Paytm (One97)": "PAYTM.NS",
    },
    "Global": {
        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "Alphabet (Google)": "GOOGL",
        "Amazon": "AMZN",
        "NVIDIA": "NVDA",
        "Tesla": "TSLA",
        "Meta Platforms": "META",
        "JPMorgan Chase": "JPM",
        "Bank of America": "BAC",
        "Goldman Sachs": "GS",
        "Coca-Cola": "KO",
        "Advance Auto Parts": "AAP",
        "Bitcoin (USD)": "BTC-USD",
    },
    "Indices": {
        "Nifty 50": "^NSEI",
        "Nifty Bank": "^NSEBANK",
        "BSE Sensex": "^BSESN",
        "S&P 500": "^GSPC",
    },
}

# Quick presets shown above the company picker  (preset name -> list of labels above)
PRESETS = {
    "Core four banks (HDFC, IndusInd, Axis, Yes)": [
        "HDFC Bank", "IndusInd Bank", "Axis Bank", "Yes Bank"],
    "Private-sector banks": [
        "HDFC Bank", "ICICI Bank", "Kotak Mahindra Bank", "Axis Bank", "IndusInd Bank",
        "Yes Bank", "Federal Bank", "IDFC First Bank"],
    "PSU banks": [
        "State Bank of India", "Bank of Baroda", "Punjab National Bank", "Canara Bank",
        "Union Bank of India", "Bank of India", "Indian Bank"],
    "Wider banking set (11)": [
        "HDFC Bank", "ICICI Bank", "Axis Bank", "Yes Bank", "Kotak Mahindra Bank",
        "IndusInd Bank", "City Union Bank", "Federal Bank", "RBL Bank", "Bandhan Bank",
        "IDFC First Bank"],
    "IT majors": [
        "Tata Consultancy Services", "Infosys", "HCL Technologies", "Wipro", "Tech Mahindra"],
    "Multi-asset mix": [
        "Advance Auto Parts", "NVIDIA", "Coca-Cola", "Reliance Industries", "Bitcoin (USD)"],
}
DEFAULT_PRESET = "Core four banks (HDFC, IndusInd, Axis, Yes)"

# ---------------------------------------------------------------------------
# 3. Economic factors / benchmarks (used as X variables in ARDL and distributed lag)
# ---------------------------------------------------------------------------
FACTORS = {
    "Nifty 50 index": "^NSEI",
    "Nifty Bank index": "^NSEBANK",
    "BSE Sensex": "^BSESN",
    "India VIX (fear index)": "^INDIAVIX",
    "USD / INR exchange rate": "INR=X",
    "Brent crude oil (USD)": "BZ=F",
    "Gold futures (USD)": "GC=F",
    "S&P 500": "^GSPC",
    "US 10-year Treasury yield": "^TNX",
    "US dollar index": "DX-Y.NYB",
}
BENCHMARKS = {"None": None, "Nifty Bank index": "^NSEBANK", "Nifty 50 index": "^NSEI",
              "BSE Sensex": "^BSESN"}
DEFAULT_BENCHMARK = "Nifty Bank index"

# ---------------------------------------------------------------------------
# 4. Major events used in the event study (date, short label).  Edit freely.
# ---------------------------------------------------------------------------
EVENTS = [
    ("2021-02-01", "Union Budget 2021-22"),
    ("2021-04-12", "Second COVID-19 wave hits India"),
    ("2021-11-26", "Omicron variant sell-off"),
    ("2022-02-24", "Russia invades Ukraine"),
    ("2022-05-04", "RBI off-cycle repo hike, tightening begins"),
    ("2023-01-24", "Hindenburg report on Adani Group"),
    ("2023-03-10", "Silicon Valley Bank collapse"),
    ("2024-06-04", "Indian general election results"),
    ("2025-02-07", "RBI cuts repo rate, first cut in five years"),
    ("2025-04-02", "US reciprocal tariffs announced"),
    ("2025-06-06", "RBI cuts repo by 50 bps and CRR by 100 bps"),
]

# ---------------------------------------------------------------------------
# 5. Defaults
# ---------------------------------------------------------------------------
DATA_START = "2020-11-01"       # download window start (covers "Since Jan 2021" plus warm-up)
DEFAULT_RF_PERCENT = 7.0        # annual risk-free rate
