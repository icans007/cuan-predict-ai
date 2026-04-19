import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CuanPredict AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --bg:      #0a0e14;
    --bg2:     #0f1520;
    --panel:   #131c2b;
    --border:  #1e2d42;
    --accent:  #00d4ff;
    --green:   #00e676;
    --red:     #ff3d57;
    --yellow:  #ffd740;
    --orange:  #ff9100;
    --text:    #c8d8e8;
    --muted:   #4a6a8a;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Rajdhani', sans-serif !important;
}
.stApp { background: var(--bg) !important; }

[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

.stSelectbox > div > div {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    color: var(--accent) !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

[data-testid="metric-container"] {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    padding: 12px 16px !important;
}
[data-testid="metric-container"] label {
    color: var(--muted) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.12em !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1.2rem !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: var(--bg2) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.08em !important;
    border-radius: 4px 4px 0 0 !important;
    padding: 8px 16px !important;
}
.stTabs [aria-selected="true"] {
    background: var(--panel) !important;
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

[data-testid="stDataFrame"] {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
}

.js-plotly-plot, .stPlotlyChart {
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    overflow: hidden;
}

hr { border-color: var(--border) !important; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
.stSpinner > div { border-top-color: var(--accent) !important; }

/* Alert boxes */
.stAlert { border-radius: 6px !important; }

/* Expander */
.streamlit-expanderHeader {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    color: var(--accent) !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
ASSETS = {
    " BBCA.JK  — Bank BCA":           "BBCA.JK",
    " BBRI.JK  — Bank BRI":            "BBRI.JK",
    " TLKM.JK  — Telkom Indonesia":   "TLKM.JK",
    " ASII.JK  — Astra International": "ASII.JK",
    " BSDE.JK  — BSD City":            "BSDE.JK",
    " NVIDIA   — NVDA":                "NVDA",
    " Apple    — AAPL":                "AAPL",
    " Amazon   — AMZN":                "AMZN",
    " Google   — GOOGL":               "GOOGL",
    " Bitcoin  — BTC-USD":             "BTC-USD",
    " Ethereum — ETH-USD":             "ETH-USD",
    " Solana   — SOL-USD":             "SOL-USD",
    " Dogecoin — DOGE-USD":            "DOGE-USD",
}

# ─────────────────────────────────────────────
#  DATA FUNCTIONS
# ─────────────────────────────────────────────
@st.cache_data(ttl=300)
def get_usd_idr() -> float:
    try:
        fx = yf.Ticker("USDIDR=X")
        hist = fx.history(period="2d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return 16_000.0


@st.cache_data(ttl=300)
def get_data(ticker: str, period: str = "6mo") -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        # Flatten MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df.index = pd.to_datetime(df.index)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        # Ensure numeric
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        return df
    except Exception as e:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def get_info(ticker: str) -> dict:
    try:
        t = yf.Ticker(ticker)
        return t.info or {}
    except Exception:
        return {}


# ─────────────────────────────────────────────
#  TECHNICAL INDICATORS
# ─────────────────────────────────────────────
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - 100 / (1 + rs)


def compute_macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist   = macd - signal
    return macd, signal, hist


def compute_bb(series: pd.Series, period: int = 20):
    sma   = series.rolling(period).mean()
    std   = series.rolling(period).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    return upper, sma, lower


def compute_stochastic(df: pd.DataFrame, k=14, d=3):
    low_min  = df["Low"].rolling(k).min()
    high_max = df["High"].rolling(k).max()
    k_pct = 100 * (df["Close"] - low_min) / (high_max - low_min + 1e-9)
    d_pct = k_pct.rolling(d).mean()
    return k_pct, d_pct


# ─────────────────────────────────────────────
#  UPGRADED AI PREDICTION  (7 sinyal)
# ─────────────────────────────────────────────
def ai_prediction(df: pd.DataFrame) -> dict:
    if len(df) < 30:
        return {
            "signal": "NEUTRAL", "confidence": 50,
            "signals": [("Data", "tidak cukup < 30 hari", "yellow")],
            "score": 3, "max_score": 6,
            "rsi": 50, "macd": 0, "macd_signal": 0,
            "sma5": 0, "sma20": 0, "momentum": 0,
        }

    close  = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    # ── Indikator ──
    sma5   = close.rolling(5).mean()
    sma20  = close.rolling(20).mean()
    sma50  = close.rolling(50).mean() if len(df) >= 50 else sma20
    rsi    = compute_rsi(close)
    macd, macd_sig, macd_hist = compute_macd(close)
    upper_bb, mid_bb, lower_bb = compute_bb(close)
    stoch_k, stoch_d = compute_stochastic(df)

    # Nilai terakhir
    last_close   = close.iloc[-1]
    last_sma5    = sma5.iloc[-1]
    last_sma20   = sma20.iloc[-1]
    last_sma50   = sma50.iloc[-1]
    last_rsi     = rsi.iloc[-1]
    last_macd    = macd.iloc[-1]
    last_msig    = macd_sig.iloc[-1]
    last_macd_h  = macd_hist.iloc[-1]
    prev_macd_h  = macd_hist.iloc[-2]
    last_vol     = volume.iloc[-1]
    avg_vol10    = volume.rolling(10).mean().iloc[-1]
    last_stoch_k = stoch_k.iloc[-1]
    last_stoch_d = stoch_d.iloc[-1]
    momentum3    = (close.iloc[-1] - close.iloc[-4]) / close.iloc[-4] * 100
    momentum10   = (close.iloc[-1] - close.iloc[-11]) / close.iloc[-11] * 100

    # ── Scoring (maks 10) ──
    signals = []
    score = 0

    # 1. SMA Crossover
    if last_sma5 > last_sma20:
        score += 2
        signals.append(("SMA 5/20", "Bullish ✓", "green"))
    else:
        signals.append(("SMA 5/20", "Bearish ✗", "red"))

    # 2. Harga vs SMA50 (tren jangka menengah)
    if last_close > last_sma50:
        score += 1
        signals.append(("Tren SMA50", "Di atas ✓", "green"))
    else:
        signals.append(("Tren SMA50", "Di bawah ✗", "red"))

    # 3. RSI
    if 40 < last_rsi < 70:
        score += 2
        signals.append(("RSI", f"{last_rsi:.1f} Normal ✓", "green"))
    elif last_rsi <= 40:
        score += 1  # oversold = potensi rebound
        signals.append(("RSI", f"{last_rsi:.1f} Oversold ⚠", "yellow"))
    else:
        signals.append(("RSI", f"{last_rsi:.1f} Overbought ✗", "red"))

    # 4. MACD crossover
    if last_macd > last_msig and last_macd_h > prev_macd_h:
        score += 2
        signals.append(("MACD", "Bullish Cross ✓", "green"))
    elif last_macd < last_msig:
        signals.append(("MACD", "Bearish Cross ✗", "red"))
    else:
        score += 1
        signals.append(("MACD", "Sideways ↔", "yellow"))

    # 5. Bollinger Bands position
    bb_range = upper_bb.iloc[-1] - lower_bb.iloc[-1]
    bb_pos   = (last_close - lower_bb.iloc[-1]) / (bb_range + 1e-9)
    if 0.3 < bb_pos < 0.8:
        score += 1
        signals.append(("Bollinger", f"Pos {bb_pos:.0%} Normal ✓", "green"))
    elif bb_pos <= 0.3:
        score += 1  # near lower = potential bounce
        signals.append(("Bollinger", "Dekat Lower ⚠", "yellow"))
    else:
        signals.append(("Bollinger", "Dekat Upper ✗", "red"))

    # 6. Volume confirmation
    if last_vol > avg_vol10 * 1.3:
        score += 1
        signals.append(("Volume", f"Surge {last_vol/avg_vol10:.1f}x ✓", "green"))
    elif last_vol > avg_vol10:
        score += 0
        signals.append(("Volume", "Normal →", "yellow"))
    else:
        signals.append(("Volume", f"Rendah {last_vol/avg_vol10:.1f}x ✗", "red"))

    # 7. Momentum
    if momentum3 > 1.0:
        score += 1
        signals.append(("Momentum 3H", f"{momentum3:+.2f}% ✓", "green"))
    elif momentum3 > 0:
        score += 0
        signals.append(("Momentum 3H", f"{momentum3:+.2f}% →", "yellow"))
    else:
        signals.append(("Momentum 3H", f"{momentum3:+.2f}% ✗", "red"))

    max_score = 10
    pct = score / max_score

    # Sinyal final
    if pct >= 0.65:
        signal = "NAIK "
        confidence = round(pct * 100)
    elif pct <= 0.35:
        signal = "TURUN "
        confidence = round((1 - pct) * 100)
    else:
        signal = "SIDEWAYS"
        # Confidence = seberapa yakin sideways
        confidence = round(50 + abs(pct - 0.5) * 40)

    return {
        "signal":      signal,
        "confidence":  confidence,
        "signals":     signals,
        "score":       score,
        "max_score":   max_score,
        "rsi":         last_rsi,
        "macd":        last_macd,
        "macd_signal": last_msig,
        "sma5":        last_sma5,
        "sma20":       last_sma20,
        "momentum":    momentum3,
        "momentum10":  momentum10,
        "stoch_k":     last_stoch_k,
        "stoch_d":     last_stoch_d,
        "bb_pos":      bb_pos,
        # full series for chart
        "_rsi":        rsi,
        "_macd":       macd,
        "_macd_sig":   macd_sig,
        "_macd_hist":  macd_hist,
        "_sma5":       sma5,
        "_sma20":      sma20,
        "_sma50":      sma50,
        "_upper_bb":   upper_bb,
        "_lower_bb":   lower_bb,
        "_mid_bb":     mid_bb,
        "_stoch_k":    stoch_k,
        "_stoch_d":    stoch_d,
    }


# ─────────────────────────────────────────────
#  FORMAT HELPERS
# ─────────────────────────────────────────────
def fmt_idr(val: float) -> str:
    return "Rp " + f"{val:,.0f}".replace(",", ".")

def fmt_usd(val: float) -> str:
    if val >= 1_000:
        return f"${val:,.2f}"
    elif val >= 1:
        return f"${val:.4f}"
    return f"${val:.6f}"

def is_idr(ticker: str) -> bool:
    return ticker.endswith(".JK")

def fmt_price(val: float, ticker: str) -> str:
    return fmt_idr(val) if is_idr(ticker) else fmt_usd(val)

def to_idr(val: float, ticker: str, rate: float) -> str:
    if is_idr(ticker):
        return fmt_idr(val)
    return fmt_idr(val * rate)


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:10px 0 18px;">
        <div style="font-family:'Share Tech Mono',monospace;font-size:1.5rem;
                    color:#00d4ff;letter-spacing:.12em;line-height:1.3;">
             CUAN<br>PREDICT AI
        </div>
        <div style="font-size:.65rem;color:#4a6a8a;font-family:'IBM Plex Mono',monospace;
                    letter-spacing:.15em;margin-top:4px;">
            REAL-TIME DASHBOARD v2.0
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("####  Pilih Aset")
    asset_label = st.selectbox("Aset", list(ASSETS.keys()), label_visibility="collapsed")
    ticker = ASSETS[asset_label]

    st.markdown("####  Periode Data")
    period_map = {"1 Bulan": "1mo", "3 Bulan": "3mo", "6 Bulan": "6mo",
                  "1 Tahun": "1y", "2 Tahun": "2y"}
    period_label = st.selectbox("Periode", list(period_map.keys()),
                                 index=2, label_visibility="collapsed")
    period = period_map[period_label]

    st.markdown("####  Indikator Teknikal")
    show_sma   = st.checkbox("SMA 5 / 20 / 50",   value=True)
    show_bb    = st.checkbox("Bollinger Bands",     value=False)
    show_vol   = st.checkbox("Volume",              value=True)
    show_rsi   = st.checkbox("RSI (14)",            value=True)
    show_macd  = st.checkbox("MACD",                value=False)
    show_stoch = st.checkbox("Stochastic",          value=False)

    st.markdown("---")
    if st.button(" Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:.6rem;
                color:#4a6a8a;line-height:1.9;margin-top:8px;">
        📡 Data: Yahoo Finance<br>
        🤖 Prediksi: 7 Indikator<br>
        💱 Kurs: Real-time USDIDR=X<br>
        ⏱ Cache: 5 menit
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────
usd_idr_rate = get_usd_idr()

with st.spinner(f"⟳ Mengambil data {ticker}…"):
    df = get_data(ticker, period)

if df is None or df.empty:
    st.error(f"❌ Gagal mengambil data untuk **{ticker}**. Coba ticker lain atau periksa koneksi.")
    st.stop()

if len(df) < 10:
    st.warning(f"⚠️ Data {ticker} hanya {len(df)} hari. Kurang akurat untuk analisis.")

pred = ai_prediction(df)

# Prices
latest     = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else latest
prev_prev  = float(df["Close"].iloc[-3]) if len(df) > 2 else prev_close
chg_pct    = (latest - prev_close) / prev_close * 100
chg_val    = latest - prev_close
price_idr  = latest if is_idr(ticker) else latest * usd_idr_rate
price_usd  = latest / usd_idr_rate if is_idr(ticker) else latest

# 52-week high/low
hi52 = float(df["High"].max())
lo52 = float(df["Low"].min())


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown(f"""
    <div style="display:flex;align-items:baseline;gap:14px;margin-bottom:2px;">
        <span style="font-family:'Rajdhani',sans-serif;font-size:2.2rem;font-weight:700;
                     color:#00d4ff;letter-spacing:.06em;">{ticker}</span>
        <span style="font-family:'IBM Plex Mono',monospace;font-size:1.5rem;font-weight:500;
                     color:#c8d8e8;">{fmt_price(latest, ticker)}</span>
        <span style="font-family:'IBM Plex Mono',monospace;font-size:.9rem;
                     color:{'#00e676' if chg_pct >= 0 else '#ff3d57'};">
            {'▲' if chg_pct >= 0 else '▼'} {abs(chg_pct):.2f}%
        </span>
    </div>
    <div style="font-family:'IBM Plex Mono',monospace;font-size:.65rem;color:#4a6a8a;">
        {datetime.now().strftime('%A, %d %B %Y  %H:%M WIB')}  ·  Period: {period_label}  ·  {len(df)} hari data
    </div>
    """, unsafe_allow_html=True)
with col_h2:
    st.markdown(f"""
    <div style="text-align:right;font-family:'IBM Plex Mono',monospace;">
        <div style="font-size:.6rem;color:#4a6a8a;letter-spacing:.1em;">KURS LIVE</div>
        <div style="font-size:1rem;color:#ffd740;">USD = {fmt_idr(usd_idr_rate)}</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  METRIC ROW
# ─────────────────────────────────────────────
m1, m2, m3, m4, m5, m6 = st.columns(6)

hi_day = float(df["High"].iloc[-1])
lo_day = float(df["Low"].iloc[-1])
vol    = float(df["Volume"].iloc[-1])
avg_vol = float(df["Volume"].rolling(20).mean().iloc[-1])

with m1:
    label = "Harga (IDR)" if is_idr(ticker) else "Harga (USD)"
    st.metric(label, fmt_price(latest, ticker),
              f"{'▲' if chg_pct >= 0 else '▼'} {abs(chg_pct):.2f}%")
with m2:
    st.metric("Harga (IDR)", fmt_idr(price_idr))
with m3:
    st.metric("High Hari Ini", fmt_price(hi_day, ticker),
              f"Low: {fmt_price(lo_day, ticker)}")
with m4:
    range52 = ((latest - lo52) / (hi52 - lo52) * 100) if (hi52 - lo52) > 0 else 50
    st.metric(f"52W High", fmt_price(hi52, ticker),
              f"Low: {fmt_price(lo52, ticker)}")
with m5:
    vol_chg = (vol / avg_vol - 1) * 100 if avg_vol > 0 else 0
    st.metric("Volume", f"{vol:,.0f}",
              f"vs avg: {vol_chg:+.0f}%")
with m6:
    st.metric("RSI (14)", f"{pred['rsi']:.1f}",
              "Oversold" if pred['rsi'] < 30 else "Overbought" if pred['rsi'] > 70 else "Normal")


# ─────────────────────────────────────────────
#  AI PREDICTION BOX (UPGRADED)
# ─────────────────────────────────────────────
sig   = pred["signal"]
conf  = pred["confidence"]
score = pred["score"]
maxsc = pred["max_score"]

if "NAIK" in sig:
    box_bg = "#003320"; box_bd = "#00e676"; box_col = "#00e676"
elif "TURUN" in sig:
    box_bg = "#2d0011"; box_bd = "#ff3d57"; box_col = "#ff3d57"
else:
    box_bg = "#1a1500"; box_bd = "#ffd740"; box_col = "#ffd740"

def sig_color(c):
    return {"green": "#00e676", "red": "#ff3d57", "yellow": "#ffd740"}.get(c, "#c8d8e8")

tags_html = "".join(
    f'<span style="display:inline-block;margin:3px 4px 3px 0;padding:3px 10px;'
    f'background:rgba(255,255,255,.04);border:1px solid {sig_color(col)};'
    f'border-radius:3px;font-size:.68rem;color:{sig_color(col)};'
    f'font-family:IBM Plex Mono,monospace;">{name}: {val}</span>'
    for name, val, col in pred["signals"]
)

# Score bar
bar_filled = int(score / maxsc * 10)
bar_html = "".join(
    f'<span style="display:inline-block;width:18px;height:8px;margin:0 1px;'
    f'border-radius:2px;background:{box_col if i < bar_filled else "#1e2d42"};"></span>'
    for i in range(10)
)

st.markdown(f"""
<div style="background:{box_bg};border:1px solid {box_bd};border-left:4px solid {box_bd};
            border-radius:8px;padding:16px 22px;margin:14px 0 8px;">
    <div style="display:flex;align-items:flex-start;gap:28px;flex-wrap:wrap;">
        <div style="min-width:150px;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:.6rem;
                        color:#4a6a8a;letter-spacing:.14em;margin-bottom:3px;">🤖 PREDIKSI AI</div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:2.2rem;
                        font-weight:700;color:{box_col};line-height:1.1;">{sig}</div>
            <div style="font-family:'IBM Plex Mono',monospace;font-size:.7rem;
                        color:{box_col};opacity:.85;margin-top:2px;">
                Confidence: <b>{conf}%</b>
            </div>
            <div style="margin-top:8px;">{bar_html}</div>
            <div style="font-family:'IBM Plex Mono',monospace;font-size:.58rem;
                        color:#4a6a8a;margin-top:3px;">Skor: {score}/{maxsc}</div>
        </div>
        <div style="flex:1;min-width:300px;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:.6rem;
                        color:#4a6a8a;letter-spacing:.1em;margin-bottom:7px;">
                SINYAL TEKNIKAL (7 INDIKATOR)
            </div>
            {tags_html}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Grafik Utama",
    "📉 Indikator Osilator",
    "🗂️ Data Historis",
    "📋 Ringkasan Aset",
])

# ════════════════════════════════
# TAB 1 — CANDLESTICK CHART
# ════════════════════════════════
with tab1:
    # Determine subplot rows
    n_rows = 1 + int(show_vol)
    row_heights = [0.75, 0.25] if show_vol else [1.0]
    subplot_titles = [ticker] + (["Volume"] if show_vol else [])

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        row_heights=row_heights,
        vertical_spacing=0.02,
        subplot_titles=subplot_titles,
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"],
        low=df["Low"],   close=df["Close"],
        name="OHLC",
        increasing_line_color="#00e676",  decreasing_line_color="#ff3d57",
        increasing_fillcolor="#003320",   decreasing_fillcolor="#2d0011",
        whiskerwidth=0.6,
    ), row=1, col=1)

    # SMA
    if show_sma:
        fig.add_trace(go.Scatter(
            x=df.index, y=pred["_sma5"],
            name="SMA 5", line=dict(color="#00d4ff", width=1.2, dash="dot"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=pred["_sma20"],
            name="SMA 20", line=dict(color="#ffd740", width=1.2),
        ), row=1, col=1)
        if len(df) >= 50:
            fig.add_trace(go.Scatter(
                x=df.index, y=pred["_sma50"],
                name="SMA 50", line=dict(color="#ff9100", width=1.5),
            ), row=1, col=1)

    # Bollinger Bands
    if show_bb:
        fig.add_trace(go.Scatter(
            x=df.index, y=pred["_upper_bb"], name="BB Upper",
            line=dict(color="rgba(120,100,255,0.6)", width=1, dash="dash"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=pred["_lower_bb"], name="BB Lower",
            line=dict(color="rgba(120,100,255,0.6)", width=1, dash="dash"),
            fill="tonexty", fillcolor="rgba(100,80,200,0.06)",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=pred["_mid_bb"], name="BB Mid",
            line=dict(color="rgba(150,130,255,0.4)", width=1),
        ), row=1, col=1)

    # Volume
    if show_vol:
        vol_colors = ["#003320" if df["Close"].iloc[i] >= df["Open"].iloc[i]
                      else "#2d0011" for i in range(len(df))]
        fig.add_trace(go.Bar(
            x=df.index, y=df["Volume"], name="Volume",
            marker_color=vol_colors, marker_line_width=0,
            showlegend=False,
        ), row=2, col=1)
        # avg volume line
        avg20 = df["Volume"].rolling(20).mean()
        fig.add_trace(go.Scatter(
            x=df.index, y=avg20, name="Avg Vol (20)",
            line=dict(color="#ffd740", width=1, dash="dot"),
            showlegend=False,
        ), row=2, col=1)

    # Common layout
    tick_pfx = "Rp " if is_idr(ticker) else "$"
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        plot_bgcolor="#0a0e14",
        paper_bgcolor="#0a0e14",
        font=dict(family="IBM Plex Mono, monospace", color="#c8d8e8", size=11),
        legend=dict(bgcolor="rgba(15,21,32,.9)", bordercolor="#1e2d42",
                    borderwidth=1, font=dict(size=10)),
        hovermode="x unified",
        margin=dict(l=10, r=60, t=30, b=10),
        height=520 if show_vol else 460,
    )
    fig.update_xaxes(gridcolor="#1e2d42", showgrid=True, zeroline=False,
                     tickfont=dict(family="IBM Plex Mono", size=10))
    fig.update_yaxes(gridcolor="#1e2d42", showgrid=True, zeroline=False,
                     tickfont=dict(family="IBM Plex Mono", size=10), side="right")
    fig.update_yaxes(tickprefix=tick_pfx, row=1, col=1)
    if show_vol:
        fig.update_yaxes(tickformat=".2s", row=2, col=1)
    for ann in fig.layout.annotations:
        ann.font.color = "#4a6a8a"
        ann.font.size  = 10

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True})


# ════════════════════════════════
# TAB 2 — OSCILLATORS
# ════════════════════════════════
with tab2:
    n_osc = sum([show_rsi, show_macd, show_stoch])
    if n_osc == 0:
        st.info("ℹ️ Aktifkan minimal satu indikator (RSI / MACD / Stochastic) di sidebar.")
    else:
        osc_titles = (
            (["RSI (14)"] if show_rsi else []) +
            (["MACD (12,26,9)"] if show_macd else []) +
            (["Stochastic (%K/%D)"] if show_stoch else [])
        )
        fig_osc = make_subplots(
            rows=n_osc, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            subplot_titles=osc_titles,
        )
        row = 1

        if show_rsi:
            fig_osc.add_trace(go.Scatter(
                x=df.index, y=pred["_rsi"], name="RSI",
                line=dict(color="#00d4ff", width=1.5),
            ), row=row, col=1)
            fig_osc.add_hline(y=70, line_dash="dash", line_color="#ff3d57",
                              line_width=1, row=row, col=1)
            fig_osc.add_hline(y=30, line_dash="dash", line_color="#00e676",
                              line_width=1, row=row, col=1)
            fig_osc.add_hrect(y0=30, y1=70, fillcolor="rgba(0,212,255,.04)",
                              line_width=0, row=row, col=1)
            row += 1

        if show_macd:
            macd_col = ["#00e676" if v >= 0 else "#ff3d57"
                        for v in pred["_macd_hist"]]
            fig_osc.add_trace(go.Bar(
                x=df.index, y=pred["_macd_hist"], name="MACD Hist",
                marker_color=macd_col, marker_line_width=0,
            ), row=row, col=1)
            fig_osc.add_trace(go.Scatter(
                x=df.index, y=pred["_macd"], name="MACD",
                line=dict(color="#00d4ff", width=1.2),
            ), row=row, col=1)
            fig_osc.add_trace(go.Scatter(
                x=df.index, y=pred["_macd_sig"], name="Signal",
                line=dict(color="#ffd740", width=1.2),
            ), row=row, col=1)
            row += 1

        if show_stoch:
            fig_osc.add_trace(go.Scatter(
                x=df.index, y=pred["_stoch_k"], name="%K",
                line=dict(color="#00d4ff", width=1.2),
            ), row=row, col=1)
            fig_osc.add_trace(go.Scatter(
                x=df.index, y=pred["_stoch_d"], name="%D",
                line=dict(color="#ffd740", width=1.2, dash="dot"),
            ), row=row, col=1)
            fig_osc.add_hline(y=80, line_dash="dash", line_color="#ff3d57",
                              line_width=1, row=row, col=1)
            fig_osc.add_hline(y=20, line_dash="dash", line_color="#00e676",
                              line_width=1, row=row, col=1)

        fig_osc.update_layout(
            plot_bgcolor="#0a0e14", paper_bgcolor="#0a0e14",
            font=dict(family="IBM Plex Mono, monospace", color="#c8d8e8", size=11),
            legend=dict(bgcolor="rgba(15,21,32,.9)", bordercolor="#1e2d42",
                        borderwidth=1, font=dict(size=10)),
            hovermode="x unified",
            margin=dict(l=10, r=60, t=30, b=10),
            height=200 * n_osc + 40,
        )
        fig_osc.update_xaxes(gridcolor="#1e2d42", showgrid=True, zeroline=False,
                             tickfont=dict(family="IBM Plex Mono", size=10))
        fig_osc.update_yaxes(gridcolor="#1e2d42", showgrid=True, zeroline=False,
                             tickfont=dict(family="IBM Plex Mono", size=10), side="right")
        for ann in fig_osc.layout.annotations:
            ann.font.color = "#4a6a8a"
            ann.font.size  = 10

        st.plotly_chart(fig_osc, use_container_width=True,
                        config={"displayModeBar": True})


# ════════════════════════════════
# TAB 3 — HISTORICAL TABLE (30 hari)
# ════════════════════════════════
with tab3:
    n_rows_tbl = st.slider("Tampilkan hari terakhir:", 10, min(90, len(df)), 20)
    last_n = df.tail(n_rows_tbl).copy().iloc[::-1]

    close_s = last_n["Close"].astype(float)
    chg_s   = close_s.pct_change(-1) * -100

    def fp(v):
        return fmt_idr(v) if is_idr(ticker) else (f"${v:.6f}" if v < 1 else f"${v:,.2f}")

    display = pd.DataFrame({
        "Tanggal":     last_n.index.strftime("%d %b %Y"),
        "Open":        last_n["Open"].astype(float).apply(fp),
        "High":        last_n["High"].astype(float).apply(fp),
        "Low":         last_n["Low"].astype(float).apply(fp),
        "Close":       last_n["Close"].astype(float).apply(fp),
        "Close (IDR)": last_n["Close"].astype(float).apply(
                           lambda v: fmt_idr(v if is_idr(ticker) else v * usd_idr_rate)),
        "Volume":      last_n["Volume"].astype(float).apply(lambda v: f"{v:,.0f}"),
        "Change %":    chg_s.apply(lambda x: f"{x:+.2f}%" if pd.notna(x) else "—"),
    })

    st.dataframe(display.reset_index(drop=True),
                 use_container_width=True, hide_index=True)

    # Download CSV
    csv = display.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download CSV",
        data=csv,
        file_name=f"{ticker}_{period}_historis.csv",
        mime="text/csv",
    )


# ════════════════════════════════
# TAB 4 — RINGKASAN ASET
# ════════════════════════════════
with tab4:
    st.markdown("#### 📋 Statistik Ringkasan")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
        <div style="background:#131c2b;border:1px solid #1e2d42;border-radius:8px;padding:16px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:.65rem;color:#4a6a8a;
                    letter-spacing:.1em;margin-bottom:10px;">📈 STATISTIK HARGA</div>
        """, unsafe_allow_html=True)

        stats = {
            "Harga Sekarang":  fmt_price(latest, ticker),
            "Harga (IDR)":     fmt_idr(price_idr),
            "High Periode":    fmt_price(hi52, ticker),
            "Low Periode":     fmt_price(lo52, ticker),
            "Avg Close":       fmt_price(float(df["Close"].mean()), ticker),
            "Std Deviasi":     fmt_price(float(df["Close"].std()), ticker),
            "Return Periode":  f"{((latest / float(df['Close'].iloc[0])) - 1) * 100:+.2f}%",
        }
        for k, v in stats.items():
            color = "#00e676" if ("+" in str(v) and "Return" in k) else \
                    "#ff3d57" if ("-" in str(v) and "Return" in k) else "#c8d8e8"
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;
                        padding:5px 0;border-bottom:1px solid rgba(30,45,66,.5);">
                <span style="font-family:'IBM Plex Mono',monospace;font-size:.7rem;
                             color:#4a6a8a;">{k}</span>
                <span style="font-family:'IBM Plex Mono',monospace;font-size:.7rem;
                             color:{color};font-weight:500;">{v}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div style="background:#131c2b;border:1px solid #1e2d42;border-radius:8px;padding:16px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:.65rem;color:#4a6a8a;
                    letter-spacing:.1em;margin-bottom:10px;">🤖 RINGKASAN TEKNIKAL</div>
        """, unsafe_allow_html=True)

        tech_stats = {
            "RSI (14)":       f"{pred['rsi']:.2f}",
            "MACD":           f"{pred['macd']:.4f}",
            "MACD Signal":    f"{pred['macd_signal']:.4f}",
            "SMA 5":          fmt_price(pred['sma5'], ticker),
            "SMA 20":         fmt_price(pred['sma20'], ticker),
            "Momentum 3H":    f"{pred['momentum']:+.2f}%",
            "Stoch %K":       f"{pred['stoch_k']:.1f}",
            "Stoch %D":       f"{pred['stoch_d']:.1f}",
            "BB Position":    f"{pred['bb_pos']:.0%}",
        }
        for k, v in tech_stats.items():
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;
                        padding:5px 0;border-bottom:1px solid rgba(30,45,66,.5);">
                <span style="font-family:'IBM Plex Mono',monospace;font-size:.7rem;
                             color:#4a6a8a;">{k}</span>
                <span style="font-family:'IBM Plex Mono',monospace;font-size:.7rem;
                             color:#00d4ff;font-weight:500;">{v}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div style="margin-top:16px;background:#1a1000;border:1px solid #ffd740;
                border-left:3px solid #ffd740;border-radius:6px;padding:12px 16px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:.65rem;
                    color:#ffd740;letter-spacing:.1em;margin-bottom:4px;">
            ⚠️ DISCLAIMER
        </div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:.68rem;
                    color:#c8d8e8;line-height:1.7;">
            Dashboard ini hanya untuk tujuan edukasi dan analisis teknikal.<br>
            Prediksi AI bersifat probabilistik, bukan jaminan. Selalu lakukan
            riset mandiri dan konsultasi dengan profesional keuangan sebelum
            membuat keputusan investasi.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(f"""
<div style="font-family:'IBM Plex Mono',monospace;font-size:.62rem;
            color:#4a6a8a;text-align:center;padding:4px 0 12px;">
    CuanPredict AI v2.0  ·  Data: Yahoo Finance  ·
    Kurs USD/IDR: {usd_idr_rate:,.0f}  ·
    Cache: 5 menit  ·  {datetime.now().strftime('%H:%M:%S WIB')}  ·
    Bukan saran investasi
</div>
""", unsafe_allow_html=True)