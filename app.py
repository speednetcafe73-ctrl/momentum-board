"""
Momentum Board - live web app (Streamlit).
Files needed in the GitHub repo: app.py, nse_intraday_momentum.py, angel_feed.py, requirements.txt
Secrets (Streamlit app settings -> Secrets, NEVER on GitHub):
    ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET
"""
from datetime import datetime, timedelta, timezone, time as dtime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import angel_feed
import nse_intraday_momentum as nse

IST = timezone(timedelta(hours=5, minutes=30))
BOARD_PATH = "/tmp/momentum_board.html"

st.set_page_config(page_title="Momentum Board", page_icon="📈", layout="wide")


def get_creds():
    try:
        s = st.secrets
        c = {"api_key": s.get("ANGEL_API_KEY"), "client_code": s.get("ANGEL_CLIENT_CODE"),
             "pin": s.get("ANGEL_PIN"), "totp_secret": s.get("ANGEL_TOTP_SECRET")}
        return c if all(c.values()) else None
    except Exception:
        return None


CREDS = get_creds()

# ---------------- sidebar settings ----------------
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Live (latest bar)", "Replay a time (latest session)"], index=0)
    replay = st.time_input("Replay time (IST)", value=dtime(10, 0)) if mode.startswith("Replay") else None
    min_score = st.slider("Minimum score (of 10)", 4, 9, nse.MIN_SCORE)
    topn = st.slider("Picks per side", 3, 15, 8)
    blast_n = st.slider("Blast picks to show", 1, 6, 4)
    blast_min = st.slider("Blast minimum score", 6, 10, nse.BLAST_MIN)
    blast_rvol = st.slider("Blast minimum volume (x normal)", 1.0, 3.0, nse.BLAST_MIN_RVOL, 0.1)
    refresh_label = st.selectbox("Auto-refresh", ["Off", "1 min", "2 min", "5 min"], index=1)
    st.subheader("Angel One (live OI)")
    if CREDS:
        st.caption("Keys found in Secrets.")
        if st.button("Test Angel One login"):
            ok, msg = angel_feed.test_login(CREDS)
            (st.success if ok else st.error)(msg)
    else:
        st.caption("Not connected. Add the 4 ANGEL_* values in app Secrets to get live OI.")
    st.caption("Candles: Yahoo Finance 5-min (may lag a few minutes). Screening tool only - not investment advice.")
    if st.button("Clear signal log"):
        st.session_state["log"] = []
        st.session_state["seen"] = set()

RUN_EVERY = {"Off": None, "1 min": "60s", "2 min": "120s", "5 min": "300s"}[refresh_label]


@st.cache_data(ttl=60, show_spinner="Downloading 5-minute data ...")
def load_data():
    return nse.download_all(nse.UNIVERSE)


@st.cache_data(ttl=300, show_spinner=False)
def load_indices():
    try:
        return nse.fetch_indices()
    except Exception:
        return []


@st.cache_data(ttl=90, show_spinner="Reading option-chain OI ...")
def load_oi(symbols):
    creds = get_creds()
    if creds:
        return angel_feed.fetch_oi_map(list(symbols), creds)
    out, note = nse.fetch_oi_map(list(symbols))
    if note:
        note = "OI is not live: connect Angel One (sidebar) - NSE blocks cloud servers"
    return out, note


def market_open(now):
    return now.weekday() < 5 and dtime(9, 15) <= now.time() <= dtime(15, 30)


@st.fragment(run_every=RUN_EVERY)
def board():
    nse.MIN_SCORE = min_score
    nse.TOPN = topn
    now = datetime.now(IST)
    data = load_data()
    if not data:
        st.error("No data from Yahoo Finance right now (it may be rate-limiting). Try again in a minute.")
        return
    cutoff = replay if replay else None

    last_bar = max(d.index[-1] for d in data.values())
    lag = (now - last_bar.to_pydatetime()).total_seconds() / 60
    lag_txt = f"last candle {last_bar.strftime('%H:%M')} IST ({max(lag, 0):.0f} min old)"
    src = "OI: Angel One" if CREDS else "OI: not connected"
    if market_open(now):
        st.success(f"● LIVE  |  {now.strftime('%a %d %b %H:%M:%S')} IST  |  refresh {refresh_label}  |  {lag_txt}  |  {src}")
    else:
        st.info(f"Market CLOSED  |  {now.strftime('%a %d %b %H:%M')} IST  |  showing the latest session. "
                f"Live signals Mon-Fri 9:15-15:30 IST. ({lag_txt})")

    syms = tuple(nse.blast_symbols(data, cutoff, minscore=blast_min, limit=6))
    st.session_state["blast_syms"] = list(syms)
    oi, oi_note = load_oi(syms) if syms else ({}, None)
    ok = nse.build_board(data, cutoff, BOARD_PATH, load_indices(), oi=oi, oi_note=oi_note or "",
                         blast_limit=blast_n, blast_min=blast_min, blast_rvol=blast_rvol)
    if not ok:
        st.warning("Not enough data to build the board yet.")
        return
    with open(BOARD_PATH, encoding="utf-8") as f:
        components.html(f.read(), height=3400, scrolling=True)

    # ---------------- signal log ----------------
    uni = nse.build_universe(data)
    date = max(keys[-1] for _, keys in uni.values())
    cands = nse.pick_candidates(uni, date, cutoff)
    log = st.session_state.setdefault("log", [])
    seen = st.session_state.setdefault("seen", set())
    fresh = []
    for c in sorted(cands, key=lambda x: -x["score"]):
        key = (str(date), c["sym"], c["side"])
        if key in seen:
            continue
        seen.add(key)
        fresh.append(c)
        log.insert(0, {"time": now.strftime("%H:%M"), "stock": c["sym"], "side": c["side"], "score": c["score"],
                       "entry": round(c["entry"], 2), "SL": round(c["sl"], 2), "target": round(c["tp"], 2),
                       "signals": c["flags"]})
    for c in fresh[:3]:
        st.toast(f"NEW {c['side']}: {c['sym']}  score {c['score']}/10  entry {c['entry']:.2f}")
    st.subheader("Signal log (new signals since you opened this page)")
    if log:
        st.dataframe(pd.DataFrame(log), use_container_width=True, hide_index=True)
    else:
        st.caption("No signal yet. A stock appears here when it reaches the minimum score.")


st.title("📈 Momentum Board")
board()


# ---------------- LIVE CHARTS: TradingView grid (outside the refresh loop, so charts never flicker) ----------------
def tv_symbol(sym):
    return "NSE:" + sym.replace("&", "_").replace("-", "_")


def _use_blast():
    st.session_state["chart_syms"] = list(st.session_state.get("blast_syms", []))[:4]


st.subheader("Live charts (VWAP + EMA + RSI)")
all_syms = sorted(nse.UNIVERSE)
default = [s for s in st.session_state.get("blast_syms", []) if s in all_syms][:4] or all_syms[:2]
if "chart_syms" not in st.session_state:
    st.session_state["chart_syms"] = default
chosen = st.multiselect("Stocks (up to 4)", all_syms, key="chart_syms", max_selections=4)
st.button("Use current Blast picks", on_click=_use_blast)
if chosen:
    boxes, scripts = [], []
    for i, sym in enumerate(chosen):
        boxes.append(f'<div class="b"><div id="tv{i}" style="height:100%"></div></div>')
        scripts.append('new TradingView.widget({autosize:true,symbol:"%s",interval:"5",timezone:"Asia/Kolkata",theme:"dark",'
                       'style:"1",locale:"in",enable_publishing:false,allow_symbol_change:true,hide_side_toolbar:true,'
                       'studies:["VWAP@tv-basicstudies","MAExp@tv-basicstudies","RSI@tv-basicstudies"],container_id:"tv%d"});'
                       % (tv_symbol(sym), i))
    rows = (len(chosen) + 1) // 2
    html = ('<style>body{margin:0;background:#0b0f1a}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:8px}'
            '.b{height:520px;border:1px solid #1e2a44;border-radius:10px;overflow:hidden}</style>'
            '<div class="g">' + "".join(boxes) + '</div>'
            '<script src="https://s3.tradingview.com/tv.js"></script><script>' + "".join(scripts) + '</script>')
    components.html(html, height=540 * rows + 10, scrolling=True)
st.caption("Charts by TradingView (free widget) - they run by themselves, no refresh needed. "
           "NSE prices there may be delayed unless your TradingView account has NSE real-time data.")
