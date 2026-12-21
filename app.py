"""
Momentum Board - live web app (Streamlit).
Deploy free on Streamlit Community Cloud. Needs these 3 files in one GitHub repo:
    app.py, nse_intraday_momentum.py, requirements.txt
"""
from datetime import datetime, timedelta, timezone, time as dtime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import nse_intraday_momentum as nse

IST = timezone(timedelta(hours=5, minutes=30))
BOARD_PATH = "/tmp/momentum_board.html"

st.set_page_config(page_title="Momentum Board", page_icon="📈", layout="wide")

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
    refresh_label = st.selectbox("Auto-refresh", ["Off", "1 min", "2 min", "5 min"], index=2)
    st.caption("Data: Yahoo Finance 5-minute candles (may be delayed). Screening tool only - not investment advice.")
    if st.button("Clear signal log"):
        st.session_state["log"] = []
        st.session_state["seen"] = set()

RUN_EVERY = {"Off": None, "1 min": "60s", "2 min": "120s", "5 min": "300s"}[refresh_label]


@st.cache_data(ttl=90, show_spinner="Downloading 5-minute data ...")
def load_data():
    return nse.download_all(nse.UNIVERSE)


@st.cache_data(ttl=300, show_spinner=False)
def load_indices():
    try:
        return nse.fetch_indices()
    except Exception:
        return []


@st.cache_data(ttl=120, show_spinner=False)
def load_oi(symbols):
    return nse.fetch_oi_map(list(symbols))


def market_status(now):
    open_ = now.weekday() < 5 and dtime(9, 15) <= now.time() <= dtime(15, 30)
    return open_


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
    if market_status(now):
        st.success(f"Market OPEN  |  {now.strftime('%a %d %b %H:%M:%S')} IST  |  refreshes: {refresh_label}  |  {lag_txt}")
    else:
        st.info(f"Market CLOSED  |  {now.strftime('%a %d %b %H:%M')} IST  |  showing the latest available session. "
                f"Live signals appear Mon-Fri 9:15-15:30 IST. ({lag_txt})")

    syms = tuple(nse.blast_symbols(data, cutoff, minscore=blast_min, limit=8))
    st.session_state["blast_syms"] = list(syms)
    oi, oi_note = load_oi(syms) if syms else ({}, None)
    ok = nse.build_board(data, cutoff, BOARD_PATH, load_indices(), oi=oi, oi_note=oi_note or "",
                         blast_limit=blast_n, blast_min=blast_min, blast_rvol=blast_rvol)
    if not ok:
        st.warning("Not enough data to build the board yet.")
        return
    with open(BOARD_PATH, encoding="utf-8") as f:
        components.html(f.read(), height=3400, scrolling=True)

    # ---------------- signal log (new signals since you opened the page) ----------------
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


# ---------------- LIVE CHART (TradingView widget, runs by itself, outside the refresh loop) ----------------
def tv_symbol(sym):
    return "NSE:" + sym.replace("&", "_").replace("-", "_")


st.subheader("Live chart (VWAP + EMA + RSI + Volume)")
opts = st.session_state.get("blast_syms") or []
opts = opts + [s for s in sorted(nse.UNIVERSE) if s not in opts]
pick = st.selectbox("Stock", opts, index=0, key="chart_sym")
tv = """
<div class="tradingview-widget-container" style="height:640px;width:100%">
  <div id="tv_chart" style="height:100%;width:100%"></div>
  <script src="https://s3.tradingview.com/tv.js"></script>
  <script>
  new TradingView.widget({autosize:true,symbol:"__SYM__",interval:"5",timezone:"Asia/Kolkata",theme:"dark",style:"1",
    locale:"in",enable_publishing:false,allow_symbol_change:true,hide_side_toolbar:false,withdateranges:true,
    studies:["VWAP@tv-basicstudies","MAExp@tv-basicstudies","RSI@tv-basicstudies"],container_id:"tv_chart"});
  </script>
</div>""".replace("__SYM__", tv_symbol(pick))
components.html(tv, height=660)
st.caption("Chart by TradingView (free widget). NSE prices there may be delayed unless your TradingView account has NSE real-time data.")
