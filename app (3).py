"""
Momentum Board - live web app (Streamlit).
Files in the GitHub repo: app.py, upstox_feed.py, live_view.py, nse_intraday_momentum.py, angel_feed.py, requirements.txt
Secrets (Streamlit app settings -> Secrets, NEVER on GitHub):
    UPSTOX_TOKEN   (Upstox Analytics Token - read only)
    ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET   (optional, for option OI)
"""
from datetime import datetime, timedelta, timezone, time as dtime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import angel_feed
import gold as gold_qm
import live_view
import nse_intraday_momentum as nse
import quasimodo
import upstox_feed as up

IST = timezone(timedelta(hours=5, minutes=30))
BOARD_PATH = "/tmp/momentum_board.html"
INDEX_NAMES = {"NIFTY 50": "Nifty 50", "BANK NIFTY": "Nifty Bank", "INDIA VIX": "India VIX", "IT": "Nifty IT",
               "AUTO": "Nifty Auto", "PHARMA": "Nifty Pharma", "FMCG": "Nifty FMCG", "METAL": "Nifty Metal",
               "ENERGY": "Nifty Energy", "REALTY": "Nifty Realty", "PSU BANK": "Nifty PSU Bank"}

st.set_page_config(page_title="Momentum Board", page_icon="📈", layout="wide")


def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def get_creds():
    c = {"api_key": secret("ANGEL_API_KEY"), "client_code": secret("ANGEL_CLIENT_CODE"),
         "pin": secret("ANGEL_PIN"), "totp_secret": secret("ANGEL_TOTP_SECRET")}
    return c if all(c.values()) else None


TOKEN = secret("UPSTOX_TOKEN")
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
    st.caption("Upstox: " + ("token mila" if TOKEN else "UPSTOX_TOKEN Secrets me nahi hai"))
    if CREDS and st.button("Test Angel One login"):
        ok, msg = angel_feed.test_login(CREDS)
        (st.success if ok else st.error)(msg)
    st.caption("Screening tool only - not investment advice.")


# ---------------- data (cached, shared by all viewers) ----------------
@st.cache_data(ttl=6 * 3600, show_spinner="Upstox stock list ...")
def load_master():
    return up.load_master(nse.UNIVERSE, INDEX_NAMES)


@st.cache_data(ttl=6 * 3600, show_spinner="Pichhle dino ka data (din me ek baar) ...")
def load_history(day):
    return up.all_history(TOKEN, load_master()[0])


@st.cache_data(ttl=180, show_spinner="Scanning ...")
def load_upstox():
    eq = load_master()[0]
    return up.all_candles(TOKEN, eq, load_history(str(datetime.now(IST).date())))


@st.cache_data(ttl=300, show_spinner="Yahoo data (delayed) ...")
def load_yahoo():
    return nse.download_all(nse.UNIVERSE), nse.fetch_indices()


@st.cache_data(ttl=2, show_spinner=False)
def load_ltp():
    eq, idx = load_master()
    q = up.ltp(TOKEN, list(eq.values()) + list(idx.values()))
    return ({s: q[k] for s, k in eq.items() if k in q}, {n: q[k] for n, k in idx.items() if k in q})


@st.cache_data(ttl=30, show_spinner=False)
def load_chart_candles(sym):
    return up.intraday(TOKEN, load_master()[0][sym])


@st.cache_data(ttl=180, show_spinner=False)
def load_oi(symbols):
    creds = get_creds()
    if creds:
        return angel_feed.fetch_oi_map(list(symbols), creds)
    out, note = nse.fetch_oi_map(list(symbols))
    if note:
        note = "OI is not live: NSE blocks cloud servers"
    return out, note


@st.cache_data(ttl=600, max_entries=3, show_spinner="Board bana rahe hain ...")
def board_html(stamp, cutoff, min_score, topn, blast_n, blast_min, blast_rvol, _data, _indices, _source):
    nse.MIN_SCORE, nse.TOPN = min_score, topn
    syms = tuple(nse.blast_symbols(_data, cutoff, minscore=blast_min, limit=6))
    oi, note = load_oi(syms) if syms else ({}, None)
    if not nse.build_board(_data, cutoff, BOARD_PATH, _indices, oi=oi, oi_note=note or "",
                           blast_limit=blast_n, blast_min=blast_min, blast_rvol=blast_rvol):
        return None, syms
    with open(BOARD_PATH, encoding="utf-8") as f:
        return f.read().replace("Yahoo Finance data (may be delayed)", _source), syms


@st.cache_resource
def backoff():
    return {"until": 0.0, "error": None}


@st.cache_resource
def signal_store():
    return {}


def signal_log(data, date, min_score, now):
    """For every stock: the FIRST completed 5-min candle of the session where it reached the score.
    Calculated from candles, so the time does not depend on when the page was opened."""
    store = signal_store()
    for k in [k for k in store if k[1] != date]:
        del store[k]
    rows = []
    for sym, d in data.items():
        days = nse.split_sessions(d)
        if date not in days:
            continue
        keys = sorted(days)
        k = keys.index(date)
        prev = [days[x] for x in keys[max(0, k - nse.HIST_DAYS):k] if len(days[x]) >= 60]
        day = days[date]
        done = int((day.index + pd.Timedelta(minutes=5) <= now).sum())
        state = store.setdefault((sym, date, min_score), {"n": 3, "found": {}})
        for i in range(state["n"] + 1, done + 1):
            sub = day.iloc[:i]
            m = nse.metrics_for(sub, prev)
            if m is None or abs(m["chg"]) * 100 > nse.MAX_MOVE_PCT:
                continue
            for side, (score, flags) in zip(("LONG", "SHORT"), nse.score_sides(m)):
                if score >= min_score and side not in state["found"]:
                    entry, sl, tp, _ = nse.trade_plan(m, side)
                    state["found"][side] = {
                        "time": (sub.index[-1] + timedelta(minutes=5)).strftime("%H:%M"), "stock": sym, "side": side,
                        "score": score, "entry": round(entry, 2), "sl": round(sl, 2), "target": round(tp, 2),
                        "signals": flags}
        state["n"] = max(state["n"], done)
        rows += state["found"].values()
    return sorted(rows, key=lambda r: (r["time"], r["score"]), reverse=True)


def sentiment(data, date, prices, indices):
    """5 simple checks, each +1 (bullish), -1 (bearish) or 0."""
    reasons = []

    def add(name, text, vote):
        reasons.append([name, text, vote])

    def vote(x, up_at, dn_at):
        return 1 if x > up_at else -1 if x < dn_at else 0

    for name in ("NIFTY 50", "BANK NIFTY"):
        if name in indices:
            val, chg = indices[name]
            add(name, f"{val:,.2f} ({chg:+.2f}%)", vote(chg, 0.3, -0.3))
    adv = dec = above = total = 0
    for sym, d in data.items():
        day = d[d.index.date == date]
        if day.empty:
            continue
        q = prices.get(sym)
        last = q["ltp"] if q else float(day["Close"].iloc[-1])
        if q and q["cp"]:
            prev = q["cp"]
        else:
            before = d[d.index.date < date]
            prev = float(before["Close"].iloc[-1])
        adv += last > prev
        dec += last < prev
        vol = day["Volume"].sum()
        if vol > 0:
            total += 1
            above += last > ((day["High"] + day["Low"] + day["Close"]) / 3 * day["Volume"]).sum() / vol
    if adv + dec:
        add("Advance / Decline", f"{adv} upar, {dec} neeche", vote(adv / (adv + dec), 0.6, 0.4))
    if total:
        add("VWAP ke upar", f"{above} / {total} stocks", vote(above / total, 0.6, 0.4))
    if "INDIA VIX" in indices:
        val, chg = indices["INDIA VIX"]
        add("INDIA VIX (dar)", f"{val:.2f} ({chg:+.2f}%)", -vote(chg, 5, -5))
    score = sum(r[2] for r in reasons)
    return {"label": "BULLISH" if score >= 2 else "BEARISH" if score <= -2 else "SIDEWAYS",
            "score": score, "reasons": reasons}


def market_open(now):
    return now.weekday() < 5 and dtime(9, 15) <= now.time() <= dtime(15, 30)


def chart_payload(sym, data, price, now, live):
    d = data[sym]
    if live:
        fresh = load_chart_candles(sym)
        if len(fresh):
            d = pd.concat([d, fresh])
            d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d.iloc[-225:].copy()
    ltp = price["ltp"] if price else None
    if ltp and market_open(now) and now.time() < dtime(15, 30):   # move the running candle with the live price
        bar = pd.Timestamp(now).tz_convert("Asia/Kolkata").floor("5min")
        if d.index[-1] == bar:
            i = d.index[-1]
            d.loc[i, ["High", "Low", "Close"]] = [max(d.loc[i, "High"], ltp), min(d.loc[i, "Low"], ltp), ltp]
        elif d.index[-1].date() == bar.date() and bar > d.index[-1]:
            d.loc[bar] = {"Open": ltp, "High": ltp, "Low": ltp, "Close": ltp, "Volume": 0}
    day = d.index.date
    tv = (d["High"] + d["Low"] + d["Close"]) / 3 * d["Volume"]
    vwap = tv.groupby(day).cumsum() / d["Volume"].groupby(day).cumsum().replace(0, float("nan"))
    bars = [[t.strftime("%d %b %H:%M"), r.Open, r.High, r.Low, r.Close, int(r.Volume), None if pd.isna(v) else round(v, 2)]
            for t, r, v in zip(d.index, d.itertuples(), vwap)]
    chg = (ltp / price["cp"] - 1) * 100 if ltp and price.get("cp") else None
    return {"sym": sym, "bars": bars, "ltp": ltp, "chg": chg}


@st.cache_data(ttl=600, max_entries=2, show_spinner="Quasimodo scan + backtest ...")
def qm_scan(stamp, _data, _now):
    return quasimodo.scan(_data, _now)


@st.cache_data(ttl=600, max_entries=4, show_spinner="Best setups chun rahe hain ...")
def qm_top(stamp, limit, _data, _setups, _now):
    return quasimodo.top_picks(_data, _setups, _now, limit)


st.title("📈 Momentum Board")
VIEWS = ["📋 Signals + Sentiment", "📈 Live Charts", "🔥 Scanner Board", "🎯 A+ Quasimodo", "🥇 XAUUSD"]
view = st.radio("View", VIEWS, index=0, horizontal=True, label_visibility="collapsed")


@st.fragment(run_every="3s")
def live():
    now = datetime.now(IST)
    prices, indices, data, error = {}, {}, {}, None
    wait = backoff()
    if TOKEN and now.timestamp() < wait["until"]:
        error = wait["error"]
    elif TOKEN:
        try:
            data = load_upstox()
            prices, idx = load_ltp()
            indices = {n: (q["ltp"], (q["ltp"] / q["cp"] - 1) * 100) for n, q in idx.items() if q["cp"]}
        except Exception as e:
            error = str(e)
            wait.update(until=now.timestamp() + 60, error=error)     # retry after 1 min, don't hammer the API
    live_feed = bool(data)
    if not live_feed:
        data, yidx = load_yahoo()
        indices = {n: (v, c) for n, v, c in yidx}
        prices = {}
    if error:
        st.error("Upstox: " + error)
    if not data:
        st.error("Abhi data nahi mil raha. Thodi der me dobara koshish hogi.")
        return

    date = max(d.index[-1].date() for d in data.values())
    last_bar = max(d.index[-1] for d in data.values())
    src = "Upstox live price" if prices else ("Upstox candles (live price nahi)" if live_feed else "Yahoo DELAYED data")
    if market_open(now):
        msg = f"● MARKET OPEN | {now.strftime('%H:%M:%S')} IST | {src} | scan har 3 min"
        (st.success if prices else st.warning)(msg)
    else:
        st.info(f"Market CLOSED | session {date} | {src}")

    log = signal_log(data, date, min_score, now)
    if replay:
        log = [r for r in log if r["time"] <= replay.strftime("%H:%M")]
    rows = [dict(r, live=(prices.get(r["stock"]) or {}).get("ltp")) for r in log]

    if view == VIEWS[0]:
        live_view.live_panel(title=f"Aaj ka market sentiment ({date})",
                             sentiment=sentiment(data, date, prices, indices), rows=rows, key="panel", default=None)
    elif view == VIEWS[1]:
        options = sorted(data)
        picked = st.session_state.get("kept_syms") or list(dict.fromkeys([r["stock"] for r in rows] + options))[:2]
        st.session_state.setdefault("chart_syms", picked)
        st.session_state["chart_syms"] = [s for s in st.session_state["chart_syms"] if s in options]
        chosen = st.multiselect("Stocks (up to 4)", options, key="chart_syms", max_selections=4)
        st.session_state["kept_syms"] = chosen       # remember the choice while another view is open
        if chosen:
            live_view.charts(charts=[chart_payload(s, data, prices.get(s), now, live_feed) for s in chosen],
                             key="charts", default=None)
    elif view == VIEWS[3]:
        setups = qm_scan((str(last_bar), live_feed, int(now.timestamp() // 180)), data, now)
        mood = sentiment(data, date, prices, indices)["label"]
        kind = st.radio("Quasimodo mode", ["⭐ Top Picks (strict)", "Sab setups (A+ / A)"], horizontal=True)
        cutoff_ok = lambda s: not replay or s["found"] <= replay.strftime("%H:%M")
        if kind.startswith("⭐"):
            limit = st.slider("Din me zyada se zyada kitne stocks", 2, 4, 3)
            picks, waiting = qm_top((str(last_bar), live_feed, int(now.timestamp() // 180)), limit, data, setups, now)
            history_set, out_of, title = picks, 18, f"Top {limit} Picks"
            today = sorted((s for s in picks if s["day"] == date and cutoff_ok(s)), key=lambda s: s["found"], reverse=True)
            shown = today + [w for w in waiting if w["day"] == date and cutoff_ok(w)][:max(limit - len(today), 0)]
        else:
            history_set, out_of, title = setups, 10, "Sab setups"
            today = sorted((s for s in setups if s["day"] == date and s["grade"] in ("A+", "A") and cutoff_ok(s)),
                           key=lambda s: s["found"], reverse=True)
            shown = today
        table = [{"found": s["found"], "stock": s["stock"], "side": s["side"], "grade": s["grade"], "score": s["score"],
                  "status": s["status"], "filled": s.get("filled"), "entry": s["entry"], "sl": s["sl"],
                  "target": s["target"], "why": s["why"], "live": (prices.get(s["stock"]) or {}).get("ltp"),
                  "market": {"BUY": "BULLISH", "SELL": "BEARISH"}[s["side"]] == mood} for s in shown]
        past = [s for s in history_set if s["day"] < date]
        live_view.qm_panel(rows=table, mood=mood, title=title, out_of=out_of,
                           stats=[x for x in quasimodo.stats(past, ("TOP",) if out_of == 18 else ("A+", "A", "B"))],
                           sessions=len({s["day"] for s in setups if s["day"] < date}), key="qm", default=None)
        if today:
            labels = {f'{s["stock"]} {s["side"]} {s["found"]} ({s["grade"]})': s for s in today}
            pick = labels[st.selectbox("Setup ka chart", list(labels))]
            chart = chart_payload(pick["stock"], data, prices.get(pick["stock"]), now, live_feed)
            chart["levels"] = [[pick["entry"], "ENTRY", "#38bdf8"], [pick["sl"], "SL", "#ef4444"],
                               [pick["target"], "TARGET", "#22c55e"]]
            chart["points"] = pick["points"]
            live_view.charts(charts=[chart], key="qm_chart", default=None)
    else:
        chips = [(n, v, c) for n, (v, c) in indices.items()]
        source = "Upstox data" if live_feed else "Yahoo Finance data (delayed)"
        html, _ = board_html((str(last_bar), live_feed), replay, min_score, topn, blast_n, blast_min, blast_rvol,
                             data, chips, source)
        if html:
            live_view.board_view(html=html, prices={s: q["ltp"] for s, q in prices.items() if not replay},
                                 key="board", default=None)
        else:
            st.warning("Board ke liye abhi data kam hai (9:35 ke baad banega).")

def gold():
    """View only: TradingView's own widget streams XAUUSD by itself (outside the refresh loop)."""
    tf = st.radio("Timeframe", ["1", "5", "15", "60"], index=1, horizontal=True, format_func=lambda x: x + " min")
    components.html(
        '<div id="g" style="height:640px"></div><script src="https://s3.tradingview.com/tv.js"></script>'
        '<script>new TradingView.widget({container_id:"g",autosize:true,symbol:"OANDA:XAUUSD",interval:"%s",'
        'timezone:"Asia/Kolkata",theme:"dark",style:"1",locale:"in",allow_symbol_change:false,'
        'studies:["MAExp@tv-basicstudies","RSI@tv-basicstudies"]});</script>' % tf, height=660)
    st.caption("Chart: TradingView (live). Neeche ke signals Twelve Data se, sirf analysis / paper practice ke liye.")
    gold_qm.signals()


if view == VIEWS[4]:
    gold()
else:
    live()
