"""XAUUSD Quasimodo scanner (5-min), data: Twelve Data. Key comes from Streamlit Secrets: TWELVE_KEY."""
import pandas as pd
import requests
import streamlit as st

import live_view
import quasimodo as qm

COST = 0.30      # assumed spread + slippage in USD per ounce
MIN_SCORE = 5    # out of 8
WAIT = 24        # candles allowed for the retest


@st.cache_data(ttl=180, show_spinner="Gold data ...")        # 180s keeps a full day under 800 free requests
def load(key):
    r = requests.get("https://api.twelvedata.com/time_series", timeout=30, params={
        "symbol": "XAU/USD", "interval": "5min", "outputsize": 5000, "timezone": "Asia/Kolkata", "apikey": key})
    js = r.json()
    if js.get("status") != "ok":
        return None, str(js.get("message", r.status_code))
    d = pd.DataFrame(js["values"])
    d.index = pd.to_datetime(d.pop("datetime")).dt.tz_localize("Asia/Kolkata")
    d.index.name = None
    d = d[["open", "high", "low", "close"]].astype(float).sort_index()
    d.columns = ["Open", "High", "Low", "Close"]
    return d, None


def scan(d):
    """Break of structure -> retest of left shoulder -> rejection candle -> entry at its close."""
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    prev = pd.Series(c).shift(1).fillna(c[0])
    atr = pd.concat([pd.Series(h - l), (pd.Series(h) - prev).abs(), (pd.Series(l) - prev).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean()
    e50 = pd.Series(c).ewm(span=50, adjust=False).mean()
    e200 = pd.Series(c).ewm(span=200, adjust=False).mean()
    piv, swings, n, used, out = qm._pivots(h, l), [], 0, set(), []
    for i in range(200, len(d)):
        while n < len(piv) and piv[n][3] <= i - 1:
            qm._add_swing(swings, piv[n])
            n += 1
        if len(swings) < 3:
            continue
        ls, neck, head = swings[-3:]
        for side, sign, kinds in (("BUY", 1, "LHL"), ("SELL", -1, "HLH")):
            if ls[1] + neck[1] + head[1] != kinds or (head[2] - ls[2]) * sign >= 0 or (ls[0], side) in used:
                continue
            if not ((c[i] - neck[2]) * sign > 0 and (c[i - 1] - neck[2]) * sign <= 0) or i - ls[0] > qm.MAX_AGE:
                continue
            used.add((ls[0], side))
            sl = head[2] - sign * 0.1 * atr[i]
            extreme = h[head[0]:i + 1].max() if sign > 0 else l[head[0]:i + 1].min()
            for j in range(i + 1, min(i + WAIT + 1, len(d))):
                if (l[j] <= sl) if sign > 0 else (h[j] >= sl):
                    break
                rng = (h[j] - l[j]) or 1e-9
                touched = (l[j] <= ls[2] + 0.25 * atr[j]) if sign > 0 else (h[j] >= ls[2] - 0.25 * atr[j])
                rejected = (c[j] - o[j]) * sign > 0 and ((c[j] - l[j]) if sign > 0 else (h[j] - c[j])) / rng >= 0.6
                if not (touched and rejected):
                    continue
                entry, risk = c[j], (c[j] - sl) * sign
                if risk < atr[j] * 0.8 or risk > atr[j] * 6:
                    break
                checks = [("Bada trend (EMA200)", 2, (c[j] - e200[j]) * sign > 0),
                          ("EMA50", 1, (c[j] - e50[j]) * sign > 0),
                          ("Room 2R", 2, (extreme - entry) * sign >= 2 * risk),
                          ("Strong break", 1, abs(c[i] - o[i]) >= atr[i]),
                          ("Deep head", 1, (ls[2] - head[2]) * sign >= 0.5 * atr[i]),
                          ("London/NY time", 1, 12 <= d.index[j].hour < 23)]
                score = sum(w for _, w, ok in checks if ok)
                if score < MIN_SCORE:
                    break
                tp, status, r = entry + sign * 2 * risk, "OPEN", None
                for k in range(j + 1, len(d)):
                    if (l[k] <= sl) if sign > 0 else (h[k] >= sl):      # both in one candle -> SL
                        status, r = "SL", -1 - COST / risk
                        break
                    if (h[k] >= tp) if sign > 0 else (l[k] <= tp):
                        status, r = "TARGET", 2 - COST / risk
                        break
                t = d.index[j] + pd.Timedelta(minutes=5)
                out.append({"day": t.date(), "at": t, "found": t.strftime("%H:%M"), "filled": t.strftime("%H:%M"),
                            "stock": "XAUUSD", "side": side, "grade": "A+" if score >= 7 else "A", "score": score,
                            "entry": round(entry, 2), "sl": round(sl, 2), "target": round(tp, 2), "status": status, "r": r,
                            "why": " + ".join(name for name, _, ok in checks if ok),
                            "points": [[d.index[p[0]].strftime("%d %b %H:%M"), p[2], name] for p, name in ((ls, "LS"), (head, "HEAD"))]})
                break
    return sorted(out, key=lambda s: s["at"])


@st.fragment(run_every="60s")
def signals():
    try:
        key = st.secrets.get("TWELVE_KEY")
    except Exception:
        key = None
    if not key:
        st.info("Signals ke liye Secrets me TWELVE_KEY daalein. Upar ka chart bina key ke chalta hai.")
        return
    d, error = load(key)
    if error:
        st.error("Twelve Data: " + error)
        return
    d = d[d.index + pd.Timedelta(minutes=5) <= pd.Timestamp.now(tz="Asia/Kolkata")]     # finished candles only
    setups = scan(d)
    today = d.index[-1].date()
    shown = [s for s in setups if s["day"] == today][:4]           # first 4 of the day, no hindsight
    past, count = [], {}
    for s in setups:
        count[s["day"]] = count.get(s["day"], 0) + 1
        if s["day"] < today and count[s["day"]] <= 4:
            past.append(s)
    price = float(d["Close"].iloc[-1])
    st.caption(f"Last 5-min close {price:.2f} ({(d.index[-1] + pd.Timedelta(minutes=5)).strftime('%d %b %H:%M')} IST). Signal data har 3 min me.")
    stats = qm.stats([dict(s, grade="A+" if s["grade"] == "A+" else "A") for s in past], ("A+", "A"))
    rows = [dict({k: v for k, v in s.items() if k not in ("day", "at", "points")}, live=price, market=True) for s in shown[::-1]]
    live_view.qm_panel(rows=rows, mood="Gold", title="XAUUSD", out_of=8, stats=stats,
                       sessions=len({x for x in d.index.date if x < today}), key="gold_qm", default=None)
    bars = [[t.strftime("%d %b %H:%M"), r.Open, r.High, r.Low, r.Close, 0, None] for t, r in zip(d.index[-225:], d.iloc[-225:].itertuples())]
    chart = {"sym": "XAUUSD", "bars": bars, "ltp": price, "chg": None}
    if shown:
        s = shown[-1]
        chart["levels"] = [[s["entry"], "ENTRY", "#38bdf8"], [s["sl"], "SL", "#ef4444"], [s["target"], "TARGET", "#22c55e"]]
        chart["points"] = s["points"]
    live_view.charts(charts=[chart], key="gold_chart", default=None)
