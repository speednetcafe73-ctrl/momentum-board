"""
NSE Intraday Momentum Scanner (F&O stocks)  -  free, runs in Google Colab / any PC.

What it does
  1) Downloads 5-minute data of liquid F&O stocks (Yahoo Finance, free).
  2) Scores each stock for ONE-SIDED intraday momentum (long and short):
       Opening-range breakout, VWAP trend, relative volume (money flowing in),
       gap-and-go, RSI, EMA20, day move.
  3) Gives Entry / Stop-loss / Target for the top stocks.
  4) --backtest : replays the same rules on the last ~40 sessions so you can see
       whether they actually make money (after costs) BEFORE risking real money.
  5) --greeks   : for the top picks, pulls the NSE option chain and shows PCR,
       OI build-up, support/resistance strikes, ATM IV and Delta/Gamma/Theta/Vega
       (best-effort: NSE sometimes blocks cloud servers).

Setup:   pip install yfinance pandas numpy requests
Usage:
  python nse_intraday_momentum.py                      # scan (latest session, all bars)
  python nse_intraday_momentum.py --time 10:00         # replay: what it would have picked at 10:00
  python nse_intraday_momentum.py --backtest           # test rules on past sessions
  python nse_intraday_momentum.py --greeks             # add option-chain Greeks for top picks
  python nse_intraday_momentum.py --html               # build a dashboard web page (momentum_board.html)
  python nse_intraday_momentum.py --min-score 6 --top 8

This is a screening tool, NOT a guarantee of profit. Always use a stop-loss.
"""

import argparse
import html as _html
import math
import sys
import time as _time
from datetime import datetime, time as dtime, timedelta
from urllib.parse import quote

import numpy as np
import pandas as pd

TZ = "Asia/Kolkata"

# ---------------- SETTINGS ----------------
HISTORY = "60d"        # Yahoo allows max 60 days of 5-minute data
HIST_DAYS = 10         # sessions used for "normal volume" comparison
MIN_SCORE = 7          # out of 10
TOPN = 5               # picks per side
MAX_MOVE_PCT = 5.0     # skip stocks already moved more than this (chasing risk)
SL_ATR = 3.0           # stop = 3 x ATR(5m) ...
MIN_RISK_PCT = 0.4     # ... but never tighter than 0.4% of price
RR = 2.0               # target = 2 x risk
COST_PCT = 0.05        # round-trip cost + slippage assumption (% of price)
RISK_FREE = 0.07       # for Black-Scholes

UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "SBIN", "ITC", "LT",
    "KOTAKBANK", "AXISBANK", "HINDUNILVR", "BAJFINANCE", "MARUTI", "SUNPHARMA", "M&M", "NTPC",
    "POWERGRID", "ONGC", "TITAN", "ULTRACEMCO", "ADANIENT", "ADANIPORTS", "COALINDIA",
    "TATASTEEL", "JSWSTEEL", "HCLTECH", "WIPRO", "TECHM", "BAJAJFINSV", "ASIANPAINT",
    "NESTLEIND", "GRASIM", "HINDALCO", "DRREDDY", "CIPLA", "EICHERMOT", "BPCL", "INDUSINDBK",
    "HEROMOTOCO", "APOLLOHOSP", "TRENT", "SHRIRAMFIN", "BAJAJ-AUTO", "SBILIFE", "HDFCLIFE",
    "VEDL", "PNB", "BANKBARODA", "CANBK", "IOC", "GAIL", "DLF", "TATAPOWER", "HAL", "BEL",
    "IRCTC", "JINDALSTEL", "SAIL", "NMDC", "PFC", "RECLTD", "IDFCFIRSTB", "FEDERALBNK",
    "AUBANK", "LUPIN", "AUROPHARMA", "TVSMOTOR", "PIDILITIND", "SIEMENS", "ABB", "CHOLAFIN",
    "MUTHOOTFIN", "POLYCAB", "DIXON", "INDIGO", "ETERNAL", "JIOFIN",
]


# =====================================================
# DATA
# =====================================================
def download_all(symbols):
    import yfinance as yf  # imported here so the logic can be tested offline
    tickers = [s + ".NS" for s in symbols]
    raw = yf.download(tickers, period=HISTORY, interval="5m", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = {}
    for s in symbols:
        try:
            d = raw[s + ".NS"] if isinstance(raw.columns, pd.MultiIndex) else raw
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
        except Exception:
            continue
        if d.empty:
            continue
        idx = pd.to_datetime(d.index)
        idx = idx.tz_localize(TZ) if idx.tz is None else idx.tz_convert(TZ)
        d.index = idx
        d = d[(d.index.time >= dtime(9, 15)) & (d.index.time <= dtime(15, 25))]
        if len(d) > 300:
            out[s] = d
    return out


def split_sessions(d):
    return {dt: g for dt, g in d.groupby(d.index.date)}


# =====================================================
# METRICS + SCORING
# =====================================================
def _rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return float((100 - 100 / (1 + rs)).iloc[-1])


def _atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


def metrics_for(day, prev_days):
    """day = today's 5-min bars so far; prev_days = list of previous full sessions."""
    n = len(day)
    if n < 4 or len(prev_days) < 3:
        return None
    prev_close = float(prev_days[-1]["Close"].iloc[-1])
    o = float(day["Open"].iloc[0])
    last = float(day["Close"].iloc[-1])
    orb = day.iloc[:3]                                   # first 15 minutes
    orh, orl = float(orb["High"].max()), float(orb["Low"].min())

    typical = (day["High"] + day["Low"] + day["Close"]) / 3
    cumv = day["Volume"].cumsum().replace(0, np.nan)
    vwap_s = (typical * day["Volume"]).cumsum() / cumv
    vwap = float(vwap_s.iloc[-1])
    if math.isnan(vwap):
        return None
    above = float((day["Close"] > vwap_s).mean())        # share of bars above VWAP

    vol_today = float(day["Volume"].sum())
    hist = [float(p["Volume"].iloc[:n].sum()) for p in prev_days if len(p) >= n]
    hm = float(np.mean(hist)) if hist else 0.0
    relvol = vol_today / hm if hm > 0 else float("nan")

    ctx = pd.concat([prev_days[-1], day])
    return {
        "prev_close": prev_close, "open": o, "last": last, "orh": orh, "orl": orl,
        "vwap": vwap, "above": above, "relvol": relvol, "bars": n,
        "gap": o / prev_close - 1, "chg": last / prev_close - 1,
        "rsi": _rsi(ctx["Close"]), "atr": _atr(ctx),
        "ema20": float(ctx["Close"].ewm(span=20, adjust=False).mean().iloc[-1]),
        "turnover_cr": float((day["Close"] * day["Volume"]).sum() / 1e7),
    }


def score_sides(m):
    """Return ((long_score, long_flags), (short_score, short_flags)) - each score max 10."""
    L, S, lf, sf = 0, 0, [], []
    last = m["last"]
    # Opening range breakout (2)
    if last > m["orh"]:
        L += 2; lf.append("ORB")
    if last < m["orl"]:
        S += 2; sf.append("ORB")
    # VWAP trend (2 = above & persistent, 1 = just above)
    if last > m["vwap"]:
        if m["above"] >= 0.7:
            L += 2; lf.append("VWAP")
        else:
            L += 1; lf.append("vwap")
    if last < m["vwap"]:
        if m["above"] <= 0.3:
            S += 2; sf.append("VWAP")
        else:
            S += 1; sf.append("vwap")
    # Relative volume = money pouring in (up to 2 points, to the side the stock is moving)
    rv = m["relvol"]
    if not math.isnan(rv) and rv >= 1.5:
        pts = 2 if rv >= 2.5 else 1
        if m["chg"] > 0:
            L += pts; lf.append("VOL")
        elif m["chg"] < 0:
            S += pts; sf.append("VOL")
    # Gap and go (1)
    if m["gap"] >= 0.003 and last > m["open"]:
        L += 1; lf.append("GAP")
    if m["gap"] <= -0.003 and last < m["open"]:
        S += 1; sf.append("GAP")
    # RSI (1)
    if m["rsi"] >= 60:
        L += 1; lf.append("RSI")
    if m["rsi"] <= 40:
        S += 1; sf.append("RSI")
    # EMA20 (1)
    if last > m["ema20"]:
        L += 1; lf.append("EMA")
    if last < m["ema20"]:
        S += 1; sf.append("EMA")
    # Day move (1)
    if m["chg"] >= 0.007:
        L += 1; lf.append("MOVE")
    if m["chg"] <= -0.007:
        S += 1; sf.append("MOVE")
    return (L, "+".join(lf)), (S, "+".join(sf))


def trade_plan(m, side):
    entry = m["last"]
    risk = max(SL_ATR * m["atr"], entry * MIN_RISK_PCT / 100.0)
    if side == "LONG":
        return entry, entry - risk, entry + RR * risk, risk
    return entry, entry + risk, entry - RR * risk, risk


def simulate(rest, side, entry, sl, tp, risk):
    """Walk the remaining 5-min bars; SL checked first if both hit in one bar."""
    for _, b in rest.iterrows():
        if side == "LONG":
            if b["Low"] <= sl:
                return -1.0, "SL"
            if b["High"] >= tp:
                return RR, "TP"
        else:
            if b["High"] >= sl:
                return -1.0, "SL"
            if b["Low"] <= tp:
                return RR, "TP"
    exit_p = float(rest["Close"].iloc[-1])
    r = (exit_p - entry) / risk if side == "LONG" else (entry - exit_p) / risk
    return r, "EOD"


def net_r(r, entry, risk):
    return r - (COST_PCT / 100.0 * entry) / risk


def pick_candidates(universe_days, k_date, cutoff):
    """universe_days: {sym: (days_dict, sorted_keys)}. Returns list of candidate dicts for k_date."""
    cands = []
    for sym, (days, keys) in universe_days.items():
        if k_date not in days:
            continue
        k = keys.index(k_date)
        full = days[k_date]
        day = full[full.index.time < cutoff] if cutoff else full
        prev = [days[d] for d in keys[max(0, k - HIST_DAYS):k] if len(days[d]) >= 60]
        m = metrics_for(day, prev)
        if m is None or abs(m["chg"]) * 100 > MAX_MOVE_PCT:
            continue
        (ls, lfl), (ss, sfl) = score_sides(m)
        rest = full[full.index.time >= cutoff] if cutoff else None
        for side, sc, fl in (("LONG", ls, lfl), ("SHORT", ss, sfl)):
            if sc >= MIN_SCORE:
                entry, sl, tp, risk = trade_plan(m, side)
                cands.append({"sym": sym, "side": side, "score": sc, "flags": fl, "m": m,
                              "entry": entry, "sl": sl, "tp": tp, "risk": risk, "rest": rest})
    return cands


def rank(cands, side, topn):
    c = [x for x in cands if x["side"] == side]
    c.sort(key=lambda x: (x["score"], 0 if math.isnan(x["m"]["relvol"]) else x["m"]["relvol"],
                          x["m"]["turnover_cr"]), reverse=True)
    return c[:topn]


# =====================================================
# SCAN
# =====================================================
def build_universe(data):
    return {s: (split_sessions(d), sorted(split_sessions(d).keys())) for s, d in data.items()}


def run_scan(data, cutoff, topn, greeks):
    uni = build_universe(data)
    latest = max(keys[-1] for _, keys in uni.values())
    cands = pick_candidates(uni, latest, cutoff)
    when = f"{latest} " + (f"decision at {cutoff.strftime('%H:%M')} IST" if cutoff else "latest bar")
    print(f"\nSession: {when}   | stocks scanned: {len(uni)}   | min score {MIN_SCORE}/10")
    shown = []
    for side in ("LONG", "SHORT"):
        top = rank(cands, side, topn)
        print(f"\n=== {side} momentum candidates ===")
        if not top:
            print("  none (no stock reached the minimum score)")
            continue
        extra = "  RESULT(replay)" if cutoff else ""
        print(f"{'STOCK':12}{'SCORE':>6}{'CHG%':>7}{'GAP%':>7}{'RVOL':>6}{'TURN(Cr)':>10}{'ENTRY':>10}{'SL':>10}{'TARGET':>10}  SIGNALS{extra}")
        for c in top:
            m = c["m"]
            res = ""
            if cutoff and c["rest"] is not None and len(c["rest"]) > 0:
                r, how = simulate(c["rest"], side, c["entry"], c["sl"], c["tp"], c["risk"])
                res = f"  {net_r(r, c['entry'], c['risk']):+.2f}R ({how})"
            print(f"{c['sym']:12}{c['score']:>4}/10{m['chg'] * 100:>7.2f}{m['gap'] * 100:>7.2f}{m['relvol']:>6.1f}"
                  f"{m['turnover_cr']:>10.0f}{c['entry']:>10.2f}{c['sl']:>10.2f}{c['tp']:>10.2f}  {c['flags']}{res}")
            shown.append(c)
    rows = [{"stock": c["sym"], "side": c["side"], "score": c["score"], "entry": c["entry"], "sl": c["sl"],
             "target": c["tp"], "chg_pct": c["m"]["chg"] * 100, "relvol": c["m"]["relvol"],
             "turnover_cr": c["m"]["turnover_cr"], "signals": c["flags"]} for c in shown]
    if rows:
        pd.DataFrame(rows).to_csv("nse_momentum_picks.csv", index=False)
        print("\nSaved: nse_momentum_picks.csv")
    print("\nSIGNALS: ORB=opening range breakout, VWAP=above/below VWAP most of day, VOL=volume surge, "
          "GAP=gap&go, RSI, EMA=EMA20, MOVE=day move.")
    print("RVOL = today's volume vs normal volume till this time; TURN = traded value so far (Cr).")
    print("Screening tool only - not a guarantee. Always use the stop-loss.")
    if greeks and shown:
        run_greeks(shown[: 3] + [c for c in shown if c["side"] == "SHORT"][:3])


# =====================================================
# BACKTEST
# =====================================================
def run_backtest(data, cutoff):
    uni = build_universe(data)
    all_dates = sorted({d for _, keys in uni.values() for d in keys})
    trades = []
    for d in all_dates:
        sample = [days[d] for days, _ in uni.values() if d in days]
        if not sample or max(len(x) for x in sample) < 70:        # skip incomplete (today) sessions
            continue
        cands = pick_candidates(uni, d, cutoff)
        for side in ("LONG", "SHORT"):
            for c in rank(cands, side, TOPN):
                if c["rest"] is None or len(c["rest"]) == 0:
                    continue
                r, how = simulate(c["rest"], side, c["entry"], c["sl"], c["tp"], c["risk"])
                trades.append({"date": d, "sym": c["sym"], "side": side, "score": c["score"],
                               "how": how, "r": net_r(r, c["entry"], c["risk"])})
    if not trades:
        print("No trades found with current settings (try --min-score 5 or 6).")
        return
    t = pd.DataFrame(trades)
    t.to_csv("nse_backtest_trades.csv", index=False)

    def summ(x, name):
        eq = x["r"].cumsum()
        dd = float((eq.cummax() - eq).max())
        print(f"{name:7} trades={len(x):4}  win%={100 * (x['r'] > 0).mean():5.1f}  avgR(net)={x['r'].mean():+.2f}  "
              f"totalR={x['r'].sum():+7.1f}  maxDD={dd:5.1f}R")

    print(f"\nBacktest: decision at {cutoff.strftime('%H:%M')} IST, sessions {t['date'].min()} to {t['date'].max()}, "
          f"min score {MIN_SCORE}, top {TOPN}/side, costs {COST_PCT}% per trade, SL={SL_ATR}xATR(min {MIN_RISK_PCT}%), RR={RR}")
    print("-" * 100)
    summ(t, "ALL")
    summ(t[t["side"] == "LONG"], "LONG")
    summ(t[t["side"] == "SHORT"], "SHORT")
    print("Exits:", t["how"].value_counts().to_dict())
    print("Saved: nse_backtest_trades.csv")
    print("\nHow to read: avgR(net) > 0 means profitable after costs. Only ~40 sessions of data, so treat as a rough guide.")
    print("R = multiples of the risk per trade (SL = -1R). Past results do not guarantee future results.")


# =====================================================
# OPTION CHAIN + GREEKS (best-effort)
# =====================================================
def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_greeks(S, K, T, r, sigma, call=True):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return None
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    if call:
        delta = _ncdf(d1)
        theta = -S * pdf * sigma / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * _ncdf(d2)
    else:
        delta = _ncdf(d1) - 1.0
        theta = -S * pdf * sigma / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * _ncdf(-d2)
    return {"delta": delta, "gamma": pdf / (S * sq), "theta_day": theta / 365.0, "vega_1pct": S * pdf * math.sqrt(T) / 100.0}


def nse_session():
    import requests
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
        "Accept": "application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain"})
    s.get("https://www.nseindia.com", timeout=15)
    s.get("https://www.nseindia.com/option-chain", timeout=15)
    return s


def fetch_chain(sess, sym):
    r = sess.get("https://www.nseindia.com/api/option-chain-equities?symbol=" + quote(sym, safe=""), timeout=20)
    r.raise_for_status()
    return r.json()


def analyze_chain(js, now=None):
    rec = js["records"]
    spot = float(rec["underlyingValue"])
    rows = rec["data"]
    exps = sorted({r["expiryDate"] for r in rows}, key=lambda e: datetime.strptime(e, "%d-%b-%Y"))
    exp = exps[0]
    rows = [r for r in rows if r["expiryDate"] == exp]
    strikes = sorted({float(r["strikePrice"]) for r in rows})
    atm = min(strikes, key=lambda k: abs(k - spot))
    i = strikes.index(atm)
    near = set(strikes[max(0, i - 5): i + 6])
    c_oi = p_oi = c_doi = p_doi = 0.0
    max_c = (0.0, None)
    max_p = (0.0, None)
    atm_ce = atm_pe = None
    for r in rows:
        k = float(r["strikePrice"])
        ce, pe = r.get("CE"), r.get("PE")
        if ce:
            c_oi += ce.get("openInterest", 0)
            if ce.get("openInterest", 0) > max_c[0]:
                max_c = (ce["openInterest"], k)
            if k in near:
                c_doi += ce.get("changeinOpenInterest", 0)
            if k == atm:
                atm_ce = ce
        if pe:
            p_oi += pe.get("openInterest", 0)
            if pe.get("openInterest", 0) > max_p[0]:
                max_p = (pe["openInterest"], k)
            if k in near:
                p_doi += pe.get("changeinOpenInterest", 0)
            if k == atm:
                atm_pe = pe
    pcr = p_oi / c_oi if c_oi > 0 else float("nan")
    tot = abs(c_doi) + abs(p_doi)
    diff = (p_doi - c_doi) / tot if tot > 0 else 0.0
    bias = "BULLISH" if diff > 0.2 else "BEARISH" if diff < -0.2 else "NEUTRAL"
    now = now or datetime.now()
    exp_dt = datetime.strptime(exp, "%d-%b-%Y").replace(hour=15, minute=30)
    T = max((exp_dt - now).total_seconds() / (365 * 24 * 3600), 1.0 / (365 * 24))
    ivs = [x["impliedVolatility"] for x in (atm_ce, atm_pe) if x and x.get("impliedVolatility", 0) > 0]
    iv = float(np.mean(ivs)) if ivs else float("nan")
    g_ce = bs_greeks(spot, atm, T, RISK_FREE, iv / 100.0, True) if not math.isnan(iv) else None
    g_pe = bs_greeks(spot, atm, T, RISK_FREE, iv / 100.0, False) if not math.isnan(iv) else None
    return {"expiry": exp, "spot": spot, "atm": atm, "pcr": pcr, "call_doi": c_doi, "put_doi": p_doi,
            "bias": bias, "resistance": max_c[1], "support": max_p[1], "iv": iv, "ce": g_ce, "pe": g_pe,
            "ce_ltp": atm_ce.get("lastPrice") if atm_ce else None, "pe_ltp": atm_pe.get("lastPrice") if atm_pe else None}


def run_greeks(picks):
    print("\n=== Option chain / Greeks for top picks (NSE, best-effort) ===")
    try:
        sess = nse_session()
    except Exception as e:
        print(f"Could not connect to NSE ({e}). NSE often blocks cloud servers; try from your own PC/internet.")
        return
    for c in picks:
        try:
            a = analyze_chain(fetch_chain(sess, c["sym"]))
        except Exception as e:
            print(f"{c['sym']:12} option chain not available ({type(e).__name__})")
            continue
        g = a["ce"] if c["side"] == "LONG" else a["pe"]
        leg = "CE" if c["side"] == "LONG" else "PE"
        want = "BULLISH" if c["side"] == "LONG" else "BEARISH"
        confirm = "OI CONFIRMS" if a["bias"] == want else ("OI against" if a["bias"] != "NEUTRAL" else "OI neutral")
        print(f"\n{c['sym']} {c['side']} | expiry {a['expiry']} | spot {a['spot']:.2f} | ATM {a['atm']:.0f} {leg}"
              f" | PCR {a['pcr']:.2f} | support {a['support']} | resistance {a['resistance']} | {confirm}")
        print(f"   fresh OI near ATM: calls {a['call_doi']:+,.0f}  puts {a['put_doi']:+,.0f}  ->  {a['bias']}   | ATM IV {a['iv']:.1f}%")
        if g:
            ltp = a["ce_ltp"] if leg == "CE" else a["pe_ltp"]
            print(f"   {leg} premium {ltp}  Delta {g['delta']:+.2f}  Gamma {g['gamma']:.4f}  "
                  f"Theta/day {g['theta_day']:.2f}  Vega/1% {g['vega_1pct']:.2f}")
        _time.sleep(1.0)
    print("\nTip: for option buying prefer ATM/slightly ITM (|delta| ~0.5-0.6), high gamma, and avoid very high theta "
          "(expiry-day premium decays fast). 'OI CONFIRMS' = fresh OI supports your direction.")


# =====================================================
# MAIN
# =====================================================
# =====================================================
# HTML DASHBOARD ("Momentum Board")
# =====================================================
INDICES = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK", "INDIA VIX": "^INDIAVIX", "IT": "^CNXIT",
           "AUTO": "^CNXAUTO", "PHARMA": "^CNXPHARMA", "FMCG": "^CNXFMCG", "METAL": "^CNXMETAL",
           "ENERGY": "^CNXENERGY", "REALTY": "^CNXREALTY", "PSU BANK": "^CNXPSUBANK"}


def fetch_indices():
    import yfinance as yf
    out = []
    for name, t in INDICES.items():
        try:
            d = yf.Ticker(t).history(period="5d", interval="1d")
            if len(d) >= 2:
                out.append((name, float(d["Close"].iloc[-1]), float(d["Close"].iloc[-1] / d["Close"].iloc[-2] - 1) * 100))
        except Exception:
            pass
    return out


def _spark(vals, w=90, h=26):
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    pts = " ".join(f"{i * (w / (len(vals) - 1)):.1f},{h - 2 - (v - lo) / rng * (h - 4):.1f}" for i, v in enumerate(vals))
    col = "#22c55e" if vals[-1] >= vals[0] else "#ef4444"
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}"><polyline fill="none" stroke="{col}" '
            f'stroke-width="1.6" points="{pts}"/></svg>')


def _c(text, v=None, cls=""):
    dv = "" if v is None or (isinstance(v, float) and math.isnan(v)) else f' data-v="{v}"'
    return f'<td class="{cls}"{dv}>{text}</td>'


def _pct(x):
    return _c(f"{x:+.2f}%", x, "up" if x >= 0 else "dn")


def _board_rows(uni, date, cutoff):
    rows = []
    for sym, (days, keys) in uni.items():
        if date not in days:
            continue
        k = keys.index(date)
        full = days[date]
        day = full[full.index.time < cutoff] if cutoff else full
        prev = [days[d] for d in keys[max(0, k - HIST_DAYS):k] if len(days[d]) >= 60]
        m = metrics_for(day, prev)
        if m is None:
            continue
        (ls, lf), (ss, sf) = score_sides(m)
        n = len(day)
        c6 = float(day["Close"].iloc[-7]) if n >= 7 else float(day["Open"].iloc[0])
        v6 = float(day["Volume"].iloc[-6:].sum())
        avgbar = float(day["Volume"].mean())
        rows.append({"sym": sym, "day": day, "prev": prev, "m": m, "ls": ls, "lf": lf, "ss": ss, "sf": sf,
                     "p30": m["last"] / c6 - 1, "burst": v6 / (avgbar * 6) if avgbar > 0 else float("nan"),
                     "spark": [float(x) for x in day["Close"].iloc[-75:]]})
    return rows


def _table(title, sub, headers, rows, empty="No stock qualifies right now.", wide=False):
    th = "".join(f'<th data-sort="1">{h}</th>' for h in headers)
    if rows:
        body = "".join(f'<tr data-sym="{_html.escape(s)}">{cells}</tr>' for s, cells in rows)
    else:
        body = f'<tr data-sym=""><td colspan="{len(headers)}" class="muted">{empty}</td></tr>'
    return (f'<section class="card{" wide" if wide else ""}"><h2>{title}</h2><p class="sub">{sub}</p><div class="scroll"><table>'
            f'<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div></section>')


_BOARD_CSS = """
*{box-sizing:border-box}body{margin:0;background:#0b0f1a;color:#e5e7eb;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:18px 20px 8px;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
h1{margin:0;font-size:22px;letter-spacing:.3px}h1 span{color:#38bdf8}
.meta{color:#94a3b8;font-size:12px}
#search{background:#121a2b;border:1px solid #243049;color:#e5e7eb;padding:8px 12px;border-radius:8px;min-width:200px}
.ticker{display:flex;gap:10px;overflow-x:auto;padding:6px 20px 14px;scrollbar-width:thin}
.chip{background:#121a2b;border:1px solid #1e2a44;border-radius:10px;padding:7px 12px;white-space:nowrap;font-size:12px}
.chip b{display:block;color:#94a3b8;font-weight:600;font-size:11px;letter-spacing:.4px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:14px;padding:0 20px 20px}
.card{background:#101728;border:1px solid #1e2a44;border-radius:14px;padding:14px 14px 8px;min-width:0}
.wide{grid-column:1/-1}.card h2{margin:0;font-size:16px}.sub{margin:2px 0 10px;color:#94a3b8;font-size:12px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px}
th{position:sticky;top:0;text-align:right;color:#94a3b8;font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.4px;padding:6px 8px;cursor:pointer;white-space:nowrap}
th:nth-child(2),td:nth-child(2){text-align:left}th:first-child,td:first-child{text-align:left;color:#64748b}
td{padding:7px 8px;border-top:1px solid #18223a;text-align:right;white-space:nowrap}
tr:hover td{background:#141e36}.up{color:#22c55e}.dn{color:#ef4444}.muted{color:#64748b;text-align:center}
.sym{font-weight:700;color:#e2e8f0}.tag{font-size:11px;color:#7dd3fc}
.score{display:inline-block;min-width:34px;text-align:center;border-radius:6px;padding:1px 6px;font-weight:700;background:#0f2a3f;color:#38bdf8}
footer{padding:6px 20px 28px;color:#64748b;font-size:12px;max-width:980px}
@media(max-width:600px){.grid{grid-template-columns:1fr;padding:0 10px 14px}}
"""

_BOARD_JS = """
document.getElementById('search').addEventListener('input',function(){var v=this.value.trim().toUpperCase();
document.querySelectorAll('tbody tr').forEach(function(r){var s=r.dataset.sym||'';r.style.display=(!v||s.indexOf(v)>=0)?'':'none'})});
document.querySelectorAll('th[data-sort]').forEach(function(th){th.addEventListener('click',function(){
var tb=th.closest('table').tBodies[0],i=th.cellIndex,asc=th.dataset.dir!=='asc';th.dataset.dir=asc?'asc':'desc';
var rows=Array.from(tb.rows);rows.sort(function(a,b){var x=parseFloat(a.cells[i].dataset.v),y=parseFloat(b.cells[i].dataset.v);
if(isNaN(x)||isNaN(y)){var p=a.cells[i].innerText,q=b.cells[i].innerText;return asc?p.localeCompare(q):q.localeCompare(p)}
return asc?x-y:y-x});rows.forEach(function(r){tb.appendChild(r)})})});
"""


# =====================================================
# BLAST PICKS: strict shortlist (technicals + volume + OI on the same side) with chart
# =====================================================
BLAST_MIN = 8          # minimum score (of 10) for a "blast" pick
BLAST_MIN_RVOL = 1.5   # volume must be at least this x normal


def fetch_oi_map(symbols):
    """NSE option-chain OI analysis for a few stocks. Returns (dict sym->analysis or None, error note or None)."""
    symbols = list(symbols)
    if not symbols:
        return {}, None
    try:
        sess = nse_session()
    except Exception as e:
        return {s: None for s in symbols}, f"NSE not reachable ({type(e).__name__})"
    out, ok = {}, 0
    for s in symbols:
        try:
            out[s] = analyze_chain(fetch_chain(sess, s))
            ok += 1
        except Exception:
            out[s] = None
        _time.sleep(0.4)
    err = None if ok else "NSE option-chain blocked or unavailable (common on cloud servers)"
    return out, err


def select_blast(rows, oi=None, minscore=None, min_rvol=None, limit=4, strict_oi=False):
    """Pick the few stocks where momentum, volume, VWAP trend and (if known) OI all point the same way."""
    minscore = BLAST_MIN if minscore is None else minscore
    min_rvol = BLAST_MIN_RVOL if min_rvol is None else min_rvol
    picks = []
    for r in rows:
        m = r["m"]
        if m["bars"] < 6 or abs(m["chg"]) * 100 > MAX_MOVE_PCT:
            continue
        rv = m["relvol"]
        if math.isnan(rv) or rv < min_rvol:
            continue
        for side in ("LONG", "SHORT"):
            sc, fl = (r["ls"], r["lf"]) if side == "LONG" else (r["ss"], r["sf"])
            parts = fl.split("+")
            if sc < minscore or "ORB" not in parts or "VWAP" not in parts:
                continue
            info = (oi or {}).get(r["sym"])
            want = "BULLISH" if side == "LONG" else "BEARISH"
            if info:
                if info["bias"] == want:
                    status = "CONFIRMED"
                elif info["bias"] == "NEUTRAL":
                    status = "NEUTRAL"
                else:
                    continue                      # OI points the other way -> reject
            else:
                status = "UNVERIFIED"
            if strict_oi and status != "CONFIRMED":
                continue
            rank = sc + (2.0 if status == "CONFIRMED" else 0.5 if status == "NEUTRAL" else 0.0) + min(rv, 4.0) / 2
            picks.append({"r": r, "side": side, "score": sc, "flags": fl, "oi": info, "status": status, "rank": rank,
                          "minscore": minscore, "min_rvol": min_rvol})
    picks.sort(key=lambda p: p["rank"], reverse=True)
    seen, out = set(), []
    for p in picks:
        if p["r"]["sym"] not in seen:
            seen.add(p["r"]["sym"])
            out.append(p)
    return out[:limit]


def blast_symbols(data, cutoff, minscore=None, limit=8):
    """Technical-only shortlist (used to decide for which stocks to fetch OI)."""
    uni = build_universe(data)
    date = max(keys[-1] for _, keys in uni.values())
    rows = _board_rows(uni, date, cutoff)
    return [p["r"]["sym"] for p in select_blast(rows, None, minscore, limit=limit)]


def _candles_svg(day, entry, sl, tp, orh, orl, w=620, h=260):
    d = day.iloc[-75:]
    n = len(d)
    if n < 2:
        return ""
    typical = (d["High"] + d["Low"] + d["Close"]) / 3
    cumv = d["Volume"].cumsum().replace(0, np.nan)
    vw = ((typical * d["Volume"]).cumsum() / cumv).ffill().bfill()
    lo = min(float(d["Low"].min()), sl, tp, entry)
    hi = max(float(d["High"].max()), sl, tp, entry)
    pad = (hi - lo) * 0.06 or 1.0
    lo -= pad
    hi += pad
    ml, mr, mt, mb = 52, 84, 8, 20
    pw, ph = w - ml - mr, h - mt - mb

    def y(p):
        return mt + (hi - p) / (hi - lo) * ph

    step = pw / n
    bw = max(step * 0.62, 1.4)
    s = [f'<svg class="chart" viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    for i in range(5):
        p = lo + (hi - lo) * i / 4
        s.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y(p):.1f}" y2="{y(p):.1f}" stroke="#1b2740"/>')
        s.append(f'<text x="{ml - 6}" y="{y(p) + 3:.1f}" fill="#64748b" font-size="10" text-anchor="end">{p:.2f}</text>')
    for k in range(0, n, 12):
        s.append(f'<text x="{ml + step * k:.1f}" y="{h - 5}" fill="#64748b" font-size="10">{d.index[k].strftime("%H:%M")}</text>')
    for i, (o, hh, ll, c) in enumerate(zip(d["Open"], d["High"], d["Low"], d["Close"])):
        x = ml + step * i + step / 2
        col = "#22c55e" if c >= o else "#ef4444"
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y(hh):.1f}" y2="{y(ll):.1f}" stroke="{col}"/>')
        s.append(f'<rect x="{x - bw / 2:.1f}" y="{y(max(o, c)):.1f}" width="{bw:.1f}" height="{max(abs(y(o) - y(c)), 1.0):.1f}" fill="{col}"/>')
    pts = " ".join(f"{ml + step * i + step / 2:.1f},{y(float(v)):.1f}" for i, v in enumerate(vw))
    s.append(f'<polyline fill="none" stroke="#a78bfa" stroke-width="1.6" points="{pts}"/>')
    s.append(f'<text x="{ml + 6}" y="{mt + 11}" fill="#a78bfa" font-size="10">VWAP</text>')

    def hl(p, col, label, dash=""):
        yy = y(p)
        s.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.2" {dash}/>')
        s.append(f'<text x="{ml + pw + 4}" y="{yy + 3:.1f}" fill="{col}" font-size="10">{label}</text>')

    hl(orh, "#64748b", "ORH", 'stroke-dasharray="3 3"')
    hl(orl, "#64748b", "ORL", 'stroke-dasharray="3 3"')
    hl(entry, "#38bdf8", f"E {entry:.2f}")
    hl(sl, "#ef4444", f"SL {sl:.2f}", 'stroke-dasharray="5 3"')
    hl(tp, "#22c55e", f"T {tp:.2f}", 'stroke-dasharray="5 3"')
    s.append("</svg>")
    return "".join(s)


def _oi_block(info):
    if not info:
        return ('<div class="oi na"><b>OI:</b> not available right now. '
                'Check OI in your broker app before entry.</div>')
    c, p = info["call_doi"], info["put_doi"]
    tot = (abs(c) + abs(p)) or 1.0
    cw, pw = abs(c) / tot * 100, abs(p) / tot * 100
    lab = "Fresh OI" if info.get("mode", "change") == "change" else "OI near ATM"
    verdict, cls = {"BULLISH": ("Put OI > Call OI  =  BULLISH side", "up"),
                    "BEARISH": ("Call OI > Put OI  =  BEARISH side", "dn"),
                    "NEUTRAL": ("Mixed OI  =  no clear side", "mid")}[info["bias"]]
    sup = f"{info['support']:.0f}" if info.get("support") else "-"
    res = f"{info['resistance']:.0f}" if info.get("resistance") else "-"
    pcr = "-" if math.isnan(info["pcr"]) else f"{info['pcr']:.2f}"
    iv = "" if math.isnan(info.get("iv", float("nan"))) else f' | ATM IV {info["iv"]:.0f}%'
    return (f'<div class="oi"><div class="oibar"><span class="c" style="width:{cw:.0f}%"></span>'
            f'<span class="p" style="width:{pw:.0f}%"></span></div>'
            f'<div class="oilab"><span class="dn">Calls {lab} {c:+,.0f}</span><span class="up">Puts {lab} {p:+,.0f}</span></div>'
            f'<div class="oiv {cls}">{verdict}</div>'
            f'<div class="oimeta">PCR {pcr} | Support {sup} | Resistance {res}{iv} | Spot {info["spot"]:.2f} | Expiry {info.get("expiry", "")}</div></div>')


def listed_at(day, prev, side, minscore, min_rvol):
    """First candle (bar close time) of today's session when the stock met the blast technical rules."""
    for i in range(6, len(day) + 1):
        sub = day.iloc[:i]
        m = metrics_for(sub, prev)
        if m is None or abs(m["chg"]) * 100 > MAX_MOVE_PCT:
            continue
        (ls, lf), (ss, sf) = score_sides(m)
        sc, fl = (ls, lf) if side == "LONG" else (ss, sf)
        parts = fl.split("+")
        rv = m["relvol"]
        if sc >= minscore and "ORB" in parts and "VWAP" in parts and not math.isnan(rv) and rv >= min_rvol:
            return {"time": (sub.index[-1] + timedelta(minutes=5)).strftime("%H:%M"), "price": m["last"], "chg": m["chg"]}
    return None


def _listed_html(p, side, last):
    try:
        L = listed_at(p["r"]["day"], p["r"]["prev"], side, p["minscore"], p["min_rvol"])
    except Exception:
        L = None
    if not L:
        return ""
    since = (last / L["price"] - 1) * 100 if side == "LONG" else (L["price"] / last - 1) * 100
    return (f'<div class="listed">Listed at <b>{L["time"]}</b> @ {L["price"]:.2f} ({L["chg"] * 100:+.2f}%) '
            f'&rarr; since listing <b class="{"up" if since >= 0 else "dn"}">{since:+.2f}%</b></div>')


def _pick_card(p):
    r, side, m = p["r"], p["side"], p["r"]["m"]
    entry, sl, tp, risk = trade_plan(m, side)
    chart = _candles_svg(r["day"], entry, sl, tp, m["orh"], m["orl"])
    st_cls, st_txt = {"CONFIRMED": ("ok", "OI CONFIRMED"), "NEUTRAL": ("mid", "OI NEUTRAL"), "UNVERIFIED": ("na", "OI UNVERIFIED")}[p["status"]]
    tags = "".join(f"<span>{t}</span>" for t in p["flags"].split("+") if t) + f'<span>RVOL {m["relvol"]:.1f}x</span><span>Turnover {m["turnover_cr"]:,.0f} Cr</span>'
    return (f'<div class="pick"><div class="ph"><div><span class="psym">{_html.escape(r["sym"])}</span>'
            f'<span class="badge {side.lower()}">{side}</span><span class="st {st_cls}">{st_txt}</span></div>'
            f'<div><b>{m["last"]:.2f}</b> <span class="{"up" if m["chg"] >= 0 else "dn"}">{m["chg"] * 100:+.2f}%</span> '
            f'<span class="score">{p["score"]}/10</span></div></div>{_listed_html(p, side, m["last"])}{chart}'
            f'<div class="plan"><div><i>Entry</i>{entry:.2f}</div><div class="dn"><i>Stop-loss</i>{sl:.2f}</div>'
            f'<div class="up"><i>Target</i>{tp:.2f}</div><div><i>Risk</i>{risk / entry * 100:.2f}%</div></div>'
            f'<div class="tags">{tags}</div>{_oi_block(p["oi"])}</div>')


def _blast_html(picks, oi_note=""):
    note = f' <span style="color:#f59e0b">{_html.escape(oi_note)}</span>' if oi_note else ""
    head = ('<h2>🔥 Blast Picks</h2><p class="sub">Only stocks where price momentum, volume, VWAP trend and OI all point the same way. '
            f'Fewer is better. If nothing shows, waiting is the trade.{note}</p>')
    if not picks:
        return f'<div class="blast">{head}<div class="empty">No blast setup right now. Check again in a few minutes (needs score, volume and OI to align).</div></div>'
    return f'<div class="blast">{head}<div class="picks">{"".join(_pick_card(p) for p in picks)}</div></div>'


_BLAST_CSS = """
.blast{padding:4px 20px 14px}.blast h2{margin:0;font-size:19px}
.picks{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px;margin-top:10px}
.pick{background:#101728;border:1px solid #2b4a7a;border-radius:14px;padding:12px;min-width:0}
.ph{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.psym{font-size:19px;font-weight:800;margin-right:8px}
.badge{font-size:11px;font-weight:800;padding:2px 8px;border-radius:6px}.badge.long{background:#0d3a22;color:#22c55e}.badge.short{background:#3f1218;color:#ef4444}
.st{font-size:11px;padding:2px 8px;border-radius:6px;margin-left:6px;font-weight:700}.st.ok{background:#0d3a22;color:#4ade80}.st.mid{background:#3a3210;color:#facc15}.st.na{background:#2b2f3a;color:#9ca3af}
.chart{display:block;margin:8px 0}.listed{margin:6px 0 0;font-size:12px;color:#cbd5e1;background:#0e1526;border:1px solid #1b2740;border-radius:8px;padding:5px 8px}
.plan{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;text-align:center}
.plan div{background:#0e1526;border:1px solid #1b2740;border-radius:8px;padding:6px 4px;font-weight:700}
.plan i{display:block;font-style:normal;font-size:10px;color:#94a3b8;font-weight:600;text-transform:uppercase}
.tags{margin:8px 0;display:flex;flex-wrap:wrap;gap:6px}.tags span{font-size:11px;background:#0f2a3f;color:#7dd3fc;border-radius:6px;padding:2px 7px}
.oi{margin-top:6px;background:#0e1526;border:1px solid #1b2740;border-radius:10px;padding:8px 10px}
.oibar{display:flex;height:12px;border-radius:6px;overflow:hidden;background:#1b2740}.oibar .c{background:#ef4444}.oibar .p{background:#22c55e}
.oilab{display:flex;justify-content:space-between;font-size:12px;margin-top:4px}
.oiv{font-weight:800;margin-top:4px}.oiv.mid{color:#facc15}
.oimeta{color:#94a3b8;font-size:11px;margin-top:2px}.oi.na{color:#9ca3af;font-size:12px}
.empty{padding:16px;background:#101728;border:1px dashed #2a3b5e;border-radius:12px;color:#cbd5e1}
@media(max-width:600px){.blast{padding:4px 10px 12px}.picks{grid-template-columns:1fr}}
"""


def build_board(data, cutoff, path, indices, sample=False, oi=None, oi_note="", blast_limit=4, blast_min=None, blast_rvol=None):
    uni = build_universe(data)
    date = max(keys[-1] for _, keys in uni.values())
    rows = _board_rows(uni, date, cutoff)
    if not rows:
        print("Not enough data to build the board.")
        return None
    # Flow score = average percentile of traded value and relative volume (0-100)
    ps = pd.DataFrame({"t": [r["m"]["turnover_cr"] for r in rows], "v": [r["m"]["relvol"] for r in rows]})
    flow = ((ps["t"].rank(pct=True) + ps["v"].fillna(0).rank(pct=True)) / 2 * 100).tolist()
    for r, f in zip(rows, flow):
        r["flow"] = f

    # 1) Money Flow
    top = sorted(rows, key=lambda r: r["flow"], reverse=True)[:12]
    t1 = _table("Money Flow", "Where the money is going: traded value + volume vs normal",
                ["#", "Symbol", "LTP", "% Chg", "Turnover (Cr)", "RVOL", "Flow", "Today"],
                [(r["sym"], _c(i + 1) + _c(f'<span class="sym">{_html.escape(r["sym"])}</span>', r["sym"]) +
                  _c(f'{r["m"]["last"]:.2f}', r["m"]["last"]) + _pct(r["m"]["chg"] * 100) +
                  _c(f'{r["m"]["turnover_cr"]:,.0f}', r["m"]["turnover_cr"]) +
                  _c(f'{r["m"]["relvol"]:.1f}x', r["m"]["relvol"]) + _c(f'<span class="score">{r["flow"]:.0f}</span>', r["flow"]) +
                  _c(_spark(r["spark"])))
                 for i, r in enumerate(top)])

    # 2) Pulse: fastest last-30-minute moves backed by a volume burst
    pl = sorted(rows, key=lambda r: abs(r["p30"]) * min(r["burst"] if not math.isnan(r["burst"]) else 1.0, 5.0), reverse=True)[:12]
    t2 = _table("Momentum Pulse", "Biggest last-30-minute moves with a volume burst",
                ["#", "Symbol", "LTP", "30m %", "Burst", "Day %", "Today"],
                [(r["sym"], _c(i + 1) + _c(f'<span class="sym">{_html.escape(r["sym"])}</span>', r["sym"]) +
                  _c(f'{r["m"]["last"]:.2f}', r["m"]["last"]) + _pct(r["p30"] * 100) +
                  _c(f'{r["burst"]:.1f}x', r["burst"]) + _pct(r["m"]["chg"] * 100) + _c(_spark(r["spark"])))
                 for i, r in enumerate(pl)])

    # 3) Strong intraday (long + short), 4) Elite
    def plan_rows(side, minsc, extra=None, limit=10):
        out = []
        sel = [r for r in rows if (r["ls"] if side == "LONG" else r["ss"]) >= minsc and abs(r["m"]["chg"]) * 100 <= MAX_MOVE_PCT]
        if extra:
            sel = [r for r in sel if extra(r)]
        sel.sort(key=lambda r: ((r["ls"] if side == "LONG" else r["ss"]), 0 if math.isnan(r["m"]["relvol"]) else r["m"]["relvol"]), reverse=True)
        for i, r in enumerate(sel[:limit]):
            sc, fl = (r["ls"], r["lf"]) if side == "LONG" else (r["ss"], r["sf"])
            entry, sl, tp, _ = trade_plan(r["m"], side)
            out.append((r["sym"], _c(i + 1) + _c(f'<span class="sym">{_html.escape(r["sym"])}</span>', r["sym"]) +
                        _c(f'<span class="score">{sc}</span>', sc) + _c(f"{entry:.2f}", entry) + _pct(r["m"]["chg"] * 100) +
                        _c(f'{r["m"]["relvol"]:.1f}x', r["m"]["relvol"]) + _c(f"{sl:.2f}", sl, "dn") + _c(f"{tp:.2f}", tp, "up") +
                        _c(f'<span class="tag">{fl}</span>') + _c(_spark(r["spark"]))))
        return out

    hdr = ["#", "Symbol", "Score", "Entry", "% Chg", "RVOL", "SL", "Target", "Signals", "Today"]
    t3 = _table("Strong Intraday - LONG", f"One-sided up momentum, score >= {MIN_SCORE}/10", hdr, plan_rows("LONG", MIN_SCORE), wide=True)
    t4 = _table("Strong Intraday - SHORT", f"One-sided down momentum, score >= {MIN_SCORE}/10", hdr, plan_rows("SHORT", MIN_SCORE), wide=True)
    el = lambda r: not math.isnan(r["m"]["relvol"]) and r["m"]["relvol"] >= 1.5
    t5 = _table("Elite - LONG", "Score >= 8 with strong volume (RVOL >= 1.5x)", hdr, plan_rows("LONG", 8, el, 8), wide=True)
    t6 = _table("Elite - SHORT", "Score >= 8 with strong volume (RVOL >= 1.5x)", hdr, plan_rows("SHORT", 8, el, 8), wide=True)

    picks = select_blast(rows, oi, blast_min, blast_rvol, blast_limit)
    blast_html = _blast_html(picks, oi_note)
    chips = "".join(f'<div class="chip"><b>{_html.escape(n)}</b>{v:,.2f} <span class="{"up" if c >= 0 else "dn"}">{c:+.2f}%</span></div>'
                    for n, v, c in indices) or '<div class="chip"><b>INDICES</b>not available</div>'
    stamp = f"Session {date}" + (f" (replay {cutoff.strftime('%H:%M')} IST)" if cutoff else "") + f" | generated {datetime.now().strftime('%d %b %Y %H:%M')}"
    sample_note = ' <b style="color:#f59e0b">SAMPLE DATA - not real prices.</b>' if sample else ""
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Momentum Board</title><style>{_BOARD_CSS}{_BLAST_CSS}</style></head><body>'
            f'<header><div><h1>Momentum <span>Board</span></h1><div class="meta">{stamp}{sample_note}</div></div>'
            f'<input id="search" placeholder="Search symbol..."></header><div class="ticker">{chips}</div>{blast_html}'
            f'<div class="grid">{t1}{t2}{t3}{t4}{t5}{t6}</div>'
            f'<footer>Rule-based screening of {len(rows)} F&amp;O stocks from 5-minute Yahoo Finance data (may be delayed). '
            f'RVOL = volume vs normal volume till this time. Flow = percentile of traded value + RVOL. Score = ORB, VWAP, volume, gap, RSI, EMA20, day move (max 10). '
            f'This is an analytics tool, not investment advice or a profit guarantee. Always use a stop-loss.</footer>'
            f'<script>{_BOARD_JS}</script></body></html>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"Dashboard saved: {path}  ({len(rows)} stocks, {stamp})")
    return path


def parse_time(s):
    h, m = s.split(":")
    return dtime(int(h), int(m))


def main():
    global MIN_SCORE, TOPN
    ap = argparse.ArgumentParser(description="NSE intraday momentum scanner")
    ap.add_argument("--symbols", nargs="+", help="NSE symbols, e.g. RELIANCE SBIN (default: ~75 F&O stocks)")
    ap.add_argument("--min-score", type=int, default=MIN_SCORE)
    ap.add_argument("--top", type=int, default=TOPN)
    ap.add_argument("--time", help="decision time HH:MM IST (e.g. 10:00). Scan: replay latest session. Backtest default 10:00")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--greeks", action="store_true")
    ap.add_argument("--html", nargs="?", const="momentum_board.html", help="build a dashboard web page (default momentum_board.html)")
    a = ap.parse_args()
    MIN_SCORE, TOPN = a.min_score, a.top
    symbols = [s.upper() for s in a.symbols] if a.symbols else UNIVERSE
    print(f"Downloading 5-minute data for {len(symbols)} stocks ...")
    data = download_all(symbols)
    print(f"Got data for {len(data)} stocks.")
    if not data:
        print("No data downloaded (check internet / Yahoo).")
        return 1
    if a.html:
        cut = parse_time(a.time) if a.time else None
        oi, note = fetch_oi_map(blast_symbols(data, cut, limit=8))
        build_board(data, cut, a.html, fetch_indices(), oi=oi, oi_note=note or "")
    elif a.backtest:
        run_backtest(data, parse_time(a.time) if a.time else dtime(10, 0))
    else:
        run_scan(data, parse_time(a.time) if a.time else None, TOPN, a.greeks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
