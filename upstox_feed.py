"""Upstox market data (read-only). Needs only `requests` + `pandas`. Token comes from Streamlit Secrets."""
import gzip
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone, time as dtime
from urllib.parse import quote

import pandas as pd
import requests

API = "https://api.upstox.com/v3"
MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
IST = timezone(timedelta(hours=5, minutes=30))
TZ = "Asia/Kolkata"
GAP = 0.06  # seconds between requests (Upstox limits: 50/sec, 500/min, 2000 per 30 min)

_lock = threading.Lock()
_next_slot = [0.0]


class UpstoxError(Exception):
    pass


def _get(token, url, params=None):
    with _lock:
        wait = _next_slot[0] - time.time()
        if wait > 0:
            time.sleep(wait)
        _next_slot[0] = time.time() + GAP
    r = requests.get(url, params=params, timeout=15,
                     headers={"Accept": "application/json", "Authorization": "Bearer " + token})
    if r.status_code == 401:
        raise UpstoxError("Token galat hai ya expire ho gaya (401). Naya Analytics Token Secrets me daalein.")
    if r.status_code == 429:
        raise UpstoxError("Upstox rate limit (429). Thodi der me apne aap theek hoga.")
    if not r.ok:
        raise UpstoxError(f"Upstox error {r.status_code}: {r.text[:200]}")
    return r.json().get("data") or {}


def load_master(symbols, index_names):
    """Returns ({SYMBOL: instrument_key}, {display name: instrument_key})."""
    r = requests.get(MASTER_URL, timeout=90)
    r.raise_for_status()
    want = set(symbols)
    wanted_idx = {v.lower(): k for k, v in index_names.items()}
    eq, idx = {}, {}
    for it in json.loads(gzip.decompress(r.content)):
        seg = it.get("segment")
        if seg == "NSE_EQ" and it.get("instrument_type") == "EQ" and it.get("trading_symbol") in want:
            eq[it["trading_symbol"]] = it["instrument_key"]
        elif seg == "NSE_INDEX":
            for field in ("name", "trading_symbol"):
                shown = wanted_idx.get(str(it.get(field, "")).lower())
                if shown:
                    idx[shown] = it["instrument_key"]
    return eq, idx


def ltp(token, keys):
    """{instrument_key: {'ltp', 'cp' (previous close), 'volume'}} - one request for up to 500 keys."""
    data = _get(token, API + "/market-quote/ltp", {"instrument_key": ",".join(keys)})
    return {v["instrument_token"]: {"ltp": v.get("last_price"), "cp": v.get("cp"), "volume": v.get("volume")}
            for v in data.values() if v and v.get("instrument_token")}


def _frame(candles):
    if not candles:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    d = pd.DataFrame([c[:6] for c in candles], columns=["ts", "Open", "High", "Low", "Close", "Volume"])
    d.index = pd.to_datetime(d.pop("ts"), utc=True).dt.tz_convert(TZ)
    d.index.name = None
    return d.sort_index().astype(float)


def intraday(token, key):
    return _frame(_get(token, f"{API}/historical-candle/intraday/{quote(key, safe='')}/minutes/5").get("candles"))


def history(token, key, today):
    to, frm = today - timedelta(days=1), today - timedelta(days=28)   # max 1 month for 5-min candles
    return _frame(_get(token, f"{API}/historical-candle/{quote(key, safe='')}/minutes/5/{to}/{frm}").get("candles"))


def _many(fn, eq):
    out, errors = {}, []

    def one(item):
        sym, key = item
        try:
            out[sym] = fn(key)
        except Exception as e:
            errors.append(str(e))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, eq.items()))
    if errors and len(out) < 0.8 * len(eq):     # don't cache a half-empty result
        raise UpstoxError(errors[0])
    return out


def all_history(token, eq):
    today = datetime.now(IST).date()
    return _many(lambda k: history(token, k, today), eq)


def all_candles(token, eq, hist):
    """History + today's candles, same shape as nse.download_all()."""
    today = _many(lambda k: intraday(token, k), eq)
    out = {}
    for sym in eq:
        parts = [p for p in (hist.get(sym), today.get(sym)) if p is not None and len(p)]
        if not parts:
            continue
        d = pd.concat(parts)
        d = d[~d.index.duplicated(keep="last")].sort_index()
        d = d[(d.index.time >= dtime(9, 15)) & (d.index.time <= dtime(15, 25))]
        if len(d) > 300:
            out[sym] = d
    return out
