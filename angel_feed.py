"""
Angel One SmartAPI feed (plain REST, no SDK needed): live spot price + option-chain OI for F&O stocks.
Needs only `requests` and `pyotp`.

Credentials are read by the app from Streamlit "Secrets" (never put them in GitHub):
    ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET
"""
import math
import time
from datetime import datetime, date

import numpy as np
import requests

BASE = "https://apiconnect.angelone.in"
MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
STRIKES_EACH_SIDE = 8        # strikes fetched on each side of ATM
QUOTE_BATCH = 50             # Angel One allows up to 50 tokens per quote request
QUOTE_GAP = 1.1              # seconds between quote calls (rate limit ~1/sec)

_master_cache = {}


class AngelError(Exception):
    pass


class AngelFeed:
    def __init__(self, api_key, client_code, pin, totp_secret):
        self.api_key, self.client, self.pin, self.secret = api_key, client_code, pin, totp_secret
        self.jwt = None
        self.http = requests.Session()

    def _headers(self, auth=False):
        h = {"Content-Type": "application/json", "Accept": "application/json", "X-UserType": "USER",
             "X-SourceID": "WEB", "X-ClientLocalIP": "127.0.0.1", "X-ClientPublicIP": "127.0.0.1",
             "X-MACAddress": "00:00:00:00:00:00", "X-PrivateKey": self.api_key}
        if auth and self.jwt:
            h["Authorization"] = "Bearer " + self.jwt
        return h

    def login(self):
        import pyotp  # imported here so the rest can be tested without it
        body = {"clientcode": self.client, "password": self.pin, "totp": pyotp.TOTP(self.secret).now()}
        r = self.http.post(BASE + "/rest/auth/angelbroking/user/v1/loginByPassword", json=body,
                           headers=self._headers(), timeout=20)
        js = r.json()
        if not js.get("status"):
            raise AngelError(f"login failed: {js.get('message') or js.get('errorcode') or r.status_code}")
        self.jwt = js["data"]["jwtToken"]

    def _quote_call(self, mode, exch_tokens):
        r = self.http.post(BASE + "/rest/secure/angelbroking/market/v1/quote/",
                           json={"mode": mode, "exchangeTokens": exch_tokens}, headers=self._headers(True), timeout=20)
        return r.json()

    def quote(self, mode, exchange, tokens):
        """Returns {token: quote dict}. Logs in first / again when needed."""
        out = {}
        tokens = [str(t) for t in tokens]
        for i in range(0, len(tokens), QUOTE_BATCH):
            chunk = tokens[i:i + QUOTE_BATCH]
            if not self.jwt:
                self.login()
            js = self._quote_call(mode, {exchange: chunk})
            if not js.get("status"):                      # token expired -> login once more
                self.login()
                js = self._quote_call(mode, {exchange: chunk})
            if not js.get("status"):
                raise AngelError(f"quote failed: {js.get('message') or js.get('errorcode')}")
            for q in (js.get("data") or {}).get("fetched", []):
                out[str(q.get("symbolToken"))] = q
            if i + QUOTE_BATCH < len(tokens):
                time.sleep(QUOTE_GAP)
        return out


# ---------------- instrument master ----------------
def parse_master(items, symbols, today=None):
    """items = list of dicts from OpenAPIScripMaster.json. Returns (eq_tokens, options)
       eq_tokens: {SYM: token}   options: {SYM: {expiry_date: {strike: {'CE': token, 'PE': token}}}}"""
    today = today or date.today()
    want = set(symbols)
    eq, opts = {}, {}
    for it in items:
        name = it.get("name")
        if name not in want:
            continue
        seg, typ = it.get("exch_seg"), it.get("instrumenttype", "")
        if seg == "NSE" and it.get("symbol", "").endswith("-EQ"):
            eq[name] = it["token"]
        elif seg == "NFO" and typ == "OPTSTK":
            try:
                exp = datetime.strptime(it["expiry"], "%d%b%Y").date()
            except Exception:
                continue
            if exp < today:
                continue
            kind = it["symbol"][-2:]
            if kind not in ("CE", "PE"):
                continue
            strike = float(it["strike"]) / 100.0
            opts.setdefault(name, {}).setdefault(exp, {}).setdefault(strike, {})[kind] = it["token"]
    return eq, opts


def load_master(symbols):
    key = tuple(sorted(symbols))
    if key not in _master_cache:
        r = requests.get(MASTER_URL, timeout=180)
        r.raise_for_status()
        _master_cache[key] = parse_master(r.json(), symbols)
    return _master_cache[key]


# ---------------- option chain analysis ----------------
def _f(x):
    try:
        v = float(x)
        return 0.0 if math.isnan(v) else v
    except Exception:
        return 0.0


def analyze(spot, expiry, rows):
    """rows = [{'strike': k, 'CE': quote or None, 'PE': quote or None}, ...] -> same dict shape as the NSE analysis."""
    strikes = sorted(r["strike"] for r in rows)
    atm = min(strikes, key=lambda k: abs(k - spot))
    i = strikes.index(atm)
    near = set(strikes[max(0, i - 5): i + 6])
    c_tot = p_tot = c_near = p_near = c_doi = p_doi = 0.0
    max_c, max_p = (0.0, None), (0.0, None)
    have_change = False
    for r in rows:
        k = r["strike"]
        ce, pe = r.get("CE"), r.get("PE")
        if ce:
            oi = _f(ce.get("opnInterest"))
            c_tot += oi
            if oi > max_c[0]:
                max_c = (oi, k)
            if k in near:
                c_near += oi
                if "netChangeInOpenInterest" in ce:
                    have_change = True
                    c_doi += _f(ce.get("netChangeInOpenInterest"))
        if pe:
            oi = _f(pe.get("opnInterest"))
            p_tot += oi
            if oi > max_p[0]:
                max_p = (oi, k)
            if k in near:
                p_near += oi
                if "netChangeInOpenInterest" in pe:
                    have_change = True
                    p_doi += _f(pe.get("netChangeInOpenInterest"))
    if have_change:
        tot = abs(c_doi) + abs(p_doi)
        diff = (p_doi - c_doi) / tot if tot > 0 else 0.0
        bias = "BULLISH" if diff > 0.2 else "BEARISH" if diff < -0.2 else "NEUTRAL"
        a, b, mode = c_doi, p_doi, "change"
    else:                                                    # fallback: OI level (put vs call concentration near ATM)
        ratio = p_near / c_near if c_near > 0 else float("nan")
        bias = "NEUTRAL" if math.isnan(ratio) else "BULLISH" if ratio > 1.2 else "BEARISH" if ratio < 0.8 else "NEUTRAL"
        a, b, mode = c_near, p_near, "level"
    return {"expiry": expiry.strftime("%d-%b-%Y"), "spot": spot, "atm": atm,
            "pcr": p_tot / c_tot if c_tot > 0 else float("nan"), "call_doi": a, "put_doi": b, "mode": mode,
            "bias": bias, "resistance": max_c[1], "support": max_p[1], "iv": float("nan"),
            "ce": None, "pe": None, "ce_ltp": None, "pe_ltp": None}


def fetch_oi_map(symbols, creds, today=None, feed=None):
    """creds = dict(api_key, client_code, pin, totp_secret). Returns ({sym: analysis or None}, note or None)."""
    symbols = list(symbols)
    if not symbols:
        return {}, None
    try:
        feed = feed or AngelFeed(creds["api_key"], creds["client_code"], creds["pin"], creds["totp_secret"])
        eq, opts = load_master(symbols)
        spots = {}
        tok = {s: eq[s] for s in symbols if s in eq}
        if tok:
            q = feed.quote("LTP", "NSE", list(tok.values()))
            for s, t in tok.items():
                if t in q:
                    spots[s] = _f(q[t].get("ltp"))
    except Exception as e:
        return {s: None for s in symbols}, f"Angel One: {e}"
    out, ok, last_err = {}, 0, None
    today = today or date.today()
    for s in symbols:
        try:
            if s not in opts or not spots.get(s):
                raise AngelError("no option data for " + s)
            expiry = min(e for e in opts[s] if e >= today)
            chain = opts[s][expiry]
            ks = sorted(chain)
            atm = min(ks, key=lambda k: abs(k - spots[s]))
            j = ks.index(atm)
            sel = ks[max(0, j - STRIKES_EACH_SIDE): j + STRIKES_EACH_SIDE + 1]
            tokens = [t for k in sel for t in chain[k].values()]
            time.sleep(QUOTE_GAP)
            q = feed.quote("FULL", "NFO", tokens)
            rows = [{"strike": k, "CE": q.get(chain[k].get("CE")), "PE": q.get(chain[k].get("PE"))} for k in sel]
            out[s] = analyze(spots[s], expiry, rows)
            ok += 1
        except Exception as e:
            out[s] = None
            last_err = str(e)
    note = None if ok else f"Angel One OI unavailable ({last_err})"
    return out, note


def test_login(creds):
    """Used by the app's 'Test Angel One' button. Returns (ok, message)."""
    try:
        f = AngelFeed(creds["api_key"], creds["client_code"], creds["pin"], creds["totp_secret"])
        f.login()
        return True, "Login OK"
    except Exception as e:
        return False, str(e)
