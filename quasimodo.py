"""
Quasimodo (QM) scanner on 5-minute candles, with A+ / A / B grading and a simple backtest.

BUY  : swing low (left shoulder) -> swing high -> LOWER low (head) -> close ABOVE that swing high (break)
       -> buy when price returns to the left-shoulder low. SL below head.
SELL : mirror image.
No look-ahead: a swing point is used only after PIVOT candles have closed after it.
"""
import numpy as np
import pandas as pd

PIVOT = 3        # candles on each side that make a swing high / low
MAX_AGE = 60     # left shoulder must be within this many candles of the break
RETEST = 24      # entry must come within 24 candles (2 hours) of the break
RR = 2.0         # target = 2 x risk
COST_PCT = 0.05  # round-trip cost + slippage (% of price)


def _pivots(h, l):
    """Alternating swing list [(index, 'H'/'L', price)], with the index at which each became known."""
    out = []
    for i in range(PIVOT, len(h) - PIVOT):
        a, b = i - PIVOT, i + PIVOT + 1
        for kind, v, hit in (("H", h[i], h[i] == h[a:b].max()), ("L", l[i], l[i] == l[a:b].min())):
            if hit:
                out.append((i, kind, v, i + PIVOT))
    return out


def _add_swing(s, p):
    """Keep swings alternating; of two same-type neighbours keep the more extreme one."""
    if s and s[-1][1] == p[1]:
        if (p[2] > s[-1][2]) == (p[1] == "H"):
            s[-1] = p
    else:
        s.append(p)


def scan_symbol(sym, d):
    """All QM setups of one stock. d = 5-min candles (completed only), several sessions."""
    if len(d) < 80:
        return []
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    day = np.array(d.index.date)
    minute = np.array(d.index.hour) * 60 + np.array(d.index.minute)
    prev_c = np.r_[c[0], c[:-1]]
    atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - prev_c), abs(l - prev_c)))).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    ema = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
    avgv = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    tv = pd.Series((h + l + c) / 3 * v)
    vwap = (tv.groupby(day).cumsum() / pd.Series(v).groupby(day).cumsum().replace(0, np.nan)).to_numpy()
    piv = _pivots(h, l)
    out, used, swings, n = [], set(), [], 0
    for i in range(60, len(d)):
        while n < len(piv) and piv[n][3] <= i - 1:      # only swings already confirmed
            _add_swing(swings, piv[n])
            n += 1
        if not 9 * 60 + 30 <= minute[i] < 14 * 60 + 45:  # skip opening noise and late setups
            continue
        s = swings[-3:]
        if len(s) < 3:
            continue
        ls, neck, head = s
        for side, sign, kinds in (("BUY", 1, "LHL"), ("SELL", -1, "HLH")):
            if ls[1] + neck[1] + head[1] != kinds or (head[2] - ls[2]) * sign >= 0:
                continue
            if not ((c[i] - neck[2]) * sign > 0 and (c[i - 1] - neck[2]) * sign <= 0):
                continue                       # this candle must be the break
            if i - ls[0] > MAX_AGE or (ls[0], side) in used:
                continue
            entry, sl = ls[2], head[2] - sign * 0.1 * atr[i]
            risk = (entry - sl) * sign
            if risk < entry * 0.0015 or (c[i] - entry) * sign <= 0:
                continue
            used.add((ls[0], side))
            start = d.index.get_indexer([d.index[head[0]]])[0]
            extreme = h[start:i + 1].max() if sign > 0 else l[start:i + 1].min()
            checks = [
                ("Volume", 2, v[i] >= 1.5 * avgv[i]),
                ("VWAP", 2, (c[i] - vwap[i]) * sign > 0),
                ("Room 2R", 2, (extreme - entry) * sign >= RR * risk),
                ("Strong break", 1, abs(c[i] - o[i]) >= atr[i]),
                ("Deep head", 1, (ls[2] - head[2]) * sign >= 0.5 * atr[i]),
                ("EMA50", 1, (c[i] - ema[i]) * sign > 0),
                ("Morning", 1, minute[i] < 12 * 60),
            ]
            score = sum(w for _, w, ok in checks if ok)
            out.append(dict(_follow(d, day, minute, h, l, c, i, sign, entry, sl, risk),
                            stock=sym, side=side, day=day[i], found=_t(d, i), entry=round(entry, 2), sl=round(sl, 2),
                            target=round(entry + sign * RR * risk, 2), score=score,
                            grade="A+" if score >= 8 else "A" if score >= 6 else "B",
                            why=" + ".join(n for n, _, ok in checks if ok),
                            points=[[_bar(d, p[0]), p[2], name] for p, name in ((ls, "LS"), (head, "HEAD"))]))
    return out


def _bar(d, i):
    return d.index[i].strftime("%d %b %H:%M")


def _t(d, i):
    return (d.index[i] + pd.Timedelta(minutes=5)).strftime("%H:%M")     # candle close time


def _follow(d, day, minute, h, l, c, i, sign, entry, sl, risk):
    """What happened after the break: WAITING / EXPIRED / OPEN / TARGET / SL / CLOSED (day end)."""
    tp = entry + sign * RR * risk
    fill = None
    j = i
    for j in range(i + 1, len(d)):
        if day[j] != day[i]:
            j -= 1
            break
        if fill is None:
            if j - i > RETEST or minute[j] >= 15 * 60:
                return {"status": "EXPIRED", "filled": None, "r": None}
            if ((l[j] <= entry) if sign > 0 else (h[j] >= entry)):
                fill = j
            else:
                continue
        stop = (l[j] <= sl) if sign > 0 else (h[j] >= sl)
        goal = j > fill and ((h[j] >= tp) if sign > 0 else (l[j] <= tp))   # entry candle: order unknown
        if stop or goal:                                                   # both in one candle -> count SL
            r = -1.0 if stop else RR
            return {"status": "SL" if stop else "TARGET", "filled": _t(d, fill), "r": r - COST_PCT / 100 * entry / risk}
    over = minute[j] >= 15 * 60 + 25 or day[j] != day[-1]
    if fill is None:
        return {"status": "EXPIRED" if over or len(d) - 1 - i >= RETEST else "WAITING", "filled": None, "r": None}
    if over:
        return {"status": "CLOSED", "filled": _t(d, fill), "r": (c[j] - entry) * sign / risk - COST_PCT / 100 * entry / risk}
    return {"status": "OPEN", "filled": _t(d, fill), "r": None}


def scan(data, now):
    out = []
    for sym, d in data.items():
        out += scan_symbol(sym, d[d.index + pd.Timedelta(minutes=5) <= now])
    return out


def stats(setups):
    """Backtest table by grade, from trades that were entered and finished."""
    rows = []
    for g in ("A+", "A", "B"):
        r = [s["r"] for s in setups if s["grade"] == g and s["r"] is not None]
        rows.append({"grade": g, "trades": len(r),
                     "win": 100 * sum(x > 0 for x in r) / len(r) if r else None,
                     "avg": sum(r) / len(r) if r else None, "total": sum(r)})
    return rows
