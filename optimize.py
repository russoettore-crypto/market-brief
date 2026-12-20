"""
Confronta varianti della strategia sugli ultimi N giorni (default 90).
Ogni variante è valutata su due periodi (primi 2/3 e ultimo 1/3) per non fidarsi di una fortuna isolata.
Dati a 1 minuto (feed IEX), indicatori e rischio presi da daytrader.py.
"""
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
import daytrader as d

DAYS = int(os.getenv("DAYS", "90"))
CAPITAL, SLIP = 100_000.0, 0.01

# tf = minuti per barra, vwap = compra solo sopra il VWAP, start = ora (New York) della prima entrata
VARIANTS = [
    dict(name="1m base (attuale)",         tf=1,  vwap=False, start="10:05", stop=1.5, rr=2.0),
    dict(name="1m + VWAP + dalle 10:30",   tf=1,  vwap=True,  start="10:30", stop=1.5, rr=2.0),
    dict(name="5m base",                   tf=5,  vwap=False, start="10:05", stop=1.5, rr=2.0),
    dict(name="5m + VWAP",                 tf=5,  vwap=True,  start="10:05", stop=1.5, rr=2.0),
    dict(name="5m + VWAP + dalle 10:30",   tf=5,  vwap=True,  start="10:30", stop=1.5, rr=2.0),
    dict(name="5m + VWAP + 10:30, stop 2 / target 1.5", tf=5, vwap=True, start="10:30", stop=2.0, rr=1.5),
    dict(name="15m base",                  tf=15, vwap=False, start="10:05", stop=1.5, rr=2.0),
    dict(name="15m + VWAP",                tf=15, vwap=True,  start="10:05", stop=1.5, rr=2.0),
    dict(name="15m + VWAP, stop 2 / target 2", tf=15, vwap=True, start="10:05", stop=2.0, rr=2.0),
]


def load(sym):
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Minute,
                           start=datetime.now(timezone.utc) - timedelta(days=DAYS),
                           feed=DataFeed.IEX)
    df = d.data.get_stock_bars(req).df
    if df.empty:
        return None
    df = df.droplevel(0)
    df.index = df.index.tz_convert("America/New_York")
    return df


def prepare(raw, tf):
    """Orario regolare, barre da tf minuti, indicatori (continui tra i giorni) e VWAP di giornata."""
    df = raw.between_time("09:30", "15:54")
    if tf > 1:
        df = (df.resample(f"{tf}min")
                .agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
                .dropna(subset=["close"]))
    df = d.indicators(df.copy())
    day = df.index.date
    tp = (df.high + df.low + df.close) / 3
    pv = (tp * df.volume).groupby(day).cumsum()
    vv = df.volume.groupby(day).cumsum()
    df["vwap"] = pv / vv.replace(0, np.nan)
    return df


def simulate(sym, g, v):
    out = []
    t = g.index.strftime("%H:%M")
    days = g.index.date
    o, h, l, c, vw = (g[k].to_numpy() for k in ("open", "high", "low", "close", "vwap"))
    ef, es, rsi, atr = (g[k].to_numpy() for k in ("ema_f", "ema_s", "rsi", "atr"))
    bounds = pd.Series(np.arange(len(g))).groupby(days).agg(["min", "max"])
    for day, (a, b) in bounds.iterrows():
        i = a + 1
        while i < b:
            ok = (t[i] >= v["start"] and ef[i-1] <= es[i-1] and ef[i] > es[i] and 50 < rsi[i] < 70
                  and (not v["vwap"] or c[i] > vw[i]))
            if not ok:
                i += 1
                continue
            entry = o[i+1] + SLIP
            risk = atr[i] * v["stop"]
            qty = int(min(CAPITAL * d.RISK_PER_TRADE / risk,
                          CAPITAL * d.MAX_POSITION_PCT / entry)) if risk > 0 else 0
            if qty < 1:
                i += 1
                continue
            stop, tp = entry - risk, entry + risk * v["rr"]
            j, px = b, c[b]
            for k in range(i + 1, b + 1):
                if l[k] <= stop:
                    j, px = k, min(o[k], stop)
                    break
                if h[k] >= tp:
                    j, px = k, max(o[k], tp)
                    break
            out.append(dict(day=day, sym=sym, pnl=(px - SLIP - entry) * qty))
            i = j + 1
    return out


def main():
    raw = {s: load(s) for s in d.SYMBOLS}
    raw = {s: r for s, r in raw.items() if r is not None}
    if not raw:
        print("Nessun dato"); return
    cache = {}
    ref = next(iter(raw.values()))
    all_days = sorted(set(ref.between_time("09:30", "15:54").index.date))
    cut = all_days[int(len(all_days) * 2 / 3)]

    spy_txt = ""
    if "SPY" in raw:
        s = raw["SPY"].between_time("09:30", "15:54")
        first = s.groupby(s.index.date).open.first()
        last = s.groupby(s.index.date).close.last()
        r = lambda a, b: (b / a - 1) * 100
        p1 = last[last.index < cut]; p2 = first[first.index >= cut]
        spy_tot = r(first.iloc[0], last.iloc[-1])
        spy_txt = (f"SPY comprato e tenuto: {spy_tot:+.1f}% totale "
                   f"({r(first.iloc[0], p1.iloc[-1]):+.1f}% periodo 1, {r(p2.iloc[0], last.iloc[-1]):+.1f}% periodo 2)")

    rows = []
    for v in VARIANTS:
        trades = []
        for sym, rw in raw.items():
            key = (sym, v["tf"])
            if key not in cache:
                cache[key] = prepare(rw, v["tf"])
            trades += simulate(sym, cache[key], v)
        if not trades:
            rows.append((v["name"], 0, 0, 0, 0, 0, False)); continue
        t = pd.DataFrame(trades)
        gains, losses = t[t.pnl > 0].pnl.sum(), -t[t.pnl <= 0].pnl.sum()
        pf = gains / losses if losses > 0 else float("inf")
        tot = t.pnl.sum() / CAPITAL * 100
        q1 = t[t.day < cut].pnl.sum() / CAPITAL * 100
        q2 = t[t.day >= cut].pnl.sum() / CAPITAL * 100
        robust = len(t) >= 40 and q1 > 0 and q2 > 0 and pf >= 1.1
        rows.append((v["name"], len(t), tot, q1, q2, pf, robust))

    rows.sort(key=lambda x: x[2], reverse=True)
    L = [f"## Confronto varianti, ultimi {DAYS} giorni", "",
         f"Periodo 1: fino al {cut} (esclusa). Periodo 2: dal {cut}. Capitale simulato {CAPITAL:,.0f} $.", "",
         "| Variante | Oper. | Totale | Per. 1 | Per. 2 | PF | OK |", "|---|---|---|---|---|---|---|"]
    for n, k, tot, q1, q2, pf, ok in rows:
        L.append(f"| {n} | {k} | {tot:+.2f}% | {q1:+.2f}% | {q2:+.2f}% | {pf:.2f} | {'✅' if ok else '❌'} |")
    good = [r for r in rows if r[6]]
    L += ["", spy_txt, "",
          ("**Varianti solide** (positive in entrambi i periodi, PF ≥ 1,1, almeno 40 operazioni): "
           + ", ".join(r[0] for r in good)) if good else
          "**Nessuna variante è positiva in modo coerente in entrambi i periodi.**",
          "", "_PF = profit factor (sopra 1 = in guadagno). Semplificazioni: titoli simulati separatamente, "
          "niente limite di perdita giornaliera, slippage 0,01 $/azione, dati IEX. "
          "I risultati reali possono differire._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    best = rows[0]
    d.log(f"Varianti: {len(good)} solide su {len(rows)}. Migliore: {best[0]} {best[2]:+.2f}% "
          f"(per.1 {best[3]:+.2f}%, per.2 {best[4]:+.2f}%). {spy_txt}", push=True)


if __name__ == "__main__":
    main()
