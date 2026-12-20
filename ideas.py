"""
Confronto di 4 idee di trading, ciascuna valutata su due periodi (primi 2/3 e ultimo 1/3).
Intraday (ultimi 90 giorni, barre da 5 minuti): rottura dei primi 30 minuti, ritorno al VWAP,
Elliott meccanico (onda 3 dopo ritracciamento). Giornaliero (6 anni): trend e momentum su ETF.
"""
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment
import daytrader as d
import optimize as opt

CAP, SLIP = opt.CAPITAL, opt.SLIP
ETFS = ["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD"]
COST = 0.0005   # 0,05% per ogni variazione di posizione (giornaliero)


# ---------------- Intraday ----------------
def walk(o, h, l, c, i, b, stop, tp):
    for k in range(i + 1, b + 1):
        if l[k] <= stop:
            return k, min(o[k], stop)
        if h[k] >= tp:
            return k, max(o[k], tp)
    return b, c[b]


def gen_orb(A, a, b):
    """Prima chiusura sopra il massimo dei primi 30 minuti. Stop sul minimo del range, target 2x il rischio."""
    t, c, atr = A["t"], A["c"], A["atr"]
    rng = [k for k in range(a, b + 1) if t[k] < "10:00"]
    if len(rng) < 4:
        return []
    hi, lo = max(A["h"][k] for k in rng), min(A["l"][k] for k in rng)
    for i in range(rng[-1] + 1, b):
        if t[i] > "14:30":
            break
        if c[i] > hi and np.isfinite(atr[i]):
            stop = max(lo, c[i] - 2.5 * atr[i])
            return [(i, stop, c[i] + 2 * (c[i] - stop))]
    return []


def gen_mr(A, a, b):
    """Calo forte sotto il VWAP con RSI basso: compra puntando al ritorno sul VWAP."""
    t, c, vw, atr, rsi = A["t"], A["c"], A["vw"], A["atr"], A["rsi"]
    return [(i, c[i] - 1.5 * atr[i], vw[i]) for i in range(a + 1, b)
            if "10:00" <= t[i] <= "15:00" and rsi[i] < 25 and c[i] < vw[i] - 2 * atr[i]]


def gen_elliott(A, a, b):
    """Zigzag senza sguardo al futuro. Schema: minimo L0, massimo H1 (onda 1), ritracciamento
    38-79% fino a L2 (onda 2) -> compra puntando a L2 + 1,618 x onda 1 (onda 3)."""
    t, h, l, atr = A["t"], A["h"], A["l"], A["atr"]
    ev, piv = [], []
    hi, hi_i, lo, lo_i, dirn = h[a], a, l[a], a, 1
    for i in range(a + 1, b + 1):
        thr = 2 * atr[i]
        if not np.isfinite(thr) or thr <= 0:
            continue
        if dirn == 1:
            if h[i] > hi:
                hi, hi_i = h[i], i
            elif hi - l[i] >= thr:
                piv.append(("H", hi_i, hi)); dirn = -1; lo, lo_i = l[i], i
        else:
            if l[i] < lo:
                lo, lo_i = l[i], i
            elif h[i] - lo >= thr:
                piv.append(("L", lo_i, lo)); dirn = 1; hi, hi_i = h[i], i
                if len(piv) >= 3 and piv[-3][0] == "L" and piv[-2][0] == "H":
                    L0, H1, L2 = piv[-3][2], piv[-2][2], piv[-1][2]
                    wave = H1 - L0
                    if (L2 > L0 and wave >= 2 * thr and 0.382 <= (H1 - L2) / wave <= 0.786
                            and "10:00" <= t[i] <= "15:00"):
                        ev.append((i, L2 - 0.25 * thr, L2 + 1.618 * wave))
    return ev


def run_idea(sym, g, gen):
    t = g.index.strftime("%H:%M")
    A = dict(t=t, o=g.open.to_numpy(), h=g.high.to_numpy(), l=g.low.to_numpy(), c=g.close.to_numpy(),
             vw=g.vwap.to_numpy(), atr=g.atr.to_numpy(), rsi=g.rsi.to_numpy())
    bounds = pd.Series(np.arange(len(g))).groupby(g.index.date).agg(["min", "max"])
    out = []
    for day, (a, b) in bounds.iterrows():
        last = -1
        for i, stop, tp in gen(A, a, b):
            if i <= last or i >= b:
                continue
            entry = A["o"][i + 1] + SLIP
            if not (stop < entry < tp):
                continue
            risk = entry - stop
            qty = int(min(CAP * d.RISK_PER_TRADE / risk, CAP * d.MAX_POSITION_PCT / entry))
            if qty < 1:
                continue
            j, px = walk(A["o"], A["h"], A["l"], A["c"], i, b, stop, tp)
            out.append(dict(day=day, pnl=(px - SLIP - entry) * qty))
            last = j
    return out


def intraday_row(name, trades, cut):
    if not trades:
        return (name, 0, 0, 0, 0, 0, False)
    t = pd.DataFrame(trades)
    gains, losses = t[t.pnl > 0].pnl.sum(), -t[t.pnl <= 0].pnl.sum()
    pf = gains / losses if losses > 0 else float("inf")
    tot, q1, q2 = (x / CAP * 100 for x in (t.pnl.sum(), t[t.day < cut].pnl.sum(), t[t.day >= cut].pnl.sum()))
    return (name, len(t), tot, q1, q2, pf, len(t) >= 40 and q1 > 0 and q2 > 0 and pf >= 1.1)


# ---------------- Giornaliero ----------------
def fetch_daily(syms):
    req = StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame.Day,
                           start=datetime.now(timezone.utc) - timedelta(days=6 * 365),
                           feed=DataFeed.IEX, adjustment=Adjustment.ALL)
    df = d.data.get_stock_bars(req).df
    close = df["close"].unstack(0).dropna()
    close.index = pd.to_datetime(close.index).tz_convert(None).normalize()
    return close


def daily_returns(close):
    ret = close.pct_change().fillna(0)
    spy = close["SPY"]
    pos = (spy > spy.rolling(200).mean()).shift(1).fillna(False).astype(float)
    trend = pos * ret["SPY"] - pos.diff().abs().fillna(0) * COST

    mom, above = close.pct_change(126), close > close.rolling(200).mean()
    month = close.index.to_period("M")
    w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    cur = pd.Series(0.0, index=close.columns)
    for k in range(1, len(close)):
        if month[k] != month[k - 1]:
            cur = pd.Series(0.0, index=close.columns)
            m = mom.iloc[k - 1]
            if m.notna().all():
                for s in m.nlargest(2).index:
                    if above.iloc[k - 1][s]:
                        cur[s] = 0.5
        w.iloc[k] = cur
    rot = (w * ret).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * COST
    out = pd.DataFrame({"SPY comprato e tenuto": ret["SPY"], "Trend SPY (sopra media 200 giorni)": trend,
                        "Momentum: 2 migliori ETF su 6": rot})
    return out.iloc[200:]


def perf(r):
    if len(r) < 20:
        return (np.nan,) * 3
    eq = (1 + r).cumprod()
    return ((eq.iloc[-1] ** (252 / len(r)) - 1) * 100, (eq / eq.cummax() - 1).min() * 100,
            r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan)


# ---------------- Main ----------------
def main():
    raw = {s: opt.load(s) for s in d.SYMBOLS}
    raw = {s: r for s, r in raw.items() if r is not None}
    ref = next(iter(raw.values()))
    days = sorted(set(ref.between_time("09:30", "15:54").index.date))
    cut = days[int(len(days) * 2 / 3)]
    ideas = [("Rottura dei primi 30 minuti", gen_orb), ("Ritorno al VWAP (calo forte)", gen_mr),
             ("Elliott meccanico (onda 3)", gen_elliott)]
    prep = {s: opt.prepare(r, 5) for s, r in raw.items()}
    rows = []
    for name, gen in ideas:
        tr = []
        for s, g in prep.items():
            tr += run_idea(s, g, gen)
        rows.append(intraday_row(name, tr, cut))

    L = [f"## Idee intraday, ultimi {opt.DAYS} giorni (barre da 5 minuti)", "",
         f"Periodo 1: fino al {cut} (esclusa). Periodo 2: dal {cut}. Capitale simulato {CAP:,.0f} $.", "",
         "| Idea | Oper. | Totale | Per. 1 | Per. 2 | PF | OK |", "|---|---|---|---|---|---|---|"]
    for n, k, tot, q1, q2, pf, ok in rows:
        L.append(f"| {n} | {k} | {tot:+.2f}% | {q1:+.2f}% | {q2:+.2f}% | {pf:.2f} | {'✅' if ok else '❌'} |")
    if "SPY" in raw:
        s = raw["SPY"].between_time("09:30", "15:54")
        f, la = s.groupby(s.index.date).open.first(), s.groupby(s.index.date).close.last()
        L += ["", f"SPY comprato e tenuto: {(la.iloc[-1] / f.iloc[0] - 1) * 100:+.1f}% nel periodo."]

    short = [f"Intraday: {sum(r[6] for r in rows)} idee solide su {len(rows)}."]
    L += ["", "## Idee sui grafici giornalieri (ETF, circa 5 anni)", ""]
    try:
        r = daily_returns(fetch_daily(ETFS))
        c2 = int(len(r) * 2 / 3)
        L += [f"Periodo 1: primi {c2} giorni di borsa. Periodo 2: ultimi {len(r) - c2}. Costi: 0,05% a ogni cambio.", "",
              "| Strategia | Rend. annuo | Calo max | Sharpe | Sharpe per. 1 | Sharpe per. 2 |", "|---|---|---|---|---|---|"]
        for n in r.columns:
            cagr, dd, sh = perf(r[n])
            s1, s2 = perf(r[n].iloc[:c2])[2], perf(r[n].iloc[c2:])[2]
            L.append(f"| {n} | {cagr:+.1f}% | {dd:.1f}% | {sh:.2f} | {s1:.2f} | {s2:.2f} |")
            short.append(f"{n}: {cagr:+.1f}%/anno, calo {dd:.0f}%")
    except Exception as e:
        L.append(f"Dati giornalieri non disponibili: {e}")
    L += ["", "_Sharpe = rendimento per unità di rischio (sopra 0,5 è discreto). PF = profit factor. "
          "Semplificazioni: titoli separati, dati IEX, slippage 0,01 $/azione. I risultati reali possono differire._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    d.log(" | ".join(short), push=True)


if __name__ == "__main__":
    main()
