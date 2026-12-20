"""
Test di due effetti documentati in letteratura, su 4 anni di barre da 30 minuti (SPY, QQQ, IWM):
 1) Momentum intraday (Gao, Han, Li, Zhou): il rendimento della prima mezz'ora (dalla chiusura precedente)
    predice l'ultima mezz'ora. Si compra/vende dalle 15:30 alle 16:00 nella stessa direzione.
 2) Effetto overnight: comprare alla chiusura e vendere all'apertura.
Ogni strategia è mostrata al netto dei costi e su due periodi (primi 2/3 e ultimo 1/3).
"""
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed, Adjustment
import daytrader as d

SYMS = ["SPY", "QQQ", "IWM"]
YEARS = int(os.getenv("YEARS", "4"))
COST = float(os.getenv("COST_BP", "1")) / 10_000   # costo per ogni operazione completa (andata e ritorno)


def load30(sym):
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame(30, TimeFrameUnit.Minute),
                           start=datetime.now(timezone.utc) - timedelta(days=YEARS * 365),
                           feed=DataFeed.IEX, adjustment=Adjustment.ALL)
    df = d.data.get_stock_bars(req).df
    if df.empty:
        return None
    df = df.droplevel(0)
    df.index = df.index.tz_convert("America/New_York")
    return df


def daily_table(df):
    df = df.copy()
    df["day"] = pd.to_datetime(df.index.date)
    df["t"] = df.index.strftime("%H:%M")
    o, c = df.pivot(index="day", columns="t", values="open"), df.pivot(index="day", columns="t", values="close")
    D = pd.DataFrame(index=c.index)
    D["prev_close"] = c["15:30"].shift(1)
    D["gap_days"] = pd.Series(c.index, index=c.index).diff().dt.days
    D["r1"] = c["09:30"] / D.prev_close - 1          # dalla chiusura precedente alle 10:00
    D["r12"] = c["15:00"] / o["15:00"] - 1            # mezz'ora 15:00-15:30
    D["r13"] = c["15:30"] / o["15:30"] - 1            # ultima mezz'ora
    D["on"] = o["09:30"] / D.prev_close - 1           # notte: chiusura -> apertura
    return D[D.gap_days <= 4].dropna()


def strategies(D):
    s1, s12 = np.sign(D.r1), np.sign(D.r12)
    pos2 = s1.where(s1 == s12, 0)
    g = {"Momentum: segui la 1ª mezz'ora": (s1 * D.r13, s1 != 0),
         "Momentum: 1ª e penultima concordi": (pos2 * D.r13, pos2 != 0),
         "Sempre long ultima mezz'ora": (D.r13, D.r13 == D.r13),
         "Overnight (compra chiusura, vende apertura)": (D.on, D.on == D.on)}
    return {k: v[0] - COST * v[1] for k, v in g.items()}


def stats(r, c2):
    n = len(r)
    ann = r.mean() * 252 * 100
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 1e-9 else np.nan
    t = r.mean() / r.std() * np.sqrt(n) if r.std() > 1e-9 else np.nan
    return ann, sh, t, r.iloc[:c2].mean() * 252 * 100, r.iloc[c2:].mean() * 252 * 100


def main():
    L = [f"## Momentum intraday e overnight, {YEARS} anni, barre da 30 minuti", "",
         f"Costo ipotizzato: {COST * 1e4:.1f} punti base a operazione completa. Rendimenti annui sul capitale impiegato, "
         "periodo 1 = primi 2/3 dei giorni, periodo 2 = ultimo 1/3. t = misura di solidità (sopra 2 è significativa).", "",
         "| Titolo / Strategia | Giorni | Annuo netto | Sharpe | t | Per. 1 | Per. 2 | OK |", "|---|---|---|---|---|---|---|---|"]
    good = []
    for sym in SYMS:
        df = load30(sym)
        if df is None:
            L.append(f"| {sym} | nessun dato | | | | | | |"); continue
        D = daily_table(df)
        c2 = int(len(D) * 2 / 3)
        for name, r in strategies(D).items():
            ann, sh, t, a1, a2 = stats(r, c2)
            ok = ann > 0 and a1 > 0 and a2 > 0 and t >= 2
            if ok:
                good.append(f"{sym} {name}")
            L.append(f"| {sym}: {name} | {len(D)} | {ann:+.1f}% | {sh:.2f} | {t:.1f} | {a1:+.1f}% | {a2:+.1f}% | {'✅' if ok else '❌'} |")
    L += ["", ("**Positive in entrambi i periodi e con t ≥ 2:** " + "; ".join(good)) if good else
          "**Nessuna strategia positiva in modo solido in entrambi i periodi.**", "",
          "_Semplificazioni: dati IEX (solo una parte del volume), prezzi aggiustati per i dividendi, ingresso all'apertura "
          "della barra 15:30 e uscita alla chiusura, vendite allo scoperto senza costi di prestito. "
          "I risultati reali possono differire._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    d.log(f"Momentum/overnight: {len(good)} strategie solide. " + "; ".join(good), push=True)


if __name__ == "__main__":
    main()
