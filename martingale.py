"""
Simulazione della strategia "media al ribasso" con leva (martingala) su SPY, barre da 30 minuti, circa 9 anni
(include il crollo del 2020 e il 2022).
Regole: si compra quando l'RSI(14) scende sotto 30; se il prezzo scende ancora dello 0,5% dall'ultimo acquisto si
ricompra (stessa quantità, oppure il doppio), fino a 5 acquisti; si chiude tutto con un piccolo profitto (+0,2% sul prezzo
medio). Nessuno stop. Liquidazione automatica del broker quando il capitale scende al 50% del margine impegnato.
"""
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed, Adjustment
import daytrader as d

YEARS = int(os.getenv("YEARS", "9"))
EQUITY0, LEVELS, STEP, TP, FEE = 10_000.0, 5, 0.005, 0.002, 0.0001


def load30(sym="SPY"):
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame(30, TimeFrameUnit.Minute),
                           start=datetime.now(timezone.utc) - timedelta(days=YEARS * 365),
                           feed=DataFeed.IEX, adjustment=Adjustment.ALL)
    df = d.data.get_stock_bars(req).df.droplevel(0)
    df.index = df.index.tz_convert("America/New_York")
    return df


def rsi14(c):
    dl = c.diff()
    up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, 1e-9))).to_numpy()


def simulate(df, lev, mult):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    rsi, dates = rsi14(df.close), df.index
    sizes = [mult ** k for k in range(LEVELS)]
    E, units, cost, nlev, last, base = EQUITY0, 0.0, 0.0, 0, 0.0, 0.0
    peak, mdd, cycles, wins, liqs, first_liq, worst = E, 0.0, 0, 0, 0, None, 0.0
    start_cycle_E = E
    for i in range(1, len(c)):
        if E <= EQUITY0 * 0.01:
            break
        if units == 0 and rsi[i - 1] < 30:
            base = 0.9 * lev * E / sum(sizes)          # tutta la leva disponibile, ripartita sui 5 acquisti
            notional = base * sizes[0]
            units, cost, nlev, last, start_cycle_E = notional / o[i], notional, 1, o[i], E
            E -= notional * FEE
        if units > 0:
            while nlev < LEVELS and l[i] <= last * (1 - STEP):
                px = last * (1 - STEP)
                notional = base * sizes[nlev]
                units += notional / px; cost += notional; nlev += 1; last = px
                E -= notional * FEE
            margin = cost / lev
            liq_px = (cost + 0.5 * margin - E) / units          # prezzo a cui il capitale scende al 50% del margine
            if l[i] <= liq_px:
                E = max(E + units * liq_px - cost, 0.0)
                liqs += 1; cycles += 1
                first_liq = first_liq or dates[i].date()
                worst = min(worst, (E / start_cycle_E - 1) * 100)
                units, cost = 0.0, 0.0
            else:
                avg = cost / units
                if h[i] >= avg * (1 + TP):
                    E += units * avg * TP - cost * FEE
                    wins += 1; cycles += 1
                    units, cost = 0.0, 0.0
        mtm = E + (units * c[i] - cost if units > 0 else 0.0)
        peak = max(peak, mtm)
        mdd = min(mdd, (mtm / peak - 1) * 100)
    return dict(final=E / EQUITY0 * 100, mdd=mdd, cycles=cycles, winpct=wins / cycles * 100 if cycles else 0,
                liqs=liqs, first=first_liq, worst=worst)


def main():
    df = load30("SPY")
    years = (df.index[-1] - df.index[0]).days / 365
    bh = (df.close.iloc[-1] / df.close.iloc[0] - 1) * 100
    L = [f"## Media al ribasso con leva su SPY, {years:.1f} anni (barre da 30 minuti)", "",
         f"Capitale iniziale {EQUITY0:,.0f} $. Compra con RSI sotto 30, ricompra a ogni -0,5% (fino a 5 acquisti), "
         "chiude tutto a +0,2% sul prezzo medio. Nessuno stop. Liquidazione al 50% del margine.", "",
         "| Leva | Ricompra | Capitale finale | Calo max | Cicli | Chiusi in profitto | Liquidazioni | Prima liquidazione | Peggior ciclo |",
         "|---|---|---|---|---|---|---|---|---|"]
    for lev in (2, 5, 10, 20):
        for mult, nm in ((1, "stessa quantità"), (2, "doppio")):
            r = simulate(df, lev, mult)
            L.append(f"| {lev}x | {nm} | {r['final']:.0f}% | {r['mdd']:.0f}% | {r['cycles']} | {r['winpct']:.1f}% | "
                     f"{r['liqs']} | {r['first'] or '-'} | {r['worst']:.0f}% |")
    L += ["", f"Per confronto, SPY comprato e tenuto nello stesso periodo: {bh:+.0f}%.", "",
          "_Capitale finale: 100% = nessun guadagno, 0% = conto azzerato. Simulazione semplificata: barre da 30 minuti, "
          "dati IEX, costo 0,01% a ogni acquisto e vendita, nessun costo di finanziamento notturno (che nella realtà "
          "peggiorerebbe i risultati). Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    d.log("Martingala: vedi il riepilogo nella pagina dell'esecuzione", push=True)


if __name__ == "__main__":
    main()
