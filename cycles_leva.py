"""
Strategia a cicli senza stop loss, con LEVA, su barre da 30 minuti. File unico, non dipende da altri file.

Regole:
 - Regime rialzista = chiusura giornaliera sopra la media a 200 giorni (noto dal giorno prima).
 - In regime rialzista si apre un ciclo con 1 quota (esposizione 5.000 $; con leva 5x servono 1.000 $ di margine).
 - Se il prezzo scende del 4% dall'ultimo acquisto si ricompra una quota (ripetibile), se c'è margine libero.
 - Si vende tutto quando il valore raggiunge il totale investito + 2% della prima quota. Nessuno stop loss.
 - Liquidazione del broker se il capitale scende al 50% del margine impegnato (si esegue al prezzo peggiore reale).
 - Interessi 7% annuo sulla parte presa a prestito, costo 0,01% a operazione. Le posizioni aperte restano di notte.
"""
import os
import urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed, Adjustment

KEY, SECRET = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
data = StockHistoricalDataClient(KEY, SECRET)

SYMS = ["NVDA", "AAPL", "MSFT", "AMZN", "META", "TSLA", "AMD", "INTC"]
Q, FIN, COST = 5000.0, 0.07, 0.0001
DROP, TARGET = float(os.getenv("DROP", "0.04")), float(os.getenv("TARGET", "0.02"))
BAR_MIN = int(os.getenv("BAR_MIN", "30"))
NY = "America/New_York"


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Cicli con leva"}), timeout=10)
        except Exception:
            pass


def load_daily(sym):
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Day, start=datetime(2020, 12, 1, tzinfo=timezone.utc),
                           feed=DataFeed.IEX, adjustment=Adjustment.ALL)
    df = data.get_stock_bars(req).df.droplevel(0)
    df.index = pd.to_datetime(df.index).tz_convert(None).normalize()
    return df


def load_intra(sym):
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame(BAR_MIN, TimeFrameUnit.Minute),
                           start=datetime(2021, 12, 1, tzinfo=timezone.utc), feed=DataFeed.IEX, adjustment=Adjustment.ALL)
    df = data.get_stock_bars(req).df.droplevel(0)
    df.index = df.index.tz_convert(NY)
    return df.between_time("09:30", "15:59")


def regime(daily, idx):
    flag = (daily.close > daily.close.rolling(200).mean()).shift(1)       # nota prima dell'apertura del giorno
    return flag.reindex(idx.tz_localize(None).normalize()).fillna(False).to_numpy().astype(bool)


def run(df, bull, start, lev, account):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    dates = df.index
    s0 = max(int(np.searchsorted(dates, pd.Timestamp(start, tz=NY))), 1)
    marg = Q / lev
    E, inc, shares, inv, last, t0 = account, False, 0.0, 0.0, 0.0, None
    cycles = adds = missed = liqs = 0
    blk, fin_paid, peak, mdd, dead, durs = False, 0.0, account, 0.0, None, []
    for i in range(s0, len(c)):
        if inc:                                           # interessi sulla parte presa a prestito
            f = inv * (1 - 1 / lev) * FIN * (dates[i] - dates[i - 1]).total_seconds() / 86400 / 365
            E -= f; fin_paid += f
        if not inc and bull[i]:
            if E < marg:
                dead = dates[i].date()
                break
            shares, inv, last, inc, t0 = Q / o[i], Q, o[i], True, dates[i]
            E -= Q * COST
        if inc:
            while l[i] <= last * (1 - DROP):
                px = min(o[i], last * (1 - DROP))
                if E + shares * px - inv - inv / lev < marg:      # margine libero insufficiente
                    blk = True
                    break
                shares += Q / px; inv += Q; last = px; adds += 1
                E -= Q * COST
            margin_used = inv / lev
            if E + shares * l[i] - inv <= 0.5 * margin_used:      # liquidazione del broker
                fill = min((inv + 0.5 * margin_used - E) / shares, o[i])
                E = max(E + shares * fill - inv - shares * fill * COST, 0.0)
                liqs += 1; cycles += 1; missed += blk; blk = False
                durs.append((dates[i] - t0).total_seconds() / 86400)
                inc, shares, inv = False, 0.0, 0.0
            else:
                tp = (inv + TARGET * Q) / shares
                if h[i] >= tp:
                    E += shares * max(tp, o[i]) * (1 - COST) - inv
                    cycles += 1; missed += blk; blk = False
                    durs.append((dates[i] - t0).total_seconds() / 86400)
                    inc, shares, inv = False, 0.0, 0.0
        mtm = E + (shares * c[i] - inv if inc else 0.0)
        peak = max(peak, mtm)
        mdd = min(mdd, (mtm / peak - 1) * 100)
    mtm = E + (shares * c[-1] - inv if inc else 0.0)
    missed += blk
    if inc:
        durs.append((dates[-1] - t0).total_seconds() / 86400)
    return dict(cycles=cycles, adds=adds, missed=missed, liqs=liqs, final=mtm, ret=(mtm / account - 1) * 100, mdd=mdd,
                fin=fin_paid, longest=max(durs) if durs else 0.0, dead=dead, open=inc, bh=(c[-1] / o[s0] - 1) * 100)


def state(r):
    return f"esaurito {r['dead']}" if r["dead"] else ("ciclo aperto" if r["open"] else "flat")


def main():
    intra = {s: load_intra(s) for s in SYMS}
    bulls = {s: regime(load_daily(s), intra[s].index) for s in SYMS}
    last_day = intra["NVDA"].index[-1].date()
    L = [f"## Cicli con leva ({DROP * 100:.0f}% / {TARGET * 100:.0f}%), barre da {BAR_MIN} minuti, dati fino al {last_day}", "",
         f"Ogni quota vale {Q:,.0f} $ di esposizione. Ricompra a -{DROP * 100:.0f}%, vende a totale + {TARGET * 100:.0f}% della prima quota. "
         "Regime rialzista = sopra la media a 200 giorni. Liquidazione al 50% del margine, interessi 7% annuo sul prestito, "
         "costo 0,01% a operazione. Le posizioni aperte restano di notte.", "",
         "### NVDA nel 2026 con leve e conti diversi", "",
         "| Leva | Conto | Cicli | Ricompre | Cicli con ricompro bloccato | Liquidazioni | Conto oggi | Rendimento | Calo max | Interessi | Stato |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lev, acct in ((1, 5000), (1, 20000), (2, 5000), (5, 5000), (5, 10000), (5, 20000)):
        r = run(intra["NVDA"], bulls["NVDA"], "2026-01-01", lev, acct)
        L.append(f"| {lev}x | {acct:,.0f} $ | {r['cycles']} | {r['adds']} | {r['missed']} | {r['liqs']} | {r['final']:,.0f} $ | "
                 f"{r['ret']:+.0f}% | {r['mdd']:.0f}% | {r['fin']:,.0f} $ | {state(r)} |")
    L += ["", f"NVDA comprata e tenuta dal 1 gennaio 2026, senza leva: {r['bh']:+.1f}%."]
    for title, start in (("### Leva 5x, conto 10.000 $, 8 titoli, dal 2026", "2026-01-01"),
                         ("### Leva 5x, conto 10.000 $, 8 titoli, da dicembre 2021 (include il ribasso del 2022)", "2021-12-01")):
        L += ["", title, "", "| Titolo | Cicli | Ricompre | Cicli con ricompro bloccato | Liquidazioni | Conto oggi | Rendimento | Calo max | Stato | Comprato e tenuto |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in SYMS:
            r = run(intra[s], bulls[s], start, 5, 10000)
            L.append(f"| {s} | {r['cycles']} | {r['adds']} | {r['missed']} | {r['liqs']} | {r['final']:,.0f} $ | {r['ret']:+.0f}% | "
                     f"{r['mdd']:.0f}% | {state(r)} | {r['bh']:+.0f}% |")
    L += ["", "_Rendimento = variazione del conto, con posizioni aperte valutate all'ultimo prezzo. Calo max = peggior calo del conto dal "
          "suo massimo. Dati IEX, un'unica serie storica, nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test cicli con leva completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
