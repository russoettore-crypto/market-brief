"""
Test ad ampio campione: la strategia a cicli con leva (ricompra a -4%, vende a +2%, nessuno stop) su 100 titoli
casuali dell'S&P 500 (solo titoli già nell'indice a dicembre 2021), per misurare quanto spesso il conto viene azzerato.
File unico, non dipende da altri file. Le regole sono quelle di cycles_leva.py.
"""
import io, os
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

URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
N_SAMPLE = int(os.getenv("N_SAMPLE", "100"))
Q, FIN, COST = 5000.0, 0.07, 0.0001
DROP, TARGET = float(os.getenv("DROP", "0.04")), float(os.getenv("TARGET", "0.02"))
BAR_MIN = int(os.getenv("BAR_MIN", "30"))
NY = "America/New_York"


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Cicli ampio campione"}), timeout=10)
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



def universe():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    ok = [s.strip() for s in df.loc[added <= pd.Timestamp("2021-12-01"), "Symbol"]]
    return sorted(np.random.default_rng(7).choice(ok, size=min(N_SAMPLE, len(ok)), replace=False))


def load_daily_many(symbols):
    out = {}
    for k in range(0, len(symbols), 50):
        req = StockBarsRequest(symbol_or_symbols=list(symbols[k:k + 50]), timeframe=TimeFrame.Day,
                               start=datetime(2020, 12, 1, tzinfo=timezone.utc), feed=DataFeed.IEX, adjustment=Adjustment.ALL)
        df = data.get_stock_bars(req).df
        for s, g in df.groupby(level=0):
            g = g.droplevel(0)
            g.index = pd.to_datetime(g.index).tz_convert(None).normalize()
            out[s] = g
    return out


def summary(rows):
    r = pd.DataFrame(rows)
    return dict(n=len(r), med=r.ret.median(), mean=r.ret.mean(), loss=(r.ret < 0).mean() * 100,
                dead=r.dead.notna().mean() * 100, liq=(r.liqs > 0).mean() * 100, dd80=(r.mdd <= -80).mean() * 100,
                bh=r.bh.median())


def main():
    syms = universe()
    daily = load_daily_many(syms)
    intra, bulls = {}, {}
    for s in syms:
        try:
            df = load_intra(s)
            if s in daily and len(df) > 3000:
                intra[s], bulls[s] = df, regime(daily[s], df.index)
        except Exception as e:
            print(f"{s} saltato: {e}", flush=True)
    last_day = max(df.index[-1] for df in intra.values()).date()
    L = [f"## Cicli con leva su {len(intra)} titoli casuali dell'S&P 500, dati fino al {last_day}", "",
         f"Stesse regole di prima (ricompra a -{DROP * 100:.0f}%, vende a +{TARGET * 100:.0f}% della prima quota, nessuno stop, regime sopra la media a 200 giorni). "
         "Ogni titolo è un conto a parte. 'Azzerato' = il conto non ha più margine per aprire una quota. Titoli: solo quelli già nell'indice a dicembre 2021 "
         "(restano esclusi quelli usciti o falliti, quindi la realtà sarebbe peggiore).", ""]
    for title, start in (("### Dal 2026", "2026-01-01"), ("### Da dicembre 2021 (include il ribasso del 2022)", "2021-12-01")):
        L += [title, "", "| Leva | Conto | Rend. mediano | Rend. medio | Titoli in perdita | Conti azzerati | Con liquidazioni | Calo max oltre -80% | Mediana comprato e tenuto |",
              "|---|---|---|---|---|---|---|---|---|"]
        worst = []
        for lev, acct in ((1, 20000), (2, 10000), (5, 10000)):
            rows = [dict(sym=s, **run(intra[s], bulls[s], start, lev, acct)) for s in intra if len(intra[s]) and intra[s].index[-1] > pd.Timestamp(start, tz=NY)]
            q = summary(rows)
            L.append(f"| {lev}x | {acct:,.0f} $ | {q['med']:+.0f}% | {q['mean']:+.0f}% | {q['loss']:.0f}% | {q['dead']:.0f}% | {q['liq']:.0f}% | {q['dd80']:.0f}% | {q['bh']:+.0f}% |")
            if lev == 5:
                worst = sorted(rows, key=lambda x: x["ret"])[:6]
        L += ["", "Peggiori 6 titoli con leva 5x: " + ", ".join(f"{w['sym']} {w['ret']:+.0f}%" for w in worst), ""]
    L += ["_Rendimento = variazione del conto con posizioni aperte valutate all'ultimo prezzo. Dati IEX, un'unica serie storica, nessuna garanzia sul futuro. "
          "Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test ad ampio campione completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
