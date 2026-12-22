"""
Strategie intraday sui GAP di apertura, su ~420 titoli dell'S&P 500 (già nell'indice a dicembre 2021), barre giornaliere, ~5 anni.
Si compra/vende all'apertura e si chiude alla chiusura dello stesso giorno (ordini 'all'apertura' e 'alla chiusura').
Gap = apertura / chiusura precedente - 1, normalizzato con la variabilità dei gap degli ultimi 20 giorni (z).
Regole fissate in anticipo (5% dei titoli con i gap più estremi ogni giorno):
  A) Compra i titoli con i gap al ribasso più forti.      B) Vende allo scoperto quelli con i gap al rialzo più forti.
  C) A + B insieme (neutrale al mercato).                 D) Controllo: 5% scelto a caso, solo acquisto.
  E) C ma escludendo i gap oltre 4 deviazioni (spesso notizie o risultati trimestrali).
Dati: si prova prima il feed consolidato SIP (aperture e chiusure ufficiali, ritardo di 15 minuti), altrimenti IEX.
File unico, non dipende da altri file.
"""
import io, os
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

KEY, SECRET = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
data = StockHistoricalDataClient(KEY, SECRET)
URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
TOP, ZWIN, MINPX = 0.05, 20, 10.0
COSTS_BP = (5, 10)           # costo di un giro completo per posizione (apertura + chiusura), in punti base
FEED = {"name": "?"}


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Gap ampio"}), timeout=10)
        except Exception:
            pass


def universe():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    return [s.strip() for s in df.loc[added <= pd.Timestamp("2021-12-01"), "Symbol"]]


def _get(chunk, feed):
    kw = dict(symbol_or_symbols=chunk, timeframe=TimeFrame.Day, start=datetime(2021, 6, 1, tzinfo=timezone.utc),
              feed=feed, adjustment=Adjustment.ALL)
    if feed == DataFeed.SIP:
        kw["end"] = datetime.now(timezone.utc) - timedelta(minutes=20)
    return data.get_stock_bars(StockBarsRequest(**kw)).df


def fetch(symbols):
    feed, op, cl = DataFeed.SIP, [], []
    for k in range(0, len(symbols), 50):
        chunk = symbols[k:k + 50]
        try:
            try:
                df = _get(chunk, feed)
            except Exception as e:
                if feed == DataFeed.SIP:
                    print(f"SIP non disponibile ({e}); passo a IEX", flush=True)
                    feed = DataFeed.IEX
                    op, cl = [], []
                    return fetch_iex(symbols)
                raise
            op.append(df["open"].unstack(0)); cl.append(df["close"].unstack(0))
            print(f"scaricati {min(k + 50, len(symbols))}/{len(symbols)} (SIP)", flush=True)
        except Exception as e:
            print(f"gruppo {k} saltato: {e}", flush=True)
    FEED["name"] = "SIP (consolidato)"
    return _finish(op, cl)


def fetch_iex(symbols):
    op, cl = [], []
    for k in range(0, len(symbols), 50):
        try:
            df = _get(symbols[k:k + 50], DataFeed.IEX)
            op.append(df["open"].unstack(0)); cl.append(df["close"].unstack(0))
            print(f"scaricati {min(k + 50, len(symbols))}/{len(symbols)} (IEX)", flush=True)
        except Exception as e:
            print(f"gruppo {k} saltato: {e}", flush=True)
    FEED["name"] = "IEX (solo una parte del volume: aperture e chiusure approssimate)"
    return _finish(op, cl)


def _finish(op, cl):
    o, c = pd.concat(op, axis=1), pd.concat(cl, axis=1)
    for x in (o, c):
        x.index = pd.to_datetime(x.index).tz_convert(None).normalize()
    return o.sort_index(), c.sort_index()


def stats(r, cut):
    r = r.dropna()
    sd = r.std()
    return dict(bp=r.mean() * 1e4, ann=r.mean() * 252 * 100, t=r.mean() / sd * np.sqrt(len(r)) if sd > 0 else np.nan,
                sh=r.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
                p1=r[r.index < cut].mean() * 252 * 100, p2=r[r.index >= cut].mean() * 252 * 100)


def main(universe_fn=universe, fetch_fn=fetch):
    syms = universe_fn()
    o, c = fetch_fn(syms)
    ok = c.columns[c.notna().mean() > 0.9]
    o, c = o[ok], c[ok]
    gap = (o / c.shift(1) - 1).where(lambda x: x.abs() < 0.5)
    intra = (c / o - 1).where(lambda x: x.abs() < 0.5)
    z = gap / gap.rolling(ZWIN, min_periods=ZWIN).std().shift(1)
    liquid = c.shift(1) > MINPX
    rng = np.random.default_rng(5)
    rows = {k: [] for k in ("A", "B", "C", "D", "E", "MKT")}
    idx = []
    for t in z.index[ZWIN + 2:]:
        zt, it = z.loc[t][liquid.loc[t]].dropna(), intra.loc[t]
        names = zt.index.intersection(it.dropna().index)
        if len(names) < 100:
            continue
        zt = zt[names]; k = max(int(len(names) * TOP), 5)
        order = zt.sort_values()
        low, high = it[order.index[:k]].mean(), it[order.index[-k:]].mean()
        mid = zt[zt.abs() <= 4].sort_values()
        e = (it[mid.index[:k]].mean() - it[mid.index[-k:]].mean()) / 2 if len(mid) >= 2 * k else np.nan
        rows["A"].append(low); rows["B"].append(-high); rows["C"].append((low - high) / 2); rows["D"].append(it[rng.choice(names, size=k, replace=False)].mean())
        rows["E"].append(e); rows["MKT"].append(it[names].mean()); idx.append(t)
    R = pd.DataFrame(rows, index=idx).dropna()
    R.columns = ["A) Compra gap al ribasso", "B) Vende gap al rialzo", "C) A + B insieme", "D) Casuale 5% (controllo)",
                 "E) C senza gap oltre 4 dev.", "Mercato intero (giorno)"]
    cut = R.index[int(len(R) * 2 / 3)]
    L = [f"## Strategie sui gap di apertura, {len(ok)} titoli, {len(R)} giorni ({R.index[0].date()} - {R.index[-1].date()})", "",
         f"Dati: {FEED['name']}. Si apre all'apertura e si chiude alla chiusura. t = misura di solidità (con 5 strategie provate servirebbe almeno 2,5). "
         "Periodo 1 = primi 2/3 dei giorni, periodo 2 = ultimo 1/3. Il costo 'bp' è un giro completo per posizione (1 bp = 0,01%).", "",
         "| Strategia | Medio al giorno (lordo) | Annuo lordo | t | Annuo con 5 bp | Annuo con 10 bp | Per. 1 (5 bp) | Per. 2 (5 bp) |",
         "|---|---|---|---|---|---|---|---|"]
    for name in R.columns:
        g = stats(R[name], cut)
        n5, n10 = (stats(R[name] - b / 1e4, cut) for b in COSTS_BP)
        L.append(f"| {name} | {g['bp']:+.1f} bp | {g['ann']:+.1f}% | {g['t']:.1f} | {n5['ann']:+.1f}% | {n10['ann']:+.1f}% | {n5['p1']:+.1f}% | {n5['p2']:+.1f}% |")
    d_ = (R.iloc[:, 0] - R.iloc[:, 3]).dropna()
    L += ["", f"Differenza tra A e il controllo casuale: {d_.mean() * 1e4:+.1f} bp al giorno, t = {d_.mean() / d_.std() * np.sqrt(len(d_)):.1f}.", "",
          "_Il costo reale va confrontato con il guadagno medio lordo: se il guadagno per giorno è inferiore al costo dello spread e delle commissioni, la strategia perde. "
          "La lista esclude le aziende uscite dall'indice (survivorship bias). Gli short richiedono titoli prestabili e costano un interesse. "
          "Un'unica serie storica, nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test sui gap di apertura completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
