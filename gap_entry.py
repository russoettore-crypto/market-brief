"""
Controllo di realismo per le strategie sui gap: il gap si conosce solo DOPO l'apertura, quindi non si può entrare esattamente al prezzo
di apertura. Si confronta l'ingresso all'apertura (irrealistico, come nel test precedente) con l'ingresso alle 10:00 e alle 10:30
(realistici), sempre con uscita alla chiusura. Titoli: campione casuale dell'S&P 500 (già nell'indice a dicembre 2021), barre da 30 minuti,
feed consolidato SIP (con ripiego su IEX). File unico, non dipende da altri file.
Strategie come prima (5% dei titoli con i gap più estremi, normalizzati sugli ultimi 20 giorni):
  A) compra i gap al ribasso   B) vende allo scoperto i gap al rialzo   C) A + B insieme   D) controllo casuale (ingresso alle 10:00)
"""
import io, os
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed, Adjustment

KEY, SECRET = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
data = StockHistoricalDataClient(KEY, SECRET)
URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
N_SAMPLE = int(os.getenv("N_SAMPLE", "200"))
TOP, ZWIN, MINPX, NY = 0.05, 20, 10.0, "America/New_York"
FEED = {"name": "SIP (consolidato)"}


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Gap: ingresso realistico"}), timeout=10)
        except Exception:
            pass


def universe():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    ok = [s.strip() for s in df.loc[added <= pd.Timestamp("2021-12-01"), "Symbol"]]
    return sorted(np.random.default_rng(11).choice(ok, size=min(N_SAMPLE, len(ok)), replace=False))


def _get(chunk, feed):
    kw = dict(symbol_or_symbols=chunk, timeframe=TimeFrame(30, TimeFrameUnit.Minute), start=datetime(2021, 6, 1, tzinfo=timezone.utc),
              feed=feed, adjustment=Adjustment.ALL)
    if feed == DataFeed.SIP:
        kw["end"] = datetime.now(timezone.utc) - timedelta(minutes=20)
    return data.get_stock_bars(StockBarsRequest(**kw)).df


def fetch(symbols):
    feed = DataFeed.SIP
    cols = {k: [] for k in ("o930", "o1000", "o1030", "c")}
    for k in range(0, len(symbols), 25):
        chunk = list(symbols[k:k + 25])
        try:
            df = _get(chunk, feed)
        except Exception as e:
            if feed == DataFeed.SIP:
                print(f"SIP non disponibile ({e}); passo a IEX", flush=True)
                feed = DataFeed.IEX
                FEED["name"] = "IEX (solo una parte del volume: approssimato)"
                df = _get(chunk, feed)
            else:
                print(f"gruppo {k} saltato: {e}", flush=True)
                continue
        ts = df.index.get_level_values(1).tz_convert(NY)
        df = df.assign(sym=df.index.get_level_values(0), d=ts.normalize().tz_localize(None), t=ts.strftime("%H:%M"))
        for name, t, col in (("o930", "09:30", "open"), ("o1000", "10:00", "open"), ("o1030", "10:30", "open"), ("c", "15:30", "close")):
            cols[name].append(df[df.t == t].pivot(index="d", columns="sym", values=col))
        print(f"scaricati {min(k + 25, len(symbols))}/{len(symbols)}", flush=True)
    return tuple(pd.concat(cols[n], axis=1).sort_index() for n in ("o930", "o1000", "o1030", "c"))


def stats(r, cut):
    r = r.dropna()
    sd = r.std()
    return dict(bp=r.mean() * 1e4, t=r.mean() / sd * np.sqrt(len(r)) if sd > 0 else np.nan,
                n5=(r.mean() * 1e4 - 5) * 252 / 100, n10=(r.mean() * 1e4 - 10) * 252 / 100,
                p1=(r[r.index < cut].mean() * 1e4 - 5) * 252 / 100, p2=(r[r.index >= cut].mean() * 1e4 - 5) * 252 / 100)


def main(universe_fn=universe, fetch_fn=fetch):
    syms = universe_fn()
    o930, o1000, o1030, c = fetch_fn(syms)
    ok = c.columns[c.notna().mean() > 0.85]
    o930, o1000, o1030, c = (x[ok] for x in (o930, o1000, o1030, c))
    prev = c.shift(1)
    gap = (o930 / prev - 1).where(lambda x: x.abs() < 0.5)
    z = gap / gap.rolling(ZWIN, min_periods=ZWIN).std().shift(1)
    entries = {"09:30 (irrealistico)": o930, "10:00": o1000, "10:30": o1030}
    ret = {k: (c / v - 1).where(lambda x: x.abs() < 0.5) for k, v in entries.items()}
    rng = np.random.default_rng(5)
    out = {f"{s}|{e}": [] for e in entries for s in "ABC"}
    out["D|10:00"] = []
    idx = []
    for t in z.index[ZWIN + 2:]:
        zt = z.loc[t][prev.loc[t] > MINPX].dropna()
        names = zt.index
        for e in entries:
            names = names.intersection(ret[e].loc[t].dropna().index)
        if len(names) < 40:
            continue
        zt = zt[names]; k = max(int(len(names) * TOP), 3)
        order = zt.sort_values().index
        for e in entries:
            r = ret[e].loc[t]
            low, high = r[order[:k]].mean(), r[order[-k:]].mean()
            out[f"A|{e}"].append(low); out[f"B|{e}"].append(-high); out[f"C|{e}"].append((low - high) / 2)
        out["D|10:00"].append(ret["10:00"].loc[t][rng.choice(names, size=k, replace=False)].mean())
        idx.append(t)
    R = pd.DataFrame(out, index=idx).dropna()
    cut = R.index[int(len(R) * 2 / 3)]
    nm = {"A": "A) Compra gap al ribasso", "B": "B) Vende gap al rialzo", "C": "C) A + B insieme", "D": "D) Casuale (controllo)"}
    L = [f"## Gap di apertura: ingresso realistico, {len(ok)} titoli, {len(R)} giorni ({R.index[0].date()} - {R.index[-1].date()})", "",
         f"Dati: {FEED['name']}. Uscita sempre alla chiusura. La riga 09:30 entra al prezzo di apertura, che si conosce solo quando il gap è già avvenuto "
         "(non realizzabile). Le righe 10:00 e 10:30 entrano più tardi, dopo aver visto il gap. t = misura di solidità (serve almeno 2,5). "
         "Il costo 'bp' è un giro completo per posizione.", "",
         "| Strategia | Ingresso | Medio al giorno (lordo) | t | Annuo con 5 bp | Annuo con 10 bp | Per. 1 (5 bp) | Per. 2 (5 bp) |",
         "|---|---|---|---|---|---|---|---|"]
    for col in R.columns:
        s, e = col.split("|")
        g = stats(R[col], cut)
        L.append(f"| {nm[s]} | {e} | {g['bp']:+.1f} bp | {g['t']:.1f} | {g['n5']:+.1f}% | {g['n10']:+.1f}% | {g['p1']:+.1f}% | {g['p2']:+.1f}% |")
    L += ["", "_Se il guadagno lordo scende molto passando da 09:30 a 10:00, il vantaggio del test precedente nasceva dal prezzo di apertura, "
          "che non si può comprare dopo aver visto il gap. La lista esclude le aziende uscite dall'indice (survivorship bias). Gli short richiedono titoli "
          "prestabili e costano un interesse. Un'unica serie storica, nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test gap con ingresso realistico completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
