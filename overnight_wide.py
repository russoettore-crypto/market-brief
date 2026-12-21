"""
Effetto overnight su tutto l'S&P 500 (solo titoli già nell'indice a dicembre 2021), barre giornaliere, circa 5 anni.
Regole fissate in anticipo, 4 strategie soltanto (per non cercare finché qualcosa sembra funzionare):
  A) Tutti i titoli: compra alla chiusura, vende all'apertura (pesi uguali).
  B) Il 20% dei titoli con il miglior rendimento notturno medio degli ultimi 60 giorni.
  C) Il 20% dei titoli con il peggior rendimento notturno medio degli ultimi 60 giorni.
  D) Casuale: 20% dei titoli scelti a caso ogni giorno (controllo: deve somigliare ad A).
Si valuta al netto di costi crescenti e su due periodi. File unico, non dipende da altri file.
"""
import io, os
import urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

KEY, SECRET = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
data = StockHistoricalDataClient(KEY, SECRET)
URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
WIN, TOP = 60, 0.20
COSTS_BP = [0, 2, 5]          # costo di un giro completo (compra alla chiusura + vende all'apertura), in punti base


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Overnight ampio"}), timeout=10)
        except Exception:
            pass


def universe():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    return [s.strip() for s in df.loc[added <= pd.Timestamp("2021-12-01"), "Symbol"]]


def fetch(symbols):
    op, cl = [], []
    for k in range(0, len(symbols), 50):
        try:
            req = StockBarsRequest(symbol_or_symbols=symbols[k:k + 50], timeframe=TimeFrame.Day,
                                   start=datetime(2021, 6, 1, tzinfo=timezone.utc), feed=DataFeed.IEX, adjustment=Adjustment.ALL)
            df = data.get_stock_bars(req).df
            op.append(df["open"].unstack(0)); cl.append(df["close"].unstack(0))
            print(f"scaricati {min(k + 50, len(symbols))}/{len(symbols)}", flush=True)
        except Exception as e:
            print(f"gruppo {k} saltato: {e}", flush=True)
    o, c = pd.concat(op, axis=1), pd.concat(cl, axis=1)
    for x in (o, c):
        x.index = pd.to_datetime(x.index).tz_convert(None).normalize()
    return o.sort_index(), c.sort_index()


def stats(r, cut):
    r = r.dropna()
    sd = r.std()
    return dict(bp=r.mean() * 1e4, ann=r.mean() * 252 * 100, sh=r.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
                t=r.mean() / sd * np.sqrt(len(r)) if sd > 0 else np.nan,
                p1=r[r.index < cut].mean() * 252 * 100, p2=r[r.index >= cut].mean() * 252 * 100)


def main(universe_fn=universe, fetch_fn=fetch):
    syms = universe_fn()
    o, c = fetch_fn(syms)
    ok = c.columns[c.notna().mean() > 0.9]
    o, c = o[ok], c[ok]
    on = o / c.shift(1) - 1                     # notte: chiusura di ieri -> apertura di oggi
    on = on.where(on.abs() < 0.5)               # scarta errori di dati
    sig = on.rolling(WIN, min_periods=WIN // 2).mean().shift(1)   # noto alla chiusura di ieri
    k = max(int(len(ok) * TOP), 5)
    rng = np.random.default_rng(3)
    A, B, C, D = [], [], [], []
    for t in on.index[WIN + 1:]:
        row, s = on.loc[t], sig.loc[t]
        ok_t = row.dropna().index.intersection(s.dropna().index)
        if len(ok_t) < 50:
            A.append(np.nan); B.append(np.nan); C.append(np.nan); D.append(np.nan); continue
        ranked = s[ok_t].sort_values()
        A.append(row[ok_t].mean()); B.append(row[ranked.index[-k:]].mean()); C.append(row[ranked.index[:k]].mean())
        D.append(row[rng.choice(ok_t, size=k, replace=False)].mean())
    idx = on.index[WIN + 1:]
    R = pd.DataFrame({"A) Tutti i titoli": A, "B) Migliori 20% per rendimento notturno": B,
                      "C) Peggiori 20% per rendimento notturno": C, "D) Casuale 20% (controllo)": D}, index=idx).dropna()
    cut = R.index[int(len(R) * 2 / 3)]
    L = [f"## Overnight su {len(ok)} titoli dell'S&P 500, {len(R)} notti ({R.index[0].date()} - {R.index[-1].date()})", "",
         "Si compra alla chiusura e si vende all'apertura del giorno dopo. Rendimento annuo sul capitale impiegato. "
         "t = misura di solidità (con 4 strategie provate servirebbe almeno 2,5). Periodo 1 = primi 2/3 delle notti, periodo 2 = ultimo 1/3.", "",
         "| Strategia | Medio per notte (lordo) | Annuo lordo | t | Annuo con 2 bp | Annuo con 5 bp | Per. 1 (2 bp) | Per. 2 (2 bp) |",
         "|---|---|---|---|---|---|---|---|"]
    for name in R.columns:
        g, n2, n5 = stats(R[name], cut), stats(R[name] - 2e-4, cut), stats(R[name] - 5e-4, cut)
        L.append(f"| {name} | {g['bp']:+.1f} bp | {g['ann']:+.1f}% | {g['t']:.1f} | {n2['ann']:+.1f}% | {n5['ann']:+.1f}% | {n2['p1']:+.1f}% | {n2['p2']:+.1f}% |")
    diff = (R.iloc[:, 1] - R.iloc[:, 3]).dropna()
    L += ["", f"Differenza tra B (migliori 20%) e il controllo casuale: {diff.mean() * 1e4:+.1f} punti base per notte, "
          f"t = {diff.mean() / diff.std() * np.sqrt(len(diff)):.1f}.",
          "", "_1 punto base (bp) = 0,01%. Il costo si paga ogni notte (circa 250 volte l'anno). Dati IEX: aperture e chiusure sono quelle dei soli scambi su "
          "IEX, quindi i rendimenti notturni sono approssimati. La lista esclude le aziende uscite dall'indice (survivorship bias). "
          "Un'unica serie storica, nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test overnight su S&P 500 completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
