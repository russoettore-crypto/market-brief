"""
Gestione del rischio sul mercato (idee prese dallo stile di Druckenmiller, tradotte in regole): stare dentro quando c'è trend e volatilità
contenuta, ridurre o uscire quando il rischio sale, diversificare tra asset. Obiettivo: ridurre i cali a parità di rendimento.
Barre giornaliere, ETF (SPY, QQQ, TLT, GLD), dal più lontano possibile (Alpaca, feed consolidato SIP con ripiego su IEX), prezzi aggiustati per i dividendi.
Strategie fissate in anticipo (il segnale si conosce alla chiusura di ieri e vale per oggi):
  A) SPY comprato e tenuto.
  B) SPY solo se sopra la media a 200 giorni, altrimenti contanti.
  C) SPY con esposizione = min(1, 15% / volatilità a 20 giorni), il resto in contanti.
  D) B e C insieme.
  E) Momentum assoluto su 4 ETF: ogni mese pesi uguali sugli ETF con rendimento a 6 mesi positivo, il resto in contanti.
  F) I 4 ETF a pesi uguali, ribilanciati ogni mese (riferimento per E).
Contanti = rendimento 0% (prudente). Costo 2 punti base per ogni unità di esposizione cambiata. File unico, non dipende da altri file.
"""
import os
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
ETFS = ["SPY", "QQQ", "TLT", "GLD"]
COST = 0.0002
FEED = {"name": "SIP (consolidato)"}


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Gestione del rischio"}), timeout=10)
        except Exception:
            pass


def fetch(symbols):
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            kw = dict(symbol_or_symbols=symbols, timeframe=TimeFrame.Day, start=datetime(2005, 1, 1, tzinfo=timezone.utc),
                      feed=feed, adjustment=Adjustment.ALL)
            if feed == DataFeed.SIP:
                kw["end"] = datetime.now(timezone.utc) - timedelta(minutes=20)
            df = data.get_stock_bars(StockBarsRequest(**kw)).df
            FEED["name"] = "SIP (consolidato)" if feed == DataFeed.SIP else "IEX (approssimato)"
            c = df["close"].unstack(0)
            c.index = pd.to_datetime(c.index).tz_convert(None).normalize()
            return c.sort_index().dropna()
        except Exception as e:
            print(f"{feed}: {e}", flush=True)
    raise RuntimeError("dati non disponibili")


def strategies(close, sma_n=200, vol_target=0.15):
    ret = close.pct_change().fillna(0)
    spy, rs = close["SPY"], ret["SPY"]
    trend = (spy > spy.rolling(sma_n).mean()).shift(1).fillna(False).astype(float)
    vol = rs.rolling(20).std().shift(1) * np.sqrt(252)
    volx = (vol_target / vol).clip(upper=1.0).fillna(0.0)
    mom = (close.pct_change(126) > 0).shift(1).fillna(False).astype(float)
    month = close.index.to_period("M")
    first = pd.Series(month != month.shift(1), index=close.index)
    w = mom.div(mom.sum(axis=1).replace(0, np.nan), axis=0).where(first).ffill().fillna(0.0)
    ew = pd.DataFrame(1.0 / len(close.columns), index=close.index, columns=close.columns)
    out = {}
    for name, expo in (("A) SPY comprato e tenuto", pd.Series(1.0, index=close.index)), ("B) SPY sopra la media a 200 giorni", trend),
                       ("C) SPY con volatilità al 15%", volx), ("D) B + C insieme", trend * volx)):
        out[name] = rs * expo - expo.diff().abs().fillna(0) * COST
    out["E) Momentum assoluto su 4 ETF"] = (w * ret).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * COST
    out["F) 4 ETF a pesi uguali (riferimento)"] = (ew * ret).sum(axis=1) - 0.0
    exp = {"A": 1.0, "B": trend.mean(), "C": volx.mean(), "D": (trend * volx).mean(), "E": w.sum(axis=1).mean(), "F": 1.0}
    return pd.DataFrame(out), exp


def perf(r):
    r = r.dropna()
    if len(r) < 30:
        return dict(cagr=np.nan, vol=np.nan, mdd=np.nan, sh=np.nan, cal=np.nan, worst=np.nan)
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    mdd = (eq / eq.cummax() - 1).min()
    return dict(cagr=cagr * 100, vol=r.std() * np.sqrt(252) * 100, mdd=mdd * 100, sh=r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
                cal=cagr / abs(mdd) if mdd < 0 else np.nan, worst=((1 + r).rolling(252).apply(np.prod, raw=True) - 1).min() * 100)


def main(fetch_fn=fetch):
    close = fetch_fn(ETFS)
    R, exp = strategies(close)
    start = R.index[250]
    R = R[R.index >= start]
    half = R.index[len(R) // 2]
    L = [f"## Gestione del rischio sul mercato, {R.index[0].date()} - {R.index[-1].date()} ({len(R) / 252:.1f} anni)", "",
         f"Dati: {FEED['name']}. Contanti a rendimento 0%, costo 2 bp per unità di esposizione cambiata. Calmar = rendimento annuo / calo massimo (più alto = meglio). "
         "Peggior anno = peggiore variazione su 12 mesi mobili. Periodo 1 = prima metà, periodo 2 = seconda metà.", "",
         "| Strategia | Rend. annuo | Volatilità | Calo max | Sharpe | Calmar | Peggior anno | Esposizione media | Calo max per. 1 / per. 2 |", "|---|---|---|---|---|---|---|---|---|"]
    keys = list("ABCDEF")
    for k, name in zip(keys, R.columns):
        p, p1, p2 = perf(R[name]), perf(R[name][R.index < half]), perf(R[name][R.index >= half])
        L.append(f"| {name} | {p['cagr']:+.1f}% | {p['vol']:.0f}% | {p['mdd']:.0f}% | {p['sh']:.2f} | {p['cal']:.2f} | {p['worst']:.0f}% | {exp[k] * 100:.0f}% | {p1['mdd']:.0f}% / {p2['mdd']:.0f}% |")
    L += ["", "### Sensibilità ai parametri (se i risultati cambiano molto tra valori vicini, non c'è da fidarsi)", "",
          "| Media mobile (giorni) | Rend. annuo | Calo max | Volatilità obiettivo | Rend. annuo | Calo max |", "|---|---|---|---|---|---|"]
    for n_, v_ in ((100, 0.10), (150, 0.125), (200, 0.15), (250, 0.20)):
        Rb = strategies(close, sma_n=n_)[0].iloc[:, 1]; Rc = strategies(close, vol_target=v_)[0].iloc[:, 2]
        Rb, Rc = Rb[Rb.index >= start], Rc[Rc.index >= start]
        pb, pc = perf(Rb), perf(Rc)
        L.append(f"| {n_} | {pb['cagr']:+.1f}% | {pb['mdd']:.0f}% | {v_ * 100:.1f}% | {pc['cagr']:+.1f}% | {pc['mdd']:.0f}% |")
    L += ["", "_Più rischio protetto vuol dire quasi sempre meno rendimento: il valore sta nel rapporto (Calmar, Sharpe) e nella stabilità tra i due periodi, non nel rendimento da solo. "
          "Un'unica serie storica, nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test gestione del rischio completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
