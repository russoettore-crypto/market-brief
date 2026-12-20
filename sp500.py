"""
Test su tutto l'S&P 500 (lista attuale), dati giornalieri, regole fissate in anticipo e rinvestimento periodico:
 - Momentum 12-1: ogni mese i 50 titoli con il miglior rendimento tra 12 e 1 mese fa
 - Momentum + filtro di trend: come sopra, ma in contanti se SPY è sotto la media a 200 giorni
 - Inversione di breve: ogni settimana i 30 titoli peggiori dell'ultima settimana
 - Riferimenti: SPY comprato e tenuto, tutto l'S&P 500 a pesi uguali
Costi: 0,1% per ogni acquisto o vendita. Valutazione su due periodi e sull'ultimo anno.
"""
import io, os, urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment
import daytrader as d

URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
YEARS = int(os.getenv("YEARS", "6"))
COST = 0.001      # per ogni unità di capitale comprata o venduta
TOP_MOM, N_REV = 50, 30


def sp500_symbols():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    return [s.strip() for s in pd.read_csv(io.StringIO(txt))["Symbol"]]


def fetch(symbols):
    start = datetime.now(timezone.utc) - timedelta(days=YEARS * 365)
    frames = []
    for k in range(0, len(symbols), 100):
        chunk = symbols[k:k + 100]
        try:
            req = StockBarsRequest(symbol_or_symbols=chunk, timeframe=TimeFrame.Day, start=start,
                                   feed=DataFeed.IEX, adjustment=Adjustment.ALL)
            df = d.data.get_stock_bars(req).df
            frames.append(df["close"].unstack(0))
            print(f"scaricati {min(k + 100, len(symbols))}/{len(symbols)}", flush=True)
        except Exception as e:
            print(f"gruppo {k} saltato: {e}", flush=True)
    close = pd.concat(frames, axis=1)
    close.index = pd.to_datetime(close.index).tz_convert(None).normalize()
    return close.sort_index().ffill(limit=3)


def backtest(close, pick, every):
    """pick(k) -> Series di pesi usando solo dati fino al giorno k-1. Si ribilancia ogni 'every' giorni."""
    ret = close.pct_change(fill_method=None).fillna(0)
    W = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    cur = pd.Series(0.0, index=close.columns)
    for k in range(1, len(close)):
        if k % every == 0:
            cur = pick(k - 1)
        W.iloc[k] = cur
    gross = (W * ret).sum(axis=1)
    cost = W.diff().abs().sum(axis=1).fillna(0) * COST
    return gross - cost, cost


def perf(r):
    if len(r) < 20:
        return (np.nan,) * 3
    eq = (1 + r).cumprod()
    return ((eq.iloc[-1] ** (252 / len(r)) - 1) * 100, (eq / eq.cummax() - 1).min() * 100,
            r.mean() / r.std() * np.sqrt(252) if r.std() > 1e-9 else np.nan)


def main():
    syms = sp500_symbols()
    print(f"{len(syms)} titoli nella lista")
    close = fetch(syms + ["SPY"])
    stocks = [c for c in close.columns if c != "SPY"]
    spy = close["SPY"]
    print(f"{len(stocks)} titoli con dati, {len(close)} giorni")

    mom = close.shift(21) / close.shift(252) - 1
    rev = close.pct_change(5, fill_method=None)
    trend_ok = spy > spy.rolling(200).mean()

    def w_top(s, n):
        s = s.dropna()
        return pd.Series(1.0 / n, index=s.nlargest(n).index) if len(s) >= 100 else pd.Series(dtype=float)

    def mk(fn):
        return lambda j: fn(j).reindex(close.columns).fillna(0.0)

    strategies = {
        "Momentum 12-1 (50 titoli, mensile)": (mk(lambda j: w_top(mom.iloc[j][stocks], TOP_MOM)), 21),
        "Momentum + filtro di trend": (mk(lambda j: w_top(mom.iloc[j][stocks], TOP_MOM) if trend_ok.iloc[j] else pd.Series(dtype=float)), 21),
        "Inversione di breve (30 peggiori, settimanale)": (mk(lambda j: w_top(-rev.iloc[j][stocks], N_REV)), 5),
        "S&P 500 a pesi uguali (mensile)": (mk(lambda j: (lambda s: pd.Series(1.0 / len(s), index=s.index))(close.iloc[j][stocks].dropna())), 21),
        "SPY comprato e tenuto": (mk(lambda j: pd.Series({"SPY": 1.0})), 1),
    }
    res, costs = {}, {}
    for name, (fn, every) in strategies.items():
        r, c = backtest(close, fn, every)
        res[name], costs[name] = r.iloc[252:], c.iloc[252:]
    R = pd.DataFrame(res)
    c2 = int(len(R) * 2 / 3)

    L = [f"## Test sull'S&P 500 ({len(stocks)} titoli con dati), circa {len(R) / 252:.1f} anni", "",
         f"Periodo 1: primi {c2} giorni di borsa. Periodo 2: ultimi {len(R) - c2}. Costo 0,1% per ogni acquisto o vendita.", "",
         "| Strategia | Annuo | Calo max | Sharpe | Sharpe per. 1 | Sharpe per. 2 | Ultimo anno | Costi/anno |",
         "|---|---|---|---|---|---|---|---|"]
    for n in R.columns:
        cagr, dd, sh = perf(R[n])
        s1, s2 = perf(R[n].iloc[:c2])[2], perf(R[n].iloc[c2:])[2]
        last = perf(R[n].iloc[-252:])[0]
        L.append(f"| {n} | {cagr:+.1f}% | {dd:.1f}% | {sh:.2f} | {s1:.2f} | {s2:.2f} | {last:+.1f}% | {costs[n].mean() * 252 * 100:.1f}% |")
    L += ["", "**Attenzione, i risultati sono ottimistici:** la lista è quella di oggi, quindi mancano le aziende uscite "
          "dall'indice o fallite (survivorship bias). Il confronto più affidabile è con 'S&P 500 a pesi uguali', "
          "che ha lo stesso difetto: conta solo se una strategia la batte con margine in entrambi i periodi.", "",
          "_Dati IEX (solo una parte del volume), prezzi aggiustati per dividendi e frazionamenti. "
          "I risultati reali possono differire._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    d.log("S&P500: " + "; ".join(f"{n.split(' (')[0]} {perf(R[n])[0]:+.1f}%/anno" for n in R.columns), push=True)


if __name__ == "__main__":
    main()
