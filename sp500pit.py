"""
Controllo anti-bias per il momentum sull'S&P 500: a ogni data si possono scegliere solo i titoli che a quella data
erano già entrati nell'indice (colonna 'Date added'). Elimina l'errore di includere nel passato aziende
entrate nell'indice solo dopo aver fatto grandi rialzi. Non elimina quello delle aziende uscite o fallite.
Mostra anche i titoli che il momentum sceglierebbe oggi.
"""
import io, os, urllib.request
import numpy as np
import pandas as pd
import sp500 as s
import daytrader as d


def members():
    txt = urllib.request.urlopen(s.URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    return pd.Series(added.values, index=[x.strip() for x in df["Symbol"]])


def main():
    mem = members()
    close = s.fetch(list(mem.index) + ["SPY"])
    stocks = [c for c in close.columns if c != "SPY"]
    added = mem.reindex(close.columns).fillna(pd.Timestamp("1900-01-01"))
    member = pd.DataFrame(close.index.values[:, None] >= added.values[None, :],
                          index=close.index, columns=close.columns)
    mom = close.shift(21) / close.shift(252) - 1
    mom_pit = mom.where(member)

    def top(sr, n):
        sr = sr.dropna()
        return pd.Series(1.0 / n, index=sr.nlargest(n).index) if len(sr) >= 50 else pd.Series(dtype=float)

    mk = lambda fn: (lambda j: fn(j).reindex(close.columns).fillna(0.0))
    strategies = {
        "Momentum 12-1, lista di oggi": (mk(lambda j: top(mom.iloc[j][stocks], s.TOP_MOM)), 21),
        "Momentum 12-1, solo titoli già nell'indice": (mk(lambda j: top(mom_pit.iloc[j][stocks], s.TOP_MOM)), 21),
        "Pesi uguali, solo titoli già nell'indice": (mk(lambda j: (lambda x: pd.Series(1.0 / len(x), index=x.index))(
            close.iloc[j][stocks].where(member.iloc[j][stocks]).dropna())), 21),
        "SPY comprato e tenuto": (mk(lambda j: pd.Series({"SPY": 1.0})), 1),
    }
    res, costs = {}, {}
    for name, (fn, every) in strategies.items():
        r, c = s.backtest(close, fn, every)
        res[name], costs[name] = r.iloc[252:], c.iloc[252:]
    R = pd.DataFrame(res)
    c2 = int(len(R) * 2 / 3)
    n0, n1 = int(member.iloc[252][stocks].sum()), int(member.iloc[-1][stocks].sum())

    L = [f"## Momentum sull'S&P 500 con controllo anti-bias, circa {len(R) / 252:.1f} anni", "",
         f"All'inizio del test solo {n0} titoli su {len(stocks)} erano già nell'indice; oggi {n1}. "
         f"Periodo 1: primi {c2} giorni. Periodo 2: ultimi {len(R) - c2}. Costo 0,1% per operazione.", "",
         "| Strategia | Annuo | Calo max | Sharpe | Sharpe per. 1 | Sharpe per. 2 | Ultimo anno |", "|---|---|---|---|---|---|---|"]
    for n in R.columns:
        cagr, dd, sh = s.perf(R[n])
        s1, s2 = s.perf(R[n].iloc[:c2])[2], s.perf(R[n].iloc[c2:])[2]
        L.append(f"| {n} | {cagr:+.1f}% | {dd:.1f}% | {sh:.2f} | {s1:.2f} | {s2:.2f} | {s.perf(R[n].iloc[-252:])[0]:+.1f}% |")
    picks = mom.iloc[-1][stocks].dropna().nlargest(s.TOP_MOM)
    L += ["", f"### Titoli che la regola momentum sceglierebbe oggi ({close.index[-1].date()})", "",
          ", ".join(f"{k} ({v * 100:+.0f}%)" for k, v in picks.items()), "",
          "_Il numero tra parentesi è il rendimento tra 12 e 1 mese fa. Dati IEX, prezzi aggiustati. "
          "I risultati reali possono differire. Non è una raccomandazione di acquisto._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    d.log("PIT: " + "; ".join(f"{n.split(',')[0]} {s.perf(R[n])[0]:+.1f}%" for n in R.columns), push=True)


if __name__ == "__main__":
    main()
