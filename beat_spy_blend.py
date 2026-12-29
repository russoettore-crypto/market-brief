"""
(Versione con unione di metodi: contiene tutto beat_spy.py e in più il confronto 50/50, rotazione e oracolo.)
Obiettivo: battere SPY. Si misura in modo severo: rendimento annuo, calo massimo, e soprattutto ALFA e BETA rispetto a SPY
(regressione dei rendimenti giornalieri): l'alfa è il rendimento in più che NON si spiega semplicemente con avere più mercato (beta).
Un risultato conta solo se: rendimento maggiore di SPY in entrambe le metà del periodo, calo massimo non peggiore, alfa positivo con t >= 2 e parametri stabili.
Strategie fissate in anticipo (il segnale si conosce alla chiusura di ieri e vale per oggi), dal 2016 circa:
  1) SPY comprato e tenuto (riferimento)      2) QQQ comprato e tenuto (riferimento: scommessa sulla tecnologia, non un metodo)
  3) SPY con volatilità al 15%, esposizione massima 1x     4) idem, esposizione massima 1,5x (leva con costo di finanziamento 5% sulla parte a prestito)
  5) volatilità al 20%, massimo 1,5x                      6) sopra la media a 200 giorni, volatilità al 15%, massimo 1,5x
  7) Momentum 12-1 sull'S&P 500 (50 titoli, mensile, solo titoli già nell'indice a ogni data)        8) idem con la volatilità di SPY al 15% (massimo 1x)
Contanti a 0%. Costo 2 bp per unità di esposizione cambiata su ETF, 10 bp sui titoli. File unico, non dipende da altri file.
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
DATA_START = datetime(2015, 6, 1, tzinfo=timezone.utc)
COST_ETF, COST_STK, FUND = 0.0002, 0.001, 0.05
FEED = {"name": "SIP (consolidato)"}


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Battere SPY con unione"}), timeout=10)
        except Exception:
            pass


def _get(symbols, feed):
    kw = dict(symbol_or_symbols=symbols, timeframe=TimeFrame.Day, start=DATA_START, feed=feed, adjustment=Adjustment.ALL)
    if feed == DataFeed.SIP:
        kw["end"] = datetime.now(timezone.utc) - timedelta(minutes=20)
    return data.get_stock_bars(StockBarsRequest(**kw)).df


def fetch_closes(symbols):
    frames, feed = [], DataFeed.SIP
    for k in range(0, len(symbols), 50):
        chunk = list(symbols[k:k + 50])
        try:
            try:
                df = _get(chunk, feed)
            except Exception as e:
                if feed != DataFeed.SIP:
                    raise
                print(f"SIP non disponibile ({e}); passo a IEX", flush=True)
                feed, FEED["name"] = DataFeed.IEX, "IEX (approssimato)"
                df = _get(chunk, feed)
            frames.append(df["close"].unstack(0))
            print(f"scaricati {min(k + 50, len(symbols))}/{len(symbols)}", flush=True)
        except Exception as e:
            print(f"gruppo {k} saltato: {e}", flush=True)
    c = pd.concat(frames, axis=1)
    c.index = pd.to_datetime(c.index).tz_convert(None).normalize()
    return c.sort_index()


def fetch_stocks():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    added = pd.Series(added.values, index=[s.strip() for s in df["Symbol"]])
    return fetch_closes(list(added.index)), added


def perf(r, spy_r=None):
    r = r.dropna()
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    mdd = (eq / eq.cummax() - 1).min()
    out = dict(cagr=cagr * 100, vol=r.std() * np.sqrt(252) * 100, mdd=mdd * 100, sh=r.mean() / r.std() * np.sqrt(252), cal=cagr / abs(mdd))
    if spy_r is not None:
        x = spy_r.reindex(r.index)
        beta = np.cov(r, x)[0, 1] / x.var()
        res = r - beta * x
        out.update(beta=beta, alpha=res.mean() * 252 * 100, t=res.mean() / res.std() * np.sqrt(len(res)))
    return out


def main(fetch_etf=lambda: fetch_closes(["SPY", "QQQ"]), fetch_stk=fetch_stocks):
    etf = fetch_etf()
    stk, added = fetch_stk()
    ret = etf.pct_change()
    rs = ret["SPY"]
    vol = rs.rolling(20).std().shift(1) * np.sqrt(252)
    trend = (etf["SPY"] > etf["SPY"].rolling(200).mean()).shift(1).fillna(False).astype(float)

    def lev(expo):
        return rs * expo - (expo - 1).clip(lower=0) * FUND / 252 - expo.diff().abs().fillna(0) * COST_ETF

    one = pd.Series(1.0, index=etf.index)
    volx = lambda tgt, cap: (tgt / vol).clip(upper=cap).fillna(0.0)
    S = {"1) SPY comprato e tenuto": rs, "2) QQQ comprato e tenuto": ret["QQQ"],
         "3) SPY, volatilità 15%, max 1x": lev(volx(0.15, 1.0)), "4) SPY, volatilità 15%, max 1,5x": lev(volx(0.15, 1.5)),
         "5) SPY, volatilità 20%, max 1,5x": lev(volx(0.20, 1.5)), "6) Trend + volatilità 15%, max 1,5x": lev(trend * volx(0.15, 1.5))}

    # momentum 12-1 sui titoli dell'S&P 500, solo titoli già nell'indice a ogni data
    sret = stk.pct_change(fill_method=None).fillna(0)
    member = pd.DataFrame(stk.index.values[:, None] >= added.reindex(stk.columns).fillna(pd.Timestamp("1900-01-01")).values[None, :], index=stk.index, columns=stk.columns)
    mom = (stk.shift(21) / stk.shift(252) - 1).where(member & (stk.shift(1) > 5))
    month = stk.index.to_period("M")
    W = pd.DataFrame(0.0, index=stk.index, columns=stk.columns)
    cur = pd.Series(0.0, index=stk.columns)
    for k in range(1, len(stk)):
        if month[k] != month[k - 1]:
            m = mom.iloc[k - 1].dropna()
            cur = pd.Series(0.0, index=stk.columns)
            if len(m) >= 100:
                cur[m.nlargest(50).index] = 1 / 50
        W.iloc[k] = cur
    mr = (W * sret).sum(axis=1) - W.diff().abs().sum(axis=1).fillna(0) * COST_STK
    S["7) Momentum 12-1 S&P 500 (50 titoli)"] = mr
    v1 = volx(0.15, 1.0).reindex(mr.index).fillna(0.0)
    S["8) Momentum con volatilità di SPY al 15%"] = mr * v1 - v1.diff().abs().fillna(0) * COST_ETF

    R = pd.DataFrame(S).dropna()
    R = R[R.index >= R.index[0] + pd.Timedelta(days=380)]            # riscaldamento degli indicatori
    half = R.index[len(R) // 2]
    L = [f"## Battere SPY: {R.index[0].date()} - {R.index[-1].date()} ({len(R) / 252:.1f} anni)", "",
         f"Dati: {FEED['name']}. Alfa = rendimento annuo in più rispetto a quanto spiegato dal beta verso SPY (dopo i costi); t = misura di solidità (serve almeno 2). "
         "Periodo 1 = prima metà, periodo 2 = seconda metà.", "",
         "| Strategia | Rend. annuo | Calo max | Calmar | Beta | Alfa | t alfa | Rend. per. 1 | Rend. per. 2 | Batte SPY in entrambe le metà e calo non peggiore? |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    ps = perf(R.iloc[:, 0])
    for name in R.columns:
        p, p1, p2 = perf(R[name], rs), perf(R[name][R.index < half]), perf(R[name][R.index >= half])
        b1, b2 = perf(R.iloc[:, 0][R.index < half])["cagr"], perf(R.iloc[:, 0][R.index >= half])["cagr"]
        ok = name[0] != "1" and p1["cagr"] > b1 and p2["cagr"] > b2 and p["mdd"] >= ps["mdd"]
        al, tt = ("—", "—") if name[0] == "1" else (f"{p['alpha']:+.1f}%", f"{p['t']:.1f}")
        L.append(f"| {name} | {p['cagr']:+.1f}% | {p['mdd']:.0f}% | {p['cal']:.2f} | {p['beta']:.2f} | {al} | {tt} | {p1['cagr']:+.1f}% | {p2['cagr']:+.1f}% | {'(riferimento)' if name[0] == '1' else ('sì' if ok else 'no')} |")
    # ---------- unire SPY con un altro metodo ----------
    month_id = R.index.to_period("M")
    mret = R.groupby(month_id).apply(lambda g: (1 + g).prod() - 1)                 # rendimenti mensili di ogni strategia
    SWITCH = 0.0005                                                                # costo di un cambio di strategia (5 bp)

    def rotate(x_name, lookback):
        """Ogni mese si tiene tra SPY e X quella con il rendimento migliore negli ultimi 'lookback' mesi (solo dati già noti)."""
        spy_m, x_m = mret[R.columns[0]], mret[x_name]
        past_spy = (1 + spy_m).rolling(lookback).apply(np.prod, raw=True).shift(1)
        past_x = (1 + x_m).rolling(lookback).apply(np.prod, raw=True).shift(1)
        pick_x = (past_x > past_spy).fillna(False)
        return pick_x

    def build(x_name, pick_x):
        pick_day = pick_x.reindex(month_id).to_numpy()
        r = np.where(pick_day, R[x_name].to_numpy(), R.iloc[:, 0].to_numpy())
        out = pd.Series(r, index=R.index)
        switch = pd.Series(pick_day, index=R.index).astype(int).diff().abs().fillna(0)
        return out - switch * SWITCH

    B = {}
    for key, x_name in (("4", R.columns[3]), ("6", R.columns[5]), ("7", R.columns[6])):
        short = x_name.split(") ")[1]
        B[f"50% SPY + 50% [{key}] {short}"] = 0.5 * R.iloc[:, 0] + 0.5 * R[x_name]
        for lb in (6, 12):
            B[f"Rotazione ({lb} mesi passati): SPY o [{key}] {short}"] = build(x_name, rotate(x_name, lb))
        best = (mret[x_name] > mret[R.columns[0]])                                  # IMPOSSIBILE: usa il futuro
        B[f"IMPOSSIBILE (oracolo): sempre il migliore tra SPY e [{key}] {short}"] = build(x_name, best)
    BR = pd.DataFrame(B)
    L += ["", "## Unire SPY con un altro metodo: il migliore dei due in ogni periodo?", "",
          "Tre modi: **50/50** (ribilanciato ogni giorno), **rotazione** (ogni mese si tiene tra SPY e l'altro metodo quello che ha fatto meglio negli ultimi 6 o 12 mesi, usando solo dati già noti) "
          "e **oracolo** (sceglie ogni mese il migliore *dopo* aver visto cosa è successo: è impossibile da fare nella realtà e c'è solo per mostrare quanto un'idea "
          "del genere sembra bella con il senno di poi). Costo di 5 bp a ogni cambio di strategia.", "",
          "| Combinazione | Rend. annuo | Calo max | Calmar | Beta | Alfa | t alfa | Rend. per. 1 | Rend. per. 2 | Batte SPY in entrambe le metà e calo non peggiore? |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    b1, b2 = perf(R.iloc[:, 0][R.index < half])["cagr"], perf(R.iloc[:, 0][R.index >= half])["cagr"]
    for name in BR.columns:
        p, p1, p2 = perf(BR[name], rs), perf(BR[name][BR.index < half]), perf(BR[name][BR.index >= half])
        ok = p1["cagr"] > b1 and p2["cagr"] > b2 and p["mdd"] >= ps["mdd"]
        tag = "impossibile" if name.startswith("IMPOSSIBILE") else ("sì" if ok else "no")
        L.append(f"| {name} | {p['cagr']:+.1f}% | {p['mdd']:.0f}% | {p['cal']:.2f} | {p['beta']:.2f} | {p['alpha']:+.1f}% | {p['t']:.1f} | {p1['cagr']:+.1f}% | {p2['cagr']:+.1f}% | {tag} |")
    L += ["", "### Sensibilità della leva con volatilità (rendimento annuo / calo max)", "",
          "| Volatilità obiettivo \\ leva massima | 1x | 1,25x | 1,5x | 2x |", "|---|---|---|---|---|"]
    for tgt in (0.125, 0.15, 0.20):
        row = []
        for cap in (1.0, 1.25, 1.5, 2.0):
            r_ = lev(volx(tgt, cap)).reindex(R.index)
            p = perf(r_)
            row.append(f"{p['cagr']:+.1f}% / {p['mdd']:.0f}%")
        L.append(f"| {tgt * 100:.1f}% | " + " | ".join(row) + " |")
    L += ["", f"SPY comprato e tenuto: {ps['cagr']:+.1f}% l'anno, calo massimo {ps['mdd']:.0f}%.", "",
          "_Le righe 7 e 8 usano solo i titoli già nell'indice a ogni data, ma restano esclusi quelli usciti o falliti (survivorship bias): sono ottimistiche. "
          "La leva ha un costo di finanziamento del 5% sulla parte a prestito. Un'unica serie storica, nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test per battere SPY completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
