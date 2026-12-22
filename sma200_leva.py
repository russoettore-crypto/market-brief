"""
Strategia "rimbalzo sulla media a 200 giorni" con cicli senza stop e con LEVA 5x, su ~420 titoli dell'S&P 500 (già nell'indice a dicembre 2021), barre giornaliere.
 - Segnale: un titolo tocca la media a 200 giorni (minimo entro l'1%) e poi resta sopra per 2 giorni di chiusura. Si attiva UN titolo alla volta
   (se ce ne sono più di uno, quello più vicino alla media).
 - Finché il titolo attivo chiude tra la media e +20% sopra la media, si fanno cicli: 1 quota (esposizione 5.000 $, margine 1.000 $ con leva 5x);
   se scende del X% dall'ultimo acquisto si ricompra 1 quota (se c'è margine libero); si vende tutto quando il profitto totale è Y% della prima quota. Nessuno stop loss.
 - Leva: il capitale del conto è quello indicato; liquidazione di tutto il portafoglio se il capitale scende al 50% del margine impegnato (prezzi ipotizzati su una
   traiettoria lineare apertura-minimo del giorno); interessi 7% annuo sulla parte presa a prestito; costo 0,01% a operazione.
 - Se il titolo chiude sotto la media o oltre +20% sopra, non si aprono nuovi cicli e si passa a un altro titolo con segnale (l'eventuale ciclo aperto resta fino al take profit).
 - Controllo: stessi cicli, ma il titolo attivo è scelto a caso ogni 20 giorni di borsa (senza segnale).
Varianti: X/Y = 50%/20% (come descritto) e 10%/5% (sensibilità). Un 5° titolo sopra: SPY come riferimento. File unico, non dipende da altri file.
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
Q, LEV, FIN, COST, START = 5000.0, 5, 0.07, 0.0001, "2021-12-01"
FEED = {"name": "SIP (consolidato)"}


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Rimbalzo 200 giorni con leva"}), timeout=10)
        except Exception:
            pass


def universe():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    return [s.strip() for s in df.loc[added <= pd.Timestamp(START), "Symbol"]]


def _get(chunk, feed):
    kw = dict(symbol_or_symbols=chunk, timeframe=TimeFrame.Day, start=datetime(2020, 12, 1, tzinfo=timezone.utc),
              feed=feed, adjustment=Adjustment.ALL)
    if feed == DataFeed.SIP:
        kw["end"] = datetime.now(timezone.utc) - timedelta(minutes=20)
    return data.get_stock_bars(StockBarsRequest(**kw)).df


def fetch(symbols):
    feed, parts = DataFeed.SIP, {k: [] for k in ("open", "high", "low", "close")}
    for k in range(0, len(symbols), 50):
        chunk = symbols[k:k + 50]
        try:
            try:
                df = _get(chunk, feed)
            except Exception as e:
                if feed != DataFeed.SIP:
                    raise
                print(f"SIP non disponibile ({e}); passo a IEX", flush=True)
                feed, FEED["name"] = DataFeed.IEX, "IEX (solo una parte del volume: approssimato)"
                df = _get(chunk, feed)
            for key in parts:
                parts[key].append(df[key].unstack(0))
            print(f"scaricati {min(k + 50, len(symbols))}/{len(symbols)}", flush=True)
        except Exception as e:
            print(f"gruppo {k} saltato: {e}", flush=True)
    out = {}
    for key, v in parts.items():
        x = pd.concat(v, axis=1)
        x.index = pd.to_datetime(x.index).tz_convert(None).normalize()
        out[key] = x.sort_index()
    return out


def run(px, drop, target, mode, account):
    O, Hh, Ll, Cc = (px[k] for k in ("open", "high", "low", "close"))
    S = Cc.rolling(200).mean()
    touch = (Ll <= 1.01 * S) & (Cc > S)
    hold = Cc > S
    trig = (touch.shift(3) & hold.shift(2) & hold.shift(1) & (Cc.shift(1) < 1.2 * S.shift(1))).fillna(False).to_numpy()
    ratio = (Cc / S).shift(1).to_numpy()
    o, h, l, c, s = (x.to_numpy() for x in (O, Hh, Ll, Cc, S))
    dates, n = Cc.index, len(Cc)
    rng = np.random.default_rng(9)
    i0 = max(int(np.searchsorted(dates, pd.Timestamp(START))), 1)
    marg = Q / LEV
    E, active, pos = account, None, {}
    cycles = liqs = blocked_cycles = 0
    fin_paid, peak_eq, mdd, dead = 0.0, account, 0.0, None
    blk = set()

    def unreal(px_for):
        return sum(p[0] * px_for(j) - p[1] for j, p in pos.items())

    for i in range(i0, n):
        if pos:                                              # interessi sulla parte presa a prestito
            f = sum(p[1] for p in pos.values()) * (1 - 1 / LEV) * FIN * (dates[i] - dates[i - 1]).days / 365
            E -= f; fin_paid += f
        if mode == "signal":
            if active is not None:
                r = c[i - 1, active] / s[i - 1, active]
                if not (1.0 <= r <= 1.2):
                    active = None
            if active is None:
                cand = np.flatnonzero(trig[i])
                if len(cand):
                    active = int(cand[np.argmin(ratio[i, cand])])
        elif (i - i0) % 20 == 0:
            ok = np.flatnonzero(np.isfinite(o[i]) & np.isfinite(s[i - 1]))
            active = int(rng.choice(ok)) if len(ok) else None
        today, liquidated = set(), False
        for j in list(pos):                                  # ricompri (si assume prima l'evento sfavorevole)
            if not np.isfinite(o[i, j]):
                continue
            p = pos[j]
            while l[i, j] <= p[2] * (1 - drop):
                px_ = min(o[i, j], p[2] * (1 - drop))
                free = E + unreal(lambda k: px_ if k == j else (c[i - 1, k] if np.isfinite(c[i - 1, k]) else o[i, k])) \
                       - sum(q[1] for q in pos.values()) / LEV
                if free < marg:
                    blk.add(j); break
                p[0] += Q / px_; p[1] += Q; p[2] = px_; E -= Q * COST
        if pos:                                              # liquidazione del portafoglio
            valid = [j for j in pos if np.isfinite(o[i, j]) and np.isfinite(l[i, j])]
            mu = sum(p[1] for p in pos.values()) / LEV
            eq_open = E + sum(pos[j][0] * o[i, j] - pos[j][1] for j in valid)
            slope = sum(pos[j][0] * (l[i, j] - o[i, j]) for j in valid)
            alpha = 0.0 if eq_open <= 0.5 * mu else ((eq_open - 0.5 * mu) / -slope if slope < 0 else 9.0)
            if eq_open <= 0.5 * mu or alpha <= 1.0:
                for j in list(pos):
                    p = pos[j]
                    px_ = o[i, j] + alpha * (l[i, j] - o[i, j]) if j in valid else o[i, j] if np.isfinite(o[i, j]) else c[i - 1, j]
                    E = max(E + p[0] * px_ * (1 - COST) - p[1], 0.0)
                    cycles += 1; today.add(j)
                    blocked_cycles += j in blk; blk.discard(j)
                pos.clear(); liqs += 1; liquidated = True
        if not liquidated:
            for j in list(pos):                              # take profit
                if not np.isfinite(o[i, j]):
                    continue
                p = pos[j]
                tp = (p[1] + target * Q) / p[0]
                if h[i, j] >= tp:
                    E += p[0] * max(tp, o[i, j]) * (1 - COST) - p[1]
                    cycles += 1; today.add(j); blocked_cycles += j in blk; blk.discard(j)
                    del pos[j]
            if active is not None and active not in pos and active not in today and np.isfinite(o[i, active]):
                free = E + unreal(lambda k: c[i - 1, k] if np.isfinite(c[i - 1, k]) else o[i, k]) - sum(q[1] for q in pos.values()) / LEV
                if E >= marg and free >= marg:
                    pos[active] = [Q / o[i, active], Q, o[i, active], dates[i]]; E -= Q * COST
                elif E < marg and not pos:
                    dead = dates[i].date(); break
        mtm = E + sum(p[0] * c[i, j] - p[1] for j, p in pos.items() if np.isfinite(c[i, j]))
        peak_eq = max(peak_eq, mtm)
        mdd = min(mdd, (mtm / peak_eq - 1) * 100)
    final = E + sum(p[0] * c[-1, j] - p[1] for j, p in pos.items() if np.isfinite(c[-1, j]))
    blocked_cycles += len(blk & set(pos))
    return dict(cycles=cycles, liqs=liqs, blocked=blocked_cycles, final=final, ret=(final / account - 1) * 100, mdd=mdd,
                fin=fin_paid, dead=dead, openpos=len(pos))


def main(universe_fn=universe, fetch_fn=fetch):
    syms = universe_fn()
    px = fetch_fn(syms + ["SPY"])
    spy = px["close"]["SPY"].dropna()
    spy = spy[spy.index >= pd.Timestamp(START)]
    for k in px:
        px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    ok = px["close"].columns[px["close"].notna().mean() > 0.9]
    px = {k: v[ok] for k, v in px.items()}
    L = [f"## Rimbalzo sulla media a 200 giorni con leva {LEV}x, {len(ok)} titoli, {START} - {px['close'].index[-1].date()}", "",
         f"Dati: {FEED['name']}. Ogni quota vale {Q:,.0f} $ di esposizione (margine {Q / LEV:,.0f} $). Un titolo alla volta, cicli finché chiude tra la media a 200 giorni e +20% sopra. "
         "Liquidazione al 50% del margine, interessi 7% annuo sul prestito, costo 0,01% a operazione. Ogni riga è un conto a parte.", "",
         "| Titoli attivi | Ricompra a | Take profit | Conto | Cicli | Liquidazioni | Cicli con ricompro bloccato | Conto oggi | Rendimento | Calo max | Interessi | Stato |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for drop, tgt in ((0.50, 0.20), (0.10, 0.05)):
        for acct in (10000, 20000, 50000):
            for mode, name in (("signal", "Con segnale sulla media"), ("random", "Casuali (controllo)")):
                r = run(px, drop, tgt, mode, acct)
                st = f"esaurito {r['dead']}" if r["dead"] else (f"{r['openpos']} cicli aperti" if r["openpos"] else "flat")
                L.append(f"| {name} | -{drop * 100:.0f}% | +{tgt * 100:.0f}% | {acct:,.0f} $ | {r['cycles']} | {r['liqs']} | {r['blocked']} | {r['final']:,.0f} $ | "
                         f"{r['ret']:+.0f}% | {r['mdd']:.0f}% | {r['fin']:,.0f} $ | {st} |")
    L += ["", f"SPY comprato e tenuto nello stesso periodo, senza leva: {(spy.iloc[-1] / spy.iloc[0] - 1) * 100:+.0f}% "
          f"({((spy.iloc[-1] / spy.iloc[0]) ** (1 / ((spy.index[-1] - spy.index[0]).days / 365)) - 1) * 100:+.1f}% l'anno).", "",
          "_Con soglie grandi (50% / 20%) un ciclo dura giorni o settimane, non minuti. Barre giornaliere: se in un giorno scatta sia un ricompro sia il take profit, "
          "si assume prima il ricompro; la liquidazione è calcolata sul portafoglio con una traiettoria lineare apertura-minimo, quindi approssimata. "
          "La lista esclude le aziende uscite dall'indice (survivorship bias). Un'unica serie storica, nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test rimbalzo 200 giorni con leva completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
