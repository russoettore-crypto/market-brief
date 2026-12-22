"""
Test di casualità, con controllo di pari tendenza e periodo diverso (dal 2017: include il 2018 e il crollo del 2020), per la strategia "rimbalzo sulla media a 200 giorni" con cicli senza stop (~420 titoli dell'S&P 500 già nell'indice a dicembre 2021, barre giornaliere).
Il risultato con il segnale sulla media viene confrontato con N esecuzioni in cui il titolo attivo è scelto a CASO (seed diversi, stesso meccanismo a cicli,
stessa leva e stesso conto): se il segnale è inutile, il suo risultato cade in mezzo a quelli casuali. Si prova con leva 5x e senza leva (1x),
per separare l'effetto della scelta del titolo da quello della leva. Regole dei cicli: 1 quota (5.000 $ di esposizione), ricompra a -X% dall'ultimo acquisto,
vende a +Y% della prima quota, nessuno stop, liquidazione al 50% del margine, interessi 7% sul prestito, costo 0,01% a operazione. File unico.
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
Q, LEV, FIN, COST = 5000.0, 5, 0.07, 0.0001
START = os.getenv("START", "2017-06-01")
FEED = {"name": "SIP (consolidato)"}


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Test di casualità rimbalzo 200 giorni"}), timeout=10)
        except Exception:
            pass


def universe():
    txt = urllib.request.urlopen(URL, timeout=30).read().decode()
    df = pd.read_csv(io.StringIO(txt))
    added = pd.to_datetime(df["Date added"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    return [s.strip() for s in df.loc[added <= pd.Timestamp(START), "Symbol"]]


def _get(chunk, feed):
    kw = dict(symbol_or_symbols=chunk, timeframe=TimeFrame.Day, start=(pd.Timestamp(START) - pd.Timedelta(days=400)).to_pydatetime().replace(tzinfo=timezone.utc),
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


def run(px, drop, target, mode, account, lev=LEV, seed=9):
    O, Hh, Ll, Cc = (px[k] for k in ("open", "high", "low", "close"))
    S = Cc.rolling(200).mean()
    touch = (Ll <= 1.01 * S) & (Cc > S)
    hold = Cc > S
    trig = (touch.shift(3) & hold.shift(2) & hold.shift(1) & (Cc.shift(1) < 1.2 * S.shift(1))).fillna(False).to_numpy()
    ratio = (Cc / S).shift(1).to_numpy()
    o, h, l, c, s = (x.to_numpy() for x in (O, Hh, Ll, Cc, S))
    dates, n = Cc.index, len(Cc)
    rng = np.random.default_rng(seed)
    i0 = max(int(np.searchsorted(dates, pd.Timestamp(START))), 1)
    marg = Q / lev
    E, active, pos = account, None, {}
    cycles = liqs = blocked_cycles = 0
    fin_paid, peak_eq, mdd, dead = 0.0, account, 0.0, None
    blk = set()

    def unreal(px_for):
        return sum(p[0] * px_for(j) - p[1] for j, p in pos.items())

    for i in range(i0, n):
        if pos:                                              # interessi sulla parte presa a prestito
            f = sum(p[1] for p in pos.values()) * (1 - 1 / lev) * FIN * (dates[i] - dates[i - 1]).days / 365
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
        elif mode == "band":
            ok_now = active is not None and 1.0 <= c[i - 1, active] / s[i - 1, active] <= 1.2
            if not ok_now:
                rr_ = c[i - 1] / s[i - 1]
                ok = np.flatnonzero(np.isfinite(rr_) & (rr_ >= 1.0) & (rr_ <= 1.2) & np.isfinite(o[i]))
                active = int(rng.choice(ok)) if len(ok) else None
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
                       - sum(q[1] for q in pos.values()) / lev
                if free < marg:
                    blk.add(j); break
                p[0] += Q / px_; p[1] += Q; p[2] = px_; E -= Q * COST
        if pos:                                              # liquidazione del portafoglio
            valid = [j for j in pos if np.isfinite(o[i, j]) and np.isfinite(l[i, j])]
            mu = sum(p[1] for p in pos.values()) / lev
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
                free = E + unreal(lambda k: c[i - 1, k] if np.isfinite(c[i - 1, k]) else o[i, k]) - sum(q[1] for q in pos.values()) / lev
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
    n_seeds = int(os.getenv("N_SEEDS", "40"))
    syms = universe_fn()
    px = fetch_fn(syms + ["SPY"])
    spy = px["close"]["SPY"].dropna()
    spy = spy[spy.index >= pd.Timestamp(START)]
    for k in px:
        px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    ok = px["close"].columns[px["close"].notna().mean() > 0.9]
    px = {k: v[ok] for k, v in px.items()}
    last = px["close"].index[-1].date()
    dd_spy = ((spy / spy.cummax()) - 1).min() * 100
    L = [f"## Test di casualità con controllo di pari tendenza, {len(ok)} titoli, {START} - {last}, {n_seeds} esecuzioni per controllo", "",
         f"Dati: {FEED['name']}. Quota = {Q:,.0f} $ di esposizione. Due controlli: 'qualsiasi titolo' (scelto a caso ogni 20 giorni) e 'in fascia' (scelto a caso tra i titoli "
         "che oggi sono tra la media a 200 giorni e +20% sopra, cioè con la stessa tendenza del segnale ma senza il rimbalzo). Percentile = quota di esecuzioni casuali "
         "che hanno fatto PEGGIO del segnale (50% = il segnale non vale niente; sopra 95% = difficile che sia caso).", "",
         "| Leva / Conto | Ricompra / Take profit | Segnale | Qualsiasi titolo: mediana (5%-95%) | Percentile | In fascia: mediana (5%-95%) | Percentile | Calo max segnale / in fascia | Liquidazioni segnale / qualsiasi / in fascia |",
         "|---|---|---|---|---|---|---|---|---|"]
    for lev, acct in ((5, 20000), (1, 50000)):
        for drop, tgt in ((0.50, 0.20), (0.10, 0.05)):
            sg = run(px, drop, tgt, "signal", acct, lev)
            ra = [run(px, drop, tgt, "random", acct, lev, seed=sd) for sd in range(n_seeds)]
            rb = [run(px, drop, tgt, "band", acct, lev, seed=sd) for sd in range(n_seeds)]
            ia, ib = np.array([r["ret"] for r in ra]), np.array([r["ret"] for r in rb])
            bad = lambda rr: sum(1 for r in rr if r["liqs"] > 0 or r["dead"])
            L.append(f"| {lev}x / {acct:,.0f} $ | -{drop * 100:.0f}% / +{tgt * 100:.0f}% | {sg['ret']:+.0f}% | {np.median(ia):+.0f}% ({np.percentile(ia, 5):+.0f}% / {np.percentile(ia, 95):+.0f}%) | "
                     f"{(ia < sg['ret']).mean() * 100:.0f}% | {np.median(ib):+.0f}% ({np.percentile(ib, 5):+.0f}% / {np.percentile(ib, 95):+.0f}%) | {(ib < sg['ret']).mean() * 100:.0f}% | "
                     f"{sg['mdd']:.0f}% / {np.median([r['mdd'] for r in rb]):.0f}% | {1 if (sg['liqs'] or sg['dead']) else 0} / {bad(ra)} / {bad(rb)} su {n_seeds} |")
            print(L[-1], flush=True)
    L += ["", f"SPY comprato e tenuto nello stesso periodo, senza leva: {(spy.iloc[-1] / spy.iloc[0] - 1) * 100:+.0f}% "
          f"({((spy.iloc[-1] / spy.iloc[0]) ** (1 / ((spy.index[-1] - spy.index[0]).days / 365)) - 1) * 100:+.1f}% l'anno), con un calo massimo di {dd_spy:.0f}%.", "",
          "_Se il percentile in fascia scende molto rispetto a quello su qualsiasi titolo, il vantaggio nasceva dalla semplice tendenza rialzista e non dal rimbalzo. "
          "Barre giornaliere, liquidazione approssimata. La lista esclude le aziende uscite dall'indice (survivorship bias, più forte nei periodi lontani). "
          "Nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test con controllo di pari tendenza completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
