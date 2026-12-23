"""
Rimbalzo sulla media a 200 giorni con cicli e STOP LOSS al livello della media a 200 giorni (~350 titoli dell'S&P 500, barre giornaliere), in due periodi:
 giugno 2017 - novembre 2021 (include il 2018 e il crollo del 2020) e dicembre 2021 - oggi.
Il titolo attivo è quello con il segnale (tocco della media a 200 giorni e tenuta per 2 giorni, entro +20% dalla media). Cicli: 1 quota (5.000 $ di esposizione),
ricompra a -X% dall'ultimo acquisto solo se quel livello è sopra la media, vende a +Y% della prima quota. STOP: se il prezzo scende fino alla media a 200 giorni
(nota il giorno prima) si vende tutto (all'apertura se c'è un salto sotto). Confronto con la stessa strategia senza stop e con titoli scelti a caso nella stessa fascia
di tendenza (con lo stesso stop). Liquidazione al 50% del margine, interessi 7% sul prestito, costo 0,01% a operazione. File unico.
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
SPLIT = "2021-12-01"
FEED = {"name": "SIP (consolidato)"}


def notify(msg):
    topic = os.getenv("NTFY_TOPIC")
    if topic:
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode(),
                                                          headers={"Title": "Rimbalzo 200 giorni con stop"}), timeout=10)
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


def run(px, drop, target, mode, account, lev=LEV, seed=9, stop=False, start=None):
    O, Hh, Ll, Cc = (px[k] for k in ("open", "high", "low", "close"))
    S = Cc.rolling(200).mean()
    touch = (Ll <= 1.01 * S) & (Cc > S)
    hold = Cc > S
    trig = (touch.shift(3) & hold.shift(2) & hold.shift(1) & (Cc.shift(1) < 1.2 * S.shift(1))).fillna(False).to_numpy()
    ratio = (Cc / S).shift(1).to_numpy()
    o, h, l, c, s = (x.to_numpy() for x in (O, Hh, Ll, Cc, S))
    dates, n = Cc.index, len(Cc)
    rng = np.random.default_rng(seed)
    i0 = max(int(np.searchsorted(dates, pd.Timestamp(start or START))), 1)
    marg = Q / lev
    E, active, pos = account, None, {}
    cycles = liqs = blocked_cycles = 0
    fin_paid, peak_eq, mdd, dead = 0.0, account, 0.0, None
    blk = set()
    stops, stop_sum = 0, 0.0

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
            lvl = s[i - 1, j] if stop and np.isfinite(s[i - 1, j]) else -1.0
            while l[i, j] <= p[2] * (1 - drop) and p[2] * (1 - drop) > lvl:
                px_ = min(o[i, j], p[2] * (1 - drop))
                free = E + unreal(lambda k: px_ if k == j else (c[i - 1, k] if np.isfinite(c[i - 1, k]) else o[i, k])) \
                       - sum(q[1] for q in pos.values()) / lev
                if free < marg:
                    blk.add(j); break
                p[0] += Q / px_; p[1] += Q; p[2] = px_; E -= Q * COST
            if stop and lvl > 0 and l[i, j] <= lvl:          # stop loss al livello della media a 200 giorni (si esce all'apertura se c'è un salto sotto)
                px_ = min(o[i, j], lvl)
                pnl = p[0] * px_ * (1 - COST) - p[1]
                E = max(E + pnl, 0.0)
                cycles += 1; stops += 1; stop_sum += pnl / p[1] * 100
                today.add(j); blocked_cycles += j in blk; blk.discard(j)
                del pos[j]
                if active == j:
                    active = None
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
                fin=fin_paid, dead=dead, openpos=len(pos), stops=stops, avg_stop=(stop_sum / stops if stops else 0.0))


def cut(px, end):
    return {k: v[v.index <= pd.Timestamp(end)] for k, v in px.items()}


def main(universe_fn=universe, fetch_fn=fetch):
    n_seeds = int(os.getenv("N_SEEDS", "20"))
    syms = universe_fn()
    px = fetch_fn(syms + ["SPY"])
    spy = px["close"]["SPY"].dropna()
    for k in px:
        px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    ok = px["close"].columns[px["close"].notna().mean() > 0.9]
    px = {k: v[ok] for k, v in px.items()}
    last = px["close"].index[-1].date()
    periods = [(f"{START[:7]} → {str((pd.Timestamp(SPLIT) - pd.Timedelta(days=1)).date())[:7]}", START, str((pd.Timestamp(SPLIT) - pd.Timedelta(days=1)).date())),
               (f"{SPLIT[:7]} → oggi", SPLIT, str(last))]
    L = [f"## Rimbalzo sulla media a 200 giorni con stop loss sulla media, {len(ok)} titoli, dati fino al {last}", "",
         f"Dati: {FEED['name']}. Quota {Q:,.0f} $ di esposizione. Stop = vendita quando il prezzo scende fino alla media a 200 giorni. Controllo = titolo scelto a caso nella stessa fascia di tendenza "
         f"(con lo stesso stop), {n_seeds} esecuzioni. Percentile = quota di esecuzioni casuali che hanno fatto PEGGIO del segnale con stop.", "",
         "| Periodo | Leva / Conto | Ricompra / TP | Senza stop: rend. (calo max) | Con stop: rend. (calo max) | Stop eseguiti / cicli, perdita media per stop | Controllo con stop: mediana (5%-95%) | Percentile | Liquidazioni senza stop / con stop |",
         "|---|---|---|---|---|---|---|---|---|"]
    for pname, start, end in periods:
        pxp = cut(px, end)
        sp = spy[(spy.index >= pd.Timestamp(start)) & (spy.index <= pd.Timestamp(end))]
        for lev, acct in ((5, 20000), (1, 50000)):
            for drop, tgt in ((0.50, 0.20), (0.10, 0.05)):
                ns = run(pxp, drop, tgt, "signal", acct, lev, start=start)
                ws = run(pxp, drop, tgt, "signal", acct, lev, stop=True, start=start)
                rb = [run(pxp, drop, tgt, "band", acct, lev, seed=sd, stop=True, start=start) for sd in range(n_seeds)]
                ib = np.array([r["ret"] for r in rb])
                L.append(f"| {pname} | {lev}x / {acct:,.0f} $ | -{drop * 100:.0f}% / +{tgt * 100:.0f}% | {ns['ret']:+.0f}% ({ns['mdd']:.0f}%) | {ws['ret']:+.0f}% ({ws['mdd']:.0f}%) | "
                         f"{ws['stops']} / {ws['cycles']}, {ws['avg_stop']:+.1f}% | {np.median(ib):+.0f}% ({np.percentile(ib, 5):+.0f}% / {np.percentile(ib, 95):+.0f}%) | "
                         f"{(ib < ws['ret']).mean() * 100:.0f}% | {1 if (ns['liqs'] or ns['dead']) else 0} / {1 if (ws['liqs'] or ws['dead']) else 0} |")
                print(L[-1], flush=True)
    L += [""]
    for pname, start, end in periods:
        sp = spy[(spy.index >= pd.Timestamp(start)) & (spy.index <= pd.Timestamp(end))]
        L.append(f"SPY comprato e tenuto, {pname}, senza leva: {(sp.iloc[-1] / sp.iloc[0] - 1) * 100:+.0f}%, calo massimo {((sp / sp.cummax()) - 1).min() * 100:.0f}%.")
    L += ["", "_Con lo stop sulla media il ricompro a -50% quasi non scatta mai (la media viene toccata prima), quindi la strategia diventa un rimbalzo con perdita limitata. "
          "Barre giornaliere: l'ordine tra eventi dello stesso giorno è assunto sfavorevole. Liquidazione approssimata. La lista esclude le aziende uscite dall'indice "
          "(survivorship bias, più forte nel periodo lontano). Nessuna garanzia sul futuro. Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    notify("Test con stop sulla media completato: vedi il riepilogo nella pagina dell'esecuzione")


if __name__ == "__main__":
    main()
