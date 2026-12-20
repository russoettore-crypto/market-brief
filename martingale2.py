"""
Versione con controllo del rischio della strategia "media al ribasso" (stesso SPY, stesse barre da 30 minuti).
Aggiunge: stop per ciclo (perdita massima in % del conto), filtro di trend (compra solo sopra la media di 200 giorni),
meno acquisti e leva più bassa. La prima riga è la versione originale senza stop, come riferimento.
Le uscite con salto di prezzo (gap) sono eseguite al prezzo peggiore reale, non a quello teorico dello stop.
"""
import os
import numpy as np
import pandas as pd
import martingale as g
import daytrader as d

EQUITY0, STEP, TP, FEE = g.EQUITY0, g.STEP, g.TP, g.FEE


def wave3_mask(df, thr=0.04):
    """Filtro 'terza onda' meccanico su barre da 2 giorni: minimo L0, massimo H1, ritracciamento 38-79% fino a L2,
    poi il prezzo rompe H1 senza aver raggiunto L2 + 1,618 x onda 1. I pivot (inversioni di almeno 4%) sono
    riconosciuti solo a cose fatte; il segnale vale dalla barra da 2 giorni successiva."""
    day = pd.Series(df.index.normalize(), index=df.index)
    gid = day.map({dd: k // 2 for k, dd in enumerate(day.unique())}).to_numpy()
    g2 = df.groupby(gid).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    H, Lw, C = g2.high.to_numpy(), g2.low.to_numpy(), g2.close.to_numpy()
    flags, piv, dirn, hi, lo = np.zeros(len(g2), bool), [], 1, H[0], Lw[0]
    for j in range(1, len(g2)):
        if dirn == 1:
            if H[j] > hi:
                hi = H[j]
            elif Lw[j] <= hi * (1 - thr):
                piv.append(("H", hi)); dirn, lo = -1, Lw[j]
        else:
            if Lw[j] < lo:
                lo = Lw[j]
            elif H[j] >= lo * (1 + thr):
                piv.append(("L", lo)); dirn, hi = 1, H[j]
        if dirn == 1 and len(piv) >= 3 and [p[0] for p in piv[-3:]] == ["L", "H", "L"]:
            L0, H1, L2 = piv[-3][1], piv[-2][1], piv[-1][1]
            w = H1 - L0
            flags[j] = L2 > L0 and 0.382 <= (H1 - L2) / w <= 0.786 and H1 < C[j] <= L2 + 1.618 * w
    return pd.Series(np.r_[False, flags[:-1]], index=g2.index).reindex(gid).to_numpy()


def simulate(df, lev, mult, levels, stop_pct, trend):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    rsi = g.rsi14(df.close)
    sma = df.close.rolling(13 * 200).mean().to_numpy()
    sizes = [mult ** k for k in range(levels)]
    if isinstance(trend, np.ndarray):
        allow = trend
    elif trend:
        allow = np.isfinite(sma) & (c > sma)
    else:
        allow = np.ones(len(c), bool)
    E, units, cost, nlev, last, base, cyc0 = EQUITY0, 0.0, 0.0, 0, 0.0, 0.0, EQUITY0
    peak, mdd, res, liqs = E, 0.0, [], 0

    def close_cycle(px):
        nonlocal E, units, cost
        pnl = units * px - cost - cost * FEE
        E = max(E + pnl, 0.0)
        res.append(E / cyc0 - 1)
        units, cost = 0.0, 0.0

    for i in range(1, len(c)):
        if E <= EQUITY0 * 0.01:
            break
        if units == 0 and rsi[i - 1] < 30 and allow[i - 1]:
            base = 0.9 * lev * E / sum(sizes)
            units, cost, nlev, last, cyc0 = base * sizes[0] / o[i], base * sizes[0], 1, o[i], E
            E -= cost * FEE
        if units > 0:
            while nlev < levels and l[i] <= last * (1 - STEP):
                px = last * (1 - STEP)
                n = base * sizes[nlev]
                units += n / px; cost += n; nlev += 1; last = px
                E -= n * FEE
            stop_px = ((cyc0 * (1 - stop_pct) - E + cost) / units) if stop_pct else -1
            liq_px = (cost + 0.5 * cost / lev - E) / units
            if stop_pct and l[i] <= stop_px:
                close_cycle(min(stop_px, o[i]))               # gap: si esce all'apertura se è peggiore dello stop
            elif l[i] <= liq_px:
                close_cycle(min(liq_px, o[i])); liqs += 1
            else:
                avg = cost / units
                if h[i] >= avg * (1 + TP):
                    close_cycle(avg * (1 + TP))
        mtm = E + (units * c[i] - cost if units > 0 else 0.0)
        peak = max(peak, mtm)
        mdd = min(mdd, (mtm / peak - 1) * 100)
    r = np.array(res) * 100
    w, ls = r[r > 0], r[r <= 0]
    pf = w.sum() / -ls.sum() if len(ls) and ls.sum() < 0 else float("inf")
    return dict(final=E / EQUITY0 * 100, mdd=mdd, n=len(r), win=len(w) / len(r) * 100 if len(r) else 0,
                avgw=w.mean() if len(w) else 0, avgl=ls.mean() if len(ls) else 0, pf=pf, liqs=liqs)


def main():
    df = g.load30("SPY")
    years = (df.index[-1] - df.index[0]).days / 365
    w3 = wave3_mask(df)
    V = [("Originale: 5x, raddoppia, 5 acquisti, senza stop", dict(lev=5, mult=2, levels=5, stop_pct=0, trend=False)),
         ("Stop 2% del conto, 5x, stessa quantità, 3 acquisti", dict(lev=5, mult=1, levels=3, stop_pct=0.02, trend=False)),
         ("+ filtro di trend", dict(lev=5, mult=1, levels=3, stop_pct=0.02, trend=True)),
         ("+ leva 2x", dict(lev=2, mult=1, levels=3, stop_pct=0.02, trend=True)),
         ("Stop 1% del conto, 2x, filtro di trend", dict(lev=2, mult=1, levels=3, stop_pct=0.01, trend=True)),
         ("Stop 1% del conto, 2x, filtro «onda 3» a 2 giorni", dict(lev=2, mult=1, levels=3, stop_pct=0.01, trend=w3))]
    L = [f"## Media al ribasso con controllo del rischio, SPY {years:.1f} anni", "",
         "Cicli = serie di acquisti chiusa in profitto o in perdita. Le medie sono in % del conto per ciclo. "
         "PF = profit factor (sopra 1 = in guadagno).", "",
         "| Versione | Capitale finale | Calo max | Cicli | In profitto | Guad. medio | Perd. media | PF | Liquid. |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, p in V:
        r = simulate(df, **p)
        L.append(f"| {name} | {r['final']:.0f}% | {r['mdd']:.0f}% | {r['n']} | {r['win']:.1f}% | {r['avgw']:+.2f}% | "
                 f"{r['avgl']:+.2f}% | {r['pf']:.2f} | {r['liqs']} |")
    L += ["", f"Il filtro «onda 3» è attivo solo per il {w3.mean() * 100:.0f}% del tempo.", "",
          "_Capitale finale: 100% = nessun guadagno, 0% = conto azzerato. Barre da 30 minuti, dati IEX, costo 0,01% a ogni "
          "acquisto e vendita, senza costi di finanziamento notturno. Un'unica serie storica: non è una prova del futuro. "
          "Non è una raccomandazione._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    d.log("Martingala con stop: vedi il riepilogo nella pagina dell'esecuzione", push=True)


if __name__ == "__main__":
    main()
