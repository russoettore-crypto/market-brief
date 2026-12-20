"""
Backtest della strategia di daytrader.py sugli ultimi N giorni (default 30).
Dati a 1 minuto (feed IEX), stessi parametri e stessi indicatori del bot.
"""
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
import daytrader as d

DAYS = int(os.getenv("DAYS", "30"))
CAPITAL = 100_000.0     # capitale simulato (fisso, senza reinvestire)
SLIP = 0.01             # slippage per azione, per ogni lato
FIRST_ENTRY = "10:05"   # ora New York: il bot parte alle 10:05


def load(sym):
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Minute,
                           start=datetime.now(timezone.utc) - timedelta(days=DAYS),
                           feed=DataFeed.IEX)
    df = d.data.get_stock_bars(req).df
    if df.empty:
        return None
    df = df.droplevel(0)
    df.index = df.index.tz_convert("America/New_York")
    return df


def simulate(sym, df):
    out = []
    for day, g in df.groupby(df.index.date):
        g = g.between_time("09:30", "15:55")
        if len(g) < d.SLOW + 10:
            continue
        g = d.indicators(g.copy())
        t = g.index.strftime("%H:%M")
        o, h, l, c = (g[k].to_numpy() for k in ("open", "high", "low", "close"))
        ef, es, rsi, atr = (g[k].to_numpy() for k in ("ema_f", "ema_s", "rsi", "atr"))
        n, i = len(g), 1
        while i < n - 1:
            if t[i] < FIRST_ENTRY or not (ef[i-1] <= es[i-1] and ef[i] > es[i] and 50 < rsi[i] < 70):
                i += 1
                continue
            entry = o[i+1] + SLIP                      # entra all'apertura della barra dopo il segnale
            risk = atr[i] * d.ATR_STOP_MULT
            qty = int(min(CAPITAL * d.RISK_PER_TRADE / risk,
                          CAPITAL * d.MAX_POSITION_PCT / entry)) if risk > 0 else 0
            if qty < 1:
                i += 1
                continue
            stop, tp = entry - risk, entry + risk * d.REWARD_RISK
            j, px, why = n - 1, c[n-1], "fine giornata"
            for k in range(i + 1, n):
                if l[k] <= stop:                       # se stop e target nella stessa barra: vince lo stop
                    j, px, why = k, min(o[k], stop), "stop"
                    break
                if h[k] >= tp:
                    j, px, why = k, max(o[k], tp), "profitto"
                    break
            out.append(dict(day=day, sym=sym, qty=qty, why=why,
                            pnl=(px - SLIP - entry) * qty))
            i = j + 1
    return out


def main():
    trades, spy = [], None
    for sym in d.SYMBOLS:
        df = load(sym)
        if df is None:
            print(f"{sym}: nessun dato")
            continue
        trades += simulate(sym, df)
        if sym == "SPY":
            r = df.between_time("09:30", "15:59").close
            spy = (r.iloc[-1] / r.iloc[0] - 1) * 100
    if not trades:
        msg = f"Backtest {DAYS} giorni: nessuna operazione generata."
        print(msg); d.log(msg, push=True); return

    t = pd.DataFrame(trades)
    win, loss = t[t.pnl > 0].pnl, t[t.pnl <= 0].pnl
    daily = t.groupby("day").pnl.sum()
    cum = daily.cumsum()
    dd = (cum - cum.cummax().clip(lower=0)).min()
    pf = win.sum() / abs(loss.sum()) if loss.sum() != 0 else float("inf")
    tot = t.pnl.sum()

    L = [f"## Backtest ultimi {DAYS} giorni (capitale simulato {CAPITAL:,.0f} $)", "",
         f"- Operazioni: **{len(t)}** su {daily.size} giorni con attività",
         f"- Risultato: **{tot:+,.0f} $** ({tot / CAPITAL * 100:+.2f}%)",
         f"- Operazioni vincenti: {len(win) / len(t) * 100:.0f}%",
         f"- Guadagno medio: {win.mean() if len(win) else 0:+.0f} $ | Perdita media: {loss.mean() if len(loss) else 0:+.0f} $",
         f"- Profit factor: {pf:.2f} (sopra 1 = in guadagno)",
         f"- Peggior calo dal massimo: {dd:,.0f} $",
         f"- Giorno migliore: {daily.max():+,.0f} $ | peggiore: {daily.min():+,.0f} $"]
    if spy is not None:
        L.append(f"- Per confronto, SPY (comprare e tenere) nello stesso periodo: {spy:+.2f}%")
    L += ["", "**Per titolo:**"]
    for sym, r in t.groupby("sym").pnl.agg(["count", "sum"]).iterrows():
        L.append(f"- {sym}: {int(r['count'])} operazioni, {r['sum']:+,.0f} $")
    L += ["", "**Come sono finite:** " + ", ".join(f"{k} {v}" for k, v in t.why.value_counts().items()), "",
          "_Semplificazioni: ogni titolo simulato a parte, niente limite di perdita giornaliera, "
          "slippage 0,01 $/azione, dati IEX (solo una parte del volume). "
          "I risultati reali possono differire._"]
    text = "\n".join(L)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
    d.log(f"Backtest {DAYS}gg: {len(t)} operazioni, {tot:+,.0f} $ ({tot / CAPITAL * 100:+.2f}%), "
          f"vincenti {len(win) / len(t) * 100:.0f}%, profit factor {pf:.2f}", push=True)


if __name__ == "__main__":
    main()
