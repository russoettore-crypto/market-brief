"""
Day trading bot: EMA crossover + RSI + stop ATR. Solo long, tutto chiuso a fine giornata.
MODE=paper (default, soldi finti)  |  MODE=live (soldi veri)

Setup:  pip install alpaca-py pandas
        export ALPACA_KEY=...  ALPACA_SECRET=...
Run:    python daytrader.py
Live:   MODE=live python daytrader.py   (usa le chiavi LIVE di Alpaca)
"""
import os, sys, time, urllib.request
from datetime import datetime, timedelta, timezone
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (MarketOrderRequest, TakeProfitRequest,
                                     StopLossRequest, GetOrdersRequest)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# ---- Configurazione ----
MODE = os.getenv("MODE", "paper").lower()
SYMBOLS = ["AAPL", "MSFT", "SPY", "NVDA"]
RISK_PER_TRADE = 0.005    # 0.5% del capitale rischiato per operazione
MAX_POSITION_PCT = 0.20   # max 20% del capitale su un titolo
MAX_DAILY_LOSS = 0.02     # stop totale se perdi il 2% in giornata
ATR_STOP_MULT = 1.5       # stop loss = 1.5 x ATR
REWARD_RISK = 2.0         # take profit = 2 x rischio
FAST, SLOW, RSI_N, ATR_N = 9, 21, 14, 14
CLOSE_BEFORE_MIN = 5      # chiude tutto 5 minuti prima della chiusura

ONE_SHOT = os.getenv("ONE_SHOT") == "1"  # 1 = una sessione e poi esce (GitHub Actions)
NTFY_TOPIC = os.getenv("NTFY_TOPIC")  # notifiche push sull'iPhone (app ntfy)

KEY, SECRET = os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"]
trading = TradingClient(KEY, SECRET, paper=(MODE != "live"))
data = StockHistoricalDataClient(KEY, SECRET)


def log(msg, push=False):
    print(f"[{datetime.now():%H:%M:%S}] [{MODE.upper()}] {msg}", flush=True)
    if push and NTFY_TOPIC:
        try:
            req = urllib.request.Request(f"https://ntfy.sh/{NTFY_TOPIC}",
                                         data=f"[{MODE.upper()}] {msg}".encode(),
                                         headers={"Title": "Day Trader"})
            urllib.request.urlopen(req, timeout=10)
        except Exception:
            pass


def indicators(df):
    c = df["close"]
    df["ema_f"] = c.ewm(span=FAST, adjust=False).mean()
    df["ema_s"] = c.ewm(span=SLOW, adjust=False).mean()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / RSI_N, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / RSI_N, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + up / dn.replace(0, 1e-9))
    tr = pd.concat([df.high - df.low,
                    (df.high - c.shift()).abs(),
                    (df.low - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_N, adjust=False).mean()
    return df


def get_bars(sym):
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Minute,
                           start=datetime.now(timezone.utc) - timedelta(hours=5),
                           feed=DataFeed.IEX)
    df = data.get_stock_bars(req).df
    if df.empty:
        return None
    return indicators(df.droplevel(0))


def signal(df):
    """True se c'è un incrocio rialzista confermato da RSI."""
    if df is None or len(df) < SLOW + 5:
        return False
    a, b = df.iloc[-2], df.iloc[-1]   # barra precedente e ultima chiusa
    cross = a.ema_f <= a.ema_s and b.ema_f > b.ema_s
    return bool(cross and 50 < b.rsi < 70)


def buy(sym, df, equity):
    price, atr = df.iloc[-1].close, df.iloc[-1].atr
    risk_per_share = atr * ATR_STOP_MULT
    if risk_per_share <= 0:
        return
    qty = int(min(equity * RISK_PER_TRADE / risk_per_share,
                  equity * MAX_POSITION_PCT / price))
    if qty < 1:
        return
    order = MarketOrderRequest(
        symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
        order_class=OrderClass.BRACKET,
        take_profit=TakeProfitRequest(limit_price=round(price + risk_per_share * REWARD_RISK, 2)),
        stop_loss=StopLossRequest(stop_price=round(price - risk_per_share, 2)))
    trading.submit_order(order)
    log(f"BUY {qty} {sym} @~{price:.2f} | SL {price - risk_per_share:.2f} "
        f"| TP {price + risk_per_share * REWARD_RISK:.2f}", push=True)


def flatten(reason):
    trading.close_all_positions(cancel_orders=True)
    log(f"Chiuse tutte le posizioni ({reason})", push=True)


def main():
    if MODE == "live":
        if sys.stdin.isatty():
            if input("MODALITÀ REALE: si useranno soldi veri. Scrivi 'CONFERMO': ") != "CONFERMO":
                sys.exit("Annullato.")
        elif os.getenv("CONFIRM_LIVE") != "YES":
            sys.exit("Live senza terminale: imposta CONFIRM_LIVE=YES")
    log("Bot avviato", push=True)
    halted_day, last_err_push = None, 0

    while True:
        try:
            clock = trading.get_clock()
            if not clock.is_open:
                if ONE_SHOT:
                    log("Mercato chiuso, esco")
                    sys.exit(0)
                time.sleep(60)
                continue
            today = clock.timestamp.date()
            if halted_day == today:
                time.sleep(300)
                continue

            acct = trading.get_account()
            equity, start_eq = float(acct.equity), float(acct.last_equity)

            if equity < start_eq * (1 - MAX_DAILY_LOSS):
                flatten("limite perdita giornaliera")
                halted_day = today
                if ONE_SHOT:
                    sys.exit(0)
                continue

            if (clock.next_close - clock.timestamp).total_seconds() < CLOSE_BEFORE_MIN * 60:
                flatten("fine giornata")
                halted_day = today
                if ONE_SHOT:
                    sys.exit(0)
                continue

            held = {p.symbol for p in trading.get_all_positions()}
            pending = {o.symbol for o in trading.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN))}
            for sym in SYMBOLS:
                if sym in held or sym in pending:
                    continue
                df = get_bars(sym)
                if signal(df):
                    buy(sym, df, equity)
        except Exception as e:
            log(f"Errore: {e}")
            if time.time() - last_err_push > 1800:  # max 1 avviso ogni 30 min
                log(f"Errore: {e}", push=True)
                last_err_push = time.time()
        time.sleep(60)


if __name__ == "__main__":
    main()
