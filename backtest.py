"""Backtest strategi dengan data historis Binance (data publik, tanpa API key).

Contoh:
    python backtest.py                         # BTC/USDT 1h, 2 tahun terakhir
    python backtest.py --symbol ETH/USDT --days 365
    python backtest.py --exchange okx          # ambil data dari exchange lain
    python backtest.py --csv data.csv          # pakai file CSV sendiri (ts,open,high,low,close,volume)
"""
import argparse
import time

import ccxt
import numpy as np
import pandas as pd

import config
from strategy import add_indicators, ohlcv_to_df


def fetch_history(symbol: str, timeframe: str, days: int, exchange: str = "binance") -> pd.DataFrame:
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})
    since = ex.milliseconds() - days * 24 * 60 * 60 * 1000
    rows = []

    if exchange == "indodax":
        # Indodax hanya mengirim data terbatas per permintaan -> ambil mundur per blok
        tf_s = ex.parse_timeframe(timeframe)
        to_s = ex.seconds()
        while to_s * 1000 > since:
            from_s = to_s - 500 * tf_s
            batch = ex.fetch_ohlcv(symbol, timeframe, since=from_s * 1000, limit=1000,
                                   params={"until": to_s})
            if not batch:
                break
            rows = batch + rows
            to_s = batch[0][0] // 1000 - 1
            print(f"  ...data sejak {pd.to_datetime(batch[0][0], unit='ms'):%Y-%m-%d}", end="\r")
            time.sleep(ex.rateLimit / 1000)
        print()
        df = ohlcv_to_df(rows)
        return df[~df.index.duplicated()].sort_index()

    while True:
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + 1
        if batch[-1][0] >= ex.milliseconds() - ex.parse_timeframe(timeframe) * 1000:
            break
        time.sleep(ex.rateLimit / 1000)
    return ohlcv_to_df(rows)


def run_backtest(df: pd.DataFrame, start_cash: float = 1000.0) -> dict:
    if len(df) < config.EMA_TREND * 2:
        print(f"PERINGATAN: hanya {len(df)} candle — terlalu sedikit untuk EMA {config.EMA_TREND}. "
              "Hasil tidak bisa dipercaya.")
    df = add_indicators(df, config.EMA_FAST, config.EMA_SLOW, config.EMA_TREND)
    cash, qty, stop, entry = start_cash, 0.0, 0.0, 0.0
    trades, equity = [], []

    # Sinyal dihitung dari candle i (sudah close), eksekusi di harga open candle i+1
    # -> menghindari look-ahead bias.
    for i in range(len(df) - 1):
        row, nxt = df.iloc[i], df.iloc[i + 1]

        if qty > 0 and nxt["low"] <= stop:                      # kena stop-loss di candle berikutnya
            px = min(stop, nxt["open"])
            cash += qty * px * (1 - config.FEE_RATE)
            trades.append(px / entry - 1)
            qty = 0.0
        elif qty > 0 and row["signal"] == -1:                    # sinyal jual
            px = nxt["open"]
            cash += qty * px * (1 - config.FEE_RATE)
            trades.append(px / entry - 1)
            qty = 0.0
        elif qty == 0 and row["signal"] == 1 and not np.isnan(row["atr"]):  # sinyal beli
            px = nxt["open"]
            spend = cash * config.POSITION_PCT
            qty = spend * (1 - config.FEE_RATE) / px
            cash -= spend
            entry, stop = px, px - config.ATR_STOP_MULT * row["atr"]

        equity.append(cash + qty * nxt["close"])

    eq = pd.Series(equity, index=df.index[1:])
    rets = eq.pct_change().dropna()
    periods_per_year = pd.Timedelta(days=365) / (df.index[1] - df.index[0])
    sharpe = rets.mean() / rets.std() * np.sqrt(periods_per_year) if rets.std() > 0 else 0
    max_dd = (eq / eq.cummax() - 1).min()
    wins = [t for t in trades if t > 0]

    return {
        "periode": f"{df.index[0]:%Y-%m-%d} s/d {df.index[-1]:%Y-%m-%d}",
        "modal_awal": start_cash,
        "modal_akhir": round(eq.iloc[-1], 2),
        "total_return_%": round((eq.iloc[-1] / start_cash - 1) * 100, 2),
        "buy_and_hold_%": round((df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100, 2),
        "jumlah_trade": len(trades),
        "win_rate_%": round(len(wins) / len(trades) * 100, 1) if trades else 0,
        "sharpe": round(sharpe, 2),
        "max_drawdown_%": round(max_dd * 100, 2),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default=config.SYMBOL)
    p.add_argument("--timeframe", default=config.TIMEFRAME)
    p.add_argument("--days", type=int, default=730)
    p.add_argument("--exchange", default="binance", help="binance, okx, kucoin, bybit, dll.")
    p.add_argument("--csv", help="file CSV OHLCV (opsional)")
    a = p.parse_args()

    if a.csv:
        data = pd.read_csv(a.csv, parse_dates=["ts"], index_col="ts")
    else:
        print(f"Mengunduh data {a.symbol} {a.timeframe} ({a.days} hari) dari {a.exchange}...")
        data = fetch_history(a.symbol, a.timeframe, a.days, a.exchange)

    for k, v in run_backtest(data).items():
        print(f"{k:>16}: {v}")
