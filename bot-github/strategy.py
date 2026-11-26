"""Strategi: EMA crossover + filter tren.

Sinyal BELI : EMA cepat memotong ke atas EMA lambat, dan harga di atas EMA tren.
Sinyal JUAL : EMA cepat memotong ke bawah EMA lambat.
Stop-loss   : dihitung dari ATR (volatilitas), dikelola di bot/backtest.
"""
import pandas as pd


def add_indicators(df: pd.DataFrame, fast: int, slow: int, trend: int, atr_len: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=fast, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=slow, adjust=False).mean()
    df["ema_trend"] = df["close"].ewm(span=trend, adjust=False).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(atr_len).mean()

    above = df["ema_fast"] > df["ema_slow"]
    cross_up = above & ~above.shift(1, fill_value=False)
    cross_down = ~above & above.shift(1, fill_value=False)

    df["signal"] = 0
    df.loc[cross_up & (df["close"] > df["ema_trend"]), "signal"] = 1
    df.loc[cross_down, "signal"] = -1
    # Abaikan sinyal sebelum semua indikator "matang"
    df.loc[df.index[: max(slow, trend, atr_len)], "signal"] = 0
    return df


def ohlcv_to_df(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")
