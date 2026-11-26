"""Bandingkan beberapa strategi di beberapa koin & timeframe, dengan pemisahan data latih/uji.

Cara kerja (anti-overfitting):
  1. Data tiap koin dibagi: 70% awal = DATA LATIH, 30% akhir = DATA UJI.
  2. Untuk tiap strategi, beberapa kombinasi parameter dicoba di DATA LATIH,
     lalu dipilih yang Sharpe-nya terbaik.
  3. Parameter terpilih itu dijalankan di DATA UJI (data yang "belum pernah dilihat").
     Hasil DATA UJI inilah yang jujur untuk dinilai.

Semua strategi memakai 100% modal (masuk penuh atau kas penuh) agar adil dibanding buy & hold.
Sinyal dihitung saat candle close, dieksekusi di harga open candle berikutnya.

Contoh:
    python compare.py                                  # default: Indodax, 4 koin, 4h & 1d
    python compare.py --symbols BTC/IDR ETH/IDR --timeframes 1d
    python compare.py --fee 0.003 --refresh            # ubah fee, unduh ulang data
Hasil juga disimpan ke results.csv
"""
import argparse
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

from backtest import fetch_history

DATA_DIR = Path("data")
TRAIN_FRAC = 0.7


# ============================================================
# Indikator
# ============================================================
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def hold_from_signals(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Ubah sinyal masuk/keluar menjadi posisi 0/1 (pegang sampai ada sinyal keluar)."""
    pos, out = 0, np.zeros(len(entry))
    e, x = entry.to_numpy(), exit_.to_numpy()
    for i in range(len(e)):
        if pos == 0 and e[i]:
            pos = 1
        elif pos == 1 and x[i]:
            pos = 0
        out[i] = pos
    return pd.Series(out, index=entry.index)


# ============================================================
# Strategi satu koin -> mengembalikan posisi target (0 atau 1) per candle
# ============================================================
def strat_ema_cross(df, fast, slow, trend=200):
    c = df["close"]
    f, s, t = ema(c, fast), ema(c, slow), ema(c, trend)
    return hold_from_signals((f > s) & (c > t), f < s)


def strat_trend_filter(df, n):
    c = df["close"]
    return (c > ema(c, n)).astype(float)


def strat_donchian(df, entry_n, exit_n):
    hi = df["high"].rolling(entry_n).max().shift(1)
    lo = df["low"].rolling(exit_n).min().shift(1)
    return hold_from_signals(df["close"] > hi, df["close"] < lo)


def strat_rsi_dip(df, rsi_entry, trend=200, rsi_exit=55):
    c = df["close"]
    r, t = rsi(c), ema(c, trend)
    return hold_from_signals((r < rsi_entry) & (c > t), (r > rsi_exit) | (c < t * 0.97))


STRATEGIES = {
    "EMA crossover": (strat_ema_cross, [dict(fast=10, slow=30), dict(fast=20, slow=50), dict(fast=50, slow=100)]),
    "Filter tren": (strat_trend_filter, [dict(n=50), dict(n=100), dict(n=200)]),
    "Donchian breakout": (strat_donchian, [dict(entry_n=20, exit_n=10), dict(entry_n=55, exit_n=20), dict(entry_n=100, exit_n=50)]),
    "RSI beli saat koreksi": (strat_rsi_dip, [dict(rsi_entry=25), dict(rsi_entry=30), dict(rsi_entry=35)]),
}


# ============================================================
# Rotasi momentum antar koin -> bobot per koin
# ============================================================
def strat_momentum_rotation(closes: pd.DataFrame, lookback, top_n, rebalance):
    mom = (closes / closes.shift(lookback) - 1).to_numpy()
    w = np.zeros(mom.shape)
    current = np.zeros(mom.shape[1])
    for i in range(len(mom)):
        if i % rebalance == 0 and not np.isnan(mom[i]).all():
            m = np.where(np.isnan(mom[i]), -np.inf, mom[i])
            order = np.argsort(-m)[:top_n]
            current = np.zeros(mom.shape[1])
            for j in order:
                if m[j] > 0:                                # hanya koin yang momentumnya positif
                    current[j] = 1.0 / top_n                # sisa porsi = kas
        w[i] = current
    return pd.DataFrame(w, index=closes.index, columns=closes.columns)


# ============================================================
# Mesin backtest (vektor) & metrik
# ============================================================
def run_weights(opens: pd.DataFrame, weights: pd.DataFrame, fee: float) -> pd.Series:
    """Bobot diputuskan saat close candle t -> berlaku mulai open t+1."""
    held = weights.shift(1).fillna(0)                      # posisi yang dipegang selama candle t
    r = opens.shift(-1) / opens - 1                        # return open(t) -> open(t+1)
    turnover = held.diff().abs().sum(axis=1)
    port = (held * r.fillna(0)).sum(axis=1) - turnover * fee
    return port.iloc[:-1]


def metrics(rets: pd.Series, periods_per_year: float, trades: int | None = None) -> dict:
    eq = (1 + rets).cumprod()
    years = len(rets) / periods_per_year
    total = eq.iloc[-1] - 1
    sd = rets.std()
    return {
        "return_%": round(total * 100, 1),
        "per_tahun_%": round(((1 + total) ** (1 / years) - 1) * 100, 1) if years > 0 and total > -1 else np.nan,
        "max_dd_%": round((eq / eq.cummax() - 1).min() * 100, 1),
        "sharpe": round(rets.mean() / sd * np.sqrt(periods_per_year), 2) if sd > 0 else 0.0,
        "trade": trades,
    }


def count_trades(pos: pd.Series) -> int:
    return int((pos.diff() > 0).sum())


# ============================================================
# Data
# ============================================================
def load(exchange, symbol, tf, days, refresh):
    DATA_DIR.mkdir(exist_ok=True)
    f = DATA_DIR / f"{exchange}_{symbol.replace('/', '-')}_{tf}.csv"
    if f.exists() and not refresh:
        return pd.read_csv(f, parse_dates=["ts"], index_col="ts")
    print(f"Mengunduh {symbol} {tf} dari {exchange}...")
    df = fetch_history(symbol, tf, days, exchange)
    df.to_csv(f)
    return df


# ============================================================
# Main
# ============================================================
def evaluate_single(df, fee, ppy):
    split = int(len(df) * TRAIN_FRAC)
    rows = []
    test_open = df[["open"]].iloc[split:]
    bh = run_weights(test_open, pd.DataFrame(1.0, index=test_open.index, columns=["open"]), fee)
    rows.append(("Buy & hold", "-", np.nan, metrics(bh, ppy, 1)))

    for name, (fn, grid) in STRATEGIES.items():
        best, best_sharpe = None, -np.inf
        for params in grid:
            pos = fn(df, **params)                         # indikator dihitung di seluruh data,
            train_r = run_weights(df[["open"]].iloc[:split],  # tapi tiap titik hanya memakai data masa lalu
                                  pos.iloc[:split].to_frame("open"), fee)
            s = metrics(train_r, ppy)["sharpe"]
            if s > best_sharpe:
                best, best_sharpe = params, s
        pos = fn(df, **best).iloc[split:]
        test_r = run_weights(test_open, pos.to_frame("open"), fee)
        label = ", ".join(f"{k}={v}" for k, v in best.items())
        rows.append((name, label, best_sharpe, metrics(test_r, ppy, count_trades(pos))))
    return rows, df.index[split]


def evaluate_rotation(data: dict, fee, ppy, candles_per_day):
    closes = pd.DataFrame({s: d["close"] for s, d in data.items()}).dropna()
    opens = pd.DataFrame({s: d["open"] for s, d in data.items()}).reindex(closes.index)
    split = int(len(closes) * TRAIN_FRAC)
    reb = max(1, int(7 * candles_per_day))                 # rebalance mingguan
    grid = [dict(lookback=int(d * candles_per_day), top_n=n) for d in (14, 30, 60) for n in (1, 2)]

    best, best_sharpe = None, -np.inf
    for p in grid:
        w = strat_momentum_rotation(closes.iloc[:split], rebalance=reb, **p)
        s = metrics(run_weights(opens.iloc[:split], w, fee), ppy)["sharpe"]
        if s > best_sharpe:
            best, best_sharpe = p, s
    w = strat_momentum_rotation(closes, rebalance=reb, **best).iloc[split:]
    test_r = run_weights(opens.iloc[split:], w, fee)
    trades = int((w.diff().clip(lower=0).sum(axis=1) > 0).sum())
    days = best["lookback"] / candles_per_day
    label = f"lookback={days:.0f} hari, top_n={best['top_n']}"

    eq_w = pd.DataFrame(1.0 / closes.shape[1], index=closes.index, columns=closes.columns).iloc[split:]
    bh = run_weights(opens.iloc[split:], eq_w, fee)
    return [
        ("Buy & hold (rata semua koin)", "-", np.nan, metrics(bh, ppy, 1)),
        ("Rotasi momentum", label, best_sharpe, metrics(test_r, ppy, trades)),
    ], closes.index[split]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exchange", default="indodax")
    p.add_argument("--symbols", nargs="+", default=["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"])
    p.add_argument("--timeframes", nargs="+", default=["4h", "1d"])
    p.add_argument("--fee", type=float, default=0.003, help="fee per transaksi (0.003 = 0,3%%)")
    p.add_argument("--refresh", action="store_true", help="unduh ulang data")
    a = p.parse_args()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    days_for = {"1h": 730, "4h": 1095, "1d": 2000}
    all_rows = []

    for tf in a.timeframes:
        tf_sec = ccxt.Exchange.parse_timeframe(tf)
        ppy = 365 * 86400 / tf_sec
        cpd = 86400 / tf_sec
        data = {}
        for sym in a.symbols:
            try:
                df = load(a.exchange, sym, tf, days_for.get(tf, 1095), a.refresh)
                if len(df) < 600:
                    print(f"  {sym} {tf}: data terlalu sedikit ({len(df)} candle), dilewati")
                    continue
                data[sym] = df
            except Exception as e:
                print(f"  {sym} {tf}: gagal ({e.__class__.__name__}), dilewati")

        for sym, df in data.items():
            rows, split_ts = evaluate_single(df, a.fee, ppy)
            for name, params, tr_sharpe, m in rows:
                all_rows.append(dict(timeframe=tf, koin=sym, strategi=name, parameter=params,
                                     sharpe_latih=tr_sharpe, uji_mulai=f"{split_ts:%Y-%m-%d}", **m))
        if len(data) >= 2:
            rows, split_ts = evaluate_rotation(data, a.fee, ppy, cpd)
            for name, params, tr_sharpe, m in rows:
                all_rows.append(dict(timeframe=tf, koin="semua", strategi=name, parameter=params,
                                     sharpe_latih=tr_sharpe, uji_mulai=f"{split_ts:%Y-%m-%d}", **m))

    res = pd.DataFrame(all_rows)
    res.to_csv("results.csv", index=False)

    print("\n=== HASIL DI DATA UJI (30% data terakhir) ===")
    for (tf, sym), g in res.groupby(["timeframe", "koin"], sort=False):
        print(f"\n[{tf}] {sym}  — uji mulai {g['uji_mulai'].iloc[0]}")
        print(g[["strategi", "parameter", "return_%", "per_tahun_%", "max_dd_%", "sharpe", "trade"]]
              .to_string(index=False))

    print("\n=== RINGKASAN: rata-rata Sharpe di data uji per strategi ===")
    single = res[res["koin"] != "semua"]
    bh = single[single.strategi == "Buy & hold"][["timeframe", "koin", "sharpe"]].rename(columns={"sharpe": "bh"})
    single = single.merge(bh, on=["timeframe", "koin"])
    single["menang"] = single["sharpe"] > single["bh"]
    summary = single.groupby(["timeframe", "strategi"], sort=False).agg(
        sharpe_rata=("sharpe", "mean"), return_rata=("return_%", "mean"),
        max_dd_rata=("max_dd_%", "mean"), sharpe_lebih_baik_dari_BH=("menang", "sum"), jumlah_koin=("koin", "count"),
    ).round(2)
    print(summary.to_string())
    print("(sharpe_lebih_baik_dari_BH = di berapa koin strategi ini mengalahkan buy & hold secara Sharpe)")
    print("\nHasil lengkap disimpan di results.csv")


if __name__ == "__main__":
    main()
