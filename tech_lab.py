"""Uji 6 strategi teknikal (terinspirasi repo je-suis-tm/quant-trading) vs EMA 20/50.

Perbedaan penting dengan repo aslinya: di sini fee 0,3% DIHITUNG dan data dibagi latih/uji.
Semua parameter memakai nilai standar/umum (TIDAK dioptimasi), timeframe harian (1d).

Strategi:
  1. MACD 12/26/9        : pegang saat garis MACD > garis sinyal
  2. Parabolic SAR       : pegang saat harga > SAR (step 0,02, maks 0,2)
  3. Heikin-Ashi         : beli setelah 2 candle HA hijau berturut, jual setelah 2 candle HA merah
  4. Awesome Oscillator  : pegang saat AO (SMA5 - SMA34 harga tengah) > 0
  5. Bollinger Bands     : beli saat harga < pita bawah (20, 2σ), jual saat harga > garis tengah
  6. RSI 14              : beli saat RSI < 30, jual saat RSI > 70
Strategi tren (1–4) juga diuji dengan filter EMA 200; strategi mean reversion (5–6) juga diuji
dengan syarat "hanya beli saat tren besar naik" (harga > EMA 200).

Jalankan (memakai data di folder data/):
    python tech_lab.py
Detail: tech_lab.csv, tech_lab_portofolio.csv
"""
import argparse

import numpy as np
import pandas as pd

from combo_test import rp, simulate, stats
from compare import TRAIN_FRAC, load
from papers_lab import ema_cross, hold, seg


# ============================================================
# Indikator & strategi
# ============================================================
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def above_trend(df):
    return df["close"] > ema(df["close"], 200)


def macd(df, trend=False):
    c = df["close"]
    line = ema(c, 12) - ema(c, 26)
    sig = ema(line, 9)
    if not trend:
        return (line > sig).astype(float)
    return hold((line > sig) & above_trend(df), line < sig)


def psar_series(df, step=0.02, max_af=0.2):
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(h)
    sar, up = np.zeros(n), np.zeros(n, dtype=bool)
    bull, af, ep, s = True, step, h[0], l[0]
    for i in range(n):
        if i > 0:
            s = s + af * (ep - s)
            if bull:
                s = min(s, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
                if l[i] < s:                       # balik arah ke turun
                    bull, s, ep, af = False, ep, l[i], step
                elif h[i] > ep:
                    ep, af = h[i], min(af + step, max_af)
            else:
                s = max(s, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
                if h[i] > s:                       # balik arah ke naik
                    bull, s, ep, af = True, ep, h[i], step
                elif l[i] < ep:
                    ep, af = l[i], min(af + step, max_af)
        sar[i], up[i] = s, bull
    return pd.Series(sar, index=df.index), pd.Series(up, index=df.index)


def parabolic_sar(df, trend=False):
    _, up = psar_series(df)
    if not trend:
        return up.astype(float)
    return hold(up & above_trend(df), ~up)


def heikin_ashi(df, trend=False):
    ha_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    ha_open = np.zeros(len(df))
    ha_open[0] = (df["open"].iloc[0] + df["close"].iloc[0]) / 2
    hc = ha_close.to_numpy()
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + hc[i - 1]) / 2
    green = pd.Series(hc > ha_open, index=df.index)
    two_green = green & green.shift(1, fill_value=False)
    two_red = ~green & ~green.shift(1, fill_value=True)
    entry = two_green & above_trend(df) if trend else two_green
    return hold(entry, two_red)


def awesome_osc(df, trend=False):
    mid = (df["high"] + df["low"]) / 2
    ao = mid.rolling(5).mean() - mid.rolling(34).mean()
    if not trend:
        return (ao > 0).astype(float)
    return hold((ao > 0) & above_trend(df), ao < 0)


def bollinger(df, trend=False):
    c = df["close"]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    entry = c < mid - 2 * sd
    if trend:
        entry = entry & above_trend(df)
    return hold(entry, c > mid)


def rsi_strategy(df, trend=False):
    c = df["close"]
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    r = 100 - 100 / (1 + up / dn)
    entry = r < 30
    if trend:
        entry = entry & above_trend(df)
    return hold(entry, r > 70)


STRATS = {
    "Buy & hold": lambda df: pd.Series(1.0, index=df.index),
    "EMA 20/50 (bot sekarang)": ema_cross,
    "MACD 12/26/9": macd,
    "MACD + tren 200": lambda df: macd(df, True),
    "Parabolic SAR": parabolic_sar,
    "Parabolic SAR + tren 200": lambda df: parabolic_sar(df, True),
    "Heikin-Ashi": heikin_ashi,
    "Heikin-Ashi + tren 200": lambda df: heikin_ashi(df, True),
    "Awesome Oscillator": awesome_osc,
    "Awesome Osc + tren 200": lambda df: awesome_osc(df, True),
    "Bollinger (mean rev.)": bollinger,
    "Bollinger + tren 200": lambda df: bollinger(df, True),
    "RSI 30/70": rsi_strategy,
    "RSI + tren 200": lambda df: rsi_strategy(df, True),
}
REF = "EMA 20/50 (bot sekarang)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="indodax")
    ap.add_argument("--symbols", nargs="+", default=["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"])
    ap.add_argument("--fee", type=float, default=0.003)
    a = ap.parse_args()
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 20)

    data = {s: load(a.exchange, s, "1d", 2000, False) for s in a.symbols}
    k = len(data)

    # ---------------- Bagian 1: per koin, latih vs uji ----------------
    rows = []
    for sym, df in data.items():
        split, n = int(len(df) * TRAIN_FRAC), len(df)
        ones = pd.Series(1.0, index=df.index)
        bh_te = seg(df, ones, split, n, a.fee)
        for name, fn in STRATS.items():
            w = pd.Series(fn(df), index=df.index).fillna(0)
            tr, te = seg(df, w, 0, split, a.fee), seg(df, w, split, n, a.fee)
            rows.append(dict(strategi=name, koin=sym, latih_sharpe=tr["sharpe"], latih_return=tr["return_%"],
                             uji_sharpe=te["sharpe"], uji_return=te["return_%"], uji_dd=te["max_dd_%"],
                             eksposur=te["eksposur_%"], bh_uji=bh_te["sharpe"]))
    res = pd.DataFrame(rows)
    res["latih_pos"] = res.latih_sharpe > 0
    res["menang_bh"] = res.uji_sharpe > res.bh_uji
    s = res.groupby("strategi", sort=False).agg(
        latih_sharpe=("latih_sharpe", "mean"), uji_sharpe=("uji_sharpe", "mean"),
        uji_return=("uji_return", "mean"), uji_dd=("uji_dd", "mean"), eksposur=("eksposur", "mean"),
        latih_positif=("latih_pos", "sum"), menang_bh=("menang_bh", "sum"),
    ).round(2)
    need = int(np.ceil(k * 0.75))
    s["LOLOS"] = np.where((s.latih_positif >= need) & (s.menang_bh >= need) & (s.latih_sharpe > 0) & (s.uji_sharpe > 0),
                          "YA", "tidak")
    ref = s.loc[REF]
    s["vs_EMA"] = np.where((s.latih_sharpe > ref.latih_sharpe) & (s.uji_sharpe > ref.uji_sharpe), "LEBIH BAIK", "-")
    s.loc[["Buy & hold", REF], ["LOLOS", "vs_EMA"]] = "-"
    first = next(iter(data.values()))
    sp = int(len(first) * TRAIN_FRAC)
    print(f"\n=== BAGIAN 1: RATA-RATA {k} KOIN (BTC latih {first.index[0]:%Y-%m}..{first.index[sp]:%Y-%m}, "
          f"uji {first.index[sp]:%Y-%m}..{first.index[-1]:%Y-%m}) ===")
    print(s.to_string())

    # ---------------- Bagian 2: simulasi portofolio rupiah ----------------
    closes = pd.DataFrame({sy: d["close"] for sy, d in data.items()}).dropna()
    idx = closes.index
    opens = pd.DataFrame({sy: d["open"] for sy, d in data.items()}).reindex(idx)
    n, split = len(idx), int(len(idx) * TRAIN_FRAC)
    prow = []
    for name, fn in STRATS.items():
        expo = {c: pd.Series(fn(data[c]), index=data[c].index).reindex(idx).fillna(0) for c in closes.columns}
        eq_all, tr_all = simulate(opens, closes, expo, a.fee, 0, n)
        eq_te, tr_te = simulate(opens, closes, expo, a.fee, split, n)
        sa, se = stats(eq_all), stats(eq_te)
        prow.append({"strategi": name,
                     "5thn_modal_akhir": rp(sa["modal_akhir"]), "5thn_per_tahun_%": round(sa["per_tahun_%"], 1),
                     "5thn_max_dd_%": round(sa["max_dd_%"], 1), "5thn_sharpe": round(sa["sharpe"], 2),
                     "transaksi": len(tr_all), "fee": rp(tr_all["fee"].sum()) if len(tr_all) else rp(0),
                     "uji_modal_akhir": rp(se["modal_akhir"]), "uji_max_dd_%": round(se["max_dd_%"], 1)})
    pres = pd.DataFrame(prow)
    print(f"\n=== BAGIAN 2: PORTOFOLIO {k} KOIN, MODAL Rp10 JUTA "
          f"(seluruh periode {idx[0]:%b %Y}–{idx[-1]:%b %Y}; uji {idx[split]:%b %Y}–{idx[-1]:%b %Y}) ===")
    print(pres.to_string(index=False))

    res.to_csv("tech_lab.csv", index=False)
    pres.to_csv("tech_lab_portofolio.csv", index=False)
    print("\nKeterangan: LOLOS = Sharpe latih positif di ≥3 koin, kalahkan buy & hold di ≥3 koin pada periode uji, "
          "dan rata-rata Sharpe positif di kedua periode.")
    print("vs_EMA = LEBIH BAIK jika Sharpe rata-rata lebih tinggi dari EMA 20/50 di periode latih DAN uji.")


if __name__ == "__main__":
    main()
