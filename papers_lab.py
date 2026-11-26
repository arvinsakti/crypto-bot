"""Strategi dari jurnal ilmiah, diuji di data Indodax dengan cara latih/uji yang sama.

Strategi yang diterapkan (semua parameter TETAP dari paper, tidak dioptimasi):

  1. SMA ensemble          — Detzel, Liu, Strauss, Zhou & Zhu (2021), Financial Management
                             Pegang koin saat harga di atas SMA 5/10/20/50/100 hari.
                             Versi ensemble: porsi posisi = jumlah SMA yang "beli" / 5.
  2. TSMOM ensemble        — Liu & Tsyvinski (2021), Review of Financial Studies
                             Time-series momentum: pegang jika return 7/14/28/56 hari terakhir positif.
                             Porsi posisi = jumlah horizon positif / 4.
  3. Breakout ensemble     — Gerritsen, Bouri, Ramezanifar & Roubaud (2020), Finance Research Letters
                             Trading range breakout 20/50/100/150 hari (keluar di titik terendah n/2 hari).
  4. + Volatility target   — Grobys dkk. (2025), Financial Markets and Portfolio Management;
                             Moskowitz, Ooi & Pedersen (2012), Journal of Financial Economics
                             Ukuran posisi dikecilkan saat volatilitas tinggi (target 40%/tahun, tanpa leverage).

Pembanding: Buy & hold dan EMA 20/50 (strategi terbaik kita sebelumnya).

Jalankan setelah compare.py (memakai data di folder data/):
    python papers_lab.py
    python papers_lab.py --target-vol 0.5
"""
import argparse

import numpy as np
import pandas as pd

from compare import TRAIN_FRAC, ema, load, metrics, run_weights

PPY = 365
MODAL = 10_000_000


# ============================================================
# Strategi dari paper -> eksposur 0..1 per hari (dihitung dari data s/d hari itu)
# ============================================================
def hold(entry, exit_):
    e, x = entry.fillna(False).to_numpy(), exit_.fillna(False).to_numpy()
    out, pos = np.zeros(len(e)), 0
    for i in range(len(e)):
        if pos == 0 and e[i]:
            pos = 1
        elif pos == 1 and x[i]:
            pos = 0
        out[i] = pos
    return pd.Series(out, index=entry.index)


def sma_ensemble(df, lens=(5, 10, 20, 50, 100)):
    c = df["close"]
    return sum((c > c.rolling(n).mean()).astype(float) for n in lens) / len(lens)


def sma_single(df, n=20):
    c = df["close"]
    return (c > c.rolling(n).mean()).astype(float)


def tsmom_ensemble(df, lookbacks=(7, 14, 28, 56)):
    c = df["close"]
    return sum((c / c.shift(L) - 1 > 0).astype(float) for L in lookbacks) / len(lookbacks)


def breakout_ensemble(df, lens=(20, 50, 100, 150)):
    c = df["close"]
    parts = []
    for n in lens:
        hi = df["high"].rolling(n).max().shift(1)
        lo = df["low"].rolling(n // 2).min().shift(1)
        parts.append(hold(c > hi, c < lo))
    return sum(parts) / len(parts)


def ema_cross(df):
    c = df["close"]
    f, s, t = ema(c, 20), ema(c, 50), ema(c, 200)
    return hold((f > s) & (c > t), f < s)


def vol_target(df, expo, target):
    rv = df["close"].pct_change().rolling(30).std() * np.sqrt(PPY)
    scale = (target / rv).clip(upper=1.0).fillna(0)
    return expo * scale


def strategies(target):
    base = {
        "EMA 20/50 (pembanding)": ema_cross,
        "SMA 20 (Grobys dkk. 2020)": sma_single,
        "SMA ensemble (Detzel dkk.)": sma_ensemble,
        "TSMOM ensemble (Liu & Tsyvinski)": tsmom_ensemble,
        "Breakout ensemble (Gerritsen dkk.)": breakout_ensemble,
    }
    out = {}
    for name, fn in base.items():
        out[name] = fn
        if "pembanding" not in name:
            out[name.split(" (")[0] + " + vol target"] = (lambda f: (lambda df: vol_target(df, f(df), target)))(fn)
    return out


# ============================================================
# Evaluasi
# ============================================================
def seg(df, w, a, b, fee):
    o = df[["open"]].iloc[a:b]
    r = run_weights(o, w.iloc[a:b].to_frame("open"), fee)
    m = metrics(r, PPY)
    m["eksposur_%"] = round(w.iloc[a:b].mean() * 100, 0)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="indodax")
    ap.add_argument("--symbols", nargs="+", default=["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"])
    ap.add_argument("--fee", type=float, default=0.003)
    ap.add_argument("--target-vol", type=float, default=0.40, help="target volatilitas tahunan (0.40 = 40%%)")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    data = {s: load(a.exchange, s, "1d", 2000, False) for s in a.symbols}
    strats = strategies(a.target_vol)

    # ---------------- Per koin ----------------
    rows = []
    for sym, df in data.items():
        split, n = int(len(df) * TRAIN_FRAC), len(df)
        ones = pd.Series(1.0, index=df.index)
        bh_tr, bh_te = seg(df, ones, 0, split, a.fee), seg(df, ones, split, n, a.fee)
        for name, fn in {"Buy & hold": lambda d: pd.Series(1.0, index=d.index), **strats}.items():
            w = fn(df)
            tr, te = seg(df, w, 0, split, a.fee), seg(df, w, split, n, a.fee)
            rows.append(dict(strategi=name, koin=sym,
                             latih_return=tr["return_%"], latih_dd=tr["max_dd_%"], latih_sharpe=tr["sharpe"],
                             uji_return=te["return_%"], uji_dd=te["max_dd_%"], uji_sharpe=te["sharpe"],
                             uji_eksposur=te["eksposur_%"], bh_latih_sharpe=bh_tr["sharpe"], bh_uji_sharpe=bh_te["sharpe"]))
    res = pd.DataFrame(rows)
    ema_ref = res[res.strategi == "EMA 20/50 (pembanding)"][["koin", "latih_sharpe", "uji_sharpe"]]
    res = res.merge(ema_ref.rename(columns={"latih_sharpe": "ema_latih", "uji_sharpe": "ema_uji"}), on="koin")
    res["latih_positif"] = res.latih_sharpe > 0
    res["uji_menang_bh"] = res.uji_sharpe > res.bh_uji_sharpe
    res["uji_menang_ema"] = res.uji_sharpe > res.ema_uji

    s = res.groupby("strategi", sort=False).agg(
        latih_return=("latih_return", "mean"), latih_dd=("latih_dd", "mean"), latih_sharpe=("latih_sharpe", "mean"),
        uji_return=("uji_return", "mean"), uji_dd=("uji_dd", "mean"), uji_sharpe=("uji_sharpe", "mean"),
        eksposur=("uji_eksposur", "mean"),
        latih_positif=("latih_positif", "sum"), menang_bh=("uji_menang_bh", "sum"), menang_ema=("uji_menang_ema", "sum"),
    ).round(2)
    k = len(data)
    need = int(np.ceil(k * 0.75))
    s["LOLOS"] = np.where((s.latih_positif >= need) & (s.menang_bh >= need) & (s.latih_sharpe > 0) & (s.uji_sharpe > 0),
                          "YA", "tidak")
    s.loc["Buy & hold", "LOLOS"] = "-"
    ema_row = s.loc["EMA 20/50 (pembanding)"]
    s["lebih_baik_dari_EMA"] = np.where((s.latih_sharpe > ema_row.latih_sharpe) & (s.uji_sharpe > ema_row.uji_sharpe),
                                        "YA", "tidak")
    s.loc[["Buy & hold", "EMA 20/50 (pembanding)"], "lebih_baik_dari_EMA"] = "-"

    first = next(iter(data.values()))
    sp = int(len(first) * TRAIN_FRAC)
    print(f"\n=== BAGIAN 1: RATA-RATA {k} KOIN, TIMEFRAME 1d "
          f"(BTC: latih {first.index[0]:%Y-%m}..{first.index[sp]:%Y-%m}, uji {first.index[sp]:%Y-%m}..{first.index[-1]:%Y-%m}) ===")
    print(s.to_string())

    # ---------------- Portofolio ----------------
    closes = pd.DataFrame({sy: d["close"] for sy, d in data.items()}).dropna()
    idx = closes.index
    opens = pd.DataFrame({sy: d["open"] for sy, d in data.items()}).reindex(idx)
    split = int(len(idx) * TRAIN_FRAC)
    prow = []
    for name, fn in {"Buy & hold": lambda d: pd.Series(1.0, index=d.index), **strats}.items():
        w = pd.DataFrame({sy: fn(data[sy]).reindex(idx) for sy in closes.columns}).fillna(0) / k
        mt = metrics(run_weights(opens.iloc[:split], w.iloc[:split], a.fee), PPY)
        me = metrics(run_weights(opens.iloc[split:], w.iloc[split:], a.fee), PPY)
        prow.append({"portofolio": name,
                     "latih_return_%": mt["return_%"], "latih_dd_%": mt["max_dd_%"], "latih_sharpe": mt["sharpe"],
                     "Rp10jt_latih": f"Rp{MODAL * (1 + mt['return_%'] / 100) / 1e6:,.1f} jt",
                     "uji_return_%": me["return_%"], "uji_dd_%": me["max_dd_%"], "uji_sharpe": me["sharpe"],
                     "Rp10jt_uji": f"Rp{MODAL * (1 + me['return_%'] / 100) / 1e6:,.1f} jt"})
    pres = pd.DataFrame(prow)
    print(f"\n=== BAGIAN 2: PORTOFOLIO {k} KOIN, MODAL Rp10 JUTA DIBAGI RATA "
          f"(latih {idx[0]:%Y-%m}..{idx[split]:%Y-%m}, uji {idx[split]:%Y-%m}..{idx[-1]:%Y-%m}) ===")
    print(pres.to_string(index=False))

    res.to_csv("papers_lab.csv", index=False)
    pres.to_csv("papers_lab_portofolio.csv", index=False)
    print(f"\nKeterangan: eksposur = rata-rata porsi modal yang terpakai di periode uji (%). "
          f"latih_positif / menang_bh / menang_ema = jumlah koin (dari {k}).")
    print("LOLOS = kriteria sama seperti robustness.py. lebih_baik_dari_EMA = Sharpe rata-rata lebih tinggi "
          "dari EMA 20/50 di periode latih DAN uji.")
    print("Detail: papers_lab.csv dan papers_lab_portofolio.csv")


if __name__ == "__main__":
    main()
