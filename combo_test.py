"""Uji kombinasi EMA 20/50 + TSMOM dengan simulasi portofolio rupiah, transaksi demi transaksi.

Cara kerja simulasi (mendekati kondisi nyata):
  - Modal awal Rp10 juta, dibagi rata ke 4 koin (masing-masing "jatah" 25%).
  - Sinyal dihitung saat candle harian close, order dieksekusi di harga open hari berikutnya.
  - Fee 0,3% dari nilai setiap transaksi.
  - Penyesuaian kecil (< 10% dari jatah koin) diabaikan supaya tidak boros fee.

Strategi yang dibandingkan:
  1. Buy & hold
  2. EMA 20/50
  3. TSMOM ensemble
  4. EMA + TSMOM (50:50)
  5. EMA + TSMOM + vol target 40%

Output:
  - Ringkasan modal awal -> akhir untuk periode latih, uji, dan seluruh periode
  - Nilai portofolio per kuartal & return per tahun
  - Log transaksi lengkap per strategi: transaksi_<strategi>.csv
  - Nilai portofolio harian: nilai_harian.csv
  - Grafik (jika matplotlib terpasang): grafik_modal.png

Jalankan:
    python combo_test.py
    python combo_test.py --tampil "EMA + TSMOM"      # tampilkan log transaksi strategi ini di layar
"""
import argparse
import re

import numpy as np
import pandas as pd

from compare import TRAIN_FRAC, load
from papers_lab import ema_cross, tsmom_ensemble, vol_target

MODAL = 10_000_000


def weekly(series):
    """Sinyal hanya diperbarui sekali seminggu (Senin), lalu dipegang sampai Senin berikutnya."""
    return series.where(series.index.day_of_week == 0).ffill().fillna(0)


def strategies(target_vol):
    combo = lambda df: 0.5 * ema_cross(df) + 0.5 * tsmom_ensemble(df)
    return {
        "Buy & hold": lambda df: pd.Series(1.0, index=df.index),
        "EMA 20/50": ema_cross,
        "TSMOM": tsmom_ensemble,
        "TSMOM mingguan": lambda df: weekly(tsmom_ensemble(df)),
        "EMA + TSMOM": combo,
        "EMA + TSMOM mingguan": lambda df: 0.5 * ema_cross(df) + 0.5 * weekly(tsmom_ensemble(df)),
        "EMA + TSMOM + vol target": lambda df: vol_target(df, combo(df), target_vol),
        "EMA + TSMOM mingguan + vol": lambda df: weekly(vol_target(df, 0.5 * ema_cross(df) + 0.5 * tsmom_ensemble(df), target_vol)),
    }


def simulate(opens, closes, expo, fee, start, end, step=0.125, modal=MODAL):
    """Simulasi hari demi hari. expo[t] diketahui saat close t -> dieksekusi di open t+1.

    Posisi hanya diubah saat SINYAL berubah (dibulatkan ke kelipatan 12,5% jatah koin),
    bukan karena harga naik-turun -> jumlah transaksi & fee realistis.
    """
    coins = list(closes.columns)
    slot = 1.0 / len(coins)
    cash, units = modal, {c: 0.0 for c in coins}
    level = {c: 0.0 for c in coins}                  # level sinyal yang sedang dipegang
    trades, equity = [], []
    idx = closes.index[start:end]

    for k, ts in enumerate(idx):
        i = start + k
        if k > 0:                                    # eksekusi di open, berdasarkan sinyal kemarin
            px_open = opens.iloc[i]
            value_open = cash + sum(units[c] * px_open[c] for c in coins)
            for c in coins:
                target_frac = float(np.clip(np.round(expo[c].iloc[i - 1] / step) * step, 0, 1))
                if target_frac == level[c]:
                    continue                         # sinyal tidak berubah -> tidak ada transaksi
                cur_val = units[c] * px_open[c]
                tgt_val = value_open * slot * target_frac
                diff = tgt_val - cur_val
                entering, exiting = level[c] == 0, target_frac == 0
                level[c] = target_frac
                if diff > 0:
                    diff = min(diff, cash / (1 + fee))
                    if diff < 1:
                        continue
                    units[c] += diff / px_open[c]
                    cash -= diff * (1 + fee)
                    aksi = "BELI" if entering else "TAMBAH"
                else:
                    sell = -diff if not exiting else cur_val
                    units[c] -= sell / px_open[c]
                    if exiting:
                        units[c] = 0.0
                    cash += sell * (1 - fee)
                    aksi = "JUAL" if exiting else "KURANGI"
                val_after = cash + sum(units[x] * px_open[x] for x in coins)
                trades.append({
                    "tanggal": ts.strftime("%Y-%m-%d"), "koin": c, "aksi": aksi,
                    "harga": round(px_open[c]), "jumlah_koin": round(abs(diff) / px_open[c], 6),
                    "nilai_transaksi": round(abs(diff)), "fee": round(abs(diff) * fee),
                    "porsi_koin_%": round(units[c] * px_open[c] / val_after * 100, 1),
                    "kas": round(cash), "nilai_portofolio": round(val_after),
                })
        px_close = closes.iloc[i]
        equity.append(cash + sum(units[c] * px_close[c] for c in coins))
    return pd.Series(equity, index=idx), pd.DataFrame(trades)


def stats(eq):
    r = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365
    total = eq.iloc[-1] / eq.iloc[0] - 1
    return {
        "modal_awal": eq.iloc[0], "modal_akhir": eq.iloc[-1],
        "return_%": total * 100,
        "per_tahun_%": ((1 + total) ** (1 / years) - 1) * 100 if years > 0 else np.nan,
        "max_dd_%": (eq / eq.cummax() - 1).min() * 100,
        "sharpe": r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0,
    }


def rp(x):
    return f"Rp{x / 1e6:.2f} jt".replace(".", ",")


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="indodax")
    ap.add_argument("--symbols", nargs="+", default=["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"])
    ap.add_argument("--fee", type=float, default=0.003)
    ap.add_argument("--target-vol", type=float, default=0.40)
    ap.add_argument("--tampil", default="EMA + TSMOM mingguan", help="strategi yang log transaksinya ditampilkan")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_rows", 500)

    data = {s: load(a.exchange, s, "1d", 2000, False) for s in a.symbols}
    closes = pd.DataFrame({s: d["close"] for s, d in data.items()}).dropna()
    idx = closes.index
    opens = pd.DataFrame({s: d["open"] for s, d in data.items()}).reindex(idx)
    n, split = len(idx), int(len(idx) * TRAIN_FRAC)
    strats = strategies(a.target_vol)

    periods = {
        f"LATIH ({idx[0]:%b %Y} - {idx[split - 1]:%b %Y})": (0, split),
        f"UJI ({idx[split]:%b %Y} - {idx[-1]:%b %Y})": (split, n),
        f"SELURUH PERIODE ({idx[0]:%b %Y} - {idx[-1]:%b %Y})": (0, n),
    }

    full_eq, full_trades = {}, {}
    for pname, (s0, s1) in periods.items():
        rows = []
        for name, fn in strats.items():
            expo = {c: fn(data[c]).reindex(idx).fillna(0) for c in closes.columns}
            eq, tr = simulate(opens, closes, expo, a.fee, s0, s1)
            st = stats(eq)
            rows.append({"strategi": name, "modal_awal": rp(st["modal_awal"]), "modal_akhir": rp(st["modal_akhir"]),
                         "return_%": round(st["return_%"], 1), "per_tahun_%": round(st["per_tahun_%"], 1),
                         "max_dd_%": round(st["max_dd_%"], 1), "sharpe": round(st["sharpe"], 2),
                         "transaksi": len(tr), "total_fee": rp(tr["fee"].sum()) if len(tr) else rp(0)})
            if s0 == 0 and s1 == n:
                full_eq[name], full_trades[name] = eq, tr
        print(f"\n=== {pname} — modal awal Rp10 juta ===")
        print(pd.DataFrame(rows).to_string(index=False))

    eq_df = pd.DataFrame(full_eq)
    eq_df.round(0).to_csv("nilai_harian.csv")

    print("\n=== PERKEMBANGAN NILAI PORTOFOLIO (akhir tiap kuartal, mulai Rp10 juta) ===")
    q = eq_df.resample("QE").last()
    q.index = [f"{d.year}-Q{(d.month - 1) // 3 + 1}" for d in q.index]
    print((q / 1e6).round(2).map(lambda v: f"{v:.2f}".replace(".", ",") + " jt").to_string())

    print("\n=== RETURN PER TAHUN (%) ===")
    yearly = eq_df.resample("YE").last()
    first = eq_df.iloc[[0]]
    yr = pd.concat([first, yearly]).pct_change().dropna() * 100
    yr.index = [str(d.year) for d in yearly.index]
    print(yr.round(1).to_string())

    for name, tr in full_trades.items():
        tr.to_csv(f"transaksi_{slug(name)}.csv", index=False)

    show = a.tampil if a.tampil in full_trades else "EMA + TSMOM mingguan"
    tr = full_trades[show]
    print(f"\n=== LOG TRANSAKSI: {show} (seluruh periode, {len(tr)} transaksi"
          f"{'; ditampilkan 40 terakhir, lengkapnya di CSV' if len(tr) > 40 else ''}) ===")
    if len(tr):
        view = tr.tail(40).copy()
        for col in ["harga", "nilai_transaksi", "fee", "kas", "nilai_portofolio"]:
            view[col] = view[col].map(lambda v: f"{v:,.0f}".replace(",", "."))
        print(view.to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for name in eq_df.columns:
            ax.plot(eq_df.index, eq_df[name] / 1e6, label=name, lw=2.2 if name == show else 1.2)
        ax.axvline(idx[split], color="grey", ls="--", lw=1)
        ax.text(idx[split], ax.get_ylim()[1] * 0.95, "  mulai periode uji", color="grey")
        ax.set_ylabel("Nilai portofolio (Rp juta)")
        ax.set_title("Perkembangan modal Rp10 juta — 4 koin Indodax, fee 0,3%")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig("grafik_modal.png", dpi=130)
        print("\nGrafik disimpan: grafik_modal.png")
    except ImportError:
        print("\n(Grafik dilewati: jalankan 'venv/bin/pip install matplotlib' untuk membuat grafik_modal.png)")

    print("Log transaksi semua strategi: transaksi_<nama_strategi>.csv | Nilai harian: nilai_harian.csv")


if __name__ == "__main__":
    main()
