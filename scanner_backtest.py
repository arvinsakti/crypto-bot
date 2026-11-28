"""Backtest SISTEM SCANNER: scan semua koin IDR tiap hari, masuk otomatis saat sinyal cocok, jual saat sinyal jual.

Alur harian (sinyal dari candle close kemarin, eksekusi di harga open hari ini):
  1. Saring koin layak: rata-rata transaksi 30 hari >= batas likuiditas, data >= 300 hari, bukan stablecoin.
  2. Sinyal per koin: EMA 20/50 + filter EMA 200 (50%) dan AO + tren 200 (50%) -> porsi 0 / 50% / 100% slot.
  3. Koin yang DIPEGANG: jual jika porsi jadi 0%, sesuaikan jika 50% <-> 100%.
  4. Slot kosong diisi kandidat baru (porsi > 0), urut likuiditas terbesar.
  5. Ulangi besok.

Likuiditas dihitung dari volume PADA SAAT ITU (bukan volume hari ini) -> tanpa look-ahead.
Catatan: koin yang sudah dihapus Indodax tidak ada datanya (survivorship bias) -> hasil sedikit terlalu bagus.

Jalankan:
    python scanner_backtest.py                       # 80 koin teratas, maks 8 posisi
    python scanner_backtest.py --koin 150 --slot 10  # scan lebih banyak koin / posisi
    python scanner_backtest.py --min-likuid 5e9      # hanya koin dengan transaksi >= Rp5 miliar/hari
Unduhan data pertama bisa 10-20 menit (disimpan di folder data/). Hasil: scanner_log.csv, scanner_nilai.csv
"""
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

from combo_test import simulate, stats
from compare import load
from papers_lab import ema_cross
from tech_lab import awesome_osc

STABLE = {"USDT", "USDC", "DAI", "BUSD", "TUSD", "FDUSD", "IDRT", "BIDR", "XIDR", "USDD", "PYUSD"}
BOT4 = ["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"]
MODAL = 10_000_000


def rp(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def rpj(x):
    return f"Rp{x / 1e6:.2f} jt".replace(".", ",")


def universe(n):
    ex = ccxt.indodax({"enableRateLimit": True})
    mk = ex.load_markets()
    syms = [s for s, m in mk.items() if m.get("quote") == "IDR" and m.get("active", True) is not False
            and m.get("base") not in STABLE]
    try:
        tk = ex.fetch_tickers()
        vol = {s: (tk.get(s, {}).get("quoteVolume") or 0) for s in syms}
    except Exception:
        vol = {s: 0 for s in syms}
    syms.sort(key=lambda s: -vol[s])
    for s in BOT4:                       # pastikan 4 koin bot ikut untuk pembanding
        if s in mk and s not in syms[:n]:
            syms.insert(0, s)
    return syms[:max(n, 4)]


def run_scanner(data, dates, fee, slots, min_liq, min_age, modal=MODAL):
    coins = list(data)
    O = pd.DataFrame({c: data[c]["open"] for c in coins}).reindex(dates)
    C = pd.DataFrame({c: data[c]["close"] for c in coins}).reindex(dates)
    LIQ = pd.DataFrame({c: (data[c]["close"] * data[c]["volume"]).rolling(30).mean() for c in coins}).reindex(dates)
    AGE = pd.DataFrame({c: pd.Series(np.arange(1, len(data[c]) + 1), index=data[c].index) for c in coins}).reindex(dates)
    TGT = pd.DataFrame({c: 0.5 * ema_cross(data[c]) + 0.5 * awesome_osc(data[c], True) for c in coins}).reindex(dates)
    o, cl, liq, age, tgt = (x.to_numpy() for x in (O, C, LIQ, AGE, TGT))

    slot = 1.0 / slots
    cash, units, level = modal, np.zeros(len(coins)), np.zeros(len(coins))
    last_px = np.full(len(coins), np.nan)
    log, eq = [], []
    for t in range(len(dates)):
        px_o = o[t]
        valid_o = ~np.isnan(px_o)
        last_px = np.where(valid_o, px_o, last_px)
        if t > 0:
            value = cash + np.nansum(units * last_px)
            sig = np.nan_to_num(tgt[t - 1])
            eligible = (np.nan_to_num(liq[t - 1]) >= min_liq) & (np.nan_to_num(age[t - 1]) >= min_age) & valid_o

            def trade(j, new, aksi):
                nonlocal cash
                cur = units[j] * px_o[j]
                if new == 0:
                    nilai = cur
                    cash += nilai * (1 - fee)
                    units[j] = 0.0
                else:
                    diff = value * slot * new - cur
                    if diff > 0:
                        nilai = min(diff, cash / (1 + fee))
                        if nilai < 10_000:
                            return
                        units[j] += nilai / px_o[j]
                        cash -= nilai * (1 + fee)
                    else:
                        nilai = -diff
                        units[j] -= nilai / px_o[j]
                        cash += nilai * (1 - fee)
                log.append({"tanggal": f"{dates[t]:%Y-%m-%d}", "koin": coins[j].split("/")[0], "aksi": aksi,
                            "porsi": f"{level[j]:.0%}->{new:.0%}", "harga": px_o[j], "nilai": round(nilai),
                            "fee": round(nilai * fee)})
                level[j] = new

            # 1) kelola posisi yang dipegang
            for j in np.where(level > 0)[0]:
                if not valid_o[j]:
                    continue
                new = float(sig[j])
                if new == 0:
                    trade(j, 0.0, "JUAL")
                elif new != level[j]:
                    trade(j, new, "TAMBAH" if new > level[j] else "KURANGI")
            # 2) isi slot kosong dengan kandidat baru (urut likuiditas)
            free = slots - int((level > 0).sum())
            if free > 0:
                cand = [j for j in np.where((level == 0) & (sig > 0) & eligible)[0]]
                cand.sort(key=lambda j: -liq[t - 1][j])
                for j in cand[:free]:
                    trade(j, float(sig[j]), "BELI")
        px_c = np.where(np.isnan(cl[t]), last_px, cl[t])
        eq.append(cash + np.nansum(units * px_c))
    return pd.Series(eq, index=dates), pd.DataFrame(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--koin", type=int, default=80, help="jumlah koin teratas (volume) yang diunduh & discan")
    ap.add_argument("--slot", type=int, default=8, help="maksimal posisi bersamaan")
    ap.add_argument("--min-likuid", type=float, default=1e9, help="rata-rata transaksi 30 hari minimal (Rp)")
    ap.add_argument("--mulai", default="2022-11-11")
    ap.add_argument("--fee", type=float, default=0.0033)
    ap.add_argument("--simpan", default="", help="folder untuk menyimpan hasil (dipakai dashboard), mis. hasil_scanner")
    a = ap.parse_args()
    pd.set_option("display.width", 200)

    print("Mengambil daftar koin Indodax...")
    syms = universe(a.koin)
    data, skip = {}, []
    for i, s in enumerate(syms, 1):
        try:
            df = load("indodax", s, "1d", 2000, False)
            if len(df) >= 60:
                data[s] = df
            else:
                skip.append(s)
        except Exception:
            skip.append(s)
        print(f"  data {i}/{len(syms)}: {s:12s} {len(data.get(s, [])):5d} hari", end="\r")
        time.sleep(0.05)
    print(f"\n{len(data)} koin siap ({len(skip)} dilewati).")

    start = pd.Timestamp(a.mulai, tz="UTC")
    all_dates = sorted(set().union(*[d.index for d in data.values()]))
    dates = pd.DatetimeIndex([d for d in all_dates if d >= start])

    eq_s, log = run_scanner(data, dates, a.fee, a.slot, a.min_likuid, 300)

    # pembanding: bot sekarang (4 koin tetap) & buy-and-hold 4 koin, periode sama
    b4 = {s: data[s] for s in BOT4 if s in data}
    C4 = pd.DataFrame({s: d["close"] for s, d in b4.items()}).dropna()
    O4 = pd.DataFrame({s: d["open"] for s, d in b4.items()}).reindex(C4.index)
    s0 = int(np.searchsorted(C4.index, start))
    expo_bot = {s: (0.5 * ema_cross(d) + 0.5 * awesome_osc(d, True)).reindex(C4.index).fillna(0) for s, d in b4.items()}
    expo_bh = {s: pd.Series(1.0, index=C4.index) for s in b4}
    eq_b, log_b = simulate(O4, C4, expo_bot, a.fee, s0, len(C4))
    eq_h, log_h = simulate(O4, C4, expo_bh, a.fee, s0, len(C4))

    years = (dates[-1] - dates[0]).days / 365
    rows = []
    for name, e, lg in [("SCANNER (semua koin)", eq_s, log), ("Bot sekarang (4 koin)", eq_b, log_b),
                        ("Buy & hold 4 koin", eq_h, log_h)]:
        st = stats(e)
        rows.append({"sistem": name, "modal_akhir": rpj(st["modal_akhir"]), "untung_%": round(st["return_%"], 1),
                     "per_tahun_%": round(st["per_tahun_%"], 1), "max_dd_%": round(st["max_dd_%"], 1),
                     "calmar": round(st["per_tahun_%"] / abs(st["max_dd_%"]), 2) if st["max_dd_%"] else np.nan,
                     "sharpe": round(st["sharpe"], 2), "transaksi": len(lg),
                     "transaksi/thn": round(len(lg) / years, 0), "fee": rpj(lg["fee"].sum()) if len(lg) else rpj(0)})
    print(f"\n=== HASIL {dates[0]:%d %b %Y} – {dates[-1]:%d %b %Y}, modal {rp(MODAL)}, fee {a.fee:.2%}, "
          f"maks {a.slot} posisi, likuiditas >= Rp{a.min_likuid / 1e9:g} miliar/hari ===")
    print(pd.DataFrame(rows).to_string(index=False))

    if len(log):
        buys = log[log.aksi == "BELI"]
        print(f"\nKoin yang pernah dibeli scanner: {buys.koin.nunique()} koin")
        print("Paling sering:", ", ".join(f"{k} ({v}x)" for k, v in buys.koin.value_counts().head(12).items()))
        lv = log.copy()
        lv["tahun"] = lv.tanggal.str[:4]
        print("\nTransaksi per tahun:", lv.groupby("tahun").size().to_dict())
        print("\n20 transaksi terakhir:")
        v = log.tail(20).copy()
        v["harga"] = v["harga"].map(lambda x: rp(x))
        v["nilai"] = v["nilai"].map(lambda x: rp(x))
        print(v.drop(columns="fee").to_string(index=False))
        log.to_csv("scanner_log.csv", index=False)
    nilai = pd.DataFrame({"scanner": eq_s, "bot_4_koin": eq_b, "buy_hold_4": eq_h})
    nilai.to_csv("scanner_nilai.csv")
    if a.simpan:
        out = Path(a.simpan)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "ringkasan.csv", index=False)
        nilai.round(0).to_csv(out / "nilai.csv")
        (log if len(log) else pd.DataFrame(columns=["tanggal", "koin", "aksi", "porsi", "harga", "nilai", "fee"])) \
            .to_csv(out / "log.csv", index=False)
        info = {"dijalankan_wib": datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M"),
                "periode": f"{dates[0]:%Y-%m-%d} s/d {dates[-1]:%Y-%m-%d}", "koin_discan": len(data),
                "slot": a.slot, "min_likuid": a.min_likuid, "fee": a.fee, "mulai": a.mulai}
        (out / "info.json").write_text(json.dumps(info, indent=2))
        print(f"Hasil untuk dashboard disimpan di folder {out}/")
    print("\nDetail: scanner_log.csv (semua transaksi), scanner_nilai.csv (nilai harian)")
    print("Ingat: koin yang sudah dihapus Indodax tidak ada di data -> hasil scanner cenderung sedikit terlalu bagus.")


if __name__ == "__main__":
    main()
