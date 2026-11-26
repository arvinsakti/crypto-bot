"""Bot PAPER TRADING (uang virtual) — EMA 20/50 + filter EMA 200, 4 koin Indodax, timeframe harian.

Aturan sama persis dengan backtest combo_test.py:
  - Modal virtual dibagi rata: tiap koin jatah 25% dari nilai portofolio.
  - BELI  : EMA 20 > EMA 50 dan harga > EMA 200 (dihitung dari candle harian yang SUDAH close).
  - JUAL  : EMA 20 < EMA 50.
  - Fee 0,3% per transaksi. Harga eksekusi = harga terakhir di Indodax saat bot dijalankan.

TIDAK ADA order sungguhan yang dikirim. Tidak butuh API key (hanya membaca harga publik).

Pemakaian:
    python paper_bot.py               # jalankan sekali (idealnya sekali sehari)
    python paper_bot.py --status      # lihat posisi & nilai portofolio tanpa trading
    python paper_bot.py --reset --modal 10000000   # mulai ulang dengan modal virtual baru

File yang dibuat:
    paper_state.json    posisi & kas saat ini
    paper_trades.csv    log setiap transaksi virtual
    paper_equity.csv    nilai portofolio setiap kali bot dijalankan

Notifikasi Telegram (opsional): isi TELEGRAM_TOKEN dan TELEGRAM_CHAT_ID di file .env
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ccxt
import pandas as pd
from dotenv import load_dotenv

from papers_lab import ema_cross
from strategy import ohlcv_to_df

load_dotenv()

SYMBOLS = ["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"]
FEE = 0.003
STATE = Path("paper_state.json")
TRADES = Path("paper_trades.csv")
EQUITY = Path("paper_equity.csv")
WIB = timezone(timedelta(hours=7))


# ---------------- util ----------------
def rp(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def now_wib():
    return datetime.now(WIB).strftime("%Y-%m-%d %H:%M")


def telegram(msg):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": msg}, timeout=10)
    except Exception as e:
        print(f"(Telegram gagal: {e})")


def append_csv(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def load_state(modal):
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"modal_awal": modal, "kas": modal, "unit": {s: 0.0 for s in SYMBOLS},
            "mulai": now_wib(), "candle_terakhir": {}}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2))


# ---------------- data ----------------
def fetch_daily(ex, symbol, days=450):
    """Ambil candle harian Indodax (mundur per blok) dan buang candle yang belum close."""
    to_s, since_s, rows = ex.seconds(), ex.seconds() - days * 86400, []
    while to_s > since_s:
        batch = ex.fetch_ohlcv(symbol, "1d", since=(to_s - 500 * 86400) * 1000, limit=1000, params={"until": to_s})
        if not batch:
            break
        rows = batch + rows
        to_s = batch[0][0] // 1000 - 1
        time.sleep(ex.rateLimit / 1000)
    df = ohlcv_to_df(rows)
    df = df[~df.index.duplicated()].sort_index()
    closed = df.index + pd.Timedelta(days=1) <= pd.Timestamp.now(tz="UTC")
    return df[closed]


def with_retry(fn, *args, tries=3):
    for k in range(tries):
        try:
            return fn(*args)
        except ccxt.NetworkError as e:
            if k == tries - 1:
                raise
            print(f"  gangguan jaringan ({e.__class__.__name__}), coba lagi...")
            time.sleep(5)


# ---------------- inti ----------------
def run(status_only=False, modal=10_000_000):
    ex = ccxt.indodax({"enableRateLimit": True})
    st = load_state(modal)
    prices, signals, last_candle = {}, {}, {}

    for s in SYMBOLS:
        prices[s] = with_retry(ex.fetch_ticker, s)["last"]
        if not status_only:
            df = with_retry(fetch_daily, ex, s)
            signals[s] = int(ema_cross(df).iloc[-1])
            last_candle[s] = f"{df.index[-1]:%Y-%m-%d}"

    equity = st["kas"] + sum(st["unit"][s] * prices[s] for s in SYMBOLS)
    msgs = []

    if not status_only:
        for s in SYMBOLS:
            if st["candle_terakhir"].get(s) == last_candle[s]:
                continue                                  # candle ini sudah diproses -> jangan dobel
            st["candle_terakhir"][s] = last_candle[s]
            holding = st["unit"][s] > 0
            px = prices[s]
            if signals[s] == 1 and not holding:
                nilai = min(equity * 0.25, st["kas"] / (1 + FEE))
                if nilai < 10_000:
                    continue
                qty = nilai / px
                st["unit"][s], st["kas"] = qty, st["kas"] - nilai * (1 + FEE)
                aksi = "BELI"
            elif signals[s] == 0 and holding:
                qty = st["unit"][s]
                nilai = qty * px
                st["kas"], st["unit"][s] = st["kas"] + nilai * (1 - FEE), 0.0
                aksi = "JUAL"
            else:
                continue
            equity = st["kas"] + sum(st["unit"][x] * prices[x] for x in SYMBOLS)
            row = {"waktu_wib": now_wib(), "koin": s, "aksi": aksi, "harga": round(px), "jumlah_koin": round(qty, 8),
                   "nilai": round(nilai), "fee": round(nilai * FEE), "kas": round(st["kas"]),
                   "nilai_portofolio": round(equity)}
            append_csv(TRADES, row)
            msgs.append(f"{aksi} {s} @ {rp(px)} senilai {rp(nilai)}")
        save_state(st)
        append_csv(EQUITY, {"waktu_wib": now_wib(), "nilai_portofolio": round(equity), "kas": round(st["kas"]),
                            **{s: round(st["unit"][s] * prices[s]) for s in SYMBOLS}})

    # ---------- laporan ----------
    ret = equity / st["modal_awal"] - 1
    print(f"\n=== PAPER TRADING — {now_wib()} WIB (mulai {st['mulai']}) ===")
    for s in SYMBOLS:
        val = st["unit"][s] * prices[s]
        sig = "" if status_only else f" | sinyal: {'BELI/PEGANG' if signals[s] else 'KAS'} (candle {last_candle[s]})"
        print(f"  {s:8s} harga {rp(prices[s]):>18s} | posisi {rp(val):>14s}{sig}")
    print(f"  {'Kas':8s} {rp(st['kas']):>45s}")
    print(f"  NILAI PORTOFOLIO: {rp(equity)}  ({ret:+.2%} dari modal {rp(st['modal_awal'])})")
    if msgs:
        print("\nTransaksi hari ini:\n  " + "\n  ".join(msgs))
    elif not status_only:
        print("\nTidak ada transaksi hari ini (sinyal tidak berubah).")

    # Telegram: kirim jika ada transaksi, atau ringkasan harian jika TELEGRAM_DAILY=true (default)
    daily = os.getenv("TELEGRAM_DAILY", "true").lower() == "true"
    if not status_only and (msgs or daily):
        lines = ["🤖 Paper Bot — " + now_wib() + " WIB"]
        lines += (["", "📌 Transaksi:"] + [f"• {m}" for m in msgs]) if msgs else ["", "Tidak ada transaksi hari ini."]
        lines += ["", "💼 Posisi:"]
        for s in SYMBOLS:
            val = st["unit"][s] * prices[s]
            lines.append(f"• {s.split('/')[0]}: {rp(val) if val > 0 else 'kas'}")
        lines += [f"• Kas: {rp(st['kas'])}", "", f"💰 Nilai: {rp(equity)} ({ret:+.2%})"]
        telegram("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--modal", type=float, default=10_000_000)
    a = ap.parse_args()
    if a.reset:
        for f in (STATE, TRADES, EQUITY):
            f.unlink(missing_ok=True)
        print("Paper trading di-reset.")
    run(status_only=a.status, modal=a.modal)
