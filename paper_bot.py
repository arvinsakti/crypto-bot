"""Bot PAPER TRADING (uang virtual) — kombinasi EMA 20/50 + AO + tren 200, 4 koin Indodax, harian.

Aturan (sama dengan backtest wf_transaksi.py "EMA + AO (50:50)"):
  - Modal virtual dibagi rata: tiap koin jatah 25% dari nilai portofolio.
  - Jatah tiap koin dibagi DUA metode, masing-masing 50%:
      EMA 20/50 : BELI saat EMA20 > EMA50 dan harga > EMA200; JUAL saat EMA20 < EMA50.
      AO + tren : BELI saat Awesome Oscillator > 0 dan harga > EMA200; JUAL saat AO < 0.
    Posisi koin = 0% (keduanya KAS), 50% (satu metode PEGANG), atau 100% (keduanya PEGANG) dari jatah.
  - Sinyal dari candle harian yang SUDAH close. Fee 0,3% per transaksi.
    Harga eksekusi = harga terakhir di Indodax saat bot dijalankan.

TIDAK ADA order sungguhan yang dikirim. Tidak butuh API key (hanya membaca harga publik).

Pemakaian:
    python paper_bot.py               # jalankan sekali (idealnya sekali sehari)
    python paper_bot.py --status      # lihat posisi & nilai portofolio tanpa trading
    python paper_bot.py --reset --modal 10000000   # mulai ulang dengan modal virtual baru

File yang dibuat:
    paper_state.json    posisi & kas saat ini
    paper_trades.csv    log setiap transaksi virtual
    paper_equity.csv    nilai portofolio setiap kali bot dijalankan

Notifikasi Telegram (opsional): isi TELEGRAM_TOKEN dan TELEGRAM_CHAT_ID (file .env atau GitHub Secrets)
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

from papers_lab import ema_cross, hold
from strategy import ohlcv_to_df

load_dotenv()

SYMBOLS = ["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"]
SLOT = 0.25
FEE = 0.003
MIN_ORDER = 10_000
STATE = Path("paper_state.json")
TRADES = Path("paper_trades.csv")
EQUITY = Path("paper_equity.csv")
WIB = timezone(timedelta(hours=7))


# ---------------- util ----------------
def rp(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def now_wib():
    return datetime.now(WIB).strftime("%Y-%m-%d %H:%M")


def mark(ok):
    return "✅" if ok else "❌"


def telegram(msg):
    token, chat = (os.getenv("TELEGRAM_TOKEN") or "").strip(), (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat:
        print(f"\n[Telegram] dilewati: TELEGRAM_TOKEN {'ada' if token else 'KOSONG'}, "
              f"TELEGRAM_CHAT_ID {'ada' if chat else 'KOSONG'}")
        return
    try:
        import requests
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": msg}, timeout=10)
        if r.ok:
            print("\n[Telegram] pesan terkirim.")
        else:
            desc = r.json().get("description", r.text)
            print(f"\n[Telegram] GAGAL ({r.status_code}): {desc}")
            if r.status_code == 401:
                print("  -> Token salah. Salin ulang token dari @BotFather.")
            elif "chat not found" in desc.lower():
                print("  -> Chat ID salah, atau Anda belum mengirim /start ke bot Anda.")
    except Exception as e:
        print(f"\n[Telegram] GAGAL: {e}")


def append_csv(path, row):
    if path.exists():                                     # format kolom berubah -> arsipkan file lama
        with path.open() as f:
            header = f.readline().strip().split(",")
        if header != list(row.keys()):
            path.rename(path.with_name(path.stem + "_lama.csv"))
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def load_state(modal):
    if STATE.exists():
        st = json.loads(STATE.read_text())
    else:
        st = {"modal_awal": modal, "kas": modal, "unit": {s: 0.0 for s in SYMBOLS},
              "mulai": now_wib(), "candle_terakhir": {}}
    # migrasi dari versi lama (EMA saja): posisi yang ada dianggap level 100%
    st.setdefault("level", {s: (1.0 if st["unit"].get(s, 0) > 0 else 0.0) for s in SYMBOLS})
    st["strategi"] = "EMA 20/50 + AO + tren 200 (50:50)"
    return st


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2))


# ---------------- data & sinyal ----------------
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


def ao_trend(df):
    """Awesome Oscillator + filter EMA 200 (sama dengan tech_lab.awesome_osc(df, True))."""
    c = df["close"]
    mid = (df["high"] + df["low"]) / 2
    ao = mid.rolling(5).mean() - mid.rolling(34).mean()
    e200 = c.ewm(span=200, adjust=False).mean()
    return hold((ao > 0) & (c > e200), ao < 0), ao


def signals_for(df):
    c = df["close"]
    ema_pos = int(ema_cross(df).iloc[-1])
    ao_pos_s, ao = ao_trend(df)
    ao_pos = int(ao_pos_s.iloc[-1])
    e20, e50, e200 = (c.ewm(span=n, adjust=False).mean().iloc[-1] for n in (20, 50, 200))
    g_ema, g_tren, g_ao = e20 / e50 - 1, c.iloc[-1] / e200 - 1, ao.iloc[-1] / c.iloc[-1]
    diag = (f"EMA20vs50 {g_ema:+.1%} {mark(g_ema > 0)} | AO {g_ao:+.1%} {mark(g_ao > 0)} | "
            f"tren200 {g_tren:+.1%} {mark(g_tren > 0)}")
    return ema_pos, ao_pos, diag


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
    prices, target, sig, last_candle, diag = {}, {}, {}, {}, {}

    for s in SYMBOLS:
        prices[s] = with_retry(ex.fetch_ticker, s)["last"]
        if not status_only:
            df = with_retry(fetch_daily, ex, s)
            e, a, diag[s] = signals_for(df)
            sig[s] = (e, a)
            target[s] = 0.5 * e + 0.5 * a
            last_candle[s] = f"{df.index[-1]:%Y-%m-%d}"

    def equity_now():
        return st["kas"] + sum(st["unit"][x] * prices[x] for x in SYMBOLS)

    equity = equity_now()
    msgs = []

    if not status_only:
        for s in SYMBOLS:
            if st["candle_terakhir"].get(s) == last_candle[s]:
                continue                                  # candle ini sudah diproses -> jangan dobel
            st["candle_terakhir"][s] = last_candle[s]
            old, new = st["level"].get(s, 0.0), target[s]
            if new == old:
                continue
            px = prices[s]
            cur_val = st["unit"][s] * px
            if new == 0:                                  # jual semua
                qty, nilai = st["unit"][s], cur_val
                st["kas"] += nilai * (1 - FEE)
                st["unit"][s] = 0.0
                aksi = "JUAL"
            else:
                diff = equity * SLOT * new - cur_val
                if diff > 0:
                    nilai = min(diff, st["kas"] / (1 + FEE))
                    if nilai < MIN_ORDER:
                        st["level"][s] = new
                        continue
                    qty = nilai / px
                    st["unit"][s] += qty
                    st["kas"] -= nilai * (1 + FEE)
                    aksi = "BELI" if old == 0 else "TAMBAH"
                else:
                    nilai = min(-diff, cur_val)
                    qty = nilai / px
                    st["unit"][s] -= qty
                    st["kas"] += nilai * (1 - FEE)
                    aksi = "KURANGI"
            st["level"][s] = new
            equity = equity_now()
            row = {"waktu_wib": now_wib(), "koin": s, "aksi": aksi, "porsi": f"{old:.0%}->{new:.0%}",
                   "harga": round(px), "jumlah_koin": round(qty, 8), "nilai": round(nilai),
                   "fee": round(nilai * FEE), "kas": round(st["kas"]), "nilai_portofolio": round(equity)}
            append_csv(TRADES, row)
            msgs.append(f"{aksi} {s.split('/')[0]} ({old:.0%}→{new:.0%} jatah) @ {rp(px)} senilai {rp(nilai)}")
        save_state(st)
        append_csv(EQUITY, {"waktu_wib": now_wib(), "nilai_portofolio": round(equity), "kas": round(st["kas"]),
                            **{s: round(st["unit"][s] * prices[s]) for s in SYMBOLS}})

    # ---------- laporan ----------
    ret = equity / st["modal_awal"] - 1
    print(f"\n=== PAPER TRADING — {now_wib()} WIB (mulai {st['mulai']}) ===")
    print(f"Strategi: {st['strategi']}")
    for s in SYMBOLS:
        val = st["unit"][s] * prices[s]
        extra = ""
        if not status_only:
            e, a = sig[s]
            extra = f" | EMA {'PEGANG' if e else 'KAS'}, AO {'PEGANG' if a else 'KAS'} → porsi {target[s]:.0%}"
        print(f"  {s:8s} harga {rp(prices[s]):>18s} | posisi {rp(val):>14s}{extra}")
        if s in diag:
            print(f"  {'':8s} {diag[s]}")
    print(f"  {'Kas':8s} {rp(st['kas']):>45s}")
    print(f"  NILAI PORTOFOLIO: {rp(equity)}  ({ret:+.2%} dari modal {rp(st['modal_awal'])})")
    if not status_only:
        print("  (EMA beli: EMA20vs50 ✅ + tren200 ✅ | AO beli: AO ✅ + tren200 ✅)")
    if msgs:
        print("\nTransaksi hari ini:\n  " + "\n  ".join(msgs))
    elif not status_only:
        print("\nTidak ada transaksi hari ini (sinyal tidak berubah).")

    daily = os.getenv("TELEGRAM_DAILY", "true").lower() == "true"
    if not status_only and (msgs or daily):
        lines = ["🤖 Paper Bot (EMA + AO) — " + now_wib() + " WIB"]
        lines += (["", "📌 Transaksi:"] + [f"• {m}" for m in msgs]) if msgs else ["", "Tidak ada transaksi hari ini."]
        lines += ["", "💼 Posisi:"]
        for s in SYMBOLS:
            val = st["unit"][s] * prices[s]
            e, a = sig[s]
            lines.append(f"• {s.split('/')[0]}: {rp(val) if val > 0 else 'kas'} "
                         f"(EMA {mark(e)} AO {mark(a)})")
        lines += [f"• Kas: {rp(st['kas'])}", "", f"💰 Nilai: {rp(equity)} ({ret:+.2%})"]
        lines += ["", "📊 Indikator (beli butuh tren200 ✅):"]
        for s in SYMBOLS:
            lines.append(f"• {s.split('/')[0]}: {diag[s]}")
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
