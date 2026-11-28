"""Dashboard Crypto Bot — antarmuka tanpa Terminal.

Jalankan lokal :  klik dua kali "Buka Dashboard.command"  (atau: venv/bin/streamlit run app.py)
Online (HP)    :  deploy gratis di share.streamlit.io dari repositori GitHub Anda (file utama: app.py)
"""
import json
from datetime import date
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd
import streamlit as st

from combo_test import simulate, stats
from compare import load, strat_donchian
from papers_lab import ema_cross, tsmom_ensemble
from tech_lab import awesome_osc, macd, rsi_strategy

st.set_page_config(page_title="Crypto Bot", page_icon="📈", layout="wide")

SYMBOLS = ["BTC/IDR", "ETH/IDR", "SOL/IDR", "XRP/IDR"]          # koin yang dipakai paper bot
POPULAR = ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "TRX", "LINK", "AVAX", "DOT", "LTC", "TON",
           "SHIB", "PEPE", "SUI", "NEAR", "UNI", "ATOM", "POL", "ARB", "OP", "APT", "XLM", "HBAR"]
STABLE = {"USDT", "USDC", "DAI", "BUSD", "TUSD", "FDUSD", "IDRT", "BIDR", "XIDR"}


@st.cache_data(ttl=3600, show_spinner=False)
def coin_universe():
    """Semua pasangan /IDR di Indodax, diurutkan dari volume transaksi 24 jam terbesar."""
    try:
        ex = ccxt.indodax({"enableRateLimit": True})
        mk = ex.load_markets()
        syms = [s for s, m in mk.items() if m.get("quote") == "IDR" and m.get("active", True) is not False
                and m.get("base") not in STABLE]
        vol = {}
        try:
            for s, t in ex.fetch_tickers().items():
                vol[s] = t.get("quoteVolume") or ((t.get("baseVolume") or 0) * (t.get("last") or 0))
        except Exception:
            pass
        rank = {f"{b}/IDR": i for i, b in enumerate(POPULAR)}
        syms.sort(key=lambda s: (-(vol.get(s) or 0), rank.get(s, 999), s))
        return syms, vol
    except Exception:
        return [f"{b}/IDR" for b in POPULAR], {}


def vol_fmt(v):
    if not v:
        return "-"
    return (f"Rp{v / 1e9:.1f} M" if v >= 1e9 else f"Rp{v / 1e6:.0f} jt").replace(".", ",")


def fmt_coin(s, vol):
    v = vol.get(s)
    return f"{s.split('/')[0]}  ·  volume 24j {vol_fmt(v)}" if v else s.split("/")[0]
STRATS = {
    "Buy & hold": lambda df: pd.Series(1.0, index=df.index),
    "EMA 20/50": ema_cross,
    "AO + tren 200": lambda df: awesome_osc(df, True),
    "EMA + AO (50:50) — bot": lambda df: 0.5 * ema_cross(df) + 0.5 * awesome_osc(df, True),
    "MACD + tren 200": lambda df: macd(df, True),
    "Donchian 55/20": lambda df: strat_donchian(df, 55, 20),
    "TSMOM": tsmom_ensemble,
    "RSI 30/70": rsi_strategy,
}


def rp(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def rpj(x):
    return f"Rp{x / 1e6:,.2f} jt".replace(",", "X").replace(".", ",").replace("X", ".")


# ============================================================
# Data (di-cache supaya cepat)
# ============================================================
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_history(symbol, refresh_key):
    return load("indodax", symbol, "1d", 2000, refresh=refresh_key > 0)


@st.cache_data(ttl=1800, show_spinner=False)
def live_signals():
    from paper_bot import fetch_daily, signals_for
    ex = ccxt.indodax({"enableRateLimit": True})
    rows = []
    for s in SYMBOLS:
        df = fetch_daily(ex, s)
        e, a, diag = signals_for(df)
        rows.append({"Koin": s.split("/")[0], "Harga": rp(ex.fetch_ticker(s)["last"]),
                     "EMA 20/50": "✅ PEGANG" if e else "❌ KAS", "AO + tren": "✅ PEGANG" if a else "❌ KAS",
                     "Porsi target": f"{0.5 * e + 0.5 * a:.0%}", "Detail": diag,
                     "Candle": f"{df.index[-1]:%Y-%m-%d}"})
    return pd.DataFrame(rows)


def round_trips(tr):
    """Pasangkan BELI → JUAL per koin untuk statistik trade."""
    open_, out = {}, []
    for r in tr.itertuples():
        if r.aksi == "BELI":
            open_[r.koin] = r
        elif r.aksi == "JUAL" and r.koin in open_:
            b = open_.pop(r.koin)
            ret = (r.harga / b.harga) * (1 - 0.003) / (1 + 0.003) - 1
            out.append({"koin": r.koin, "beli": b.tanggal, "jual": r.tanggal,
                        "hari": (pd.Timestamp(r.tanggal) - pd.Timestamp(b.tanggal)).days, "return": ret})
    return pd.DataFrame(out)


# ============================================================
# Halaman 1: Dashboard bot
# ============================================================
def page_dashboard():
    st.title("📈 Dashboard Paper Bot")
    st.caption("Strategi: EMA 20/50 + AO + tren 200 (50:50) · 4 koin Indodax · uang virtual")

    state_f, eq_f, tr_f = Path("paper_state.json"), Path("paper_equity.csv"), Path("paper_trades.csv")
    if not state_f.exists():
        st.info("Belum ada data bot. Data muncul setelah paper bot berjalan (GitHub Actions setiap 07:30 WIB). "
                "Di laptop, jalankan dulu paper_bot.py, atau buka dashboard dari repositori GitHub Anda.")
    else:
        stt = json.loads(state_f.read_text())
        eq = pd.read_csv(eq_f) if eq_f.exists() else pd.DataFrame()
        nilai = eq["nilai_portofolio"].iloc[-1] if len(eq) else stt["kas"]
        ret = nilai / stt["modal_awal"] - 1
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Nilai portofolio", rp(nilai), f"{ret:+.2%}")
        c2.metric("Modal awal", rp(stt["modal_awal"]))
        c3.metric("Kas", rp(stt["kas"]))
        c4.metric("Mulai", stt.get("mulai", "-"))

        if len(eq):
            st.subheader("Perkembangan nilai")
            g = eq.copy()
            g["waktu_wib"] = pd.to_datetime(g["waktu_wib"])
            st.line_chart(g.set_index("waktu_wib")["nilai_portofolio"] / 1e6, y_label="Rp juta")
            last = eq.iloc[-1]
            pos = pd.DataFrame({"Koin": [s.split("/")[0] for s in SYMBOLS],
                                "Nilai posisi": [rp(last.get(s, 0)) for s in SYMBOLS],
                                "Porsi jatah": [f"{stt.get('level', {}).get(s, 0):.0%}" for s in SYMBOLS]})
            st.subheader("Posisi saat ini")
            st.dataframe(pos, hide_index=True, width="stretch")

        st.subheader("Riwayat transaksi")
        if tr_f.exists():
            tr = pd.read_csv(tr_f)
            st.dataframe(tr.iloc[::-1], hide_index=True, width="stretch")
        else:
            st.write("Belum ada transaksi. Wajar saat pasar turun: bot menyimpan modal sebagai kas.")

    st.divider()
    st.subheader("🔎 Sinyal hari ini (harga live Indodax)")
    if st.button("Cek sinyal sekarang", type="primary"):
        with st.spinner("Mengambil data Indodax..."):
            try:
                st.dataframe(live_signals(), hide_index=True, width="stretch")
                st.caption("Beli butuh tren200 ✅. Porsi 50% = satu metode PEGANG, 100% = keduanya.")
            except Exception as e:
                st.error(f"Gagal mengambil data Indodax: {e.__class__.__name__}. Coba lagi beberapa saat lagi.")


# ============================================================
# Halaman: Grafik harga & indikator (data nyata Indodax)
# ============================================================
@st.cache_data(ttl=1800, show_spinner=False)
def live_history(symbol):
    from paper_bot import fetch_daily
    ex = ccxt.indodax({"enableRateLimit": True})
    return fetch_daily(ex, symbol, days=900)


def page_chart():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    st.title("📊 Grafik harga & indikator")
    st.caption("Candle harian asli dari Indodax (diperbarui tiap 30 menit). Panah = sinyal yang diberikan strategi bot.")
    c1, c2 = st.columns([1, 2])
    universe, vol = coin_universe()
    sym = c1.selectbox(f"Koin ({len(universe)} pasangan IDR, urut volume)", universe,
                       format_func=lambda s: fmt_coin(s, vol))
    months = c2.select_slider("Rentang tampilan", options=[3, 6, 12, 24], value=12, format_func=lambda m: f"{m} bulan")

    with st.spinner("Mengambil data Indodax..."):
        try:
            df = live_history(sym)
        except Exception as e:
            st.error(f"Gagal mengambil data Indodax: {e.__class__.__name__}. Coba lagi beberapa saat lagi.")
            return

    c = df["close"]
    e20, e50, e200 = (c.ewm(span=n, adjust=False).mean() for n in (20, 50, 200))
    mid = (df["high"] + df["low"]) / 2
    ao = mid.rolling(5).mean() - mid.rolling(34).mean()
    ema_pos = ema_cross(df)
    ao_pos = awesome_osc(df, True)

    last = df.index[-1]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Harga close terakhir", rp(c.iloc[-1]), f"{c.iloc[-1] / c.iloc[-2] - 1:+.2%} (1 hari)")
    k2.metric("EMA 20/50", "✅ PEGANG" if ema_pos.iloc[-1] else "❌ KAS", f"EMA20 vs EMA50 {e20.iloc[-1] / e50.iloc[-1] - 1:+.1%}")
    k3.metric("AO + tren 200", "✅ PEGANG" if ao_pos.iloc[-1] else "❌ KAS", f"AO {ao.iloc[-1] / c.iloc[-1]:+.2%} dari harga")
    k4.metric("Tren 200", "✅ di atas" if c.iloc[-1] > e200.iloc[-1] else "❌ di bawah",
              f"harga vs EMA200 {c.iloc[-1] / e200.iloc[-1] - 1:+.1%}")
    st.caption(f"Candle terakhir yang sudah close: {last:%d %b %Y} (UTC)")

    view = df.index >= last - pd.DateOffset(months=months)
    d = df[view]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.6, 0.22, 0.18],
                        subplot_titles=("Harga + EMA 20 / 50 / 200", "Awesome Oscillator", "Volume"))
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="Harga", increasing_line_color="#1baf7a", decreasing_line_color="#e34948"),
                  row=1, col=1)
    for s_, name, color, dash in [(e20, "EMA 20", "#2a78d6", "solid"), (e50, "EMA 50", "#eda100", "solid"),
                                  (e200, "EMA 200", "#6250d6", "dash")]:
        fig.add_trace(go.Scatter(x=d.index, y=s_[view], name=name, line=dict(color=color, width=1.6, dash=dash)),
                      row=1, col=1)

    for pos, label, sym_up, sym_dn, col in [(ema_pos, "EMA", "triangle-up", "triangle-down", "#2a78d6"),
                                            (ao_pos, "AO", "triangle-up-open", "triangle-down-open", "#1baf7a")]:
        ch = pos.diff()
        buys, sells = ch[view] > 0, ch[view] < 0
        fig.add_trace(go.Scatter(x=d.index[buys], y=d["low"][buys] * 0.97, mode="markers", name=f"Beli {label}",
                                 marker=dict(symbol=sym_up, size=12, color=col)), row=1, col=1)
        fig.add_trace(go.Scatter(x=d.index[sells], y=d["high"][sells] * 1.03, mode="markers", name=f"Jual {label}",
                                 marker=dict(symbol=sym_dn, size=12, color="#e34948")), row=1, col=1)

    a = ao[view]
    fig.add_trace(go.Bar(x=d.index, y=a, name="AO", marker_color=np.where(a >= 0, "#1baf7a", "#e34948"),
                         showlegend=False), row=2, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["volume"], name="Volume", marker_color="#898781", showlegend=False),
                  row=3, col=1)
    fig.update_layout(height=760, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.04, x=0), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.markdown("""
**Cara membaca**
- **Candle hijau/merah**: harga harian. **Garis biru** EMA 20, **kuning** EMA 50, **ungu putus-putus** EMA 200.
- **Segitiga biru ▲** beli EMA 20/50, **segitiga hijau kosong △** beli AO; **segitiga merah ▼** sinyal jual.
- Beli hanya terjadi saat harga **di atas garis ungu (EMA 200)**.
- **AO hijau** (di atas nol) = momentum naik; **merah** (di bawah nol) = momentum turun.
""")


# ============================================================
# Halaman: Pemindai sinyal banyak koin
# ============================================================
@st.cache_data(ttl=1800, show_spinner=False)
def scan_one(symbol):
    from paper_bot import fetch_daily
    ex = ccxt.indodax({"enableRateLimit": True})
    df = fetch_daily(ex, symbol, days=450)
    if len(df) < 250:
        return None
    c = df["close"]
    e20, e50, e200 = (c.ewm(span=n, adjust=False).mean().iloc[-1] for n in (20, 50, 200))
    e, a = int(ema_cross(df).iloc[-1]), int(awesome_osc(df, True).iloc[-1])
    return {"Koin": symbol.split("/")[0], "Harga": rp(c.iloc[-1]),
            "7 hari": f"{c.iloc[-1] / c.iloc[-8] - 1:+.1%}", "30 hari": f"{c.iloc[-1] / c.iloc[-31] - 1:+.1%}",
            "EMA 20/50": "✅" if e else "❌", "AO + tren": "✅" if a else "❌",
            "Harga vs EMA200": f"{c.iloc[-1] / e200 - 1:+.1%}", "EMA20 vs EMA50": f"{e20 / e50 - 1:+.1%}",
            "Porsi bot": f"{0.5 * e + 0.5 * a:.0%}", "_skor": e + a + (c.iloc[-1] > e200) * 0.5}


def page_scanner():
    st.title("📋 Pemindai sinyal")
    st.caption("Status EMA 20/50 dan AO + tren 200 untuk banyak koin sekaligus (candle harian Indodax).")
    universe, vol = coin_universe()
    n = st.slider("Jumlah koin (urut volume 24 jam terbesar)", 5, min(60, len(universe)), min(20, len(universe)))
    if not st.button("🔎 Pindai sekarang", type="primary"):
        st.info("Tekan **Pindai sekarang**. Pemindaian pertama butuh sekitar 1 menit per 20 koin; "
                "hasil disimpan 30 menit.")
        return
    rows, fail = [], []
    bar = st.progress(0.0, text="Memindai...")
    for i, s in enumerate(universe[:n]):
        try:
            r = scan_one(s)
            if r:
                r["Volume 24j"] = vol_fmt(vol.get(s))
                rows.append(r)
            else:
                fail.append(s.split("/")[0])
        except Exception:
            fail.append(s.split("/")[0])
        bar.progress((i + 1) / n, text=f"Memindai {s.split('/')[0]} ({i + 1}/{n})")
    bar.empty()
    if not rows:
        st.error("Tidak ada data yang berhasil diambil. Coba lagi beberapa saat lagi.")
        return
    df = pd.DataFrame(rows).sort_values("_skor", ascending=False).drop(columns="_skor")
    both = (df["EMA 20/50"] == "✅") & (df["AO + tren"] == "✅")
    one = (df["EMA 20/50"] == "✅") ^ (df["AO + tren"] == "✅")
    c1, c2, c3 = st.columns(3)
    c1.metric("Kedua sinyal PEGANG", int(both.sum()))
    c2.metric("Satu sinyal PEGANG", int(one.sum()))
    c3.metric("Keduanya KAS", int((~both & ~one).sum()))
    st.dataframe(df, hide_index=True, width="stretch")
    if fail:
        st.caption("Dilewati (data < 250 hari atau gagal diambil): " + ", ".join(fail))
    st.caption("Catatan: strategi hanya diuji pada BTC, ETH, SOL, XRP. Untuk koin lain, uji dulu di menu "
               "**Uji strategi** sebelum dipercaya. Koin bervolume kecil rawan slippage.")


# ============================================================
# Halaman: Hasil scanner backtest (dijalankan di GitHub Actions)
# ============================================================
GITHUB_REPO = "arvinsakti/crypto-bot"


def page_scanner_result():
    st.title("🛰 Hasil scanner")
    st.caption("Sistem scanner: pindai semua koin IDR tiap hari, masuk otomatis saat sinyal EMA + AO cocok, "
               "jual saat sinyal jual. Backtest dijalankan di GitHub Actions.")
    folder = Path("hasil_scanner")
    run_url = f"https://github.com/{GITHUB_REPO}/actions/workflows/scanner_backtest.yml"
    if not (folder / "ringkasan.csv").exists():
        st.info("Belum ada hasil scanner. Jalankan dulu di GitHub: tab **Actions → Scanner Backtest → Run workflow**. "
                "Setelah selesai (10–20 menit pertama kali), hasilnya muncul otomatis di halaman ini.")
        st.link_button("Buka halaman Scanner Backtest di GitHub", run_url)
        return

    info = json.loads((folder / "info.json").read_text()) if (folder / "info.json").exists() else {}
    ring = pd.read_csv(folder / "ringkasan.csv")
    nilai = pd.read_csv(folder / "nilai.csv", index_col=0, parse_dates=True)
    log = pd.read_csv(folder / "log.csv")

    st.success(f"Dijalankan {info.get('dijalankan_wib', '-')} WIB · periode {info.get('periode', '-')} · "
               f"{info.get('koin_discan', '-')} koin discan · maks {info.get('slot', '-')} posisi · "
               f"likuiditas ≥ Rp{info.get('min_likuid', 0) / 1e9:g} miliar/hari · fee {info.get('fee', 0):.2%}")

    s = ring.set_index("sistem")
    top = st.columns(len(s))
    for col, (name, r) in zip(top, s.iterrows()):
        col.metric(name, r["modal_akhir"], f"{r['per_tahun_%']:+.1f}%/thn · DD {r['max_dd_%']:.0f}%")

    st.subheader("Perbandingan")
    st.dataframe(ring.rename(columns={"sistem": "Sistem", "modal_akhir": "Modal akhir", "untung_%": "Untung %",
                                      "per_tahun_%": "Per tahun %", "max_dd_%": "Max DD %", "calmar": "Calmar",
                                      "sharpe": "Sharpe", "transaksi": "Transaksi", "transaksi/thn": "Transaksi/thn",
                                      "fee": "Fee"}), hide_index=True, width="stretch")
    st.caption("Calmar = untung per tahun ÷ drawdown terdalam (makin tinggi makin baik).")

    st.subheader("Perkembangan modal (Rp juta)")
    st.line_chart((nilai / 1e6).rename(columns={"scanner": "Scanner", "bot_4_koin": "Bot 4 koin",
                                                "buy_hold_4": "Buy & hold 4 koin"}))

    if len(log):
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Transaksi per tahun")
            per_th = log.assign(tahun=log["tanggal"].astype(str).str[:4]).groupby("tahun").size()
            st.bar_chart(per_th)
        with c2:
            st.subheader("Koin paling sering dibeli")
            buys = log[log["aksi"] == "BELI"]["koin"].value_counts().head(12)
            st.bar_chart(buys)
        st.subheader("Log transaksi scanner")
        st.dataframe(log.iloc[::-1], hide_index=True, width="stretch")
        st.download_button("⬇ Unduh log (CSV)", log.to_csv(index=False), file_name="scanner_log.csv")

    st.divider()
    st.caption("Catatan: koin yang sudah dihapus Indodax tidak ada di data (survivorship bias), jadi hasil scanner "
               "cenderung sedikit terlalu bagus. Anggap scanner unggul hanya jika jelas lebih baik dari bot 4 koin.")
    st.link_button("Jalankan ulang dengan pengaturan lain (GitHub)", run_url)


# ============================================================
# Halaman 2: Backtest
# ============================================================
def page_backtest():
    st.title("🔬 Uji Strategi (Backtest)")
    st.caption("Simulasi realistis: eksekusi di harga open hari berikutnya, fee per transaksi, modal dibagi rata per koin.")

    with st.form("bt"):
        strats = st.multiselect("Strategi", list(STRATS), default=["Buy & hold", "EMA 20/50", "AO + tren 200",
                                                                   "EMA + AO (50:50) — bot"])
        universe, vol = coin_universe()
        coins = st.multiselect(f"Koin (pilih dari {len(universe)} pasangan IDR; ketik untuk mencari)", universe,
                               default=[s for s in SYMBOLS if s in universe] or universe[:4],
                               format_func=lambda s: s.split("/")[0])
        c1, c2, c3 = st.columns(3)
        start = c1.date_input("Mulai dari", value=date(2022, 11, 11), min_value=date(2020, 6, 1))
        modal = c2.number_input("Modal awal (Rp)", value=10_000_000, step=1_000_000, min_value=1_000_000)
        fee = c3.number_input("Fee per transaksi (%)", value=0.3, step=0.05, min_value=0.0) / 100
        refresh = st.checkbox("Unduh ulang data terbaru dari Indodax")
        go = st.form_submit_button("▶ Jalankan", type="primary")

    if not go:
        st.info("Pilih strategi, koin, dan periode, lalu tekan **Jalankan**.")
        return
    if not strats or not coins:
        st.warning("Pilih minimal satu strategi dan satu koin.")
        return

    with st.spinner("Mengambil data dan menghitung..."):
        try:
            data = {s: get_history(s, int(refresh)) for s in coins}
        except Exception as e:
            st.error(f"Gagal mengambil data Indodax: {e.__class__.__name__}. Coba lagi.")
            return
        short = [s for s, d in data.items() if len(d) < 300]
        if short:
            st.warning("Dilewati karena data kurang dari 300 hari (indikator EMA 200 belum bisa dihitung): "
                       + ", ".join(s.split("/")[0] for s in short))
            data = {s: d for s, d in data.items() if s not in short}
        if not data:
            return
        youngest = max(data, key=lambda s: data[s].index[0])
        if data[youngest].index[0] > pd.Timestamp(start, tz="UTC"):
            st.info(f"Periode mengikuti koin dengan data terpendek: {youngest.split('/')[0]} "
                    f"(data sejak {data[youngest].index[0]:%d %b %Y}).")
        closes = pd.DataFrame({s: d["close"] for s, d in data.items()}).dropna()
        opens = pd.DataFrame({s: d["open"] for s, d in data.items()}).reindex(closes.index)
        idx = closes.index
        s0 = int(np.searchsorted(idx, pd.Timestamp(start, tz="UTC")))
        if s0 >= len(idx) - 30:
            st.warning("Periode terlalu pendek. Pilih tanggal mulai lebih awal.")
            return
        results, curves, logs = [], {}, {}
        for name in strats:
            expo = {c: pd.Series(STRATS[name](data[c]), index=data[c].index).reindex(idx).fillna(0)
                    for c in closes.columns}
            eq, tr = simulate(opens, closes, expo, fee, s0, len(idx), modal=modal)
            s = stats(eq)
            curves[name], logs[name] = eq / 1e6, tr
            results.append({"Strategi": name, "Modal akhir": rpj(s["modal_akhir"]),
                            "Untung": f"{s['return_%']:+.1f}%", "Per tahun": f"{s['per_tahun_%']:+.1f}%",
                            "Max drawdown": f"{s['max_dd_%']:.1f}%", "Sharpe": round(s["sharpe"], 2),
                            "Transaksi": len(tr), "Total fee": rpj(tr["fee"].sum()) if len(tr) else rpj(0)})

    st.success(f"Periode {idx[s0]:%d %b %Y} – {idx[-1]:%d %b %Y} · modal {rp(modal)} · "
               f"{closes.shape[1]} koin @ {1 / closes.shape[1]:.0%} · fee {fee:.2%}")
    st.subheader("Ringkasan")
    st.dataframe(pd.DataFrame(results), hide_index=True, width="stretch")

    st.subheader("Perkembangan modal (Rp juta)")
    st.line_chart(pd.DataFrame(curves))

    yearly = pd.DataFrame(curves).resample("YE").last()
    first = pd.DataFrame(curves).iloc[[0]]
    yr = (pd.concat([first, yearly]).pct_change().dropna() * 100).round(1)
    yr.index = [str(d.year) for d in yearly.index]
    st.subheader("Return per tahun (%)")
    st.dataframe(yr, width="stretch")

    st.subheader("Detail transaksi per strategi")
    for name, tab in zip(strats, st.tabs(strats)):
        tr = logs[name]
        with tab:
            if not len(tr):
                st.write("Tidak ada transaksi.")
                continue
            rt = round_trips(tr)
            if len(rt):
                win = rt[rt["return"] > 0]
                loss = rt[rt["return"] <= 0]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Beli→jual", len(rt))
                c2.metric("Trade untung", f"{len(win) / len(rt):.0%}")
                c3.metric("Rata-rata untung", f"{win['return'].mean():+.1%}" if len(win) else "-")
                c4.metric("Rata-rata rugi", f"{loss['return'].mean():+.1%}" if len(loss) else "-")
                best = rt.sort_values("return", ascending=False).head(5).copy()
                best["return"] = best["return"].map(lambda v: f"{v:+.1%}")
                st.caption("5 trade terbaik")
                st.dataframe(best, hide_index=True, width="stretch")
            st.caption("Log lengkap")
            st.dataframe(tr, hide_index=True, width="stretch")
            st.download_button("⬇ Unduh CSV", tr.to_csv(index=False), file_name=f"transaksi_{name}.csv",
                               key=f"dl_{name}")


# ============================================================
# Halaman 3: Panduan
# ============================================================
def page_guide():
    st.title("📘 Panduan singkat")
    st.markdown("""
**Strategi bot (EMA + AO, 50:50)**
- Modal dibagi rata ke BTC, ETH, SOL, XRP (masing-masing 25%).
- Jatah tiap koin dibagi dua metode:
  - **EMA 20/50** — beli saat EMA20 > EMA50 *dan* harga > EMA200; jual saat EMA20 < EMA50.
  - **AO + tren 200** — beli saat Awesome Oscillator > 0 *dan* harga > EMA200; jual saat AO < 0.
- Porsi koin: 0% (keduanya kas), 50% (satu metode pegang), 100% (keduanya pegang).

**Yang perlu diingat**
- Sekitar 60% trade berakhir rugi kecil; keuntungan datang dari sedikit tren besar. Disiplin ikuti sinyal.
- Saat pasar turun, bot bisa berbulan-bulan berstatus **kas** — itu fungsi utamanya (melindungi modal).
- Hasil masa lalu bukan jaminan. Uji Deflated Sharpe: keunggulan strategi tren nyata, tetapi
  belum terbukti bahwa varian ini yang terbaik.

**Jadwal**: bot berjalan otomatis setiap hari 07:30 WIB di GitHub Actions dan mengirim ringkasan ke Telegram.
""")


PAGES = {"📈 Dashboard bot": page_dashboard, "📊 Grafik & indikator": page_chart, "📋 Pemindai sinyal": page_scanner, "🛰 Hasil scanner": page_scanner_result,
         "🔬 Uji strategi": page_backtest, "📘 Panduan": page_guide}
page = st.sidebar.radio("Menu", list(PAGES))
st.sidebar.caption("Paper trading — tidak ada uang sungguhan yang dipakai.")
PAGES[page]()
