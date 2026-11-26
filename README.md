# Bot Kripto Sederhana (Binance Spot Testnet)

Bot trading otomatis berbasis **EMA crossover + filter tren**, dengan stop-loss berbasis ATR
dan batas rugi harian. Defaultnya berjalan di **testnet dengan uang virtual**.

## Isi folder
| File | Fungsi |
|---|---|
| `strategy.py` | Menghitung indikator & sinyal beli/jual |
| `backtest.py` | Menguji strategi dengan data historis |
| `bot.py` | Bot live: ambil data → sinyal → kirim order |
| `config.py` | Membaca pengaturan dari `.env` |
| `.env.example` | Contoh pengaturan (salin jadi `.env`) |

## Strategi
- **Beli**: EMA 20 memotong ke atas EMA 50 **dan** harga di atas EMA 200 (hanya beli saat tren naik).
- **Jual**: EMA 20 memotong ke bawah EMA 50.
- **Stop-loss**: harga entry − 2 × ATR, dicek tiap menit.
- **Ukuran posisi**: 25% saldo USDT per entry.
- **Batas rugi harian**: tidak membuka posisi baru jika equity turun 3% hari itu.

## Langkah pemakaian

### 1. Instal
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Backtest dulu (tanpa API key)
```bash
python backtest.py                              # BTC/USDT 1h, 2 tahun
python backtest.py --symbol ETH/USDT --days 365
```
Lihat `total_return_%`, bandingkan dengan `buy_and_hold_%`, dan perhatikan `max_drawdown_%`.
Ubah parameter di `.env`, lalu ulangi. Hati-hati: jangan terus mengutak-atik sampai hasil
backtest "sempurna" — itu overfitting.

### 3. Buat API key testnet
1. Buka https://testnet.binance.vision dan login dengan akun GitHub.
2. Klik **Generate HMAC_SHA256 Key**, lalu simpan API key & secret.
3. Akun testnet otomatis berisi saldo virtual.

### 4. Jalankan bot di testnet
```bash
cp .env.example .env      # isi BINANCE_API_KEY dan BINANCE_API_SECRET
python bot.py
```
Log tampil di layar dan tersimpan di `bot.log`. Posisi tersimpan di `state.json`
sehingga bot bisa dihentikan dan dijalankan ulang.

### 5. Ke akun asli (nanti, setelah berminggu-minggu di testnet)
- Buat API key di Binance asli: **aktifkan hanya "Spot Trading"**, jangan pernah aktifkan
  "Withdrawal", dan batasi ke IP VPS Anda.
- Set `USE_TESTNET=false`. Coba dulu `DRY_RUN=true` (bot hanya mencatat, tidak kirim order).
- Mulai dengan modal kecil.

## Menjalankan 24 jam di VPS (Linux)
```bash
nohup python bot.py > /dev/null 2>&1 &
# atau lebih baik: pakai systemd / tmux / screen
```

## Catatan penting
- Ini contoh untuk belajar, **bukan strategi yang dijamin untung**.
- Bot ini spot & long-only (tanpa leverage) supaya risikonya terbatas.
- Hasil di testnet bisa berbeda dari pasar asli (likuiditas & harga testnet tidak realistis).
- Jangan pernah membagikan file `.env` atau API key Anda.

## Membandingkan strategi (compare.py)
```bash
python compare.py                                    # Indodax: BTC, ETH, SOL, XRP — timeframe 4h & 1d
python compare.py --symbols BTC/IDR ETH/IDR --timeframes 1d
python compare.py --refresh                          # unduh ulang data terbaru
```
Data dibagi 70% latih / 30% uji. Parameter terbaik dipilih di data latih, lalu dinilai di data uji.
Yang dinilai adalah hasil **data uji**. Data disimpan di folder `data/`, hasil lengkap di `results.csv`.

## Paper trading (paper_bot.py)
Strategi: EMA 20/50 + filter EMA 200, 4 koin Indodax (BTC, ETH, SOL, XRP), harian, modal virtual dibagi rata.
Tidak mengirim order sungguhan dan tidak butuh API key.
```bash
python paper_bot.py              # jalankan sekali sehari (mis. pukul 07:30 WIB)
python paper_bot.py --status     # cek posisi tanpa trading
python paper_bot.py --reset      # mulai ulang
```
Jadwal otomatis di Mac (crontab -e):
```
30 7 * * * cd /PATH/KE/crypto-bot && venv/bin/python paper_bot.py >> paper_bot.log 2>&1
```
