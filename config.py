"""Semua pengaturan bot. Ubah di file .env, bukan di kode."""
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("BINANCE_API_KEY", "")
API_SECRET = os.getenv("BINANCE_API_SECRET", "")

USE_TESTNET = os.getenv("USE_TESTNET", "true").lower() == "true"   # true = uang virtual
DRY_RUN = os.getenv("DRY_RUN", "false").lower() == "true"          # true = tidak kirim order sama sekali

SYMBOL = os.getenv("SYMBOL", "BTC/USDT")
TIMEFRAME = os.getenv("TIMEFRAME", "1h")

EMA_FAST = int(os.getenv("EMA_FAST", 20))
EMA_SLOW = int(os.getenv("EMA_SLOW", 50))
EMA_TREND = int(os.getenv("EMA_TREND", 200))

# Manajemen risiko
POSITION_PCT = float(os.getenv("POSITION_PCT", 0.25))       # porsi saldo USDT per entry (25%)
ATR_STOP_MULT = float(os.getenv("ATR_STOP_MULT", 2.0))      # stop-loss = entry - 2 x ATR
MAX_DAILY_LOSS_PCT = float(os.getenv("MAX_DAILY_LOSS_PCT", 0.03))  # bot berhenti entry jika rugi 3%/hari
MIN_ORDER_USDT = float(os.getenv("MIN_ORDER_USDT", 10))

FEE_RATE = 0.001  # 0.1% fee spot Binance (untuk backtest)
