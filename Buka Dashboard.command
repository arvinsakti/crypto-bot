#!/bin/bash
# Klik dua kali file ini untuk membuka Dashboard Crypto Bot di browser.
cd "$(dirname "$0")"
echo "Menyiapkan dashboard... (pertama kali bisa 1-2 menit)"
if [ ! -x venv/bin/python ]; then
  /usr/bin/python3 -m venv venv
fi
venv/bin/pip install -q -r requirements.txt
(sleep 5; open "http://localhost:8501") &
echo "Dashboard terbuka di browser: http://localhost:8501"
echo "Untuk menutup: tutup jendela Terminal ini."
venv/bin/streamlit run app.py --server.headless true --browser.gatherUsageStats false
