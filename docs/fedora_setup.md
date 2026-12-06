# Panduan Instalasi & Forward Test di Laptop Fedora Linux

Panduan ini disusun untuk menjalankan portofolio forward test (Strategi A `three_phase_v2` + Strategi B `trend_breakout_v1` dalam mode `signal`) secara aman di laptop Fedora lokal tanpa VPS.

## 1. Clone Repositori Private dari GitHub

Pilih salah satu metode autentikasi aman berikut (jangan pernah menuliskan token di command history permanen atau file dalam repo):

### Opsi A (Disarankan): SSH Key
```bash
# 1. Buat SSH key jika belum punya
ssh-keygen -t ed25519 -C "fedora-trading-bot"
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519

# 2. Tampilkan public key lalu tambahkan di GitHub -> Settings -> SSH and GPG keys
cat ~/.ssh/id_ed25519.pub

# 3. Verifikasi & clone
ssh -T git@github.com
git clone git@github.com:akmalseptain/TradingOtonomCrypto.git
cd TradingOtonomCrypto
```

### Opsi B: GitHub CLI (`gh`)
```bash
sudo dnf install -y gh
gh auth login
gh repo clone akmalseptain/TradingOtonomCrypto
cd TradingOtonomCrypto
```

### Opsi C: HTTPS dengan Credential Helper
```bash
git config --global credential.helper libsecret
git clone https://github.com/akmalseptain/TradingOtonomCrypto.git
# Masukkan username GitHub dan Fine-Grained Personal Access Token saat diminta prompt.
```

## 2. Siapkan Virtualenv & Konfigurasi Portofolio Beku

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Pakai preset portofolio beku v3 (three_phase_v2 + trend_breakout_v1, mode signal, live false, LLM false)
cp config.portfolio.example.yaml config.yaml
cp .env.example .env
```

Mode `signal` dan pengumpulan snapshot publik **tidak membutuhkan API key exchange**. Pastikan `config.yaml` tidak diubah parameternya selama forward test berjalan (lihat `docs/frozen_params.yaml`).

## 3. Verifikasi Awal & Uji Satu Siklus

```bash
chmod +x run.sh
./run.sh healthcheck
./run.sh signal --once
```

## 4. Menjalankan Forward Test Berkelanjutan di Laptop Fedora

### Jalankan Langsung di Terminal (dengan Anti-Sleep `systemd-inhibit`)
```bash
./run.sh signal
```
Di terminal terpisah, jalankan dashboard lokal (hanya bind `127.0.0.1:8501`):
```bash
./run.sh dashboard
```

### Menjalankan Sebagai Layanan Latar `systemd --user` (Opsional)
```bash
mkdir -p ~/.config/systemd/user
cp systemd/bot.service systemd/dashboard.service ~/.config/systemd/user/
# Sesuaikan path jika direktori repo bukan ~/TradingOtonomCrypto
systemctl --user daemon-reload
systemctl --user enable --now bot.service
systemctl --user enable --now dashboard.service

# Pantau log layanan
journalctl --user -u bot.service -f
```

## 5. Penanganan Sleep, Laptop Mati, & Gap Data

Saat laptop sleep, mati, atau kehilangan koneksi internet:
1. Siklus berikutnya otomatis mendeteksi selisih waktu terhadap `last_signal_cycle_ts` dan lompatan jam monotonic.
2. Periode tidak terpantau dicatat ke tabel SQLite `downtime_gaps` serta `bot_state` (`last_unmonitored_gap`, terlihat di dashboard halaman **Log & Error** serta **Kontrol & Semi**) dan mengirim notifikasi info.
3. Bot mengisi ulang candle tertutup ke cache lokal (`data/ohlcv/`) dan menyelesaikan evaluasi outcome sinyal tertunda (`+15m`, `+1h`, `+4h`, `+24h`, `+48h`).
4. Untuk evaluasi berkala setiap 50 sinyal (dengan bootstrap >= 10.000 resampel dan kesimpulan otomatis 3 tingkat), jalankan:
   ```bash
   ./run.sh report --forward
   ```
   Laporan tersimpan di `reports/forward_report.md` dan juga tampil di dashboard halaman **Forward Test (v3)**.
