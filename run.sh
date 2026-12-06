#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Error: Virtualenv .venv tidak ditemukan di $VENV_PYTHON" >&2
  echo "Jalankan: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt" >&2
  exit 1
fi

HAS_CUSTOM_CONFIG=0
for arg in "$@"; do
  if [[ "$arg" == "--config" || "$arg" == --config=* ]]; then
    HAS_CUSTOM_CONFIG=1
    break
  fi
done

if [[ "$HAS_CUSTOM_CONFIG" -eq 0 && ! -f "$SCRIPT_DIR/config.yaml" && -f "$SCRIPT_DIR/config.example.yaml" ]]; then
  echo "Error: config.yaml belum dibuat. Salin config.portfolio.example.yaml (atau config.example.yaml) menjadi config.yaml terlebih dahulu." >&2
  exit 1
fi

if [[ $# -eq 0 ]]; then
  set -- signal
fi

if command -v systemd-inhibit >/dev/null 2>&1; then
  # Coba tahan sleep saat bot berjalan di laptop; fallback bila D-Bus logind tidak tersedia (mis. container).
  if systemd-inhibit --what=sleep --why="trading bot" "$VENV_PYTHON" -c "pass" >/dev/null 2>&1; then
    exec systemd-inhibit --what=sleep --why="trading bot" "$VENV_PYTHON" "$SCRIPT_DIR/main.py" "$@"
  fi
  echo "Peringatan: systemd-inhibit tidak tersedia pada sesi ini; menjalankan tanpa sleep lock." >&2
fi

exec "$VENV_PYTHON" "$SCRIPT_DIR/main.py" "$@"
