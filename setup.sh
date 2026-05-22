#!/usr/bin/env bash
# arbtrader bootstrap — run from project root:  bash setup.sh
set -eo pipefail

cd "$(dirname "$0")"

# ---------- pick a usable Python ----------
# Python 3.14 is too new for many packages (no wheels yet). Prefer 3.12, then 3.13, then 3.11.
PICK=""
for CAND in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$CAND" >/dev/null 2>&1; then
        VERSION=$("$CAND" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "")
        case "$VERSION" in
            3.10|3.11|3.12|3.13)
                PICK="$CAND"
                break
                ;;
        esac
    fi
done

if [ -z "$PICK" ]; then
    echo "ERROR: no compatible Python found (need 3.10, 3.11, 3.12, or 3.13)."
    echo "Your system python3 is $(python3 --version 2>&1)."
    echo ""
    echo "Install Python 3.12 with Homebrew:"
    echo "    brew install python@3.12"
    echo "Then re-run:  bash setup.sh"
    exit 1
fi

echo "==> Using $PICK ($($PICK --version))"

# ---------- nuke any broken venv ----------
if [ -d ".venv" ]; then
    if [ ! -f ".venv/bin/activate" ]; then
        echo "==> Found broken .venv (no activate script), removing"
        rm -rf .venv
    else
        VENV_PY=$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "bad")
        PICK_PY=$("$PICK" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
        if [ "$VENV_PY" != "$PICK_PY" ]; then
            echo "==> Existing .venv uses Python $VENV_PY but we need $PICK_PY — rebuilding"
            rm -rf .venv
        else
            echo "==> Reusing existing .venv (Python $VENV_PY)"
        fi
    fi
fi

# ---------- create venv if missing ----------
if [ ! -d ".venv" ]; then
    echo "==> Creating virtualenv at .venv"
    "$PICK" -m venv .venv
fi

# ---------- install deps ----------
echo "==> Installing dependencies (takes ~1 min, output below)"
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# ---------- finalize ----------
if [ ! -f ".env" ]; then
    echo "==> Creating .env from template"
    cp .env.example .env
fi
mkdir -p data

cat <<EOF

============================================================
 arbtrader setup complete.
============================================================

 NEXT STEPS:
   1. Edit .env and add your TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID
      - @BotFather → bot token
      - @userinfobot → your chat id
   2. (Optional) Add FRED_API_KEY for macro overlay

 RUN THE DASHBOARD:
   source .venv/bin/activate
   streamlit run app.py

 RUN THE ALERT SCANNER (separate terminal):
   source .venv/bin/activate
   python run_scanner.py

EOF
