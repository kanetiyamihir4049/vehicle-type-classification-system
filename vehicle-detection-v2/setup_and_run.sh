#!/bin/bash
echo "============================================"
echo " Indian Road Vehicle Detection System"
echo " Setup and Launch Script"
echo "============================================"
echo

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python 3 not found. Please install Python 3.10+"
    exit 1
fi

echo "[1/3] Creating virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "Virtual environment created."
else
    echo "Virtual environment already exists."
fi

echo
echo "[2/3] Installing dependencies..."
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "Dependencies installed."

echo
echo "[3/3] Launching Streamlit app..."
echo
echo "============================================"
echo " App will open at: http://localhost:8501"
echo " Press CTRL+C to stop the app"
echo "============================================"
echo
streamlit run app.py
