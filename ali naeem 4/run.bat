@echo off
title RansomShield - Ransomware Anomaly Detection
color 0B

echo.
echo ============================================================
echo   RansomShield - Zero-Day Ransomware Anomaly Detector
echo ============================================================
echo.

REM ── Check Python is available ────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.10 or later.
    pause
    exit /b 1
)

REM ── Install / verify dependencies ────────────────────────────
REM --prefer-binary: always download pre-built wheels, never compile from source
REM --quiet: suppress noisy output; errors still shown if install truly fails
echo [1/3] Checking dependencies...
pip install -r requirements.txt --prefer-binary --quiet 2>nul
echo       Done.
echo.

REM ── Run preprocessing pipeline if processed data is missing ──
if not exist "dataset_preprocessing\processed_dataset\X_train.csv" (
    echo [2/3] Processed data not found. Running preprocessing pipeline...
    echo       This may take 2-3 minutes on first run.
    echo.
    python -m dataset_preprocessing.run_pipeline
    if errorlevel 1 (
        echo [ERROR] Preprocessing failed. See output above.
        pause
        exit /b 1
    )
    echo.
) else (
    echo [2/3] Preprocessed data found. Skipping pipeline.
    echo.
)

REM ── Launch Flask web application ─────────────────────────────
echo [3/3] Starting Flask web application...
echo.
echo   Open your browser at:  http://127.0.0.1:5000
echo   Press Ctrl+C to stop the server.
echo.
echo ============================================================
echo.

python web_app\app.py

pause
