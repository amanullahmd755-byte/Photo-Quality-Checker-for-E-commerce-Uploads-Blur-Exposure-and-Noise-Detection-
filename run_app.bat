@echo off
setlocal
cd /d "%~dp0"
title Photo Quality Checker - E-Commerce Uploads

echo ============================================================
echo   Photo Quality Checker for E-Commerce Uploads
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    echo Please install Python or Anaconda and try again.
    pause
    exit /b 1
)

if not exist "dataset\dataset_metadata.csv" (
    echo [INFO] Dataset not found. Generating 250 product images...
    python src\dataset_generator.py
    if errorlevel 1 (
        echo [ERROR] Failed to generate dataset.
        pause
        exit /b 1
    )
)

if not exist "models\svm_quality_model.pkl" (
    echo [INFO] Trained models not found. Running training pipeline...
    python src\train_and_evaluate.py
    if errorlevel 1 (
        echo [ERROR] Failed to train models.
        pause
        exit /b 1
    )
)

echo [INFO] Starting Streamlit web application...
echo [INFO] Press Ctrl+C in this window to stop the server.
echo.

python -m streamlit run app.py

if errorlevel 1 (
    echo.
    echo [ERROR] Application exited with an error.
    pause
    exit /b 1
)
