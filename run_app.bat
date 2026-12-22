@echo off
REM ====== Windows icin dashboard baslatici ======
REM Bu dosyaya cift tiklayarak ya da terminalde "run_app.bat" yazarak calistir.

cd /d "%~dp0"

REM PyTorch + XGBoost libomp cakismasi onlemi (zarari yok, guvenli)
set KMP_DUPLICATE_LIB_OK=TRUE
set OMP_NUM_THREADS=1
set TOKENIZERS_PARALLELISM=false

REM Sanal ortam yoksa uyar
if not exist ".venv\Scripts\python.exe" (
    echo HATA: .venv bulunamadi. Once kurulum yap:
    echo    python -m venv .venv
    echo    .venv\Scripts\activate
    echo    pip install -r requirements-lock.txt
    pause
    exit /b 1
)

echo Dashboard baslatiliyor... Tarayicida http://localhost:8501 acilacak.
.venv\Scripts\python.exe -m streamlit run app\dashboard.py

pause
