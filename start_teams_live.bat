@echo off
chcp 65001 >nul
title 聲影筆記 — Windows Teams 即時翻譯字幕啟動器
cd /d "%~dp0"

echo ========================================================
echo  聲影筆記 Teams 即時雙語翻譯字幕（Windows 啟動器）
echo ========================================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [錯誤] 找不到 Python，請先至 https://www.python.org/downloads/ 安裝 Python 3.10+（安裝時勾選 Add Python to PATH）
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/2] 首次啟動：建立輕量獨立環境並安裝 WASAPI 音訊擷取套件...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    pip install -q --upgrade pip
    pip install -q PyAudioWPatch requests numpy
) else (
    call .venv\Scripts\activate.bat
)

echo [2/2] 啟動置頂即時翻譯字幕視窗...
python teams_live_windows.py
pause
