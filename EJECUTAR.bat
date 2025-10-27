@echo off
cls
title QuantumLeap Trader
color 0A

echo.
echo ============================================
echo   QUANTUMLEAP TRADER
echo   Dashboard de Trading con IA
echo ============================================
echo.

REM Cambiar al directorio del script
cd /d "%~dp0"

REM Verificar si existe app.py
if not exist "app.py" (
    echo [ERROR] No se encuentra app.py
    echo.
    echo Asegurate de ejecutar este script desde:
    echo %~dp0
    echo.
    pause
    exit /b 1
)

REM Verificar si existe el entorno virtual
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] No se encuentra el entorno virtual.
    echo.
    echo Creando entorno virtual...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual.
        echo Instala Python desde: https://www.python.org/downloads/
        pause
        exit /b 1
    )
    echo.
    echo Instalando dependencias (esto puede tardar 2-3 minutos)...
    venv\Scripts\pip.exe install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] No se pudieron instalar las dependencias.
        pause
        exit /b 1
    )
    echo.
    echo [OK] Instalacion completada!
    echo.
)

REM Verificar e instalar nuevas dependencias
echo Verificando dependencias...
"%~dp0venv\Scripts\pip.exe" install -q requests python-telegram-bot 2>nul

REM Ejecutar Streamlit usando el Python del venv directamente
echo [1/1] Iniciando QuantumLeap Trader...
echo.
echo  * Abriendo en: http://localhost:8501
echo  * Para detener: Presiona Ctrl+C
echo.
echo ============================================
echo.

REM Usar la ruta completa al Python del venv
"%~dp0venv\Scripts\python.exe" -m streamlit run app.py

echo.
echo ============================================
echo   Aplicacion detenida
echo ============================================
pause

