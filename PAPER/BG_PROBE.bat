@echo off
REM ===== ARTICULO IEEE Access - Prueba de atajo por fondo =====
REM A) Clasificadores que solo ven el fondo / solo la mazorca (3 semillas, ~20-30 min con GPU)
REM B) Detectores E1 (sin reentrenar) con el fondo o la mazorca tapados (~5-10 min)
REM Todo queda en PAPER. La tesis solo se LEE.
REM Uso: "...\PAPER\BG_PROBE.bat"   o   "...\PAPER\BG_PROBE.bat --skip-a"  (solo B)
cd /d "%~dp0.."
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
python -c "import pycocotools, tabulate" 2>nul || pip install pycocotools tabulate
python PAPER\scripts\d1_background_probe.py %*
echo.
echo Listo. Resultados: PAPER\results\bg_probe\resumen_bg_probe.md
pause
