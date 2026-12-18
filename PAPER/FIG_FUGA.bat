@echo off
REM ===== ARTICULO IEEE Access - Figura: ejemplo visual de fuga (1-3 min) =====
REM Solo LEE la tesis. Escribe en PAPER\manuscript\figs y PAPER\manuscript\fig_src\leak
REM Uso:  PAPER\FIG_FUGA.bat                       (eleccion automatica, 2 mazorcas m1)
REM       PAPER\FIG_FUGA.bat --groups g00232 g00272 (mazorcas elegidas por usted)
cd /d "%~dp0.."
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
python PAPER\scripts\f2_fig_leak.py %*
if errorlevel 1 (echo. & echo Hubo un error. Envie una captura de esta ventana. & pause & exit /b 1)
start "" "PAPER\manuscript\figs\fig_leak_example.png"
pause
