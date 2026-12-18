@echo off
REM ===== ARTICULO IEEE Access - Evalua la cuantizacion NCNN (laptop + Raspberry Pi) =====
REM Antes: copia la carpeta results\RPi4B de la Pi a PAPER\results\edge_quant\RPi4B
cd /d "%~dp0.."
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
python PAPER\scripts\c3_eval_quant.py
echo.
echo Listo. Resultados: PAPER\results\edge_quant\resumen_edge_quant.md
pause
