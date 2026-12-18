@echo off
REM ===== ARTICULO IEEE Access - Cuantizacion NCNN FP32 / FP16 / INT8 (parte laptop) =====
REM 1) Exporta los 9 modelos E1 (3 modelos x 3 semillas) a NCNN FP32 y FP16 y, si estan las herramientas de NCNN
REM    en PAPER\tools\ncnn, a INT8 con dos calibraciones (random y m1rich). Arma PAPER\edge_quant_kit.
REM 2) Mide la precision de todas las variantes en la laptop con el mismo codigo que usara la Raspberry Pi.
REM 3) Evalua con pycocotools lo que haya (laptop y, si ya se copio, la Raspberry Pi).
REM Todo queda en PAPER. La tesis solo se LEE.   Uso: "...\PAPER\EDGE_Q_laptop.bat"   (unos 40-90 min)
cd /d "%~dp0.."
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
python -c "import ncnn, pycocotools, tabulate" 2>nul || pip install ncnn pycocotools tabulate
echo ===== 1) Exportacion y kit =====
python PAPER\scripts\c1_build_quant_kit.py %*
if errorlevel 1 (echo Error al armar el kit & pause & exit /b 1)
echo ===== 2) Precision en la laptop (mismo codigo que en la Pi) =====
python PAPER\scripts\c2_quant_bench.py --label Laptop-x86 --models-dir PAPER\edge_quant_kit\models --images data\grouped_s0\test\images --out PAPER\results\edge_quant --threads 8 --no-latency
if errorlevel 1 (echo Error en la medicion & pause & exit /b 1)
echo ===== 3) Evaluacion pycocotools =====
python PAPER\scripts\c3_eval_quant.py
echo.
echo Listo. Copia PAPER\edge_quant_kit a la Raspberry Pi y ejecuta alli:  bash run_quant_pi.sh
echo Resultados de la laptop: PAPER\results\edge_quant\resumen_edge_quant.md
pause
