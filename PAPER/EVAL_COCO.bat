@echo off
REM ===== ARTICULO IEEE Access - Evaluacion unificada con pycocotools + IC bootstrap =====
REM Reevalua los 9 modelos E1 (particion por mazorca) con pycocotools y calcula IC 95 % por bootstrap.
REM Si el Experimento A ya termino, evalua tambien sus modelos (particion aleatoria).
REM Todo se guarda en PAPER\results\eval_coco y PAPER\runs\eval_coco. La tesis solo se LEE.
REM Uso:  "...\moniliasis_cacao_edge\PAPER\EVAL_COCO.bat"        (unos 15-30 min con GPU)
cd /d "%~dp0.."
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
python -c "import pycocotools, tabulate, scipy" 2>nul || pip install pycocotools tabulate scipy
echo ===== Modelos E1 con particion por mazorca =====
python PAPER\scripts\b1_eval_coco.py --n-boot 1000
if errorlevel 1 (echo Error en la evaluacion & pause & exit /b 1)
if exist PAPER\results\exp_A_fuga\runs_random.jsonl (
  echo ===== Modelos del Experimento A (particion aleatoria) =====
  python PAPER\scripts\b1_eval_coco.py --runs PAPER\results\exp_A_fuga\runs_random.jsonl --data PAPER\data\random_s0\data.yaml --tag random_s0 --n-boot 1000
)
echo ===== Bootstrap jerarquico (semillas + imagenes) =====
python PAPER\scripts\b2_hier_boot.py
echo.
echo Listo. Resultados en PAPER\results\eval_coco\  (resumen_eval_coco.md, jerarquico\resumen_jerarquico.md y tablas\)
pause
