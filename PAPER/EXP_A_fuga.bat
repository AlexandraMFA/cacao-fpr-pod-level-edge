@echo off
REM ===== ARTICULO IEEE Access - Experimento A: efecto de la fuga de datos =====
REM Compara la particion ALEATORIA POR IMAGEN con la particion POR MAZORCA (ya entrenada en la tesis, E1).
REM TODO se guarda dentro de PAPER\ (data, runs, results). La tesis solo se LEE.
REM Uso desde Anaconda Prompt (en cualquier carpeta):
REM    "...\moniliasis_cacao_edge\PAPER\EXP_A_fuga.bat"       -> 3 semillas (9 entrenamientos, ~9 h con RTX 3060)
REM    "...\moniliasis_cacao_edge\PAPER\EXP_A_fuga.bat" 0     -> solo semilla 0 (3 entrenamientos, ~3 h)
REM Se puede cortar con Ctrl+C y volver a ejecutar: salta lo que ya esta hecho.
cd /d "%~dp0.."
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
python -c "import scipy, pandas, tabulate" 2>nul || pip install scipy pandas tabulate
set SEEDS=%*
if "%SEEDS%"=="" set SEEDS=0 1 2
echo ===== Paso 1: particion aleatoria por imagen (PAPER\data\random_s0) =====
if not exist PAPER\data\random_s0\data.yaml python PAPER\scripts\a1_make_random_split.py --seed 0
if errorlevel 1 (echo Error en la particion & pause & exit /b 1)
echo ===== Paso 2: entrenamiento (semillas %SEEDS%) en PAPER\runs =====
python PAPER\scripts\a_train.py --seeds %SEEDS%
if errorlevel 1 (echo Error en el entrenamiento & pause & exit /b 1)
echo ===== Paso 3: evaluacion en prueba completa / fugada / limpia =====
python PAPER\scripts\a2_eval_subsets.py
echo ===== Paso 4: tablas y estadistica =====
python PAPER\scripts\a3_summarize.py
echo.
echo Listo. Resultados en PAPER\results\exp_A_fuga  (resumen_expA.md y tablas\)
pause
