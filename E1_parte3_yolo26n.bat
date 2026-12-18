@echo off
REM ===== E1 - Parte 3 de 3: yolo26n con 3 semillas (aprox. 4-6 h) =====
REM Ejecutar desde Anaconda Prompt:  E1_parte3_yolo26n.bat
cd /d "%~dp0"
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
echo Inicio: %date% %time%
python scripts\04_train.py --suite E1 --models yolo26n.pt --seeds 0 1 2
echo Fin: %date% %time%
pause
