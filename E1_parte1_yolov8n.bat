@echo off
REM ===== E1 - Parte 1 de 3: yolov8n con 3 semillas (aprox. 4-6 h) =====
REM Ejecutar desde Anaconda Prompt:  E1_parte1_yolov8n.bat
cd /d "%~dp0"
call conda activate moniliasis
if errorlevel 1 (echo No se pudo activar el entorno moniliasis & pause & exit /b 1)
echo Inicio: %date% %time%
python scripts\04_train.py --suite E1 --models yolov8n.pt --seeds 0 1 2
echo Fin: %date% %time%
pause
