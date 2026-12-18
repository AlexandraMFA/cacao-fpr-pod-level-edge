"""Paso 0 - Verifica el entorno: Python, PyTorch, CUDA (GPU) y Ultralytics.

    python scripts/00_check_env.py
"""
import platform
import sys

print("Python      :", sys.version.split()[0], "|", platform.platform())
import os
env = os.environ.get("CONDA_DEFAULT_ENV", "?")
print("Entorno conda:", env)
if env != "moniliasis":
    print("*** ATENCION: no estas en el entorno 'moniliasis'. Ejecuta: conda activate moniliasis")
try:
    import torch
    print("PyTorch     :", torch.__version__)
    print("CUDA activo :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU         :", torch.cuda.get_device_name(0))
        print("VRAM (GB)   :", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    else:
        print("\n*** ATENCION: PyTorch NO ve la GPU. El entrenamiento sera ~30-50 veces mas lento.")
        print("*** Reinstala PyTorch con CUDA (ver README, paso 3).")
except ImportError:
    print("PyTorch no instalado (ver README, paso 3).")
try:
    import ultralytics
    print("Ultralytics :", ultralytics.__version__)
    v = tuple(int(x) for x in ultralytics.__version__.split(".")[:2])
    if v < (8, 4):
        print("*** ATENCION: YOLO26 requiere ultralytics >= 8.4.0 -> pip install -U \"ultralytics>=8.4.0\"")
except ImportError:
    print("Ultralytics no instalado (ver README, paso 4).")
for mod in ("cv2", "pandas", "PIL", "numpy", "requests", "matplotlib"):
    try:
        m = __import__(mod)
        print(f"{mod:11s} :", getattr(m, "__version__", "ok"))
    except Exception as e:
        print(f"{mod:11s} : ERROR -> {type(e).__name__}: {e}")
