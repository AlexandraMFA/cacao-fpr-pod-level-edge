"""Rutas del ARTICULO (IEEE Access). Todo lo del articulo vive en moniliasis_cacao_edge/PAPER/,
separado de la tesis. De la tesis solo se LEEN: scripts/common.py, scripts/04_train.py,
data/official (dataset preparado) y results/runs.jsonl (E1 con particion por mazorca)."""
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]          # .../moniliasis_cacao_edge/PAPER
PROJECT = PAPER.parent                                # .../moniliasis_cacao_edge (tesis)
THESIS_SCRIPTS = PROJECT / "scripts"
if str(THESIS_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(THESIS_SCRIPTS))           # para importar common.py de la tesis (solo lectura)

P_DATA = PAPER / "data"                               # particiones propias del articulo
P_RUNS = PAPER / "runs"                               # entrenamientos y evaluaciones del articulo
P_RESULTS = PAPER / "results"                         # resultados del articulo
RANDOM_TAG = "random_s0"


def exp_dir(name: str = "exp_A_fuga") -> Path:
    d = P_RESULTS / name
    (d / "tablas").mkdir(parents=True, exist_ok=True)
    return d
