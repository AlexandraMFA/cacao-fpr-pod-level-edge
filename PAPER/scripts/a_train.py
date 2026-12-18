"""Exp. A - Paso 2: entrena E1 (YOLOv8n, YOLO11n, YOLO26n) con la particion ALEATORIA, con la misma
configuracion que la particion por mazorca de la tesis (640 px, lote 16, 100 epocas, cache disco).
Reutiliza 04_train.py de la tesis, pero TODO se guarda en PAPER/ (runs/ y results/).

Reanudacion: si una corrida ya termino de entrenar (best.pt y las 100 epocas en results.csv) pero no llego
a registrarse (p. ej., se corto durante la evaluacion), NO se vuelve a entrenar: solo se evalua y se registra.

    python PAPER/scripts/a_train.py --seeds 0 1 2
"""
import json
import runpy
import sys
from pathlib import Path

from paper_common import P_DATA, P_RUNS, RANDOM_TAG, THESIS_SCRIPTS, exp_dir
import common                      # common.py de la tesis (ya en sys.path por paper_common)


def finish_trained_runs(seeds, data, log, epochs=100):
    """Evalua y registra las corridas entrenadas por completo que faltan en el registro."""
    import pandas as pd
    from ultralytics import YOLO
    lib = runpy.run_path(str(THESIS_SCRIPTS / "04_train.py"), run_name="lib")   # metrics_dict y SUITES de la tesis
    names = common.class_names()
    done = {json.loads(l)["run"] for l in log.read_text(encoding="utf-8").splitlines() if l.strip()} if log.exists() else set()
    for w in lib["SUITES"]["E1"]["models"]:
        for seed in seeds:
            run = f"E1_{Path(w).stem}_640px_{RANDOM_TAG}_s{seed}"
            save = P_RUNS / "train" / run
            best_w = save / "weights" / "best.pt"
            if run in done or not best_w.exists() or not (save / "results.csv").exists():
                continue
            res = pd.read_csv(save / "results.csv"); res.columns = [c.strip() for c in res.columns]
            if len(res) < epochs:
                continue                                    # entrenamiento incompleto: se rehace
            print(f"Reanudo {run}: ya entrenado ({len(res)} epocas), solo evaluo y registro")
            fit = 0.1 * res["metrics/mAP50(B)"] + 0.9 * res["metrics/mAP50-95(B)"]
            best = YOLO(best_w)
            rec = dict(run=run, suite="E1", model=Path(w).stem, imgsz=640, seed=int(seed), split=RANDOM_TAG,
                       epochs=epochs, batch=16, best_epoch=int(res.loc[fit.idxmax(), "epoch"]),
                       train_minutes=None, weights=str(best_w), weight_mb=round(best_w.stat().st_size / 2**20, 2),
                       nota="evaluado al reanudar; tiempo de entrenamiento no registrado")
            for split in ("val", "test"):
                m = best.val(data=str(data), split=split, imgsz=640, batch=16, conf=0.001, iou=0.7, device="0",
                             plots=(split == "test"), verbose=False, project=str(P_RUNS / "eval"),
                             name=f"{run}_{split}", exist_ok=True)
                rec[split] = lib["metrics_dict"](m, names)
            common.append_jsonl(log, rec)
            print(f">>> {run}: test mAP50-95 (h0-m3) = {rec['test']['mAP50_95_core']:.3f}")


if __name__ == "__main__":
    seeds = sys.argv[sys.argv.index("--seeds") + 1:] if "--seeds" in sys.argv else ["0", "1", "2"]
    common.RUNS = P_RUNS           # 04_train.py hace "from common import RUNS": se redirige a PAPER/runs
    log = exp_dir() / "runs_random.jsonl"
    data = P_DATA / RANDOM_TAG / "data.yaml"
    if not data.exists():
        sys.exit(f"No existe {data}. Ejecuta primero a1_make_random_split.py")
    finish_trained_runs(seeds, data, log)
    sys.argv = [str(THESIS_SCRIPTS / "04_train.py"), "--suite", "E1", "--data", str(data),
                "--seeds", *seeds, "--log", str(log)]
    runpy.run_path(sys.argv[0], run_name="__main__")
