"""Paso 4 - Entrenamiento (E1 modelos, E2 resolucion, E3 escala) con varias semillas.

Cada corrida: entrena con un presupuesto fijo de epocas (sin early stopping), guarda
best.pt elegido en VALIDACION y lo evalua UNA vez en TEST. Registra todo en
results/runs.jsonl (si una corrida ya existe, la salta: puedes cortar y reanudar).

Ejemplos:
    python scripts/04_train.py --suite E1 --seeds 0 1 2
    python scripts/04_train.py --suite E2 --models yolo11n.pt --seeds 0 1 2
    python scripts/04_train.py --suite E3 --models yolo11s.pt --seeds 0 1 2
    python scripts/04_train.py --suite E1 --seeds 0 --epochs 3      # prueba rapida
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from common import CORE_CLASSES, DATA, EARLY_CLASS, RESULTS, RUNS, append_jsonl, class_names

SUITES = {
    "E1": dict(models=["yolov8n.pt", "yolo11n.pt", "yolo26n.pt"], imgsz=[640]),
    "E2": dict(models=["yolo11n.pt"], imgsz=[640, 960]),
    "E3": dict(models=["yolov8s.pt", "yolo11s.pt", "yolo26s.pt"], imgsz=[640]),
}


def metrics_dict(m, names):
    b = m.box
    out = dict(P=float(b.mp), R=float(b.mr), mAP50=float(b.map50), mAP50_95=float(b.map), per_class={})
    for j, c in enumerate(b.ap_class_index):
        out["per_class"][names[int(c)]] = dict(P=float(b.p[j]), R=float(b.r[j]),
                                               AP50=float(b.ap50[j]), AP50_95=float(b.ap[j]))
    core = [v["AP50_95"] for k, v in out["per_class"].items() if k in CORE_CLASSES]
    out["mAP50_95_core"] = sum(core) / len(core) if core else None   # h0-m3 (sin m4)
    out["speed_ms"] = {k: float(v) for k, v in m.speed.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "grouped_s0" / "data.yaml"))
    ap.add_argument("--suite", default="E1", choices=list(SUITES))
    ap.add_argument("--models", nargs="*", default=None, help="sobrescribe los modelos de la suite")
    ap.add_argument("--imgsz", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16, help="se divide entre 2 automaticamente a 960 px")
    ap.add_argument("--workers", type=int, default=4, help="en Windows, si se cuelga usa 0 o 2")
    ap.add_argument("--device", default="0")
    ap.add_argument("--cache", default="disk", choices=["disk", "ram", "none"],
                    help="disk: guarda las fotos ya redimensionadas (.npy) y acelera mucho cada epoca")
    ap.add_argument("--log", default=str(RESULTS / "runs.jsonl"))
    a = ap.parse_args()

    names = class_names()
    split_tag = Path(a.data).parent.name
    models = a.models or SUITES[a.suite]["models"]
    sizes = a.imgsz or SUITES[a.suite]["imgsz"]
    log = Path(a.log)
    done = {json.loads(l)["run"] for l in log.read_text(encoding="utf-8").splitlines() if l.strip()} if log.exists() else set()

    for w in models:
        for sz in sizes:
            for seed in a.seeds:
                run = f"{a.suite}_{Path(w).stem}_{sz}px_{split_tag}_s{seed}"
                if run in done:
                    print("ya existe, salto:", run)
                    continue
                batch = a.batch if sz <= 640 else max(2, a.batch // 2)
                model = YOLO(w)
                t0 = time.time()
                model.train(data=a.data, epochs=a.epochs, patience=a.epochs, imgsz=sz, batch=batch,
                            workers=a.workers, device=a.device, seed=seed,
                            cache=(False if a.cache == "none" else a.cache), deterministic=True,
                            project=str(RUNS / "train"), name=run, exist_ok=True, plots=True, verbose=False)
                wall = time.time() - t0
                save = Path(model.trainer.save_dir)
                res = pd.read_csv(save / "results.csv")
                res.columns = [c.strip() for c in res.columns]
                fit = 0.1 * res["metrics/mAP50(B)"] + 0.9 * res["metrics/mAP50-95(B)"]
                best_w = save / "weights" / "best.pt"
                best = YOLO(best_w)
                rec = dict(run=run, suite=a.suite, model=Path(w).stem, imgsz=sz, seed=seed, split=split_tag,
                           epochs=a.epochs, batch=batch, best_epoch=int(res.loc[fit.idxmax(), "epoch"]),
                           train_minutes=round(wall / 60, 1), weights=str(best_w),
                           weight_mb=round(best_w.stat().st_size / 2**20, 2))
                for split in ("val", "test"):
                    m = best.val(data=a.data, split=split, imgsz=sz, batch=batch, conf=0.001, iou=0.7,
                                 device=a.device, plots=(split == "test"), verbose=False,
                                 project=str(RUNS / "eval"), name=f"{run}_{split}", exist_ok=True)
                    rec[split] = metrics_dict(m, names)
                append_jsonl(log, rec)
                t = rec["test"]
                print(f"\n>>> {run}: test mAP50-95={t['mAP50_95']:.3f} (h0-m3: {t['mAP50_95_core']:.3f}) | "
                      f"{EARLY_CLASS} AP50-95={t['per_class'].get(EARLY_CLASS, {}).get('AP50_95', float('nan')):.3f} | "
                      f"{rec['train_minutes']} min\n")


if __name__ == "__main__":
    main()
