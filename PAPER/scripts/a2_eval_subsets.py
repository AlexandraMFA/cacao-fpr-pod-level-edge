"""Exp. A - Paso 3: evalua cada modelo entrenado con la particion aleatoria en
(i) la prueba completa, (ii) la parte FUGADA (su mazorca tiene fotos en entrenamiento) y
(iii) la parte LIMPIA (mazorca nunca vista). Mismo modelo, misma configuracion de evaluacion.

    python PAPER/scripts/a2_eval_subsets.py
Salida: PAPER/results/exp_A_fuga/a2_subconjuntos.jsonl
"""
import json
from pathlib import Path

from ultralytics import YOLO

from paper_common import P_DATA, P_RUNS, RANDOM_TAG, exp_dir
from common import CORE_CLASSES, class_names


def mdict(m, names):
    b = m.box
    pc = {names[int(c)]: dict(P=float(b.p[j]), R=float(b.r[j]), AP50=float(b.ap50[j]), AP50_95=float(b.ap[j]))
          for j, c in enumerate(b.ap_class_index)}
    core = [v["AP50_95"] for k, v in pc.items() if k in CORE_CLASSES]
    return dict(P=float(b.mp), R=float(b.mr), mAP50=float(b.map50), mAP50_95=float(b.map),
                mAP50_95_core=sum(core) / len(core) if core else None, per_class=pc)


def main():
    o = exp_dir()
    names = class_names()
    log = o / "runs_random.jsonl"
    runs = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
    outf = o / "a2_subconjuntos.jsonl"
    done = {(json.loads(l)["run"], json.loads(l)["subconjunto"]) for l in outf.read_text(encoding="utf-8").splitlines()
            if l.strip()} if outf.exists() else set()
    base = P_DATA / RANDOM_TAG
    for r in runs:
        w = Path(r["weights"])
        if not w.exists():
            w = P_RUNS / "train" / r["run"] / "weights" / "best.pt"
        model = YOLO(w)
        for sub, yaml in (("completa", "data.yaml"), ("fugada", "data_test_fugada.yaml"), ("limpia", "data_test_limpia.yaml")):
            if (r["run"], sub) in done:
                continue
            m = model.val(data=str(base / yaml), split="test", imgsz=r["imgsz"], batch=16, conf=0.001, iou=0.7,
                          device=0, plots=False, verbose=False, project=str(P_RUNS / "eval_expA"),
                          name=f"{r['run']}_{sub}", exist_ok=True)
            rec = dict(run=r["run"], model=r["model"], seed=r["seed"], subconjunto=sub, **mdict(m, names))
            with open(outf, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{r['run']:40s} {sub:9s} mAP50-95(h0-m3)={rec['mAP50_95_core']:.3f} "
                  f"m1={rec['per_class'].get('m1', {}).get('AP50_95', float('nan')):.3f}")
    print("Listo ->", outf)


if __name__ == "__main__":
    main()
