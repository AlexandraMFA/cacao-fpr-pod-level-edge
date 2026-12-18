"""Evaluacion unificada con pycocotools + IC por bootstrap de imagenes (ARTICULO, carpeta PAPER).

Para cada modelo entrenado:
  1) Ultralytics model.val(save_json=True) genera las predicciones del conjunto de prueba (mismo
     preprocesado que en la tesis: 640 px, conf 0.001, IoU NMS 0.7, lote 16).
  2) La verdad de terreno se convierte a formato COCO (tamano de imagen corregido por EXIF, igual que Ultralytics).
  3) pycocotools (COCOeval) calcula AP50-95 y AP50 por estadio  -> evaluador de REFERENCIA del articulo.
  4) Bootstrap de imagenes (1000 remuestreos, los mismos para todos los modelos) con el algoritmo exacto de
     COCOeval.accumulate: IC 95 % por estadio, mAP (h0-m3), recall de m1 con precision >= 0.80 y deteccion
     binaria enferma (m1-m3) vs sana (h0).
  5) Resumen: COCO vs Ultralytics por corrida, media +- DE por modelo (3 semillas), IC con promedio de semillas
     y diferencias pareadas entre modelos.

De la tesis solo se leen results/runs.jsonl, los pesos best.pt y data/grouped_s0 (no se escribe nada alli).

    python PAPER/scripts/b1_eval_coco.py                       # E1 con particion por mazorca (9 modelos)
    python PAPER/scripts/b1_eval_coco.py --n-boot 200          # prueba rapida
    python PAPER/scripts/b1_eval_coco.py --runs PAPER/results/exp_A_fuga/runs_random.jsonl ^
           --data PAPER/data/random_s0/data.yaml --tag random_s0   # modelos del Experimento A
Salida: PAPER/results/eval_coco/<tag>/
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from paper_common import P_RUNS, PROJECT, exp_dir
from common import CORE_CLASSES, DATA, RESULTS, class_names, label_of, list_images, read_yolo
from coco_boot import BootCache, boot_weights, ci, coco_from_dict, p_boot, per_class_from_eval, run_cocoeval

MODELS = ["yolov8n", "yolo11n", "yolo26n"]


def yaml_test_dir(data_yaml: Path) -> Path:
    root, test = None, "test/images"
    for line in Path(data_yaml).read_text(encoding="utf-8").splitlines():
        if line.startswith("path:"):
            root = Path(line.split(":", 1)[1].strip())
        if line.startswith("test:"):
            test = line.split(":", 1)[1].strip()
    return (root / test) if root else Path(data_yaml).parent / test


def build_gt(imgs, names):
    from ultralytics.data.utils import exif_size
    images, anns, stem2id, aid = [], [], {}, 1
    build_gt.rotadas = 0
    for i, p in enumerate(imgs, 1):
        with Image.open(p) as im:
            w, h = exif_size(im)                      # (ancho, alto) tras la orientacion EXIF, como Ultralytics
            build_gt.rotadas += int(im.getexif().get(274, 1) not in (1, None))
        images.append(dict(id=i, file_name=p.name, width=w, height=h))
        stem2id[p.stem] = i
        for c, cx, cy, bw, bh in read_yolo(label_of(p)):
            x, y, ww, hh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
            anns.append(dict(id=aid, image_id=i, category_id=int(c) + 1, bbox=[x, y, ww, hh], area=ww * hh, iscrowd=0))
            aid += 1
    cats = [dict(id=k + 1, name=n) for k, n in enumerate(names)]
    return dict(images=images, annotations=anns, categories=cats), stem2id


def to_binary(gt, dets, names):
    """sana (h0) = 1, enferma (m1, m2, m3) = 2; se descartan las demas clases (m4)."""
    cmap = {names.index("h0") + 1: 1, **{names.index(c) + 1: 2 for c in ("m1", "m2", "m3") if c in names}}
    anns = [dict(a, category_id=cmap[a["category_id"]]) for a in gt["annotations"] if a["category_id"] in cmap]
    g = dict(images=gt["images"], annotations=anns, categories=[dict(id=1, name="sana"), dict(id=2, name="enferma")])
    d = [dict(x, category_id=cmap[x["category_id"]]) for x in dets if x["category_id"] in cmap]
    return g, d


def load_preds(pred_json: Path, stem2id: dict):
    raw = json.loads(pred_json.read_text(encoding="utf-8"))
    off = 1 if raw and min(r["category_id"] for r in raw) == 0 else 0      # Ultralytics: 0-based o 1-based
    out, miss = [], 0
    for r in raw:
        stem = Path(r["file_name"]).stem if "file_name" in r else str(r["image_id"])
        iid = stem2id.get(stem)
        if iid is None:
            miss += 1
            continue
        out.append(dict(image_id=iid, category_id=int(r["category_id"]) + off, bbox=r["bbox"], score=float(r["score"])))
    return out, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS / "runs.jsonl"), help="registro de corridas (por defecto E1 de la tesis)")
    ap.add_argument("--data", default=str(DATA / "grouped_s0" / "data.yaml"))
    ap.add_argument("--tag", default="grouped_s0")
    ap.add_argument("--suite", default="E1")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--pmin", type=float, default=0.80)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    from ultralytics import YOLO
    names = class_names()
    core_ids = [names.index(c) for c in CORE_CLASSES]
    k_m1 = names.index("m1")
    out = exp_dir("eval_coco") / a.tag
    (out / "por_corrida").mkdir(parents=True, exist_ok=True)
    T = out / "tablas"; T.mkdir(exist_ok=True)

    runs = [json.loads(l) for l in Path(a.runs).read_text(encoding="utf-8").splitlines() if l.strip()]
    runs = [r for r in runs if r.get("suite") == a.suite and r.get("split", a.tag) == a.tag]
    if not runs:
        raise SystemExit(f"No hay corridas {a.suite} con particion {a.tag} en {a.runs}")
    imgs = list_images(yaml_test_dir(Path(a.data)))
    gt_dict, stem2id = build_gt(imgs, names)
    (out / f"gt_test_{a.tag}.json").write_text(json.dumps(gt_dict), encoding="utf-8")
    gt = coco_from_dict(gt_dict)
    W = boot_weights(len(imgs), a.n_boot, seed=0)
    print(f"{len(imgs)} imagenes de prueba ({build_gt.rotadas} con orientacion EXIF distinta de 1), "
          f"{len(gt_dict['annotations'])} objetos, {len(runs)} corridas, {a.n_boot} remuestreos")

    rows_cmp, rows_run, boots, chks = [], [], {}, []
    for r in sorted(runs, key=lambda x: (x["model"], x["seed"])):
        # La ruta registrada puede ser de otra carpeta (el proyecto se copio): se busca por nombre de corrida
        cands = [Path(r["weights"]), PROJECT / "runs" / "train" / r["run"] / "weights" / "best.pt",
                 P_RUNS / "train" / r["run"] / "weights" / "best.pt"]
        w = next((c for c in cands if c.exists()), None)
        if w is None:
            raise SystemExit(f"No encuentro los pesos de {r['run']} (buscado en: {', '.join(map(str, cands))})")
        m = YOLO(w).val(data=a.data, split="test", imgsz=r.get("imgsz", 640), batch=16, conf=0.001, iou=0.7,
                        device=a.device, save_json=True, plots=False, verbose=False,
                        project=str(P_RUNS / "eval_coco" / a.tag), name=r["run"], exist_ok=True)
        ultra = {names[int(c)]: float(m.box.ap[j]) for j, c in enumerate(m.box.ap_class_index)}
        pj = Path(m.save_dir) / "predictions.json"
        dets, miss = load_preds(pj, stem2id)
        E = run_cocoeval(gt, dets)
        pc = per_class_from_eval(E)
        bc = BootCache(E)
        full = bc.ap()                                              # K x T, debe coincidir con pycocotools
        chk = max(abs(np.nanmean(full[k]) - pc[cid]["AP50_95"]) for k, cid in enumerate(bc.cat_ids)
                  if not np.isnan(pc[cid]["AP50_95"]))
        gb, db = to_binary(gt_dict, dets, names)
        Eb = run_cocoeval(coco_from_dict(gb), db)
        bcb = BootCache(Eb)
        kb = bcb.cat_ids.index(2)
        rec = dict(run=r["run"], model=r["model"], seed=r["seed"], n_pred=len(dets), pred_sin_imagen=miss,
                   verificacion_boot_vs_pycocotools=chk,
                   coco={names[cid - 1]: pc[cid] for cid in pc},
                   ultralytics_AP50_95=ultra,
                   coco_mAP50_95_core=float(np.mean([pc[i + 1]["AP50_95"] for i in core_ids])),
                   coco_mAP50_core=float(np.mean([pc[i + 1]["AP50"] for i in core_ids])),
                   m1_recall_at_P=bc.recall_at_precision(bc.cat_ids.index(k_m1 + 1), a.pmin),
                   enferma_AP50=float(np.nanmean(bcb.ap()[kb, 0])),
                   enferma_recall_at_P=bcb.recall_at_precision(kb, a.pmin))
        chks.append(chk)
        (out / "por_corrida" / f"{r['run']}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        # bootstrap
        kidx = [bc.cat_ids.index(i + 1) for i in range(len(names)) if (i + 1) in bc.cat_ids]
        ap95 = np.zeros((a.n_boot, len(names))); ap50 = np.zeros((a.n_boot, len(names)))
        rp = np.zeros(a.n_boot); eb = np.zeros(a.n_boot); er = np.zeros(a.n_boot)
        for b, wb in enumerate(W):
            A_ = bc.ap(wb)
            ap95[b] = [np.nanmean(A_[k]) if not np.all(np.isnan(A_[k])) else np.nan for k in kidx]
            ap50[b] = [A_[k, 0] for k in kidx]
            rp[b] = bc.recall_at_precision(bc.cat_ids.index(k_m1 + 1), a.pmin, wb)
            eb[b] = bcb.ap(wb)[kb, 0]
            er[b] = bcb.recall_at_precision(kb, a.pmin, wb)
        core = np.nanmean(ap95[:, core_ids], axis=1)
        np.savez_compressed(out / "por_corrida" / f"{r['run']}_boot.npz", ap95=ap95, ap50=ap50, core=core,
                            m1_rp=rp, enf_ap50=eb, enf_rp=er)
        boots[(r["model"], r["seed"])] = dict(core=core, m1=ap95[:, k_m1], m1_rp=rp, enf=eb,
                                              **{f"AP_{n}": ap95[:, i] for i, n in enumerate(names)})
        for n in names:
            rows_cmp.append(dict(run=r["run"], clase=n, ultralytics=ultra.get(n), pycocotools=rec["coco"][n]["AP50_95"],
                                 diferencia=(rec["coco"][n]["AP50_95"] - ultra[n]) if n in ultra else None))
        rows_run.append(dict(model=r["model"], seed=r["seed"], mAP_core=rec["coco_mAP50_95_core"],
                             mAP50_core=rec["coco_mAP50_core"], m1_rp=rec["m1_recall_at_P"],
                             enf_AP50=rec["enferma_AP50"], enf_rp=rec["enferma_recall_at_P"],
                             **{f"AP_{n}": rec["coco"][n]["AP50_95"] for n in names}))
        print(f"{r['run']:40s} COCO mAP(h0-m3)={rec['coco_mAP50_95_core']:.3f}  m1={rec['coco']['m1']['AP50_95']:.3f} "
              f"(Ultralytics m1={ultra.get('m1', float('nan')):.3f})  m1 R@P>={a.pmin}={rec['m1_recall_at_P']:.2f}  "
              f"[verif. {chk:.1e}, sin imagen {miss}]")

    # ---------------- tablas
    cmp_df = pd.DataFrame(rows_cmp); cmp_df.to_csv(T / "coco_vs_ultralytics.csv", index=False)
    run_df = pd.DataFrame(rows_run); run_df.to_csv(T / "coco_por_corrida.csv", index=False)
    ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"
    cols = ["mAP_core", "mAP50_core"] + [f"AP_{n}" for n in CORE_CLASSES] + ["m1_rp", "enf_AP50", "enf_rp"]
    by_model = run_df.groupby("model")[cols].agg(ms).reindex([m for m in MODELS if m in set(run_df.model)])
    by_model.to_csv(T / "coco_media_de_por_modelo.csv")

    # IC con promedio de semillas (variabilidad de las imagenes de prueba) y diferencias pareadas
    metrics = ["core"] + [f"AP_{n}" for n in CORE_CLASSES] + ["m1_rp", "enf"]
    seedavg = {}
    rows_ci = []
    for mdl in [m for m in MODELS if any(k[0] == m for k in boots)]:
        ks = [k for k in boots if k[0] == mdl]
        seedavg[mdl] = {me: np.nanmean([boots[k][me] for k in ks], axis=0) for me in metrics}
        pt = run_df[run_df.model == mdl]
        point = dict(core=pt.mAP_core.mean(), m1_rp=pt.m1_rp.mean(), enf=pt.enf_AP50.mean(),
                     **{f"AP_{n}": pt[f"AP_{n}"].mean() for n in CORE_CLASSES})
        for me in metrics:
            lo, hi = ci(seedavg[mdl][me])
            rows_ci.append(dict(modelo=mdl, metrica=me, n_semillas=len(ks), estimacion=point[me], ic95_inf=lo, ic95_sup=hi))
    ci_df = pd.DataFrame(rows_ci); ci_df.to_csv(T / "coco_ic95_bootstrap.csv", index=False)
    rows_d = []
    for m1_, m2_ in itertools.combinations(list(seedavg), 2):
        for me in ("core", "AP_m1", "m1_rp", "enf"):
            d = seedavg[m1_][me] - seedavg[m2_][me]
            lo, hi = ci(d)
            rows_d.append(dict(comparacion=f"{m1_} - {m2_}", metrica=me, diferencia_media=float(np.nanmean(d)),
                               ic95_inf=lo, ic95_sup=hi, p_bootstrap=p_boot(d)))
    d_df = pd.DataFrame(rows_d); d_df.to_csv(T / "coco_diferencias_pareadas.csv", index=False)

    def md(df, index=False):
        try:
            return df.to_markdown(index=index, floatfmt=".4f")
        except Exception:
            return df.to_string(index=index)
    cmp_core = cmp_df[cmp_df.clase.isin(CORE_CLASSES)]
    lines = [f"# Evaluacion unificada con pycocotools — {a.tag}\n",
             f"- {len(imgs)} imagenes de prueba ({build_gt.rotadas} con orientacion EXIF distinta de 1); {len(runs)} corridas; "
             f"{a.n_boot} remuestreos bootstrap de imagenes (semilla 0).",
             f"- Diferencia pycocotools − Ultralytics en AP50-95 por estadio (h0–m3): media {cmp_core.diferencia.mean():+.4f}, "
             f"maxima absoluta {cmp_core.diferencia.abs().max():.4f}.",
             f"- Verificacion bootstrap vs pycocotools (debe ser ~0): max {max(chks):.1e}.\n",
             "## Media ± DE por modelo (semillas), pycocotools\n", md(by_model, index=True), "",
             "## IC 95 % bootstrap (promedio de semillas por remuestreo)\n", md(ci_df), "",
             "## Diferencias pareadas entre modelos (mismos remuestreos)\n", md(d_df), "",
             "## pycocotools vs Ultralytics por corrida y estadio\n", md(cmp_df), ""]
    (out / "resumen_eval_coco.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:4]))
    print("\nListo ->", out)


if __name__ == "__main__":
    main()
