"""Prueba de atajo por fondo (ARTICULO, carpeta PAPER). La tesis solo se LEE.

Pregunta: ¿los modelos reconocen el estadio por la MAZORCA o por el CONTEXTO (fondo, finca, camara, luz)?

Prueba A - ¿el fondo basta para adivinar el estadio?  (clasificadores YOLO11n-cls, 3 semillas)
  bg_only : se tapan con gris (114) todas las cajas anotadas -> el clasificador solo ve el fondo.
  obj_only: se tapa con gris todo lo que esta FUERA de las cajas -> solo ve la mazorca (referencia).
  geom_only: control; imagen gris con las cajas en negro -> solo ve el tamano, forma, numero y posicion de las
            cajas. Si acierta tanto como bg_only, la "pista" de bg_only es la silueta tapada, no el fondo.
  Etiqueta de la imagen = clase dominante de sus cajas. Particion por mazorca (grouped_s0), sin tocar la prueba.
  Metricas en prueba: exactitud, exactitud balanceada y F1 macro, con IC 95 % bootstrap; referencia: clase
  mayoritaria y azar balanceado (1/K).

Prueba B - ¿que miran los detectores ya entrenados?  (los 9 modelos E1, sin reentrenar)
  Imagenes de prueba en 3 versiones: original, sin_fondo (fuera de las cajas en gris) y sin_mazorca (cajas en gris).
  original vs sin_fondo: AP50-95 por estadio con pycocotools (misma verdad de terreno); bootstrap jerarquico.
  sin_mazorca: detecciones que sobreviven (conf >= 0.25) y si su clase coincide con la etiqueta tapada.
  Las tres versiones se re-codifican igual (JPEG calidad 95) para que la comparacion sea justa.

    python PAPER/scripts/d1_background_probe.py              # A + B
    python PAPER/scripts/d1_background_probe.py --skip-a     # solo B (unos minutos)
Salida: PAPER/results/bg_probe/  (resumen_bg_probe.md y tablas/)
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from paper_common import P_DATA, P_RUNS, PROJECT, exp_dir
from common import CORE_CLASSES, DATA, class_names, list_images, read_yolo
from coco_boot import BootCache, boot_weights, ci, coco_from_dict, p_boot, per_class_from_eval, run_cocoeval

MODELS = ["yolov8n", "yolo11n", "yolo26n"]
GRAY = 114


def imread(p):
    """Lectura segura con tildes en la ruta (Windows) y orientacion EXIF aplicada, como la verdad de terreno."""
    from PIL import Image, ImageOps
    with Image.open(p) as im:
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)


def imwrite(p, im, q=95):
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError(f"No se pudo codificar {p}")
    buf.tofile(str(p))


def boxes_px(lab, w, h):
    out = []
    for c, cx, cy, bw, bh in lab:
        x1, y1 = max(int(round((cx - bw / 2) * w)), 0), max(int(round((cy - bh / 2) * h)), 0)
        x2, y2 = min(int(round((cx + bw / 2) * w)), w), min(int(round((cy + bh / 2) * h)), h)
        out.append((int(c), x1, y1, x2, y2))
    return out


def masked(im, bx, mode):
    """mode: bg_only / sin_mazorca -> cajas en gris; obj_only / sin_fondo -> fuera de las cajas en gris."""
    if mode in ("bg_only", "sin_mazorca"):
        out = im.copy()
        for _, x1, y1, x2, y2 in bx:
            out[y1:y2, x1:x2] = GRAY
        return out
    if mode == "geom_only":                       # control: solo la forma/posicion de las cajas, sin pixeles reales
        out = np.full_like(im, GRAY)
        for _, x1, y1, x2, y2 in bx:
            out[y1:y2, x1:x2] = 0
        return out
    if mode in ("obj_only", "sin_fondo"):
        out = np.full_like(im, GRAY)
        for _, x1, y1, x2, y2 in bx:
            out[y1:y2, x1:x2] = im[y1:y2, x1:x2]
        return out
    return im


def split_items(split):
    d = DATA / "grouped_s0" / split
    items = []
    for p in list_images(d / "images"):
        lab = read_yolo(d / "labels" / (p.stem + ".txt"))
        if lab:
            items.append((p, lab))
    return items


def metrics_cls(y, yhat, K, n_boot=2000, seed=0):
    y, yhat = np.asarray(y), np.asarray(yhat)
    present = sorted(set(y))

    def stats(idx):
        yy, pp = y[idx], yhat[idx]
        acc = float(np.mean(yy == pp))
        rec = [np.mean(pp[yy == k] == k) for k in present if np.any(yy == k)]
        f1 = []
        for k in present:
            tp = np.sum((pp == k) & (yy == k)); fp = np.sum((pp == k) & (yy != k)); fn = np.sum((pp != k) & (yy == k))
            f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        return acc, float(np.mean(rec)), float(np.mean(f1))
    point = stats(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    B = np.array([stats(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    return point, B


# ----------------------------------------------------------------------------------------- Prueba A
def probe_a(a, names, T):
    from ultralytics import YOLO
    rows, per_img = [], []
    splits = {s: split_items(s) for s in ("train", "val", "test")}
    for mode in a.modes:
        root = P_DATA / "bg_probe" / mode
        if not (root / "test").exists():
            print(f"Creando imagenes {mode} ...", flush=True)
            for s, items in splits.items():
                for p, lab in items:
                    c = Counter(int(b[0]) for b in lab).most_common(1)[0][0]
                    im = imread(p); h, w = im.shape[:2]
                    out = masked(im, boxes_px(lab, w, h), mode)
                    d = root / s / names[c]; d.mkdir(parents=True, exist_ok=True)
                    imwrite(d / (p.stem + ".jpg"), cv2.resize(out, (320, int(round(320 * h / w)))))
        test = [(q, q.parent.name) for q in sorted((root / "test").rglob("*.jpg"))]
        y = [names.index(c) for _, c in test]
        K = len(set(y))
        for s in a.seeds:
            run = P_RUNS / "bg_probe" / f"{mode}_s{s}"
            wts = run / "weights" / "best.pt"
            if not wts.exists():
                print(f"Entrenando clasificador {mode} semilla {s} ...", flush=True)
                YOLO("yolo11n-cls.pt").train(data=str(root.resolve()), epochs=a.epochs, imgsz=224, device=a.device,
                                             seed=s, deterministic=True, project=str(P_RUNS / "bg_probe"),
                                             name=f"{mode}_s{s}", exist_ok=True, verbose=False, plots=False)
            m = YOLO(str(wts))
            yhat = []
            for i in range(0, len(test), 64):
                for r in m.predict([str(q) for q, _ in test[i:i + 64]], imgsz=224, device=a.device, verbose=False):
                    yhat.append(names.index(r.names[int(r.probs.top1)]))
            (acc, bacc, f1), B = metrics_cls(y, yhat, K)
            core_ids = {names.index(n) for n in CORE_CLASSES}
            keep = [i for i, t in enumerate(y) if t in core_ids]        # sin m4 (solo 2 imagenes de prueba)
            (_, bacc4, f14), B4 = metrics_cls([y[i] for i in keep], [yhat[i] for i in keep], 4)
            rows.append(dict(prueba=mode, semilla=s, n_test=len(y), exactitud=acc, exactitud_balanceada=bacc, f1_macro=f1,
                             bacc_ic95_inf=ci(B[:, 1])[0], bacc_ic95_sup=ci(B[:, 1])[1],
                             bacc_h0_m3=bacc4, bacc_h0_m3_ic95_inf=ci(B4[:, 1])[0], bacc_h0_m3_ic95_sup=ci(B4[:, 1])[1],
                             f1_macro_h0_m3=f14))
            for (q, c), ph in zip(test, yhat):
                per_img.append(dict(prueba=mode, semilla=s, imagen=q.name, real=c, predicha=names[ph]))
            print(f"  {mode} s{s}: exactitud {acc:.3f} | balanceada {bacc:.3f} | F1 macro {f1:.3f}", flush=True)
    cnt = Counter(c for _, c in test)
    maj = max(cnt.values()) / sum(cnt.values())
    df = pd.DataFrame(rows)
    df.to_csv(T / "a_clasificadores.csv", index=False)
    pd.DataFrame(per_img).to_csv(T / "a_predicciones.csv", index=False)
    pi = pd.DataFrame(per_img)
    conf = {m: pd.crosstab(pi[pi.prueba == m].real, pi[pi.prueba == m].predicha) for m in a.modes}
    for m, c in conf.items():
        c.to_csv(T / f"a_confusion_{m}.csv")
    # fraccion de la imagen tapada por las cajas (si es muy alta, queda poco fondo que "leer")
    frac = []
    for p, lab in splits["test"]:
        frac.append(sum(b[3] * b[4] for b in lab))
    return df, dict(clases_test=dict(cnt), mayoritaria=maj, azar_balanceado=1 / len(cnt),
                    area_cajas_media=float(np.mean(np.clip(frac, 0, 1))),
                    area_cajas_mediana=float(np.median(np.clip(frac, 0, 1)))), conf


# ----------------------------------------------------------------------------------------- Prueba B
def probe_b(a, names, T):
    from ultralytics import YOLO
    gtf = exp_dir("eval_coco") / "grouped_s0" / "gt_test_grouped_s0.json"
    if not gtf.exists():
        raise SystemExit(f"Falta {gtf}: ejecuta antes PAPER\\EVAL_COCO.bat")
    gt_dict = json.loads(gtf.read_text(encoding="utf-8"))
    gt = coco_from_dict(gt_dict)
    name2id = {Path(i["file_name"]).stem: i["id"] for i in gt_dict["images"]}
    items = split_items("test")
    conds = ("original", "sin_fondo", "sin_mazorca")
    dom = {}
    for c in conds:
        d = P_DATA / "bg_probe" / "test_det" / c
        if not d.exists() or len(list(d.glob("*.jpg"))) < len(items):
            d.mkdir(parents=True, exist_ok=True)
            print(f"Creando imagenes de prueba '{c}' ...", flush=True)
            for p, lab in items:
                im = imread(p); h, w = im.shape[:2]
                imwrite(d / (p.stem + ".jpg"), masked(im, boxes_px(lab, w, h), c))
    for p, lab in items:
        dom[p.stem] = Counter(int(b[0]) for b in lab).most_common(1)[0][0]
    W = boot_weights(len(gt_dict["images"]), a.n_boot, seed=0)
    core = [names.index(n) for n in CORE_CLASSES]
    rows, resid, boots = [], [], {}
    for mdl in MODELS:
        for s in a.seeds:
            run = f"E1_{mdl}_640px_grouped_s0_s{s}"
            wts = next((q for q in [PROJECT / "runs" / "train" / run / "weights" / "best.pt",
                                    P_RUNS / "train" / run / "weights" / "best.pt"] if q.exists()), None)
            if wts is None:
                print("No encuentro", run); continue
            m = YOLO(str(wts))
            for c in conds:
                files = sorted((P_DATA / "bg_probe" / "test_det" / c).glob("*.jpg"))
                dets = []
                for i in range(0, len(files), 16):
                    for f, r in zip(files[i:i + 16], m.predict([str(q) for q in files[i:i + 16]], imgsz=640, conf=0.001,
                                                               iou=0.7, max_det=300, device=a.device, verbose=False)):
                        b = r.boxes
                        for (x1, y1, x2, y2), sc, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                            dets.append(dict(image_id=name2id[f.stem], category_id=int(k) + 1, score=float(sc),
                                             bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], _stem=f.stem))
                if c in ("original", "sin_fondo"):
                    E = run_cocoeval(gt, [{k: v for k, v in d.items() if k != "_stem"} for d in dets])
                    pc = per_class_from_eval(E)
                    rec = dict(modelo=mdl, semilla=s, condicion=c,
                               mAP_core=float(np.mean([pc[k + 1]["AP50_95"] for k in core])),
                               **{f"AP_{n}": pc[names.index(n) + 1]["AP50_95"] for n in CORE_CLASSES})
                    rows.append(rec)
                    bc = BootCache(E)
                    kidx = {n: bc.cat_ids.index(names.index(n) + 1) for n in CORE_CLASSES}
                    bb = {"core": np.zeros(len(W)), "AP_m1": np.zeros(len(W))}
                    for j, wb in enumerate(W):
                        A_ = bc.ap(wb)
                        apc = {n: np.nanmean(A_[kidx[n]]) for n in CORE_CLASSES}
                        bb["core"][j] = np.nanmean(list(apc.values())); bb["AP_m1"][j] = apc["m1"]
                    boots[(mdl, s, c)] = bb
                    print(f"  {mdl} s{s} {c:12s} mAP={rec['mAP_core']:.3f}  m1={rec['AP_m1']:.3f}", flush=True)
                if c in ("original", "sin_mazorca"):
                    hi = [d for d in dets if d["score"] >= 0.25]
                    by = {}
                    for d in hi:
                        if d["score"] > by.get(d["_stem"], (0, None))[0]:
                            by[d["_stem"]] = (d["score"], d["category_id"] - 1)
                    n_img = len(name2id)
                    match = [by[k][1] == dom[k] for k in by]
                    resid.append(dict(modelo=mdl, semilla=s, condicion=c, det_conf025_por_imagen=len(hi) / n_img,
                                      imagenes_con_deteccion=len(by) / n_img,
                                      clase_top_coincide_con_etiqueta=float(np.mean(match)) if match else np.nan,
                                      n_imagenes_con_deteccion=len(by)))
                    print(f"  {mdl} s{s} {c:12s} {len(hi) / n_img:.2f} det/img (conf>=0.25) | "
                          f"{len(by)}/{n_img} imagenes con deteccion", flush=True)
    det = pd.DataFrame(rows); det.to_csv(T / "b_original_vs_sin_fondo.csv", index=False)
    res = pd.DataFrame(resid); res.to_csv(T / "b_sin_mazorca.csv", index=False)
    rng = np.random.default_rng(0)
    drows = []
    for mdl in MODELS:
        seeds = sorted(s for (m_, s, c) in boots if m_ == mdl and c == "original" and (m_, s, "sin_fondo") in boots)
        if not seeds:
            continue
        img_idx = rng.integers(0, a.n_boot, size=a.n_hier)
        for me, col in (("core", "mAP_core"), ("AP_m1", "AP_m1")):
            M = np.vstack([boots[(mdl, s, "sin_fondo")][me] - boots[(mdl, s, "original")][me] for s in seeds])
            si = rng.integers(0, len(seeds), size=(a.n_hier, len(seeds)))
            d = M[si, img_idx[:, None]].mean(1)
            g = det[det.modelo == mdl]
            o = g[g.condicion == "original"].sort_values("semilla")[col].values
            f = g[g.condicion == "sin_fondo"].sort_values("semilla")[col].values
            lo, hi = ci(d)
            drows.append(dict(modelo=mdl, metrica=me, original=o.mean(), sin_fondo=f.mean(), diferencia=(f - o).mean(),
                              ic95_inf=lo, ic95_sup=hi, p_bootstrap=p_boot(d)))
    dif = pd.DataFrame(drows); dif.to_csv(T / "b_diferencia_sin_fondo.csv", index=False)
    return det, res, dif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-hier", type=int, default=5000)
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--modes", nargs="+", default=["bg_only", "obj_only", "geom_only"])
    ap.add_argument("--skip-b", action="store_true")
    a = ap.parse_args()
    names = class_names()
    base = exp_dir("bg_probe"); T = base / "tablas"

    def md(x):
        try:
            return x.to_markdown(index=False, floatfmt=".3f")
        except Exception:
            return x.to_string(index=False)
    lines = ["# Prueba de atajo por fondo\n"]
    if not a.skip_b:
        det, res, dif = probe_b(a, names, T)
        lines += ["## B. Detectores E1 (sin reentrenar) con el fondo o la mazorca tapados\n",
                  "### Original vs sin fondo (AP50-95, pycocotools)\n", md(det), "",
                  "### Diferencia sin fondo - original (bootstrap jerarquico)\n", md(dif), "",
                  "### Sin mazorca: detecciones que sobreviven (conf >= 0.25)\n", md(res), ""]
    if not a.skip_a:
        df, info, conf = probe_a(a, names, T)
        summ = df.groupby("prueba")[["exactitud", "exactitud_balanceada", "bacc_h0_m3", "f1_macro_h0_m3"]].agg(["mean", "std"]).round(3)
        lines += ["## A. Clasificadores que solo ven el fondo (bg_only) o solo la mazorca (obj_only)\n",
                  f"- Prueba: {info['clases_test']}; clase mayoritaria = {info['mayoritaria']:.3f}; "
                  f"azar balanceado = {info['azar_balanceado']:.3f} (5 clases) / 0.250 (h0-m3).",
                  f"- Area media de la imagen cubierta por cajas: {info['area_cajas_media']:.2f} "
                  f"(mediana {info['area_cajas_mediana']:.2f}).\n",
                  md(df), "", "### Media y DE por prueba\n", summ.to_string(), "",
                  ]
        for m_, c_ in conf.items():
            lines += [f"### Matriz de confusion {m_} (3 semillas juntas; filas = real)\n", c_.to_string(), ""]
        (T / "a_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (base / "resumen_bg_probe.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nListo ->", base)


if __name__ == "__main__":
    main()
