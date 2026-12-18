"""Evalua con pycocotools las predicciones NCNN FP32 / FP16 / INT8 de c2_quant_bench.py (ARTICULO, carpeta PAPER).

Lee  PAPER/results/edge_quant/<equipo>/preds/*.json  y  quant_<equipo>.jsonl  (laptop y/o Raspberry Pi) y la verdad
de terreno COCO creada por b1_eval_coco.py (eval_coco/grouped_s0/gt_test_grouped_s0.json).

Calcula por variante: AP50-95 por estadio, mAP (h0-m3), recall de m1 con precision >= 0.80 y AP50 enferma vs sana.
Perdida por cuantizacion = variante - FP32 del MISMO equipo, modelo y semilla (mismo codigo de inferencia), con
bootstrap jerarquico (semillas + imagenes, mismo remuestreo de imagenes para las variantes que se comparan).
Tambien compara FP32-NCNN con PyTorch (b1) y FP32 laptop vs FP32 Raspberry Pi.

    python PAPER/scripts/c3_eval_quant.py
Salida: PAPER/results/edge_quant/tablas/  y  resumen_edge_quant.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper_common import exp_dir
from common import CORE_CLASSES, class_names
from coco_boot import BootCache, boot_weights, ci, coco_from_dict, p_boot, per_class_from_eval, run_cocoeval
from b1_eval_coco import to_binary

MODELS = ["yolov8n", "yolo11n", "yolo26n"]
PREC_ORDER = ["fp32", "fp16", "int8-random", "int8-m1rich", "int8-nodfl", "int8-nohead"]


def merge_log(f: Path) -> dict:
    out = {}
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                out.setdefault(r["variant"], {}).update({k: v for k, v in r.items() if v is not None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-hier", type=int, default=5000)
    ap.add_argument("--pmin", type=float, default=0.80)
    a = ap.parse_args()

    names = class_names()
    k_m1 = names.index("m1")
    core_ids = [names.index(c) for c in CORE_CLASSES]
    base = exp_dir("edge_quant")
    T = base / "tablas"
    gtf = exp_dir("eval_coco") / "grouped_s0" / "gt_test_grouped_s0.json"
    if not gtf.exists():
        raise SystemExit(f"Falta {gtf}: ejecuta antes EVAL_COCO.bat")
    gt_dict = json.loads(gtf.read_text(encoding="utf-8"))
    gt = coco_from_dict(gt_dict)
    name2id = {Path(i["file_name"]).name: i["id"] for i in gt_dict["images"]}
    gb_dict, _ = to_binary(gt_dict, [], names)
    gtb = coco_from_dict(gb_dict)
    W = boot_weights(len(gt_dict["images"]), a.n_boot, seed=0)
    rng = np.random.default_rng(0)

    rows, boots, lat_rows = [], {}, []
    for dev in sorted(d for d in base.iterdir() if (d / "preds").is_dir()):
        log = merge_log(dev / f"quant_{dev.name}.jsonl")
        for pj in sorted((dev / "preds").glob("*.json")):
            v = pj.stem
            info = log.get(v, {})
            parts = v.rsplit("_", 2)                    # modelo, sSEMILLA, precision
            model, seed, prec = parts[0], int(parts[1][1:]), parts[2]
            raw = json.loads(pj.read_text(encoding="utf-8"))
            dets, miss = [], 0
            for r in raw:
                iid = name2id.get(Path(r["file_name"]).name)
                if iid is None:
                    miss += 1; continue
                dets.append(dict(image_id=iid, category_id=int(r["category_id"]) + 1, bbox=r["bbox"], score=r["score"]))
            if info.get("n_images") and info["n_images"] != len(gt_dict["images"]):
                print(f"AVISO {dev.name}/{v}: {info['n_images']} imagenes procesadas vs {len(gt_dict['images'])} en la verdad de terreno")
            E = run_cocoeval(gt, dets)
            pc = per_class_from_eval(E)
            bc = BootCache(E)
            db = to_binary(gt_dict, dets, names)[1]
            bcb = BootCache(run_cocoeval(gtb, db))
            kb = bcb.cat_ids.index(2)
            km1 = bc.cat_ids.index(k_m1 + 1)
            rec = dict(equipo=dev.name, modelo=model, semilla=seed, precision=prec, size_mb=info.get("size_mb"),
                       n_pred=len(dets), pred_sin_imagen=miss,
                       mAP_core=float(np.mean([pc[i + 1]["AP50_95"] for i in core_ids])),
                       m1_rp=bc.recall_at_precision(km1, a.pmin), enf_AP50=float(np.nanmean(bcb.ap()[kb, 0])),
                       **{f"AP_{n}": pc[names.index(n) + 1]["AP50_95"] for n in CORE_CLASSES})
            rows.append(rec)
            kidx = {n: bc.cat_ids.index(names.index(n) + 1) for n in CORE_CLASSES}
            B = {me: np.zeros(a.n_boot) for me in ["core", "AP_m1", "m1_rp", "enf"]}
            for b, wb in enumerate(W):
                A_ = bc.ap(wb)
                apc = {n: np.nanmean(A_[kidx[n]]) for n in CORE_CLASSES}
                B["core"][b] = np.nanmean(list(apc.values()))
                B["AP_m1"][b] = apc["m1"]
                B["m1_rp"][b] = bc.recall_at_precision(km1, a.pmin, wb)
                B["enf"][b] = bcb.ap(wb)[kb, 0]
            boots[(dev.name, model, seed, prec)] = B
            if info.get("median_total_ms") is not None:
                lat_rows.append(dict(equipo=dev.name, modelo=model, precision=prec, size_mb=info.get("size_mb"),
                                     mediana_ms=info["median_total_ms"], p95_ms=info["p95_total_ms"], fps=info["fps"],
                                     inferencia_ms=info["median_inference_ms"], temp_fin=info.get("temp_end"),
                                     throttled=info.get("throttled"), ncnn=info.get("ncnn_version"),
                                     opciones=json.dumps(info.get("ncnn_opts", {}))))
            print(f"{dev.name:10s} {v:26s} mAP={rec['mAP_core']:.3f}  m1={rec['AP_m1']:.3f}  "
                  f"m1 R@P={rec['m1_rp']:.2f}  enf={rec['enf_AP50']:.3f}  [{len(dets)} pred, sin imagen {miss}]", flush=True)
    if not rows:
        raise SystemExit(f"No hay predicciones en {base}/<equipo>/preds")
    df = pd.DataFrame(rows)
    df.to_csv(T / "q_por_variante.csv", index=False)

    ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"
    cols = ["mAP_core"] + [f"AP_{n}" for n in CORE_CLASSES] + ["m1_rp", "enf_AP50"]
    summ = df.groupby(["equipo", "modelo", "precision"])[cols].agg(ms).reset_index()
    summ["n_semillas"] = df.groupby(["equipo", "modelo", "precision"]).size().values
    summ["size_mb"] = df.groupby(["equipo", "modelo", "precision"]).size_mb.first().values
    summ["_o"] = summ.precision.map({p: i for i, p in enumerate(PREC_ORDER)})
    summ = summ.sort_values(["equipo", "modelo", "_o"]).drop(columns="_o")
    summ.to_csv(T / "q_media_de.csv", index=False)

    # perdida por cuantizacion: variante - FP32 (mismo equipo, modelo); bootstrap jerarquico
    rows_d = []
    for (dev, model), g in df.groupby(["equipo", "modelo"]):
        if "fp32" not in set(g.precision):
            continue
        img_idx = rng.integers(0, a.n_boot, size=a.n_hier)     # mismo remuestreo de imagenes para todas las variantes
        for prec in [p for p in PREC_ORDER[1:] if p in set(g.precision)]:
            common = sorted(set(g[g.precision == prec].semilla) & set(g[g.precision == "fp32"].semilla))
            for me, col in [("core", "mAP_core"), ("AP_m1", "AP_m1"), ("m1_rp", "m1_rp"), ("enf", "enf_AP50")]:
                # semillas emparejadas: la misma semilla en FP32 y en la variante
                M = np.vstack([boots[(dev, model, s, prec)][me] - boots[(dev, model, s, "fp32")][me] for s in common])
                si = rng.integers(0, len(common), size=(a.n_hier, len(common)))
                d = M[si, img_idx[:, None]].mean(1)
                lo, hi = ci(d)
                pv = g[(g.precision == prec) & g.semilla.isin(common)].sort_values("semilla")[col].values
                p0 = g[(g.precision == "fp32") & g.semilla.isin(common)].sort_values("semilla")[col].values
                rows_d.append(dict(equipo=dev, modelo=model, variante=prec, metrica=me, n_semillas=len(common),
                                   fp32=float(np.mean(p0)), variante_valor=float(np.mean(pv)),
                                   diferencia=float(np.mean(pv - p0)), dif_por_semilla=", ".join(f"{x:+.3f}" for x in pv - p0),
                                   ic95_inf=lo, ic95_sup=hi, p_bootstrap=p_boot(d)))
    d_df = pd.DataFrame(rows_d)
    d_df.to_csv(T / "q_perdida_vs_fp32.csv", index=False)

    # FP32 NCNN vs PyTorch (b1, misma verdad de terreno) y laptop vs Pi
    ref_rows = []
    b1dir = exp_dir("eval_coco") / "grouped_s0" / "por_corrida"
    for _, r in df[df.precision == "fp32"].iterrows():
        f = b1dir / f"E1_{r.modelo}_640px_grouped_s0_s{r.semilla}.json"
        if f.exists():
            b = json.loads(f.read_text(encoding="utf-8"))
            ref_rows.append(dict(equipo=r.equipo, modelo=r.modelo, semilla=r.semilla, pytorch_mAP=b["coco_mAP50_95_core"],
                                 ncnn_fp32_mAP=r.mAP_core, dif_mAP=r.mAP_core - b["coco_mAP50_95_core"],
                                 pytorch_m1=b["coco"]["m1"]["AP50_95"], ncnn_fp32_m1=r.AP_m1,
                                 dif_m1=r.AP_m1 - b["coco"]["m1"]["AP50_95"]))
    ref_df = pd.DataFrame(ref_rows)
    ref_df.to_csv(T / "q_fp32_vs_pytorch.csv", index=False)
    devs = sorted(df.equipo.unique())
    cross = pd.DataFrame()
    if len(devs) > 1:
        piv = df.pivot_table(index=["modelo", "semilla", "precision"], columns="equipo", values=["mAP_core", "AP_m1"])
        cross = piv.reset_index()
        cross.columns = ["_".join(c).strip("_") for c in cross.columns]
        cross.to_csv(T / "q_entre_equipos.csv", index=False)
    lat_df = pd.DataFrame(lat_rows)
    if len(lat_df):
        lat_df["_o"] = lat_df.precision.map({p: i for i, p in enumerate(PREC_ORDER)})
        lat_df = lat_df.sort_values(["equipo", "modelo", "_o"]).drop(columns="_o")
        lat_df.to_csv(T / "q_latencia.csv", index=False)

    def md(x, index=False):
        try:
            return x.to_markdown(index=index, floatfmt=".4f")
        except Exception:
            return x.to_string(index=index)
    lines = ["# Cuantizacion NCNN (FP32 / FP16 / INT8): precision por estadio y latencia\n",
             f"- Evaluador: pycocotools sobre las {len(gt_dict['images'])} imagenes de prueba (particion por mazorca); "
             f"bootstrap jerarquico ({a.n_hier} replicas; semillas emparejadas FP32-variante + {a.n_boot} remuestreos de imagenes).",
             "- Todas las variantes usan el mismo codigo de inferencia NCNN (letterbox 640, umbral 0.001, NMS por clase 0.7, "
             "max. 300); la perdida se mide contra FP32-NCNN del mismo equipo.\n",
             "## Media ± DE por variante (semillas)\n", md(summ), "",
             "## Perdida respecto a FP32 (variante - FP32)\n", md(d_df), "",
             "## FP32-NCNN vs PyTorch (b1)\n", md(ref_df), ""]
    if len(cross):
        lines += ["## Mismas variantes en distintos equipos\n", md(cross), ""]
    if len(lat_df):
        lines += ["## Latencia (semilla 0; lote 1, 640 px, 30 + 100 imagenes)\n", md(lat_df), ""]
    (base / "resumen_edge_quant.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nListo ->", base)


if __name__ == "__main__":
    main()
