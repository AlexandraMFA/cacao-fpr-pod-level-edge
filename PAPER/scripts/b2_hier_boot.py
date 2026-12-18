"""Bootstrap jerarquico (semillas + imagenes de prueba) sobre los resultados de b1_eval_coco.py (ARTICULO).

Por que: el bootstrap de imagenes de b1 solo mide la incertidumbre debida a QUE imagenes hay en la prueba;
el ADEVA entre semillas solo mide la debida a VOLVER A ENTRENAR. Aqui se combinan ambas fuentes:
en cada replica h
  1) se elige un remuestreo de imagenes b (el mismo para todos los modelos de una particion, porque
     comparten las imagenes de prueba; b1 guardo 1000 remuestreos por corrida con los mismos pesos),
  2) para cada modelo se remuestrean sus semillas con reemplazo (independiente entre modelos:
     las semillas de modelos distintos no estan emparejadas),
  3) la metrica del modelo es la media, sobre las semillas elegidas, del valor de la replica b.
Entre particiones (aleatoria vs por mazorca) los conjuntos de prueba son distintos, asi que sus
remuestreos de imagenes se eligen de forma independiente.

Limitacion: con 3 semillas solo hay 10 combinaciones distintas de semillas; el IC es aproximado.

No entrena ni evalua nada: solo lee PAPER/results/eval_coco/<tag>/por_corrida/*.json y *_boot.npz.
    python PAPER/scripts/b2_hier_boot.py                 # por defecto grouped_s0 y random_s0
Salida: PAPER/results/eval_coco/jerarquico/
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from paper_common import exp_dir
from common import CORE_CLASSES, class_names
from coco_boot import ci, p_boot

MODELS = ["yolov8n", "yolo11n", "yolo26n"]
TAG_NAME = {"grouped_s0": "por_mazorca", "random_s0": "aleatoria"}


def load_tag(base, tag, names):
    """Devuelve {modelo: {"seeds": [...], "point": {metrica: array(semillas)}, "boot": {metrica: array(semillas x B)}}}."""
    d = base / tag / "por_corrida"
    if not d.exists():
        raise SystemExit(f"No existe {d}: ejecuta antes b1_eval_coco.py para {tag}")
    out = {}
    for js in sorted(d.glob("*.json")):
        rec = json.loads(js.read_text(encoding="utf-8"))
        npz = d / f"{rec['run']}_boot.npz"
        if not npz.exists():
            continue
        z = np.load(npz)
        k_m1 = names.index("m1")
        boot = dict(core=z["core"], AP_m1=z["ap95"][:, k_m1], m1_rp=z["m1_rp"], enf=z["enf_ap50"])
        for n in CORE_CLASSES:
            boot[f"AP_{n}"] = z["ap95"][:, names.index(n)]
        point = dict(core=rec["coco_mAP50_95_core"], m1_rp=rec["m1_recall_at_P"], enf=rec["enferma_AP50"],
                     **{f"AP_{n}": rec["coco"][n]["AP50_95"] for n in CORE_CLASSES})
        e = out.setdefault(rec["model"], dict(seeds=[], point={}, boot={}))
        e["seeds"].append(rec["seed"])
        for k, v in point.items():
            e["point"].setdefault(k, []).append(v)
        for k, v in boot.items():
            e["boot"].setdefault(k, []).append(v)
    for e in out.values():
        e["point"] = {k: np.asarray(v, float) for k, v in e["point"].items()}
        e["boot"] = {k: np.vstack(v) for k, v in e["boot"].items()}     # semillas x B
    return out


def hier_draws(e, metric, img_idx, rng):
    """Replicas jerarquicas de un modelo: remuestreo de semillas + remuestreo de imagenes img_idx[h]."""
    M = e["boot"][metric]                      # S x B
    S = M.shape[0]
    H = len(img_idx)
    sidx = rng.integers(0, S, size=(H, S))     # semillas con reemplazo
    return np.nanmean(M[sidx, img_idx[:, None]], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["grouped_s0", "random_s0"])
    ap.add_argument("--n-hier", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    names = class_names()
    base = exp_dir("eval_coco")
    out = exp_dir("eval_coco/jerarquico")
    T = out / "tablas"
    rng = np.random.default_rng(a.seed)
    metrics = ["core"] + [f"AP_{n}" for n in CORE_CLASSES] + ["m1_rp", "enf"]

    data = {t: load_tag(base, t, names) for t in a.tags if (base / t / "por_corrida").exists()}
    if not data:
        raise SystemExit("No hay resultados de b1_eval_coco.py")
    draws = {}                                  # (tag, modelo, metrica) -> H replicas
    rows_ci, rows_dm, rows_dp = [], [], []
    for tag, D in data.items():
        B = next(iter(D.values()))["boot"]["core"].shape[1]
        img_idx = rng.integers(0, B, size=a.n_hier)           # mismo remuestreo de imagenes para todos los modelos
        for mdl in [m for m in MODELS if m in D]:
            e = D[mdl]
            for me in metrics:
                h = hier_draws(e, me, img_idx, rng)
                draws[(tag, mdl, me)] = h
                lo, hi = ci(h)
                rows_ci.append(dict(particion=TAG_NAME.get(tag, tag), modelo=mdl, metrica=me, n_semillas=len(e["seeds"]),
                                    estimacion=float(np.nanmean(e["point"][me])), ic95_inf=lo, ic95_sup=hi))
        for m1_, m2_ in itertools.combinations([m for m in MODELS if m in D], 2):
            for me in ("core", "AP_m1", "m1_rp", "enf"):
                d = draws[(tag, m1_, me)] - draws[(tag, m2_, me)]
                lo, hi = ci(d)
                rows_dm.append(dict(particion=TAG_NAME.get(tag, tag), comparacion=f"{m1_} - {m2_}", metrica=me,
                                    diferencia=float(np.nanmean(D[m1_]["point"][me]) - np.nanmean(D[m2_]["point"][me])),
                                    ic95_inf=lo, ic95_sup=hi, p_bootstrap=p_boot(d)))
    # brecha por fuga: aleatoria - por mazorca (conjuntos de prueba distintos -> replicas independientes)
    if {"grouped_s0", "random_s0"} <= set(data):
        G, R = data["grouped_s0"], data["random_s0"]
        for mdl in [m for m in MODELS if m in G and m in R]:
            for me in metrics:
                d = draws[("random_s0", mdl, me)] - draws[("grouped_s0", mdl, me)]
                lo, hi = ci(d)
                pg, pr = np.nanmean(G[mdl]["point"][me]), np.nanmean(R[mdl]["point"][me])
                rows_dp.append(dict(modelo=mdl, metrica=me, por_mazorca=pg, aleatoria=pr, brecha=pr - pg,
                                    brecha_pct=100 * (pr - pg) / pg if pg else np.nan,
                                    ic95_inf=lo, ic95_sup=hi, p_bootstrap=p_boot(d)))

    ci_df, dm_df, dp_df = pd.DataFrame(rows_ci), pd.DataFrame(rows_dm), pd.DataFrame(rows_dp)
    ci_df.to_csv(T / "jer_ic95.csv", index=False)
    dm_df.to_csv(T / "jer_diferencias_modelos.csv", index=False)
    if len(dp_df):
        dp_df.to_csv(T / "jer_brecha_particion.csv", index=False)

    def md(df):
        try:
            return df.to_markdown(index=False, floatfmt=".4f")
        except Exception:
            return df.to_string(index=False)
    seeds_txt = "; ".join(f"{TAG_NAME.get(t, t)}: " + ", ".join(f"{m} {len(D[m]['seeds'])}" for m in MODELS if m in D)
                          for t, D in data.items())
    lines = ["# Bootstrap jerarquico (semillas + imagenes de prueba)\n",
             f"- {a.n_hier} replicas; semillas por modelo -> {seeds_txt}.",
             "- En cada replica: un remuestreo de imagenes comun a los modelos de la misma particion y "
             "remuestreo con reemplazo de las semillas de cada modelo (independiente entre modelos).",
             "- Metricas: core = mAP50-95 (h0-m3); AP_x = AP50-95 del estadio; m1_rp = recall de m1 con precision >= 0.80; "
             "enf = AP50 enferma (m1-m3) vs sana.",
             "- Limitacion: con 3 semillas solo hay 10 combinaciones distintas de semillas.\n",
             "## IC 95 % jerarquico por modelo\n", md(ci_df), "",
             "## Diferencias entre modelos (misma particion)\n", md(dm_df), ""]
    if len(dp_df):
        lines += ["## Brecha por fuga de datos: aleatoria - por mazorca\n", md(dp_df), ""]
    (out / "resumen_jerarquico.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nListo ->", out)


if __name__ == "__main__":
    main()
