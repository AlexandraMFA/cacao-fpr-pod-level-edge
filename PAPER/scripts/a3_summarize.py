"""Exp. A - Paso 4: tablas y estadistica.
 - Tabla 1: mAP50-95 (h0-m3) y AP50-95 de m1, por modelo y por tipo de particion (media ± DE, 3 semillas).
 - Brecha de optimismo = aleatoria - por mazorca (absoluta y relativa).
 - ADEVA de dos factores (modelo x particion, 3 repeticiones) para mAP y m1.
 - Tabla 2: modelos de particion aleatoria evaluados en prueba completa / fugada / limpia.
 - Comprobacion de seleccion: mAP de validacion vs prueba en cada particion.

    python PAPER/scripts/a3_summarize.py
Salida: PAPER/results/exp_A_fuga/tablas/*.csv y resumen_expA.md
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from paper_common import exp_dir
from common import RESULTS          # results/runs.jsonl de la tesis (E1 por mazorca), solo lectura

MODELS = ["yolov8n", "yolo11n", "yolo26n"]


def load(f):
    f = Path(f)
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []


def flat(r, split):
    t = r["test"]
    d = dict(model=r["model"], seed=r["seed"], particion=split, mAP=t["mAP50_95_core"],
             m1=t["per_class"].get("m1", {}).get("AP50_95"), val_mAP=r["val"].get("mAP50_95_core"))
    for c in ("h0", "m1", "m2", "m3"):
        d[f"AP_{c}"] = t["per_class"].get(c, {}).get("AP50_95")
    return d


def anova2(df, y):
    """ADEVA de dos factores con replicas, diseno balanceado."""
    a_lv, b_lv = sorted(df.model.unique()), sorted(df.particion.unique())
    r = df.groupby(["model", "particion"]).size().min()
    gm = df[y].mean()
    ssa = r * len(b_lv) * sum((df[df.model == a][y].mean() - gm) ** 2 for a in a_lv)
    ssb = r * len(a_lv) * sum((df[df.particion == b][y].mean() - gm) ** 2 for b in b_lv)
    cell = df.groupby(["model", "particion"])[y].mean()
    ssab = r * sum((cell[(a, b)] - df[df.model == a][y].mean() - df[df.particion == b][y].mean() + gm) ** 2
                   for a, b in product(a_lv, b_lv))
    sse = sum(((df[(df.model == a) & (df.particion == b)][y] - cell[(a, b)]) ** 2).sum() for a, b in product(a_lv, b_lv))
    dfa, dfb, dfab, dfe = len(a_lv) - 1, len(b_lv) - 1, (len(a_lv) - 1) * (len(b_lv) - 1), len(a_lv) * len(b_lv) * (r - 1)
    mse = sse / dfe
    rows = []
    for nm, ss, d in (("Modelo", ssa, dfa), ("Particion", ssb, dfb), ("Modelo x Particion", ssab, dfab)):
        F = (ss / d) / mse
        rows.append(dict(fuente=nm, gl=d, SC=ss, CM=ss / d, F=F, p=1 - stats.f.cdf(F, d, dfe)))
    rows.append(dict(fuente="Error", gl=dfe, SC=sse, CM=mse, F=np.nan, p=np.nan))
    rows.append(dict(fuente="Total", gl=dfa + dfb + dfab + dfe, SC=ssa + ssb + ssab + sse, CM=np.nan, F=np.nan, p=np.nan))
    return pd.DataFrame(rows)


def md(d):
    try:
        return d.to_markdown(index=False)
    except Exception:
        return d.to_string(index=False)


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"


def main():
    o = exp_dir(); T = o / "tablas"
    grouped = [flat(r, "por_mazorca") for r in load(RESULTS / "runs.jsonl") if r.get("suite") == "E1" and r.get("split") == "grouped_s0"]
    rnd = [flat(r, "aleatoria") for r in load(o / "runs_random.jsonl")]
    df = pd.DataFrame(grouped + rnd)
    df.to_csv(T / "a3_corridas.csv", index=False)
    lines = ["# Experimento A — Efecto de la fuga de datos (partición aleatoria vs. por mazorca)\n"]
    audit = o / "a1_auditoria_particion_aleatoria.json"
    if audit.exists():
        au = json.loads(audit.read_text(encoding="utf-8"))
        lines += [f"- Partición aleatoria: {au['mazorcas_en_mas_de_un_subconjunto']} de {au['mazorcas']} mazorcas quedan repartidas "
                  f"en más de un subconjunto; {au['test_imagenes_fugadas_desde_train']} de {au['por_subconjunto']['test']['imagenes']} "
                  f"imágenes de prueba ({au['pct_test_fugado_train']} %) tienen otra foto de la misma mazorca en entrenamiento.\n"]

    # Tabla 1
    t1 = []
    for m in MODELS:
        row = dict(modelo=m)
        for p in ("por_mazorca", "aleatoria"):
            s = df[(df.model == m) & (df.particion == p)]
            row[f"mAP_{p}"] = ms(s.mAP) if len(s) else ""
            row[f"m1_{p}"] = ms(s.m1) if len(s) else ""
            row[f"n_{p}"] = len(s)
        g, r_ = df[(df.model == m) & (df.particion == "por_mazorca")], df[(df.model == m) & (df.particion == "aleatoria")]
        if len(g) and len(r_):
            row["brecha_mAP"] = round(r_.mAP.mean() - g.mAP.mean(), 3)
            row["brecha_mAP_pct"] = round(100 * (r_.mAP.mean() - g.mAP.mean()) / g.mAP.mean(), 1)
            row["brecha_m1"] = round(r_.m1.mean() - g.m1.mean(), 3)
            row["brecha_m1_pct"] = round(100 * (r_.m1.mean() - g.m1.mean()) / g.m1.mean(), 1)
            if len(g) > 1 and len(r_) > 1:
                row["p_welch_mAP"] = round(stats.ttest_ind(r_.mAP, g.mAP, equal_var=False).pvalue, 4)
        t1.append(row)
    t1 = pd.DataFrame(t1); t1.to_csv(T / "a3_tabla_brecha.csv", index=False)
    lines += ["## Tabla 1. Prueba con partición por mazorca vs. aleatoria\n", md(t1), ""]

    # Tabla 1b: brecha por estadio (media de semillas)
    t1b = []
    for m in MODELS:
        g, r_ = df[(df.model == m) & (df.particion == "por_mazorca")], df[(df.model == m) & (df.particion == "aleatoria")]
        if len(g) and len(r_):
            row = dict(modelo=m)
            for c in ("h0", "m1", "m2", "m3"):
                row[f"{c}_mazorca"] = round(g[f"AP_{c}"].mean(), 3)
                row[f"{c}_aleatoria"] = round(r_[f"AP_{c}"].mean(), 3)
                row[f"{c}_brecha_pct"] = round(100 * (r_[f"AP_{c}"].mean() - g[f"AP_{c}"].mean()) / g[f"AP_{c}"].mean(), 1)
            t1b.append(row)
    if t1b:
        t1b = pd.DataFrame(t1b); t1b.to_csv(T / "a3_tabla_brecha_por_estadio.csv", index=False)
        lines += ["## Tabla 1b. Brecha por estadio (AP50-95, media de semillas)\n", md(t1b), ""]

    # ADEVA 2 factores (si el diseno esta completo)
    cnt = df.groupby(["model", "particion"]).size()
    if len(cnt) == 6 and cnt.min() >= 2:
        for y, nm in (("mAP", "mAP50-95 (h0-m3)"), ("m1", "AP50-95 m1")):
            av = anova2(df, y); av.to_csv(T / f"a3_anova2_{y}.csv", index=False)
            show = av.copy()
            show["p"] = show["p"].map(lambda v: "" if pd.isna(v) else ("< 0.0001" if v < 1e-4 else f"{v:.4f}"))
            lines += [f"## ADEVA de dos factores — {nm}\n", md(show.round(5)), ""]
    else:
        lines += ["(ADEVA de dos factores pendiente: se necesitan al menos 2 semillas por modelo en la particion aleatoria)\n"]

    # Tabla 2: subconjuntos
    sub = load(o / "a2_subconjuntos.jsonl")
    if sub:
        s = pd.DataFrame([dict(model=x["model"], seed=x["seed"], sub=x["subconjunto"], mAP=x["mAP50_95_core"],
                               m1=x["per_class"].get("m1", {}).get("AP50_95")) for x in sub])
        s.to_csv(T / "a2_subconjuntos_flat.csv", index=False)
        t2 = s.groupby(["model", "sub"]).agg(mAP=("mAP", ms), m1=("m1", ms), n=("seed", "size")).reset_index()
        t2.to_csv(T / "a2_tabla_subconjuntos.csv", index=False)
        lines += ["## Tabla 2. Modelos de partición aleatoria: prueba completa, fugada y limpia\n", md(t2), ""]
        piv = s.pivot_table(index=["model", "seed"], columns="sub", values="mAP")
        if {"fugada", "limpia"} <= set(piv.columns) and len(piv) > 1:
            d = (piv["fugada"] - piv["limpia"]).dropna()
            tt = stats.ttest_rel(piv.loc[d.index, "fugada"], piv.loc[d.index, "limpia"])
            lines += [f"- Diferencia fugada − limpia (mAP, pareada por modelo y semilla): media {d.mean():.3f}, "
                      f"n = {len(d)}, t pareada p = {tt.pvalue:.4f}\n"]

    # validacion vs prueba
    vt = df.groupby(["model", "particion"]).agg(val=("val_mAP", "mean"), test=("mAP", "mean")).reset_index()
    vt["val_menos_test"] = (vt.val - vt.test).round(3)
    vt.to_csv(T / "a3_val_vs_test.csv", index=False)
    lines += ["## Validación vs. prueba (mAP50-95 h0-m3)\n", md(vt.round(3)), ""]
    (o / "resumen_expA.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nTablas en", T)


if __name__ == "__main__":
    main()
