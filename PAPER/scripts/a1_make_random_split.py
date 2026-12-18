"""Exp. A - Paso 1: particion ALEATORIA POR IMAGEN (la practica habitual que se quiere evaluar).
Mismas 1.913 imagenes y mismas proporciones 70/15/15 que la particion por mazorca, estratificada por la
clase dominante de cada IMAGEN. No respeta las mazorcas: fotos de una misma mazorca pueden caer en
entrenamiento y prueba. Se marca cada imagen de prueba como 'fugada' si su mazorca (grupo) tiene al menos
una foto en entrenamiento.

    python PAPER/scripts/a1_make_random_split.py --seed 0
Salida: PAPER/data/random_s0/{train,val,test,test_fugada,test_limpia}/..., data.yaml, data_test_fugada.yaml,
        data_test_limpia.yaml, manifest.csv  (+ copia de la auditoria en PAPER/results/exp_A_fuga)
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from paper_common import P_DATA, RANDOM_TAG, exp_dir
from common import DATA, class_names, read_yolo, write_yaml


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default=str(DATA / "official"))
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    off = Path(a.official)
    names = class_names(off)
    rows = list(csv.DictReader(open(off / "groups.csv", encoding="utf-8")))
    rng = random.Random(a.seed)
    for r in rows:
        r["boxes"] = read_yolo(off / r["split"] / "labels" / (Path(r["image"]).stem + ".txt"))
        cnt = Counter(b[0] for b in r["boxes"])
        r["dom"] = cnt.most_common(1)[0][0] if cnt else -1

    # estratificado por clase dominante de la imagen
    assign = {}
    for c in sorted({r["dom"] for r in rows}):
        imgs = [r["image"] for r in rows if r["dom"] == c]
        rng.shuffle(imgs)
        n = len(imgs); ntr = round(a.ratios[0] * n); nva = round(a.ratios[1] * n)
        for i, im in enumerate(imgs):
            assign[im] = "train" if i < ntr else ("val" if i < ntr + nva else "test")

    gsplits = defaultdict(set)
    for r in rows:
        gsplits[r["group"]].add(assign[r["image"]])
    out = P_DATA / RANDOM_TAG
    manifest, inst = [], Counter()
    for r in rows:
        s = assign[r["image"]]
        leak_train = s == "test" and "train" in gsplits[r["group"]]
        leak_any = s == "test" and len(gsplits[r["group"]] - {"test"}) > 0
        src_img = off / r["split"] / "images" / r["image"]
        src_lab = off / r["split"] / "labels" / (Path(r["image"]).stem + ".txt")
        link_or_copy(src_img, out / s / "images" / r["image"])
        link_or_copy(src_lab, out / s / "labels" / src_lab.name)
        if s == "test":
            sub = "test_fugada" if leak_train else "test_limpia"
            link_or_copy(src_img, out / sub / "images" / r["image"])
            link_or_copy(src_lab, out / sub / "labels" / src_lab.name)
        for b in r["boxes"]:
            inst[(s, b[0])] += 1
            if s == "test":
                inst[("test_fugada" if leak_train else "test_limpia", b[0])] += 1
        manifest.append(dict(image=r["image"], group=r["group"], split=s,
                             dominant_class=names[r["dom"]] if 0 <= r["dom"] < len(names) else r["dom"],
                             test_fugada_train=int(leak_train), test_fugada_train_o_val=int(leak_any)))

    write_yaml(out / "data.yaml", out, names)
    write_yaml(out / "data_test_fugada.yaml", out, names, test="test_fugada/images")
    write_yaml(out / "data_test_limpia.yaml", out, names, test="test_limpia/images")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys())); w.writeheader(); w.writerows(manifest)

    test = [m for m in manifest if m["split"] == "test"]

    def sel(s):
        if s == "test_fugada":
            return [m for m in test if m["test_fugada_train"]]
        if s == "test_limpia":
            return [m for m in test if not m["test_fugada_train"]]
        return [m for m in manifest if m["split"] == s]
    audit = {
        "seed": a.seed,
        "imagenes": len(manifest),
        "mazorcas": len(gsplits),
        "mazorcas_en_mas_de_un_subconjunto": sum(len(v) > 1 for v in gsplits.values()),
        "mazorcas_con_mas_de_una_foto": sum(1 for g in gsplits if sum(m["group"] == g for m in manifest) > 1),
        "por_subconjunto": {s: {"imagenes": len(sel(s)),
                                "mazorcas": len({m["group"] for m in sel(s)}),
                                "instancias": {n: inst[(s, i)] for i, n in enumerate(names)}}
                            for s in ("train", "val", "test", "test_fugada", "test_limpia")},
        "test_imagenes_fugadas_desde_train": sum(m["test_fugada_train"] for m in test),
        "test_imagenes_fugadas_desde_train_o_val": sum(m["test_fugada_train_o_val"] for m in test),
    }
    audit["pct_test_fugado_train"] = round(100 * audit["test_imagenes_fugadas_desde_train"] / len(test), 1)
    audit["pct_test_fugado_train_o_val"] = round(100 * audit["test_imagenes_fugadas_desde_train_o_val"] / len(test), 1)
    (out / "split_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    o = exp_dir()
    (o / "a1_auditoria_particion_aleatoria.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(out / "manifest.csv", o / "a1_manifest_particion_aleatoria.csv")
    print(json.dumps(audit, indent=1, ensure_ascii=False))
    print("\nListo ->", out / "data.yaml")


if __name__ == "__main__":
    main()
