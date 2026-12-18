"""Paso 3 - Particion SIN FUGA: todas las fotos de una misma mazorca (grupo del paso 2)
van a la misma particion. Estratifica por la clase dominante del grupo.

Salida: data/grouped_s<seed>/{train,val,test}/{images,labels}, data.yaml,
        manifest.csv, split_stats.json

    python scripts/03_make_grouped_split.py --seed 0
    python scripts/03_make_grouped_split.py --seed 1      # (opcional) otras semillas de particion
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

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

    groups = defaultdict(list)
    for r in rows:
        r["boxes"] = read_yolo(off / r["split"] / "labels" / (Path(r["image"]).stem + ".txt"))
        groups[r["group"]].append(r)

    def dominant(g):
        cnt = Counter(b[0] for r in groups[g] for b in r["boxes"])
        return cnt.most_common(1)[0][0] if cnt else -1

    gcls = {g: dominant(g) for g in groups}
    gsize = {g: len(v) for g, v in groups.items()}
    assign = {}
    for c in sorted(set(gcls.values())):
        gs = [g for g in groups if gcls[g] == c]
        rng.shuffle(gs)
        gs.sort(key=lambda g: -gsize[g])
        total = sum(gsize[g] for g in gs)
        target = dict(zip(("train", "val", "test"), (r * total for r in a.ratios)))
        filled = Counter()
        for g in gs:
            s = max(target, key=lambda k: (target[k] - filled[k]) / max(target[k], 1e-9))
            assign[g] = s
            filled[s] += gsize[g]

    out = DATA / f"grouped_s{a.seed}"
    manifest, inst = [], Counter()
    for g, v in groups.items():
        s = assign[g]
        for r in v:
            src = off / r["split"] / "images" / r["image"]
            link_or_copy(src, out / s / "images" / r["image"])
            link_or_copy(off / r["split"] / "labels" / (Path(r["image"]).stem + ".txt"),
                         out / s / "labels" / (Path(r["image"]).stem + ".txt"))
            for b in r["boxes"]:
                inst[(s, b[0])] += 1
            manifest.append(dict(image=r["image"], group=g, split=s, official_split=r["split"],
                                 dominant_class=names[gcls[g]] if 0 <= gcls[g] < len(names) else gcls[g]))
    # verificacion: ningun grupo en dos particiones
    gs_split = defaultdict(set)
    for m in manifest:
        gs_split[m["group"]].add(m["split"])
    assert all(len(v) == 1 for v in gs_split.values()), "Un grupo cruzo particiones"

    write_yaml(out / "data.yaml", out, names)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    stats = {s: {"images": sum(m["split"] == s for m in manifest),
                 "groups": len({m["group"] for m in manifest if m["split"] == s}),
                 "instances": {n: inst[(s, i)] for i, n in enumerate(names)}}
             for s in ("train", "val", "test")}
    (out / "split_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print("\nListo ->", out / "data.yaml")


if __name__ == "__main__":
    main()
