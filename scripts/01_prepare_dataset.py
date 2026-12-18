"""Paso 1 - Prepara CocoaMoniliaDataSet en formato YOLO estandar.

Lee la descarga original (Zenodo o GitHub) SIN suponer su estructura exacta:
  * busca todas las imagenes y todos los .txt de etiquetas YOLO (cajas o poligonos;
    los poligonos se convierten a caja envolvente);
  * busca archivos de particion (train/val/test .txt con nombres de imagen);
  * busca los nombres de clase (data.yaml, obj.names, classes.txt, obj.data).
Salida:
  data/official/{train,val,test}/{images,labels}   (particion oficial de los autores)
  data/official/data.yaml, classes.json, inventory.csv (EXIF: fecha y modelo de camara)
Si no encuentra archivos de particion, deja todo en data/official/all/ y la particion
se crea en el paso 3.

    python scripts/01_prepare_dataset.py --raw data/raw/CocoaMoniliaDataSet
"""
import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from common import DEFAULT_CLASSES, IMG_EXT, ROOT, exif_info, parse_yolo_line, write_yaml

SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def looks_like_label(txt: Path) -> bool:
    try:
        lines = [l for l in txt.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    except Exception:
        return False
    if not lines:
        return True  # empty label file = image without objects
    return all(re.fullmatch(r"\s*\d+(\s+-?\d*\.?\d+(e-?\d+)?)+\s*", l) for l in lines[:5])


def coco_class_names(raw: Path):
    """Nombres de clase desde los JSON COCO (categorias ordenadas por id; id YOLO = id COCO - 1)."""
    cats = {}
    for p in raw.rglob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if isinstance(d, dict) and isinstance(d.get("categories"), list):
            for c in d["categories"]:
                cats[int(c["id"])] = str(c["name"])
    if not cats:
        return None, None
    return [cats[k] for k in sorted(cats)], "COCO categories (JSON)"


def find_class_names(raw: Path):
    for p in raw.rglob("*"):
        n = p.name.lower()
        if n in ("data.yaml", "dataset.yaml", "data.yml"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"names\s*:\s*\[(.*?)\]", txt, re.S)
            if m:
                return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()], p
            m = re.findall(r"^\s*(\d+)\s*:\s*['\"]?([^'\"\n]+)", txt, re.M)
            if m:
                return [v.strip() for _, v in sorted(m, key=lambda t: int(t[0]))], p
        if n in ("obj.names", "classes.txt", "classes.names"):
            names = [l.strip() for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            if names:
                return names, p
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "CocoaMoniliaDataSet"))
    ap.add_argument("--out", default=str(ROOT / "data" / "official"))
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    if not raw.exists():
        raise SystemExit(f"No existe {raw}. Descarga y descomprime el dataset ahi (README, paso 5).")

    images = [p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT
              and "mask" not in str(p).lower() and "segmentation" not in str(p).lower()]
    by_stem = defaultdict(list)
    for p in images:
        by_stem[p.stem].append(p)
    dup = {s: v for s, v in by_stem.items() if len(v) > 1}

    txts = [p for p in raw.rglob("*.txt") if p.is_file()]
    labels, split_files = {}, {}
    for t in txts:
        stem_l = t.stem.lower()
        if stem_l in SPLIT_ALIASES or any(stem_l.startswith(k + "_") or stem_l.endswith("_" + k) for k in SPLIT_ALIASES):
            content = t.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"\.(jpe?g|png)", content, re.I):
                key = next(v for k, v in SPLIT_ALIASES.items() if k in stem_l)
                split_files.setdefault(key, []).append(t)
                continue
        if t.stem in by_stem and looks_like_label(t):
            labels.setdefault(t.stem, []).append(t)

    names, names_src = find_class_names(raw)
    if not names:
        names, names_src = coco_class_names(raw)
    if not names:
        names = list(DEFAULT_CLASSES)
        print("!! No encontre los nombres de clase; uso", names, "-> VERIFICA el orden en el README del dataset.")
    else:
        print("Clases leidas de", names_src, "->", names)

    split_of = {}
    for split, files in split_files.items():
        for f in files:
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line:
                    split_of[Path(line.replace("\\", "/")).stem] = split
    print(f"Imagenes: {len(images)} | etiquetas emparejadas: {len(labels)} | "
          f"archivos de particion: { {k: len(v) for k, v in split_files.items()} }")
    if dup:
        print(f"!! {len(dup)} nombres de imagen repetidos en carpetas distintas; se usa el primero. Ejemplo: {next(iter(dup))}")

    out.mkdir(parents=True, exist_ok=True)
    rows, inst, merged = [], Counter(), 0
    for stem, paths in sorted(by_stem.items()):
        # preferir la foto .jpg (las mascaras de segmentacion suelen ser .png con el mismo nombre)
        img = sorted(paths, key=lambda p: (p.suffix.lower() not in (".jpg", ".jpeg"),
                                           "segment" in str(p).lower(), len(str(p))))[0]
        split = split_of.get(stem, "all" if not split_of else "unassigned")
        boxes = []
        if stem in labels:
            # una misma foto puede estar en dos carpetas de clase: se UNEN sus etiquetas sin duplicar cajas
            for lf in labels[stem]:
                for line in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    r = parse_yolo_line(line)
                    if r and not any(r[0] == b[0] and max(abs(r[i] - b[i]) for i in range(1, 5)) < 0.01 for b in boxes):
                        boxes.append(r)
            if len(labels[stem]) > 1:
                merged += 1
        dst_img = out / split / "images" / img.name
        link_or_copy(img, dst_img)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        (out / split / "labels" / (img.stem + ".txt")).write_text(
            "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes), encoding="utf-8")
        for b in boxes:
            inst[(split, b[0])] += 1
        ex = exif_info(img)
        rows.append(dict(image=img.name, split=split, n_boxes=len(boxes),
                         classes=";".join(str(c) for c in sorted({b[0] for b in boxes})),
                         source_path=str(img.relative_to(raw)), **ex))

    with open(out / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "classes.json").write_text(json.dumps(names), encoding="utf-8")
    if split_of:
        write_yaml(out / "data.yaml", out, names)
    splits = sorted({r["split"] for r in rows})
    print("\nResumen por particion (imagenes / instancias por clase):")
    for s in splits:
        n = sum(r["split"] == s for r in rows)
        print(f"  {s:<11} {n:>5} imgs | " + ", ".join(f"{names[c] if c < len(names) else c}: {inst[(s, c)]}"
                                                   for c in range(len(names))))
    print(f"  fotos repetidas en dos carpetas con etiquetas unidas: {merged}")
    print(f"  sin etiqueta: {sum(r['n_boxes'] == 0 for r in rows)} | con EXIF de fecha: {sum(bool(r['datetime']) for r in rows)}")
    print("\nListo ->", out)


if __name__ == "__main__":
    main()
