"""Utilidades compartidas del proyecto Moniliasis-Edge (CocoaMoniliaDataSet + YOLO ligeros)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # carpeta del proyecto
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Orden por defecto de CocoaMoniliaDataSet (Alvarado et al., Data in Brief 64:112447, 2026):
# h0 sana, m1 gibas, m2 mancha cafe/oleosa, m3 esporulacion.
# 01_prepare_dataset.py lo reemplaza si el dataset trae su propio archivo de clases.
DEFAULT_CLASSES = ["h0", "m1", "m2", "m3"]
EARLY_CLASS = "m1"
# Clases del analisis principal. m4 aparece en las anotaciones pero no en el articulo del dataset
# y tiene muy pocas instancias: se entrena, pero las conclusiones se basan en h0-m3.
CORE_CLASSES = ["h0", "m1", "m2", "m3"]


def class_names(official: Path | None = None) -> list[str]:
    f = Path(official or DATA / "official") / "classes.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else list(DEFAULT_CLASSES)


def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def parse_yolo_line(line: str):
    """Devuelve (cls, cx, cy, w, h). Acepta cajas o poligonos YOLO-seg (-> caja envolvente)."""
    p = line.split()
    if len(p) < 5:
        return None
    try:
        c = int(float(p[0]))
        v = [float(x) for x in p[1:]]
    except ValueError:
        return None
    if len(v) == 4:
        return (c, *v)
    xs, ys = v[0::2], v[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return (c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def read_yolo(txt: Path):
    txt = Path(txt)
    if not txt.exists():
        return []
    out = []
    for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        r = parse_yolo_line(line)
        if r:
            out.append(r)
    return out


def label_of(img: Path) -> Path:
    parts = list(Path(img).parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def write_yaml(path: Path, root: Path, names, train="train/images", val="val/images", test="test/images"):
    lines = [f"path: {Path(root).resolve().as_posix()}", f"train: {train}", f"val: {val}",
             f"test: {test}", f"nc: {len(names)}", f"names: {list(names)}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)


def exif_info(img: Path) -> dict:
    """Fecha de captura y modelo de camara (EXIF). Vacio si no hay EXIF."""
    info = {"datetime": "", "make": "", "model": "", "width": "", "height": ""}
    try:
        from PIL import Image
        with Image.open(img) as im:
            info["width"], info["height"] = im.size
            ex = im.getexif()
            if ex:
                info["make"] = str(ex.get(271, "")).replace("\x00", "").strip()
                info["model"] = str(ex.get(272, "")).replace("\x00", "").strip()
                dt = ex.get(306, "")
                try:
                    sub = ex.get_ifd(0x8769)
                    dt = sub.get(36867, dt) or dt
                except Exception:
                    pass
                info["datetime"] = str(dt).replace("\x00", "").strip()
    except Exception:
        pass
    return info


def dhash(img: Path, flip: bool = False) -> int:
    """Hash perceptual de 64 bits (difference hash) para detectar fotos casi identicas."""
    import numpy as np
    from PIL import Image
    with Image.open(img) as im:
        im = im.convert("L")
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        a = np.asarray(im.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def append_jsonl(path: Path, rec: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
