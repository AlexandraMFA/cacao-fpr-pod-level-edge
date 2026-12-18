"""Figura del articulo: ejemplo visual de FUGA DE DATOS.
Muestra fotos de una misma mazorca que, en la particion ALEATORIA por imagen,
quedaron a la vez en entrenamiento (Train) y en prueba (Test).

Solo LEE la tesis (data/official) y el manifiesto del Experimento A.
Escribe en PAPER/manuscript:
  figs/fig_leak_example.pdf / .png  -> figura para el articulo
  fig_src/leak/candidatos.pdf       -> hoja con todas las mazorcas candidatas (para elegir otras)
  fig_src/leak/leak_example.csv     -> que fotos se usaron

Uso:
  python PAPER/scripts/f2_fig_leak.py                      (elige automaticamente 2 mazorcas m1)
  python PAPER/scripts/f2_fig_leak.py --groups g00232 g00272
  python PAPER/scripts/f2_fig_leak.py --stage h0 --n 2
"""
import argparse, csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as pa
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageOps

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
MAN = PAPER / "results" / "exp_A_fuga" / "a1_manifest_particion_aleatoria.csv"
OFF = ROOT / "data" / "official"
OUT_FIG = PAPER / "manuscript" / "figs"
OUT_SRC = PAPER / "manuscript" / "fig_src" / "leak"

NAMES = ["h0", "m1", "m2", "m3", "m4"]
STAGE_TXT = {"h0": "healthy", "m1": "humps", "m2": "brown spot", "m3": "sporulation", "m4": "m4"}
C_TRAIN, C_TEST, C_VAL = "#257de0", "#f47230", "#7f7f7f"
SPLIT_TXT = {"train": "Train", "val": "Val", "test": "Test"}
SPLIT_COL = {"train": C_TRAIN, "val": C_VAL, "test": C_TEST}

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8})


# ---------- lectura de datos ----------
def load_names():
    f = OFF / "classes.json"
    if f.exists():
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(c, dict):
                return [c[k] for k in sorted(c, key=lambda k: int(k))]
            return list(c)
        except Exception:
            pass
    return NAMES


_INDEX = None
def find_file(name):
    """Busca un archivo por nombre dentro de data/official (indice en memoria)."""
    global _INDEX
    for p in (OFF / "all" / "images" / name, OFF / "all" / "labels" / name):
        if p.exists():
            return p
    if _INDEX is None:
        _INDEX = {}
        for p in OFF.rglob("*"):
            if p.is_file():
                _INDEX.setdefault(p.name, p)
    return _INDEX.get(name)


def read_boxes(stem):
    lab = find_file(stem + ".txt")
    out = []
    if lab is None:
        return out
    for line in lab.read_text(encoding="utf-8").split("\n"):
        t = line.split()
        if len(t) >= 5:
            out.append((int(float(t[0])), *map(float, t[1:5])))
    return out


def load_image(name):
    p = find_file(name)
    if p is None:
        return None
    with Image.open(p) as im:          # PIL funciona con tildes en la ruta (cv2 no)
        return ImageOps.exif_transpose(im).convert("RGB")


def read_manifest():
    with open(MAN, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def candidates(rows, stage=None):
    g = {}
    for r in rows:
        g.setdefault(r["group"], []).append(r)
    out = []
    for gid, rr in g.items():
        ntr = sum(r["split"] == "train" for r in rr)
        nte = sum(r["split"] == "test" for r in rr)
        doms = {r["dominant_class"] for r in rr}
        if ntr >= 1 and nte >= 1 and len(doms) == 1:
            d = doms.pop()
            if stage is None or d == stage:
                out.append((gid, d, ntr, nte, rr))
    # primero las que tienen mas fotos en train (fuga mas evidente)
    out.sort(key=lambda x: (-min(x[2], 3), x[0]))
    return out


# ---------- dibujo ----------
def square_crop(im, boxes, margin=1.25):
    """Recorte cuadrado que contiene todas las cajas (coordenadas YOLO normalizadas)."""
    W, H = im.size
    if boxes:
        x1 = min((b[1] - b[3] / 2) * W for b in boxes); x2 = max((b[1] + b[3] / 2) * W for b in boxes)
        y1 = min((b[2] - b[4] / 2) * H for b in boxes); y2 = max((b[2] + b[4] / 2) * H for b in boxes)
    else:
        x1, y1, x2, y2 = 0, 0, W, H
    s = min(max(x2 - x1, y2 - y1) * margin, W, H)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = min(max(0, cx - s / 2), W - s); y0 = min(max(0, cy - s / 2), H - s)
    return (x0, y0, s)


def draw_tile(ax, r, names, tile=600):
    im = load_image(r["image"])
    ax.set_xticks([]); ax.set_yticks([])
    if im is None:
        ax.text(0.5, 0.5, "image not found", ha="center", va="center", transform=ax.transAxes)
        return False
    boxes = read_boxes(Path(r["image"]).stem)
    x0, y0, s = square_crop(im, boxes)
    k = tile / s
    ax.imshow(im.crop((int(x0), int(y0), int(x0 + s), int(y0 + s))).resize((tile, tile)))
    W, H = im.size
    col = SPLIT_COL.get(r["split"], C_VAL)
    for c, xc, yc, w, h in boxes:
        bx, by = (xc - w / 2) * W, (yc - h / 2) * H
        ax.add_patch(pa.Rectangle(((bx - x0) * k, (by - y0) * k), w * W * k, h * H * k,
                                  fill=False, ec="white", lw=1.2, ls=(0, (3, 2))))
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor(col); sp.set_linewidth(2.4)
    lab = ", ".join(sorted({names[b[0]] if b[0] < len(names) else str(b[0]) for b in boxes})) or "-"
    ax.text(8, tile - 8, f"{SPLIT_TXT.get(r['split'], r['split'])}  ·  {lab}", fontsize=7, color="white",
            va="bottom", bbox=dict(fc=col, ec="none", pad=1.6))
    ax.set_xlim(0, tile); ax.set_ylim(tile, 0)
    return True


def pick_images(rr, max_cols=4):
    tr = [r for r in rr if r["split"] == "train"]
    te = [r for r in rr if r["split"] == "test"]
    n_te = 1 if len(tr) >= max_cols - 1 else min(len(te), max_cols - min(len(tr), max_cols - 1))
    n_tr = min(len(tr), max_cols - n_te)
    return tr[:n_tr] + te[:n_te]


def make_figure(groups, names, pdf, png):
    rows = [pick_images(rr) for _, _, _, _, rr in groups]
    ncol = max(len(r) for r in rows)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(7.16, 1.92 * len(rows) + 0.15), squeeze=False)
    used = []
    for i, ((gid, dom, ntr, nte, rr), imgs) in enumerate(zip(groups, rows)):
        for j in range(ncol):
            ax = axs[i, j]
            if j < len(imgs):
                draw_tile(ax, imgs[j], names)
                used.append(dict(group=gid, image=imgs[j]["image"], split=imgs[j]["split"], dominant_class=dom))
            else:
                ax.axis("off")
        axs[i, 0].set_ylabel(f"({chr(97 + i)}) pod {i + 1}\n{dom}: {STAGE_TXT.get(dom, dom)}", fontsize=8)
    plt.tight_layout(pad=0.25, h_pad=0.4, w_pad=0.3)
    fig.savefig(pdf, dpi=300)
    fig.savefig(png, dpi=200)
    plt.close(fig)
    return used


def contact_sheet(cands, names, path, per_page=6):
    with PdfPages(path) as pp:
        for k in range(0, len(cands), per_page):
            chunk = cands[k:k + per_page]
            fig, axs = plt.subplots(len(chunk), 4, figsize=(8.27, 1.9 * len(chunk)), squeeze=False)
            for i, (gid, dom, ntr, nte, rr) in enumerate(chunk):
                imgs = pick_images(rr)
                for j in range(4):
                    if j < len(imgs):
                        draw_tile(axs[i, j], imgs[j], names, tile=300)
                    else:
                        axs[i, j].axis("off")
                axs[i, 0].set_ylabel(f"{gid}\n{dom} (train {ntr}, test {nte})", fontsize=7)
            plt.tight_layout(pad=0.3)
            pp.savefig(fig); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", help="mazorcas a mostrar (p.ej. g00232 g00272)")
    ap.add_argument("--stage", default="m1", help="estadio dominante para la eleccion automatica")
    ap.add_argument("--n", type=int, default=2, help="numero de mazorcas (filas) en la figura")
    ap.add_argument("--no-sheet", action="store_true", help="no generar la hoja de candidatas")
    a = ap.parse_args()

    if not MAN.exists():
        raise SystemExit(f"No encuentro el manifiesto: {MAN}\nEjecute antes el Experimento A (a1).")
    if not OFF.exists():
        raise SystemExit(f"No encuentro {OFF}")
    OUT_FIG.mkdir(parents=True, exist_ok=True); OUT_SRC.mkdir(parents=True, exist_ok=True)
    names = load_names()
    rows = read_manifest()

    allc = candidates(rows)
    if a.groups:
        byid = {c[0]: c for c in allc}
        miss = [g for g in a.groups if g not in byid]
        if miss:
            raise SystemExit(f"Estas mazorcas no tienen fotos a la vez en train y test (o mezclan estadios): {miss}")
        chosen = [byid[g] for g in a.groups]
    else:
        st = candidates(rows, a.stage)
        if not st:
            raise SystemExit(f"No hay mazorcas candidatas con estadio {a.stage}")
        chosen = []
        for c in st:                      # solo mazorcas cuyas fotos se encuentran
            if all(find_file(r["image"]) for r in pick_images(c[4])):
                chosen.append(c)
            if len(chosen) == a.n:
                break
    print("Mazorcas elegidas:", ", ".join(f"{g} ({d}, train {ntr}, test {nte})" for g, d, ntr, nte, _ in chosen))

    used = make_figure(chosen, names, OUT_FIG / "fig_leak_example.pdf", OUT_FIG / "fig_leak_example.png")
    with open(OUT_SRC / "leak_example.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(used[0])); w.writeheader(); w.writerows(used)
    print("Figura:", OUT_FIG / "fig_leak_example.pdf")

    if not a.no_sheet:
        sheet = [c for c in allc if c[1] in ("m1", "h0")][:24]
        contact_sheet(sheet, names, OUT_SRC / "candidatos.pdf")
        print("Hoja de candidatas (m1 y h0):", OUT_SRC / "candidatos.pdf")
    print("\nListo. Si prefiere otras mazorcas, repita con:  --groups gXXXXX gYYYYY")


if __name__ == "__main__":
    main()
