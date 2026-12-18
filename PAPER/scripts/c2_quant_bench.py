"""Precision y latencia de variantes NCNN (FP32 / FP16 / INT8) EN EL PROPIO EQUIPO (ARTICULO, carpeta PAPER).

Funciona sin PyTorch (Raspberry Pi 3B/4B/5) y tambien en la laptop: solo necesita ncnn, numpy y OpenCV (o Pillow).
El MISMO codigo procesa todas las variantes, asi las diferencias entre FP32, FP16 e INT8 se deben solo a la precision.

Para cada variante  models/<modelo>_s<semilla>_<precision>/  (precision: fp32, fp16, int8-random, int8-m1rich):
  1) Precision: infiere TODAS las imagenes de prueba (lote 1, 640 px, letterbox, umbral 0.001, NMS por clase
     IoU 0.7, max. 300 detecciones) y guarda las predicciones en formato COCO -> se evaluan en la laptop
     con pycocotools (c3_eval_quant.py).
  2) Latencia (solo semilla 0): 30 imagenes de calentamiento + 100 medidas, umbral 0.25 (igual que la tesis).

Opciones de ejecucion de NCNN fijadas EXPLICITAMENTE (en ARM, NCNN usa FP16 por defecto):
  fp32  -> use_fp16_packed/storage/arithmetic = False
  fp16  -> pesos FP16 + use_fp16_packed/storage/arithmetic = True (la aritmetica FP16 solo actua si la CPU la soporta)
  int8  -> pesos INT8 + use_int8_inference = True (capas no cuantizadas en FP16 como en fp16)

    python3 scripts/c2_quant_bench.py --label RPi4B --images ~/edge_kit/data/grouped_s0/test/images
    python3 scripts/c2_quant_bench.py --label RPi4B --seeds 0          # solo semilla 0 (prueba rapida)
Salida: results/<label>/preds/<variante>.json  y  results/<label>/quant_<label>.jsonl
Se puede interrumpir y volver a lanzar: salta las variantes ya hechas.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np

try:
    import cv2                                   # cv2.imread aplica la orientacion EXIF (igual que Ultralytics)
except Exception:
    cv2 = None
    from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(r"^(?P<model>.+)_s(?P<seed>\d+)_(?P<prec>fp32|fp16|int8-[A-Za-z0-9]+)$")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def read_rgb(p):
    if cv2 is not None:
        im = cv2.imread(str(p))
        return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    with Image.open(p) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def letterbox(im, size=640):
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR) if cv2 is not None else \
        np.asarray(Image.fromarray(im).resize((nw, nh), Image.BILINEAR))
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = rs
    x = np.ascontiguousarray(out.transpose(2, 0, 1), dtype=np.float32) / 255.0      # CHW, RGB, 0-1
    return x, r, left, top


def nms(boxes, scores, iou):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = order[1:][inter / (areas[i] + areas[order[1:]] - inter + 1e-9) <= iou]
    return np.array(keep, int)


def decode(out, r, left, top, w0, h0, conf, iou=0.7, max_det=300, multi_label=False, max_nms=30000):
    """out: (4+nc, N): cx, cy, w, h (pixeles de la imagen 640) y puntuaciones por clase (con sigmoide)."""
    out = np.asarray(out)
    out = out.reshape(out.shape[-2], out.shape[-1])
    if out.shape[0] > out.shape[1]:
        out = out.T
    box, sc = out[:4].T, out[4:].T
    if multi_label:                                   # como la validacion de Ultralytics
        i, j = np.nonzero(sc > conf)
        b, s, c = box[i], sc[i, j], j
    else:
        c = sc.argmax(1); s = sc[np.arange(len(c)), c]; m = s > conf
        b, s, c = box[m], s[m], c[m]
    if not len(s):
        return np.zeros((0, 6), np.float32)
    if len(s) > max_nms:
        t = np.argsort(-s)[:max_nms]; b, s, c = b[t], s[t], c[t]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    k = nms(xyxy + c[:, None] * 7680.0, s, iou)[:max_det]        # NMS por clase
    xyxy = xyxy[k]
    xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - left) / r, 0, w0)
    xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - top) / r, 0, h0)
    return np.concatenate([xyxy, s[k, None], c[k, None]], 1)


class NcnnModel:
    def __init__(self, folder, prec, threads):
        import ncnn
        self.ncnn = ncnn
        self.net = ncnn.Net()
        o = self.net.opt
        o.use_vulkan_compute = False
        o.num_threads = threads
        fp16 = prec != "fp32"
        for k in ("use_fp16_packed", "use_fp16_storage", "use_fp16_arithmetic"):
            if hasattr(o, k):
                setattr(o, k, fp16)
        if hasattr(o, "use_bf16_storage"):
            o.use_bf16_storage = False
        if hasattr(o, "use_int8_inference"):
            o.use_int8_inference = prec.startswith("int8")
        self.opts = {k: bool(getattr(o, k)) for k in ("use_fp16_packed", "use_fp16_storage", "use_fp16_arithmetic",
                                                      "use_bf16_storage", "use_int8_inference") if hasattr(o, k)}
        f = Path(folder)
        if self.net.load_param(str(f / "model.ncnn.param")) != 0 or self.net.load_model(str(f / "model.ncnn.bin")) != 0:
            raise RuntimeError(f"No se pudo cargar {f}")

    def __call__(self, x):
        ex = self.net.create_extractor()
        ex.input("in0", self.ncnn.Mat(x).clone())
        _, out = ex.extract("out0")
        return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--images", default=str(ROOT / "data" / "test" / "images"))
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="por defecto todas las del kit")
    ap.add_argument("--latency-seed", type=int, default=0)
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--cooldown", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    import ncnn
    imgs = sorted(p for p in Path(os.path.expanduser(a.images)).iterdir() if p.suffix.lower() in IMG_EXT)
    if not imgs:
        raise SystemExit(f"No hay imagenes en {a.images}")
    variants = []
    for d in sorted(Path(a.models_dir).iterdir()):
        m = PAT.match(d.name)
        if m and (d / "model.ncnn.param").exists() and (a.seeds is None or int(m["seed"]) in a.seeds):
            variants.append((d, m["model"], int(m["seed"]), m["prec"]))
    if not variants:
        raise SystemExit(f"No hay variantes NCNN en {a.models_dir}")
    out = Path(os.path.expanduser(a.out)) / a.label
    (out / "preds").mkdir(parents=True, exist_ok=True)
    log = out / f"quant_{a.label}.jsonl"
    done_lat = set()
    if log.exists():
        done_lat = {json.loads(l)["variant"] for l in log.read_text(encoding="utf-8").splitlines()
                    if l.strip() and json.loads(l).get("median_total_ms") is not None}
    device = sh("tr -d '\\0' < /proc/device-tree/model") or platform.processor() or platform.machine()
    print(f"{device} | ncnn {getattr(ncnn, '__version__', '?')} | {len(imgs)} imagenes | {len(variants)} variantes", flush=True)

    for vi, (d, model, seed, prec) in enumerate(variants, 1):
        name = d.name
        pj = out / "preds" / f"{name}.json"
        need_acc = not pj.exists()
        need_lat = (not a.no_latency) and seed == a.latency_seed and name not in done_lat
        if not (need_acc or need_lat):
            print(f"[{vi}/{len(variants)}] {name}: ya hecho", flush=True)
            continue
        net = NcnnModel(d, prec, a.threads)
        size_mb = round(sum(f.stat().st_size for f in d.glob("model.ncnn.*")) / 2**20, 2)
        rec = dict(device_label=a.label, device=device, ncnn_version=getattr(ncnn, "__version__", "?"),
                   variant=name, model=model, seed=seed, precision=prec, size_mb=size_mb, ncnn_opts=net.opts,
                   threads=a.threads, imgsz=a.imgsz, n_images=len(imgs))
        if need_acc:
            print(f"[{vi}/{len(variants)}] {name}: precision sobre {len(imgs)} imagenes ...", flush=True)
            preds, tinf, t0 = [], [], time.time()
            for k, p in enumerate(imgs):
                im = read_rgb(p)
                if im is None:
                    print("  no se pudo leer", p.name); continue
                h0, w0 = im.shape[:2]
                x, r, l, t = letterbox(im, a.imgsz)
                t1 = time.perf_counter(); y = net(x); tinf.append((time.perf_counter() - t1) * 1e3)
                for x1, y1, x2, y2, s, c in decode(y, r, l, t, w0, h0, conf=0.001, multi_label=True):
                    preds.append(dict(file_name=p.name, category_id=int(c), score=round(float(s), 5),
                                      bbox=[round(float(x1), 2), round(float(y1), 2),
                                            round(float(x2 - x1), 2), round(float(y2 - y1), 2)]))
                del im, x, y
                if (k + 1) % 50 == 0:
                    print(f"  {k + 1}/{len(imgs)}  ({time.time() - t0:.0f} s)", flush=True)
            tmp = pj.with_suffix(".tmp")
            tmp.write_text(json.dumps(preds), encoding="utf-8"); tmp.replace(pj)
            rec.update(acc_n_pred=len(preds), acc_median_inference_ms=float(np.median(tinf)))
        if need_lat:
            print(f"  {name}: latencia ({a.warmup} + {a.n}) ...", flush=True)
            seq = (imgs * ((a.warmup + a.n) // len(imgs) + 1))[:a.warmup + a.n]
            t_start = sh("vcgencmd measure_temp")
            pre, inf, post, tot = [], [], [], []
            for k, p in enumerate(seq):
                im = read_rgb(p); h0, w0 = im.shape[:2]
                t0 = time.perf_counter(); x, r, l, t = letterbox(im, a.imgsz)
                t1 = time.perf_counter(); y = net(x)
                t2 = time.perf_counter(); decode(y, r, l, t, w0, h0, conf=0.25)
                t3 = time.perf_counter()
                if k >= a.warmup:
                    pre.append((t1 - t0) * 1e3); inf.append((t2 - t1) * 1e3)
                    post.append((t3 - t2) * 1e3); tot.append((t3 - t0) * 1e3)
                del im, x, y
            med = float(np.median(tot))
            rec.update(n=len(tot), warmup=a.warmup, median_pre_ms=float(np.median(pre)),
                       median_inference_ms=float(np.median(inf)), median_post_ms=float(np.median(post)),
                       median_total_ms=med, p95_total_ms=float(np.percentile(tot, 95)), fps=1000.0 / med,
                       temp_start=t_start, temp_end=sh("vcgencmd measure_temp"), throttled=sh("vcgencmd get_throttled"))
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        msg = f"  -> {size_mb} MB"
        if "acc_median_inference_ms" in rec:
            msg += f" | {rec['acc_n_pred']} pred. | inferencia {rec['acc_median_inference_ms']:.0f} ms"
        if "median_total_ms" in rec:
            msg += f" | latencia {rec['median_total_ms']:.0f} ms (p95 {rec['p95_total_ms']:.0f}) | {rec['temp_end']} {rec['throttled']}"
        print(msg, flush=True)
        del net
        if need_lat and a.cooldown > 0 and vi < len(variants):
            time.sleep(a.cooldown)
    print("Listo ->", out)


if __name__ == "__main__":
    main()
