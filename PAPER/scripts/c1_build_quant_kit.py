"""Kit NCNN FP32 / FP16 / INT8 para la Raspberry Pi (ARTICULO, carpeta PAPER). Se ejecuta en la laptop.

Para cada modelo E1 (particion por mazorca) y semilla:
  - FP32 y FP16: exportacion NCNN de Ultralytics (half=False / half=True).
  - INT8: herramientas oficiales de NCNN (ncnn2table + ncnn2int8) sobre el modelo FP32, con dos conjuntos de
    calibracion de ENTRENAMIENTO (nunca validacion ni prueba): "random" (al azar) y "m1rich" (la mitad con m1).
    Las herramientas no vienen en el paquete pip: se buscan en PAPER\\tools\\ncnn (o --ncnn-tools).
    Si no se encuentran, se omite INT8 y se avisa.
  - Controles INT8 (calibracion "random"): int8-nodfl = sin cuantizar la capa DFL (convierte la distribucion
    softmax de distancias en coordenadas de la caja); int8-nohead = toda la cabeza Detect sin cuantizar
    (queda en FP16/FP32). Se hace quitando esas capas de la tabla de calibracion antes de ncnn2int8.
Los pesos de la tesis solo se LEEN: se copian a PAPER\\runs\\edge_quant y se exportan alli.

    python PAPER/scripts/c1_build_quant_kit.py                        # 3 modelos x 3 semillas
    python PAPER/scripts/c1_build_quant_kit.py --seeds 0 --with-images  # incluye las imagenes de prueba en el kit
Salida: PAPER/edge_quant_kit/  (copiar completo a la Raspberry Pi)
"""
import argparse
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from paper_common import PAPER, P_RUNS, PROJECT
from common import DATA, EARLY_CLASS, class_names, label_of, list_images, read_yolo

MODELS = ["yolov8n", "yolo11n", "yolo26n"]
HERE = Path(__file__).resolve().parent


def find_tool(root: Path, name: str):
    exe = name + (".exe" if os.name == "nt" else "")
    hits = sorted(root.rglob(exe)) if root.exists() else []
    # el zip trae x86, x64, arm y arm64: en la laptop se usa x64 (nunca arm)
    pref = [h for h in hits if "x64" in str(h).lower() and "arm" not in str(h).lower()]
    hits = pref or [h for h in hits if "arm" not in str(h).lower()]
    if hits:
        return hits[0]
    w = shutil.which(name)
    return Path(w) if w else None


def ascii_workdir() -> Path:
    """Las herramientas de NCNN pueden fallar con rutas con tildes o espacios: se trabaja en una carpeta ASCII."""
    for base in (Path(tempfile.gettempdir()), Path(os.environ.get("SystemDrive", "C:") + "\\"), Path("D:\\")):
        try:
            s = str(base)
            s.encode("ascii")
            if " " in s:
                continue
            d = base / "ncnn_q_tmp"
            d.mkdir(exist_ok=True)
            (d / ".w").write_text("ok"); (d / ".w").unlink()
            return d
        except Exception:
            continue
    raise SystemExit("No encuentro una carpeta temporal sin tildes ni espacios para las herramientas de NCNN")


def calib_sets(n, seed=0):
    names = class_names()
    k = names.index(EARLY_CLASS)
    tr = list_images(DATA / "grouped_s0" / "train" / "images")
    rng = random.Random(seed)
    has = [p for p in tr if any(b[0] == k for b in read_yolo(label_of(p)))]
    rest = [p for p in tr if p not in set(has)]
    m1rich = rng.sample(has, min(n // 2, len(has)))
    m1rich += rng.sample(rest, min(n - len(m1rich), len(rest)))
    return {"random": random.Random(seed + 1).sample(tr, min(n, len(tr))), "m1rich": m1rich}


def export_ncnn(pt: Path, half: bool, dst: Path):
    """PyTorch/pnnx (C++) no admite rutas con tildes en Windows: se exporta en una carpeta ASCII y se mueve."""
    from ultralytics import YOLO
    if (dst / "model.ncnn.bin").exists():
        return
    tmp = ascii_workdir() / "export"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tpt = tmp / pt.name
    shutil.copy2(pt, tpt)
    p = Path(YOLO(str(tpt)).export(format="ncnn", imgsz=640, half=half, device="cpu"))
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(p, dst)
    shutil.rmtree(tmp, ignore_errors=True)


CONV_TYPES = ("Convolution", "ConvolutionDepthWise")


def param_layers(param: Path):
    """[(tipo, nombre, entradas, salidas)] en el orden del archivo .param de NCNN."""
    out = []
    for line in param.read_text(encoding="utf-8").splitlines()[2:]:
        t = line.split()
        if len(t) < 4:
            continue
        ni, no = int(t[2]), int(t[3])
        out.append((t[0], t[1], t[4:4 + ni], t[4 + ni:4 + ni + no]))
    return out


def dfl_layers(layers):
    """Convoluciones que reciben (directa o via Split/Reshape/Permute) la salida de un Softmax: la capa DFL."""
    soft = {b for ty, _, _, outs in layers if ty == "Softmax" for b in outs}
    changed = True
    while changed:
        changed = False
        for ty, _, ins, outs in layers:
            if ty in ("Split", "Reshape", "Permute") and set(ins) & soft and not set(outs) <= soft:
                soft |= set(outs); changed = True
    return [n for ty, n, ins, _ in layers if ty in CONV_TYPES and set(ins) & soft]


def head_layers(layers, pt: Path):
    """Las ultimas K convoluciones del .param, con K = numero de Conv2d de la cabeza Detect usadas al exportar
    (cv2, cv3 y dfl). pnnx escribe las capas en el orden del forward y Detect es el ultimo modulo."""
    import torch.nn as nn
    from ultralytics import YOLO
    det = YOLO(str(pt)).model.model[-1]
    k = sum(isinstance(x, nn.Conv2d) for part in ("cv2", "cv3", "dfl") if hasattr(det, part) and getattr(det, part) is not None
            for x in getattr(det, part).modules())
    convs = [n for ty, n, _, _ in layers if ty in CONV_TYPES]
    return convs[-k:], k


def filter_table(src: Path, dst: Path, exclude):
    ex = set(exclude)
    keep = [l for l in src.read_text(encoding="utf-8").splitlines()
            if l.split() and l.split()[0] not in ex and l.split()[0].rsplit("_param_", 1)[0] not in ex]
    dst.write_text("\n".join(keep) + "\n", encoding="utf-8")


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Fallo {' '.join(map(str, cmd))}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--ncnn-tools", default=str(PAPER / "tools" / "ncnn"))
    ap.add_argument("--calib-n", type=int, default=200)
    ap.add_argument("--calib", nargs="+", default=["random"], help="random y/o m1rich (m1rich no cambio nada en la laptop)")
    ap.add_argument("--int8-controls", nargs="*", default=["nodfl", "nohead"])
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--with-images", action="store_true", help="copia las imagenes de prueba al kit (~1 GB)")
    ap.add_argument("--out", default=str(PAPER / "edge_quant_kit"))
    a = ap.parse_args()

    kit = Path(a.out)
    (kit / "models").mkdir(parents=True, exist_ok=True)
    (kit / "scripts").mkdir(exist_ok=True)
    work = P_RUNS / "edge_quant" / "export"
    work.mkdir(parents=True, exist_ok=True)

    t_table = find_tool(Path(a.ncnn_tools), "ncnn2table")
    t_int8 = find_tool(Path(a.ncnn_tools), "ncnn2int8")
    do_int8 = bool(t_table and t_int8)
    if not do_int8:
        print("AVISO: no encuentro ncnn2table / ncnn2int8 en", a.ncnn_tools, "-> se omite INT8 (solo FP32 y FP16).")
        print("       Descarga la version de NCNN para Windows (github.com/Tencent/ncnn/releases, archivo *windows-vs2022*),")
        print("       descomprimela en PAPER\\tools\\ncnn y vuelve a ejecutar: las variantes ya exportadas se reutilizan.")
    else:
        print("Herramientas NCNN:", t_table, "|", t_int8)
        tmp = ascii_workdir()
        calib = {k: v for k, v in calib_sets(a.calib_n).items() if k in a.calib}
        lists = {}
        for cal, imgs in calib.items():
            cd = tmp / f"calib_{cal}"
            cd.mkdir(exist_ok=True)
            for p in imgs:
                if not (cd / p.name).exists():
                    shutil.copy2(p, cd / p.name)
            (tmp / f"calib_{cal}.txt").write_text("\n".join(f"calib_{cal}/{p.name}" for p in imgs) + "\n", encoding="ascii")
            lists[cal] = f"calib_{cal}.txt"
            m1 = sum(any(b[0] == class_names().index(EARLY_CLASS) for b in read_yolo(label_of(p))) for p in imgs)
            print(f"Calibracion {cal}: {len(imgs)} imagenes de entrenamiento ({m1} con m1)")

    for m in a.models:
        for s in a.seeds:
            run_name = f"E1_{m}_640px_grouped_s0_s{s}"
            src = next((c for c in [PROJECT / "runs" / "train" / run_name / "weights" / "best.pt",
                                    P_RUNS / "train" / run_name / "weights" / "best.pt"] if c.exists()), None)
            if src is None:
                print("No encuentro los pesos de", run_name, "-> se omite"); continue
            base = f"{m}_s{s}"
            pt = work / f"{base}.pt"
            if not pt.exists():
                shutil.copy2(src, pt)
            print(f"===== {base} =====")
            fp32 = kit / "models" / f"{base}_fp32"
            export_ncnn(pt, False, fp32)
            export_ncnn(pt, True, kit / "models" / f"{base}_fp16")
            if do_int8:
                shutil.copy2(fp32 / "model.ncnn.param", tmp / "m.param")
                shutil.copy2(fp32 / "model.ncnn.bin", tmp / "m.bin")
                for cal, lst in lists.items():
                    dst = kit / "models" / f"{base}_int8-{cal}"
                    if (dst / "model.ncnn.bin").exists():
                        continue
                    print(f"  INT8 ({cal}): calibrando ...", flush=True)
                    run([str(t_table), "m.param", "m.bin", lst, "m.table", "mean=[0,0,0]",
                         "norm=[0.003921569,0.003921569,0.003921569]", "shape=[640,640,3]", "pixel=RGB",
                         f"thread={a.threads}", "method=kl"], cwd=tmp)
                    run([str(t_int8), "m.param", "m.bin", "q.param", "q.bin", "m.table"], cwd=tmp)
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(tmp / "q.param"), dst / "model.ncnn.param")
                    shutil.move(str(tmp / "q.bin"), dst / "model.ncnn.bin")
                    shutil.copy2(tmp / "m.table", dst / "calibration.table")
                    if (fp32 / "metadata.yaml").exists():
                        shutil.copy2(fp32 / "metadata.yaml", dst / "metadata.yaml")
                # controles: misma tabla "random" sin la capa DFL / sin la cabeza Detect
                ref = kit / "models" / f"{base}_int8-random" / "calibration.table"
                if a.int8_controls and ref.exists():
                    layers = param_layers(fp32 / "model.ncnn.param")
                    excl = {}
                    if "nodfl" in a.int8_controls:
                        excl["nodfl"] = dfl_layers(layers)
                    if "nohead" in a.int8_controls:
                        hl, k = head_layers(layers, pt)
                        excl["nohead"] = hl
                    for ctl, names_ex in excl.items():
                        dst = kit / "models" / f"{base}_int8-{ctl}"
                        if (dst / "model.ncnn.bin").exists():
                            continue
                        if not names_ex:
                            print(f"  INT8 ({ctl}): el modelo no tiene esas capas (p. ej. YOLO26n no tiene DFL) -> se omite")
                            continue
                        print(f"  INT8 ({ctl}): {len(names_ex)} capas sin cuantizar ({names_ex[0]} ... {names_ex[-1]})", flush=True)
                        filter_table(ref, tmp / "f.table", names_ex)
                        run([str(t_int8), "m.param", "m.bin", "q.param", "q.bin", "f.table"], cwd=tmp)
                        dst.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(tmp / "q.param"), dst / "model.ncnn.param")
                        shutil.move(str(tmp / "q.bin"), dst / "model.ncnn.bin")
                        shutil.copy2(tmp / "f.table", dst / "calibration.table")
                        (dst / "capas_sin_cuantizar.txt").write_text("\n".join(names_ex) + "\n", encoding="utf-8")
                        if (fp32 / "metadata.yaml").exists():
                            shutil.copy2(fp32 / "metadata.yaml", dst / "metadata.yaml")

    # variantes de calibracion no pedidas (p. ej. m1rich): fuera del kit de la Pi (sus resultados de laptop se conservan)
    keep_cal = set(a.calib) | set(a.int8_controls)
    for d in sorted((kit / "models").glob("*_int8-*")):
        if d.name.rsplit("_int8-", 1)[1] not in keep_cal:
            dst = P_RUNS / "edge_quant" / "fuera_del_kit" / d.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            shutil.move(str(d), str(dst))
            print("Fuera del kit (no se medira en la Pi):", d.name)
    shutil.copy2(HERE / "c2_quant_bench.py", kit / "scripts" / "c2_quant_bench.py")
    sh = (PAPER / "run_quant_pi.sh").read_bytes().replace(b"\r\n", b"\n")
    (kit / "run_quant_pi.sh").write_bytes(sh)
    if a.with_images:
        d = kit / "data" / "test" / "images"
        d.mkdir(parents=True, exist_ok=True)
        for p in list_images(DATA / "grouped_s0" / "test" / "images"):
            if not (d / p.name).exists():
                shutil.copy2(p, d / p.name)
    print("\nVariantes en el kit:")
    for d in sorted((kit / "models").iterdir()):
        mb = sum(f.stat().st_size for f in d.glob("model.ncnn.*")) / 2**20
        print(f"  {d.name:28s} {mb:6.2f} MB")
    print(f"\nKit listo en {kit}. Copialo a la Raspberry Pi y ejecuta:  bash run_quant_pi.sh")


if __name__ == "__main__":
    main()
