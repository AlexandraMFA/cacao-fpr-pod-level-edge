"""Paso 2 - Agrupa fotos de la MISMA mazorca y mide la fuga de la particion oficial.

El dataset fotografia cada mazorca desde varios angulos. Dos imagenes se unen en el
mismo grupo si:
  (a) son casi identicas visualmente (dHash, tambien en espejo, Hamming <= --thr), o
  (b) fueron tomadas con el mismo modelo de camara con <= --time-window segundos de
      diferencia (EXIF DateTimeOriginal) y comparten el conjunto de clases.
Es una heuristica: revisa a mano los grupos de review_groups.csv antes de publicar.

Salidas: data/official/groups.csv, results/audit_groups.json, results/review_groups.csv

    python scripts/02_audit_groups.py --thr 10 --time-window 30
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from common import ROOT, dhash


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def parse_dt(s):
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s.strip()[:19], fmt)
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default=str(ROOT / "data" / "official"))
    ap.add_argument("--thr", type=int, default=10)
    ap.add_argument("--time-window", type=int, default=30)
    a = ap.parse_args()
    off = Path(a.official)
    rows = list(csv.DictReader(open(off / "inventory.csv", encoding="utf-8")))
    n = len(rows)
    print(f"{n} imagenes; calculando hashes...")
    H, F = [], []
    for r in rows:
        p = off / r["split"] / "images" / r["image"]
        H.append(dhash(p)); F.append(dhash(p, flip=True))
    dsu = DSU(n)
    vis = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = min(bin(H[i] ^ H[j]).count("1"), bin(H[i] ^ F[j]).count("1"))
            if d <= a.thr:
                dsu.union(i, j); vis += 1
    # temporal links
    tl = 0
    by_cam = defaultdict(list)
    for i, r in enumerate(rows):
        t = parse_dt(r.get("datetime", ""))
        if t:
            by_cam[(r.get("model", ""), r["classes"])].append((t, i))
    for lst in by_cam.values():
        lst.sort()
        for (t1, i1), (t2, i2) in zip(lst, lst[1:]):
            if (t2 - t1).total_seconds() <= a.time_window:
                dsu.union(i1, i2); tl += 1
    gid = {}
    groups = defaultdict(list)
    for i in range(n):
        root = dsu.find(i)
        gid.setdefault(root, f"g{len(gid):05d}")
        groups[gid[root]].append(i)
    with open(off / "groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "group", "classes"])
        for i, r in enumerate(rows):
            w.writerow([r["image"], r["split"], gid[dsu.find(i)], r["classes"]])

    sizes = Counter(len(v) for v in groups.values())
    cross = {g: sorted({rows[i]["split"] for i in v}) for g, v in groups.items()
             if len({rows[i]["split"] for i in v}) > 1}
    leak = {}
    for s in ("val", "test"):
        imgs = [i for i, r in enumerate(rows) if r["split"] == s]
        if imgs:
            k = sum(any(rows[j]["split"] == "train" for j in groups[gid[dsu.find(i)]]) for i in imgs)
            leak[s] = {"images_sharing_group_with_train": k, "total": len(imgs), "pct": round(100 * k / len(imgs), 1)}
    rep = dict(images=n, groups=len(groups), visual_links=vis, temporal_links=tl,
               group_size_distribution=dict(sorted(sizes.items())), groups_crossing_splits=len(cross),
               leakage_official_split=leak, thr=a.thr, time_window_s=a.time_window,
               images_with_exif_time=sum(bool(parse_dt(r.get("datetime", ""))) for r in rows))
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "audit_groups.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    big = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:40]
    with open(res / "review_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "size", "splits", "images"])
        for g, v in big:
            w.writerow([g, len(v), ";".join(sorted({rows[i]["split"] for i in v})), ";".join(rows[i]["image"] for i in v)])
    print(json.dumps(rep, indent=1))
    print("\nRevisa a mano results/review_groups.csv (los 40 grupos mas grandes).")
    if any(g > 30 for g in sizes):
        print("!! Hay grupos muy grandes: baja --thr o --time-window para no unir mazorcas distintas.")


if __name__ == "__main__":
    main()
