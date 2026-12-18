"""Evaluacion COCO (pycocotools) con bootstrap de imagenes que reproduce EXACTAMENTE COCOeval.accumulate.

1) COCOeval.evaluate() hace el emparejamiento oficial de COCO por imagen y categoria.
2) Se guardan, por categoria, todas las detecciones evaluadas (puntuacion, acierto y "ignorada" para cada
   umbral IoU 0.50:0.05:0.95) y el numero de objetos no ignorados por imagen.
3) El AP de una muestra bootstrap (imagenes con reposicion) se calcula con el mismo algoritmo de
   COCOeval.accumulate (101 puntos de recall), ponderando cada imagen por las veces que aparece en la muestra.
   Con pesos = 1 el resultado coincide con pycocotools (se verifica en cada ejecucion).
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def coco_from_dict(d: dict) -> COCO:
    c = COCO()
    c.dataset = d
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def run_cocoeval(gt: COCO, dets: list, quiet: bool = True) -> COCOeval:
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        dt = gt.loadRes(dets) if dets else COCO()
        E = COCOeval(gt, dt, "bbox")
        E.evaluate()
        E.accumulate()
        E.summarize()
    return E


def per_class_from_eval(E: COCOeval) -> dict:
    """AP50-95 y AP50 por categoria a partir de E.eval['precision'] (area 'all', maxDets[-1])."""
    p = E.eval["precision"][:, :, :, 0, -1]          # T x R x K
    out = {}
    for k, cid in enumerate(E.params.catIds):
        pk = p[:, :, k]
        if (pk > -1).any():
            out[cid] = dict(AP50_95=float(np.mean(pk[pk > -1])), AP50=float(np.mean(pk[0][pk[0] > -1])))
        else:
            out[cid] = dict(AP50_95=float("nan"), AP50=float("nan"))
    return out


class BootCache:
    """Detecciones evaluadas por COCOeval, preparadas para recalcular AP con pesos por imagen."""

    def __init__(self, E: COCOeval):
        p = E.params
        self.cat_ids = list(p.catIds)
        self.img_ids = list(p.imgIds)
        self.rec_thrs = p.recThrs
        self.T = len(p.iouThrs)
        I, A = len(self.img_ids), len(p.areaRng)
        a0 = 0                                       # area 'all'
        maxdet = p.maxDets[-1]
        self.cats = []
        for k in range(len(self.cat_ids)):
            S, TP, IG, IMG = [], [], [], []
            npig = np.zeros(I)
            for i in range(I):
                e = E.evalImgs[k * A * I + a0 * I + i]
                if e is None:
                    continue
                s = np.asarray(e["dtScores"][:maxdet], float)
                S.append(s)
                TP.append(np.asarray(e["dtMatches"])[:, :maxdet] != 0)
                IG.append(np.asarray(e["dtIgnore"])[:, :maxdet].astype(bool))
                IMG.append(np.full(len(s), i))
                npig[i] = np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)
            if S:
                S = np.concatenate(S); TP = np.concatenate(TP, 1); IG = np.concatenate(IG, 1); IMG = np.concatenate(IMG)
            else:
                S = np.zeros(0); TP = np.zeros((self.T, 0), bool); IG = np.zeros((self.T, 0), bool); IMG = np.zeros(0, int)
            o = np.argsort(-S, kind="mergesort")       # mismo orden que COCOeval.accumulate
            self.cats.append(dict(S=S[o], TP=TP[:, o] & ~IG[:, o], FP=~TP[:, o] & ~IG[:, o], IMG=IMG[o], npig=npig))

    def _curve(self, c, w):
        wd = w[c["IMG"]]
        tp = np.cumsum(c["TP"] * wd, axis=1)
        fp = np.cumsum(c["FP"] * wd, axis=1)
        npig = float(np.dot(c["npig"], w))
        return tp, fp, npig, wd

    def ap(self, w=None):
        """Devuelve AP (K x T) con pesos por imagen w (None = todas las imagenes una vez)."""
        w = np.ones(len(self.img_ids)) if w is None else np.asarray(w, float)
        R = len(self.rec_thrs)
        out = np.full((len(self.cats), self.T), np.nan)
        for k, c in enumerate(self.cats):
            tp, fp, npig, _ = self._curve(c, w)
            if npig == 0:
                continue
            for t in range(self.T):
                if tp.shape[1] == 0:
                    out[k, t] = 0.0
                    continue
                rc = tp[t] / npig
                pr = tp[t] / np.maximum(tp[t] + fp[t], np.spacing(1))
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                inds = np.searchsorted(rc, self.rec_thrs, side="left")
                q = np.zeros(R)
                ok = inds < len(pr)
                q[ok] = pr[inds[ok]]
                out[k, t] = q.mean()
        return out

    def recall_at_precision(self, k, pmin=0.80, w=None, t=0):
        """Mayor recall alcanzable (IoU 0.50 por defecto) con precision >= pmin en algun umbral de confianza."""
        w = np.ones(len(self.img_ids)) if w is None else np.asarray(w, float)
        c = self.cats[k]
        tp, fp, npig, wd = self._curve(c, w)
        if npig == 0:
            return float("nan")
        n = tp[t] + fp[t]
        valid = (wd > 0) & (n > 0)
        if not valid.any():
            return 0.0
        prec = tp[t][valid] / n[valid]
        rec = tp[t][valid] / npig
        ok = prec >= pmin
        return float(rec[ok].max()) if ok.any() else 0.0


def boot_weights(n_img: int, n_boot: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float) for _ in range(n_boot)]


def ci(v, alpha=0.05):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))) if len(v) else (float("nan"),) * 2


def p_boot(diff):
    """p bilateral aproximado: 2 x proporcion de remuestreos con signo contrario al de la media."""
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    if not len(d):
        return float("nan")
    frac = np.mean(d <= 0) if d.mean() > 0 else np.mean(d >= 0)
    return float(min(1.0, 2 * frac))
