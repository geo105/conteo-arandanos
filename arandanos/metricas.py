"""Métricas de detección y conteo calculadas desde cero (solo NumPy).

La idea es no depender de una caja negra: a partir de las cajas predichas y
anotadas se arma la matriz de confusión de detección y de ahí salen
precisión, recall y F1 por clase, además del error de conteo por imagen.

Convenciones:
- Cajas en formato xyxy (x1, y1, x2, y2) en píxeles.
- La matriz de confusión tiene una fila/columna extra al final para el
  "fondo": filas = clase real, columnas = clase predicha.
    M[c, k]   objeto real de clase c detectado como clase k
    M[c, -1]  objeto real de clase c que nadie detectó  (falso negativo)
    M[-1, k]  detección de clase k que no corresponde a ningún objeto (falso positivo)
"""
from __future__ import annotations

import numpy as np


def iou_matriz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre cada caja de `a` (N, 4) y cada caja de `b` (M, 4). Devuelve (N, M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def emparejar(gt_cajas, pred_cajas, umbral_iou: float = 0.5):
    """Emparejamiento uno a uno, voraz por IoU descendente (sin mirar la clase).

    Devuelve (pares, gt_sin_pareja, pred_sin_pareja), donde `pares` es una
    lista de (indice_gt, indice_pred).
    """
    iou = iou_matriz(gt_cajas, pred_cajas)
    pares, usados_g, usados_p = [], set(), set()
    if iou.size:
        g, p = np.nonzero(iou >= umbral_iou)
        orden = np.argsort(-iou[g, p], kind="stable")
        for i in orden:
            gi, pi = int(g[i]), int(p[i])
            if gi in usados_g or pi in usados_p:
                continue
            pares.append((gi, pi))
            usados_g.add(gi)
            usados_p.add(pi)
    n_g = iou.shape[0] if iou.size else len(np.asarray(gt_cajas).reshape(-1, 4))
    n_p = iou.shape[1] if iou.size else len(np.asarray(pred_cajas).reshape(-1, 4))
    return pares, [i for i in range(n_g) if i not in usados_g], [j for j in range(n_p) if j not in usados_p]


def aciertos_por_iou(gt_cajas, gt_clases, pred_cajas, pred_clases, umbrales_iou) -> np.ndarray:
    """Matriz booleana (n_pred, n_umbrales): ¿la predicción es un acierto a cada IoU?

    Mismo criterio que usa Ultralytics para su mAP: solo se emparejan cajas de
    la misma clase, uno a uno y de mayor a menor IoU. Sirve para calcular AP
    cuando las predicciones no salen de `model.val` (por ejemplo, por teselas).
    """
    gt_clases = np.asarray(gt_clases).reshape(-1)
    pred_clases = np.asarray(pred_clases).reshape(-1)
    umbrales_iou = np.asarray(umbrales_iou, dtype=float)
    correcto = np.zeros((len(pred_clases), len(umbrales_iou)), dtype=bool)
    iou = iou_matriz(gt_cajas, pred_cajas) * (gt_clases[:, None] == pred_clases[None, :])
    for k, u in enumerate(umbrales_iou):
        g, p = np.nonzero(iou >= u)
        if not len(g):
            continue
        pares = np.stack([g, p], axis=1)
        if len(pares) > 1:
            pares = pares[np.argsort(-iou[g, p], kind="stable")]
            pares = pares[np.unique(pares[:, 1], return_index=True)[1]]
            pares = pares[np.unique(pares[:, 0], return_index=True)[1]]
        correcto[pares[:, 1], k] = True
    return correcto


def matriz_confusion_imagen(gt_cajas, gt_clases, pred_cajas, pred_clases, n_clases: int,
                            umbral_iou: float = 0.5) -> np.ndarray:
    """Matriz (n_clases+1, n_clases+1) de una imagen; la última fila/columna es el fondo."""
    M = np.zeros((n_clases + 1, n_clases + 1), dtype=int)
    pares, g_solos, p_solos = emparejar(gt_cajas, pred_cajas, umbral_iou)
    gt_clases = np.asarray(gt_clases, dtype=int).ravel()
    pred_clases = np.asarray(pred_clases, dtype=int).ravel()
    for gi, pi in pares:
        M[gt_clases[gi], pred_clases[pi]] += 1
    for gi in g_solos:
        M[gt_clases[gi], -1] += 1
    for pi in p_solos:
        M[-1, pred_clases[pi]] += 1
    return M


def prf_desde_matriz(M: np.ndarray) -> dict:
    """Precisión, recall y F1 por clase (y micro) a partir de la matriz de confusión."""
    M = np.asarray(M)
    n = M.shape[0] - 1
    por_clase = []
    for c in range(n):
        tp = int(M[c, c])
        fp = int(M[:, c].sum() - tp)   # filas de otras clases + fila de fondo
        fn = int(M[c, :].sum() - tp)   # columnas de otras clases + columna de fondo
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        por_clase.append({"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1})
    tp = sum(d["tp"] for d in por_clase)
    fp = sum(d["fp"] for d in por_clase)
    fn = sum(d["fn"] for d in por_clase)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    micro = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
             "f1": 2 * p * r / (p + r) if p + r else 0.0}
    return {"por_clase": por_clase, "micro": micro}


def error_conteo(conteos_reales, conteos_predichos) -> dict:
    """Error absoluto medio (MAE) y error relativo medio del conteo por imagen."""
    y = np.asarray(conteos_reales, dtype=float)
    yh = np.asarray(conteos_predichos, dtype=float)
    if y.size == 0:
        return {"mae": 0.0, "error_relativo": 0.0}
    err = np.abs(yh - y)
    rel = np.divide(err, y, out=np.zeros_like(err), where=y > 0)
    return {"mae": float(err.mean()), "error_relativo": float(rel.mean())}


def umbral_por_conteo(confianzas, reales, umbrales) -> tuple[float, float]:
    """Umbral de confianza que minimiza el error absoluto medio del conteo por imagen.

    `confianzas` tiene una entrada por imagen con las confianzas de las
    detecciones de una clase, y `reales`, cuántos frutos de esa clase hay en
    cada imagen. No mira dónde están las cajas: un falso positivo puede
    compensar un fruto perdido, que para contar está bien y para detectar no.
    Con empate gana el umbral más alto. Devuelve (umbral, mae).
    """
    y = np.asarray(reales, dtype=float)
    mejor = None
    for u in umbrales:
        yh = np.array([np.count_nonzero(np.asarray(c) >= u) for c in confianzas], dtype=float)
        mae = float(np.abs(yh - y).mean()) if y.size else 0.0
        if mejor is None or mae <= mejor[1] + 1e-12:
            mejor = (float(u), mae)
    return mejor


def xywhn_a_xyxy(xywhn: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    """Etiquetas YOLO normalizadas (xc, yc, w, h) a cajas xyxy en píxeles."""
    a = np.asarray(xywhn, dtype=float).reshape(-1, 4)
    xc, yc, w, h = a[:, 0] * ancho, a[:, 1] * alto, a[:, 2] * ancho, a[:, 3] * alto
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)
