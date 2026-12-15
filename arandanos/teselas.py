"""Teselado para objetos pequeños: cortar, predecir por pedazos y volver a unir.

Las fotos de BlueberryDCM miden hasta ~3800 px y muchos arándanos ocupan
menos de 12 px cuando la foto entera se reduce a 1280 px. En vez de pedirle
a la GPU una entrada gigante, la foto se lleva a una escala de trabajo (lado
mayor = `lado_largo`) y se recorre con ventanas cuadradas de `lado` px que se
solapan `solape` px.

Para no contar dos veces un fruto que cae en dos ventanas, cada ventana tiene
un "núcleo": la zona del plano que le toca solo a ella (la frontera entre dos
ventanas vecinas pasa por la mitad de su solape). Una detección se queda en la
ventana cuyo núcleo contiene su centro. Si el solape es mayor que el fruto más
grande, todo fruto queda entero en la ventana que se lo queda.

Convenciones: cajas xyxy en píxeles; ventanas (x0, y0, x1, y1) con x1, y1
exclusivos.
"""
from __future__ import annotations

import numpy as np


def factor_escala(ancho: int, alto: int, lado_largo: int, ampliacion_max: float | None = None) -> float:
    """Factor que lleva la imagen a la escala de trabajo (lado mayor = lado_largo).

    Con `ampliacion_max`, una foto chica no se amplía más que ese factor: sin
    tope, una foto de 782 px se llevaría a 3072 px (casi 4 veces) y sus frutos
    quedarían mucho más grandes que los que el modelo vio al entrenar.
    """
    s = lado_largo / max(ancho, alto)
    return min(s, ampliacion_max) if ampliacion_max else s


def _cortes_1d(largo: int, lado: int, solape: int):
    """Inicios de ventana y límites de núcleo en una dimensión."""
    if largo <= lado:
        return [0], [(0, largo)], largo
    paso = lado - solape
    inicios = list(range(0, largo - lado, paso)) + [largo - lado]
    fronteras = [0.0]
    for a, b in zip(inicios[:-1], inicios[1:]):
        fronteras.append((b + a + lado) / 2)   # mitad del solape entre ventanas vecinas
    fronteras.append(float(largo))
    nucleos = list(zip(fronteras[:-1], fronteras[1:]))
    return inicios, nucleos, lado


def ventanas(ancho: int, alto: int, lado: int, solape: int):
    """Lista de (ventana, nucleo); la ventana no sale de la imagen.

    Si la imagen es más chica que `lado` en una dimensión, la ventana ocupa
    toda esa dimensión. Los núcleos forman una partición de la imagen.
    """
    if not 0 <= solape < lado:
        raise ValueError("se necesita 0 <= solape < lado")
    xs, nx, lx = _cortes_1d(ancho, lado, solape)
    ys, ny, ly = _cortes_1d(alto, lado, solape)
    salida = []
    for y0, (ny0, ny1) in zip(ys, ny):
        for x0, (nx0, nx1) in zip(xs, nx):
            salida.append(((x0, y0, x0 + lx, y0 + ly), (nx0, ny0, nx1, ny1)))
    return salida


def recortar_cajas(cajas: np.ndarray, clases: np.ndarray, ventana, min_visible: float = 0.5):
    """Cajas (en coordenadas de la imagen) vistas desde una ventana.

    Se recortan al borde de la ventana y se descartan las que quedan con menos
    de `min_visible` de su área original. Devuelve (cajas_en_ventana, clases).
    """
    cajas = np.asarray(cajas, dtype=float).reshape(-1, 4)
    clases = np.asarray(clases).reshape(-1)
    x0, y0, x1, y1 = ventana
    rec = cajas.copy()
    rec[:, [0, 2]] = rec[:, [0, 2]].clip(x0, x1)
    rec[:, [1, 3]] = rec[:, [1, 3]].clip(y0, y1)
    area = (cajas[:, 2] - cajas[:, 0]) * (cajas[:, 3] - cajas[:, 1])
    area_rec = (rec[:, 2] - rec[:, 0]) * (rec[:, 3] - rec[:, 1])
    ok = (area > 0) & (area_rec >= min_visible * area)
    rec = rec[ok] - np.array([x0, y0, x0, y0], dtype=float)
    return rec, clases[ok]


def en_nucleo(cajas: np.ndarray, nucleo) -> np.ndarray:
    """Máscara de las cajas cuyo centro cae en el núcleo [x0, x1) x [y0, y1)."""
    cajas = np.asarray(cajas, dtype=float).reshape(-1, 4)
    cx = (cajas[:, 0] + cajas[:, 2]) / 2
    cy = (cajas[:, 1] + cajas[:, 3]) / 2
    x0, y0, x1, y1 = nucleo
    return (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)


def predecir_teselas(modelo, imagen_bgr: np.ndarray, lado_largo: int, lado: int = 1024, solape: int = 256,
                     conf: float = 0.001, iou: float = 0.6, max_det: int = 1000, dispositivo="0",
                     lote: int = 8, ampliacion_max: float | None = None) -> dict:
    """Detecta en una foto completa recorriéndola por ventanas.

    Devuelve un dict con cajas (en píxeles de la foto original), conf y clases.
    Si la foto, ya escalada, cabe en una ventana, Ultralytics la lleva igual a
    `lado` px al predecir: ese es el mínimo de ampliación efectivo.
    """
    import cv2
    import torch
    from torchvision.ops import batched_nms

    alto, ancho = imagen_bgr.shape[:2]
    s = factor_escala(ancho, alto, lado_largo, ampliacion_max)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    img = cv2.resize(imagen_bgr, (round(ancho * s), round(alto * s)), interpolation=interp)
    lista = ventanas(img.shape[1], img.shape[0], lado, solape)

    cajas, confs, clases = [], [], []
    for i in range(0, len(lista), lote):
        grupo = lista[i:i + lote]
        recortes = [img[y0:y1, x0:x1] for (x0, y0, x1, y1), _ in grupo]
        res = modelo.predict(source=recortes, imgsz=lado, conf=conf, iou=iou, max_det=max_det,
                             device=dispositivo, verbose=False)
        for ((x0, y0, _, _), nucleo), r in zip(grupo, res):
            b = r.boxes.xyxy.cpu().numpy() + np.array([x0, y0, x0, y0], dtype=float)
            m = en_nucleo(b, nucleo)
            cajas.append(b[m])
            confs.append(r.boxes.conf.cpu().numpy()[m])
            clases.append(r.boxes.cls.cpu().numpy().astype(int)[m])

    cajas = np.concatenate(cajas) if cajas else np.zeros((0, 4))
    confs = np.concatenate(confs) if confs else np.zeros(0)
    clases = np.concatenate(clases) if clases else np.zeros(0, dtype=int)
    if len(cajas):
        # Por si un mismo fruto quedó partido en dos núcleos: NMS por clase sobre la foto entera.
        keep = batched_nms(torch.from_numpy(cajas).float(), torch.from_numpy(confs).float(),
                           torch.from_numpy(clases), iou).numpy()
        keep = keep[np.argsort(-confs[keep], kind="stable")][:max_det]
        cajas, confs, clases = cajas[keep], confs[keep], clases[keep]
    return {"cajas": cajas / s, "conf": confs, "clases": clases, "ancho": ancho, "alto": alto}
