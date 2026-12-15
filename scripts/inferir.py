#!/usr/bin/env python3
"""Detecta y cuenta arándanos en una imagen o carpeta y guarda las imágenes anotadas.

Uso:
  python scripts/inferir.py --pesos runs/.../best.pt --fuente datos/blueberrydcm_2c/images/test --imgsz 1920
  # modelo por teselas, con el umbral de cada clase que eligió evaluar.py:
  python scripts/inferir.py --pesos runs/yolo11m_teselas2560/weights/best.pt --teselas 3072 \
         --conf 0.35 0.45 --fuente datos/blueberrydcm_2c/images/test
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from arandanos.teselas import predecir_teselas  # noqa: E402

COLORES = [(60, 180, 75), (200, 70, 40), (0, 130, 200), (230, 25, 75)]  # BGR por clase


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", type=Path, required=True)
    ap.add_argument("--fuente", type=Path, required=True, help="imagen o carpeta")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, nargs="+", default=[0.25],
                    help="un umbral para todas las clases o uno por clase (los que dio evaluar.py)")
    ap.add_argument("--teselas", type=int, default=0,
                    help="lado mayor de trabajo para inferir por teselas (0 = foto entera a --imgsz)")
    ap.add_argument("--lado-tesela", type=int, default=1024)
    ap.add_argument("--solape", type=int, default=256)
    ap.add_argument("--ampliacion-max", type=float, default=0,
                    help="con teselas, cuántas veces como máximo se amplía una foto chica (0 = sin tope)")
    ap.add_argument("--dispositivo", default="0")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados" / "inferencia")
    a = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    modelo = YOLO(str(a.pesos))
    nombres = modelo.names
    if len(a.conf) not in (1, len(nombres)):
        ap.error(f"--conf necesita 1 valor o {len(nombres)} (uno por clase)")
    umbral = np.resize(np.asarray(a.conf, dtype=float), len(nombres))
    imgs = [a.fuente] if a.fuente.is_file() else sorted(
        p for p in a.fuente.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    a.salida.mkdir(parents=True, exist_ok=True)

    filas, tiempos = [], []
    for img in imgs:
        dibujo = cv2.imread(str(img))
        t0 = time.perf_counter()
        if a.teselas:
            p = predecir_teselas(modelo, dibujo, a.teselas, a.lado_tesela, a.solape, conf=umbral.min(),
                                 dispositivo=a.dispositivo, ampliacion_max=a.ampliacion_max or None)
            cajas, confs, cls = p["cajas"], p["conf"], p["clases"]
        else:
            r = modelo.predict(source=dibujo, imgsz=a.imgsz, conf=umbral.min(), max_det=1000,
                               device=a.dispositivo, verbose=False)[0]
            cajas = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
        tiempos.append((time.perf_counter() - t0) * 1e3)
        m = confs >= umbral[cls]
        cajas, cls = cajas[m], cls[m]
        conteo = np.bincount(cls, minlength=len(nombres))
        grosor = max(1, round(max(dibujo.shape[:2]) / 900))
        for (x1, y1, x2, y2), c in zip(cajas.astype(int), cls):
            cv2.rectangle(dibujo, (x1, y1), (x2, y2), COLORES[c % len(COLORES)], grosor)
        texto = "  ".join(f"{nombres[i]}: {conteo[i]}" for i in range(len(nombres)))
        escala = max(0.6, max(dibujo.shape[:2]) / 1600)
        cv2.putText(dibujo, texto, (15, int(40 * escala)), cv2.FONT_HERSHEY_SIMPLEX, escala,
                    (255, 255, 255), int(4 * escala), cv2.LINE_AA)
        cv2.putText(dibujo, texto, (15, int(40 * escala)), cv2.FONT_HERSHEY_SIMPLEX, escala,
                    (0, 0, 0), max(1, int(1.5 * escala)), cv2.LINE_AA)
        cv2.imwrite(str(a.salida / f"{img.stem}_conteo.jpg"), dibujo)
        filas.append({"imagen": img.name, **{nombres[i]: int(conteo[i]) for i in range(len(nombres))},
                      "total": int(conteo.sum())})
        print(f"{img.name}: {texto}  (total {conteo.sum()})")

    with open(a.salida / "conteos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"\n{len(imgs)} imágenes · {np.mean(tiempos):.0f} ms por foto (de punta a punta) · salida en {a.salida}")


if __name__ == "__main__":
    main()
