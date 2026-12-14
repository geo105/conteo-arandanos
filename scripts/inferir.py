#!/usr/bin/env python3
"""Detecta y cuenta arándanos en una imagen o carpeta y guarda las imágenes anotadas.

Uso:
  python scripts/inferir.py --pesos runs/.../best.pt --fuente datos/blueberrydcm_2c/images/test
"""
import argparse
import csv
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
COLORES = [(60, 180, 75), (200, 70, 40), (0, 130, 200), (230, 25, 75)]  # BGR por clase


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", type=Path, required=True)
    ap.add_argument("--fuente", type=Path, required=True, help="imagen o carpeta")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25, help="usa el umbral que dio evaluar.py")
    ap.add_argument("--dispositivo", default="0")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados" / "inferencia")
    a = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    modelo = YOLO(str(a.pesos))
    nombres = modelo.names
    imgs = [a.fuente] if a.fuente.is_file() else sorted(
        p for p in a.fuente.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    a.salida.mkdir(parents=True, exist_ok=True)

    filas, tiempos = [], []
    for img in imgs:
        r = modelo.predict(source=str(img), imgsz=a.imgsz, conf=a.conf, max_det=1000,
                           device=a.dispositivo, verbose=False)[0]
        tiempos.append(r.speed["inference"])
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conteo = np.bincount(cls, minlength=len(nombres))
        dibujo = r.orig_img.copy()
        grosor = max(1, round(max(dibujo.shape[:2]) / 900))
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy().astype(int), cls):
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
    print(f"\n{len(imgs)} imágenes · inferencia media {np.mean(tiempos):.1f} ms · salida en {a.salida}")


if __name__ == "__main__":
    main()
