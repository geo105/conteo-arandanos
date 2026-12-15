#!/usr/bin/env python3
"""Corta las fotos de entrenamiento y validación en teselas para entrenar a alta resolución.

Cada foto se lleva a un lado mayor de --lado-largo px (2560 por defecto, como
en el paper de BlueberryDCM) y se recorre con ventanas de --lado px que se
solapan --solape px. Un fruto cortado por el borde se conserva (recortado) si
sigue viéndose al menos --min-visible de su caja.

Así la GPU trabaja con entradas de 1024 px, pero cada arándano se ve el doble
de grande que con la foto entera a 1280 px. La prueba NO se tesela: se evalúa
sobre la foto completa con `evaluar.py --teselas 3072` (o 2560).

Uso:
  python scripts/preparar_teselas.py
  python scripts/entrenar.py --datos datos/blueberrydcm_2c_teselas2560/data.yaml --modelo yolo11m.pt \
         --imgsz 1024 --batch 4 --epocas 100 --nombre yolo11m_teselas2560
"""
import argparse
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from arandanos.metricas import xywhn_a_xyxy  # noqa: E402
from arandanos.teselas import factor_escala, recortar_cajas, ventanas  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", type=Path, default=RAIZ / "datos" / "blueberrydcm_2c")
    ap.add_argument("--lado-largo", type=int, default=2560)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--solape", type=int, default=256)
    ap.add_argument("--min-visible", type=float, default=0.5)
    a = ap.parse_args()

    import cv2
    import yaml

    destino = a.origen.parent / f"{a.origen.name}_teselas{a.lado_largo}"
    nombres = yaml.safe_load((a.origen / "data.yaml").read_text())["names"]
    for split in ("train", "val"):
        (destino / "images" / split).mkdir(parents=True, exist_ok=True)
        (destino / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_tes = n_obj = 0
        for img_p in sorted((a.origen / "images" / split).glob("*.jpg")):
            img = cv2.imread(str(img_p))
            alto, ancho = img.shape[:2]
            s = factor_escala(ancho, alto, a.lado_largo)
            img = cv2.resize(img, (round(ancho * s), round(alto * s)),
                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            etq_p = a.origen / "labels" / split / f"{img_p.stem}.txt"
            etq = np.loadtxt(etq_p, ndmin=2) if etq_p.stat().st_size else np.zeros((0, 5))
            cajas = xywhn_a_xyxy(etq[:, 1:5], img.shape[1], img.shape[0])
            for k, (v, _) in enumerate(ventanas(img.shape[1], img.shape[0], a.lado, a.solape)):
                x0, y0, x1, y1 = v
                rec, cls = recortar_cajas(cajas, etq[:, 0].astype(int), v, a.min_visible)
                w, h = x1 - x0, y1 - y0
                nombre = f"{img_p.stem}_t{k:02d}"
                cv2.imwrite(str(destino / "images" / split / f"{nombre}.jpg"), img[y0:y1, x0:x1],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                lineas = [f"{c} {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} "
                          f"{(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}" for b, c in zip(rec, cls)]
                (destino / "labels" / split / f"{nombre}.txt").write_text(
                    "\n".join(lineas) + ("\n" if lineas else ""))
                n_tes += 1
                n_obj += len(lineas)
            n_img += 1
        print(f"{split}: {n_img} fotos -> {n_tes} teselas, {n_obj} cajas")

    (destino / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(destino), "train": "images/train", "val": "images/val", "names": nombres},
        allow_unicode=True, sort_keys=False))
    print(f"Listo: {destino / 'data.yaml'}")


if __name__ == "__main__":
    main()
