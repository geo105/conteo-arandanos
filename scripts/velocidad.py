#!/usr/bin/env python3
"""Compara la latencia del mismo modelo en distintos formatos y dispositivos.

Mide PyTorch FP32 y FP16 en GPU, PyTorch en CPU y ONNX Runtime en CPU, con
calentamiento previo y la mediana de N corridas sobre imágenes reales. Sirve
para decidir qué correr en campo (por ejemplo, una laptop sin GPU o una Jetson).

Uso:
  python scripts/velocidad.py --pesos runs/.../best.pt --imgsz 1280
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent


def medir(modelo, imgs, imgsz, dispositivo, half=False, repeticiones=3, calentamiento=3):
    for img in imgs[:calentamiento]:
        modelo.predict(source=str(img), imgsz=imgsz, device=dispositivo, half=half, verbose=False)
    t = []
    for _ in range(repeticiones):
        for img in imgs:
            t0 = time.perf_counter()
            modelo.predict(source=str(img), imgsz=imgsz, device=dispositivo, half=half,
                           max_det=1000, verbose=False)
            t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", type=Path, required=True)
    ap.add_argument("--imagenes", type=Path, default=RAIZ / "datos" / "blueberrydcm_2c" / "images" / "test")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--n", type=int, default=10, help="imágenes a usar")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    imgs = sorted(p for p in a.imagenes.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:a.n]
    filas = []
    pt = YOLO(str(a.pesos))
    if torch.cuda.is_available():
        filas.append(("PyTorch FP32", "GPU", medir(pt, imgs, a.imgsz, 0)))
        filas.append(("PyTorch FP16", "GPU", medir(pt, imgs, a.imgsz, 0, half=True)))
    filas.append(("PyTorch FP32", "CPU", medir(pt, imgs, a.imgsz, "cpu", repeticiones=1)))
    ruta_onnx = pt.export(format="onnx", imgsz=a.imgsz, dynamic=False, simplify=True)
    filas.append(("ONNX Runtime", "CPU", medir(YOLO(ruta_onnx, task="detect"), imgs, a.imgsz, "cpu", repeticiones=1)))

    print(f"\nLatencia de extremo a extremo por imagen ({a.imgsz} px, mediana):")
    for fmt, disp, ms in filas:
        print(f"  {fmt:13s} {disp:4s} {ms:8.1f} ms  ({1000 / ms:5.1f} img/s)")
    salida = RAIZ / "resultados"
    salida.mkdir(exist_ok=True)
    (salida / "velocidad.json").write_text(json.dumps(
        [{"formato": f, "dispositivo": d, "ms_por_imagen": m} for f, d, m in filas], indent=2))


if __name__ == "__main__":
    main()
