#!/usr/bin/env python3
"""Entrena un detector YOLO (Ultralytics) sobre BlueberryDCM.

Ejemplo (RTX 4060 de 8 GB):
  python scripts/entrenar.py --modelo yolo11s.pt --imgsz 1280 --batch 4 --epocas 150

Los arándanos son pequeños y están amontonados, por eso se entrena a 1280 px.
Si la GPU se queda sin memoria, baja --batch o usa --imgsz 1024.
"""
import argparse
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", type=Path, default=RAIZ / "datos" / "blueberrydcm_2c" / "data.yaml")
    ap.add_argument("--modelo", default="yolo11s.pt", help="pesos de partida (preentrenados en COCO)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--paciencia", type=int, default=40, help="early stopping")
    ap.add_argument("--dispositivo", default="0", help="'0' = primera GPU, 'cpu' = CPU")
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()

    from ultralytics import YOLO

    nombre = a.nombre or f"{Path(a.modelo).stem}_{a.imgsz}_{a.datos.parent.name}"
    modelo = YOLO(a.modelo)
    modelo.train(
        data=str(a.datos), imgsz=a.imgsz, epochs=a.epocas, batch=a.batch, patience=a.paciencia,
        device=a.dispositivo, project=str(RAIZ / "runs"), name=nombre, exist_ok=True,
        seed=a.semilla, deterministic=True, plots=True,
        max_det=1000,  # hay imágenes con cientos de frutos; con 300 la validación se subestima
        # Aumentos razonables para fotos de campo: color (luz), giros y mosaico.
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=15,
    )
    mejor = RAIZ / "runs" / nombre / "weights" / "best.pt"
    print(f"\nMejor modelo: {mejor}")
    print(f"Siguiente paso: python scripts/evaluar.py --pesos {mejor.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
