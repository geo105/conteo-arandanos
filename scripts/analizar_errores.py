#!/usr/bin/env python3
"""¿Qué arándanos se le escapan al modelo? Recall por tamaño aparente y por oclusión.

El tamaño se mide como el lado mayor de la caja en la entrada de 1280 px (la
foto entera reducida a 1280 de lado mayor), así es comparable entre modelos
que miran la foto a distinta resolución. La oclusión sale de las anotaciones
.xml de BlueberryDCM (visible/ocluido), que el modelo no ve al entrenar; los
.txt del dataset no la traen.

Uso:
  python scripts/analizar_errores.py --pesos runs/yolo11s_1280_blueberrydcm_2c/weights/best.pt --conf 0.35 0.30
  python scripts/analizar_errores.py --pesos runs/yolo11m_teselas2560/weights/best.pt --teselas 3072 --conf 0.35 0.45
"""
import argparse
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))
sys.path.insert(0, str(RAIZ))
import evaluar as ev  # noqa: E402
from arandanos.blueberrydcm import clases_de_txt  # noqa: E402
from arandanos.metricas import emparejar, xywhn_a_xyxy  # noqa: E402

BORDES = [0, 12, 24, np.inf]
ETIQUETAS = ["< 12 px", "12–24 px", "> 24 px"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--teselas", type=int, default=0)
    ap.add_argument("--ampliacion-max", type=float, default=0, help="0 = sin tope")
    ap.add_argument("--conf", type=float, nargs=2, required=True, metavar=("VERDE", "MADURO"),
                    help="umbrales por clase elegidos en validación por evaluar.py")
    ap.add_argument("--dispositivo", default="0")
    a = ap.parse_args()

    from ultralytics import YOLO
    imgs, _ = ev.cargar_split(RAIZ / "datos" / "blueberrydcm_2c" / "images" / a.split)
    crudo = RAIZ / "datos" / "crudo" / "Dataset"
    preds = ev.predecir(YOLO(str(a.pesos)), imgs, a.imgsz, a.dispositivo, teselas=a.teselas,
                        ampliacion_max=a.ampliacion_max or None)

    por_tam = np.zeros((len(ETIQUETAS), 2), dtype=int)     # aciertos, total
    por_ocl = np.zeros((2, 2), dtype=int)                   # visible, ocluido
    for img, p in zip(imgs, preds):
        raw = np.loadtxt(crudo / f"{img.stem}.txt", ndmin=2)   # cajas del dataset original
        g = xywhn_a_xyxy(raw[:, 1:5], p["ancho"], p["alto"])
        c4 = clases_de_txt(crudo / f"{img.stem}.txt")           # 0-3, con la oclusión del .xml
        ocluido = np.isin(c4, [1, 3]).astype(int)
        q, _ = ev.filtrar(p, a.conf)
        acierto = np.zeros(len(g), dtype=bool)
        for i, _j in emparejar(g, q, 0.5)[0]:
            acierto[i] = True
        lado = np.maximum(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]) * 1280 / max(p["ancho"], p["alto"])
        tam = np.digitize(lado, BORDES) - 1
        np.add.at(por_tam, (tam, 0), acierto)
        np.add.at(por_tam, (tam, 1), 1)
        np.add.at(por_ocl, (ocluido, 0), acierto)
        np.add.at(por_ocl, (ocluido, 1), 1)

    print(f"{a.pesos} · split {a.split} · umbrales {a.conf}")
    print("| Tamaño del fruto (a 1280 px) | Frutos | Recall |\n|---|---|---|")
    for e, (h, n) in zip(ETIQUETAS, por_tam):
        print(f"| {e} | {n} ({n / por_tam[:, 1].sum():.0%}) | {h / max(n, 1):.3f} |")
    for e, (h, n) in zip(["visibles", "ocluidos"], por_ocl):
        print(f"Recall {e}: {h / max(n, 1):.3f} ({h}/{n})")


if __name__ == "__main__":
    main()
