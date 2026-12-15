#!/usr/bin/env python3
"""Descarga BlueberryDCM y lo deja listo para YOLO (train/val/test + data.yaml).

BlueberryDCM (Lu, 2024, Zenodo, CC BY-NC 4.0): 140 fotos de plantas de arándano
con 17 955 cajas en 4 clases: 0 Unblue_visible, 1 Unblue_occluded,
2 Blue_visible, 3 Blue_occluded. Ojo: los .txt del dataset solo distinguen
verde (id 0) de maduro (id 3); la oclusión está en los .xml, que tienen las
mismas cajas en el mismo orden. Por eso las cajas se toman del .txt y la
clase del .xml (arandanos/blueberrydcm.py).

Modos de clases (--clases):
  4  las cuatro clases originales
  2  madurez: 0 = verde (Unblue), 1 = maduro (Blue)   [por defecto]
  1  una sola clase "arandano", solo para contar

Uso:
  python scripts/preparar_datos.py                    # descarga de Zenodo
  python scripts/preparar_datos.py --archivo BlueberryDCM.7z   # si ya lo bajaste
"""
import argparse
import hashlib
import random
import shutil
import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/14002517/files/BlueberryDCM.7z?download=1"
MD5 = "77fc808520dbe7751cb367dbd06ea32f"
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from arandanos.blueberrydcm import clases_de_txt  # noqa: E402

MAPAS = {
    4: ({0: 0, 1: 1, 2: 2, 3: 3}, ["verde_visible", "verde_ocluido", "maduro_visible", "maduro_ocluido"]),
    2: ({0: 0, 1: 0, 2: 1, 3: 1}, ["verde", "maduro"]),
    1: ({0: 0, 1: 0, 2: 0, 3: 0}, ["arandano"]),
}
EXT_IMG = {".jpg", ".jpeg", ".png"}


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def descargar(destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and md5(destino) == MD5:
        print(f"Ya descargado: {destino}")
        return destino
    print(f"Descargando {URL} (~107 MB)...")
    with urllib.request.urlopen(URL) as r, open(destino, "wb") as f:
        shutil.copyfileobj(r, f)
    if md5(destino) != MD5:
        raise SystemExit("El MD5 no coincide: la descarga está incompleta o cambió el archivo.")
    return destino


def extraer(archivo: Path, carpeta: Path) -> Path:
    import py7zr
    if carpeta.exists() and any(carpeta.rglob("*.txt")):
        return carpeta
    carpeta.mkdir(parents=True, exist_ok=True)
    print(f"Extrayendo en {carpeta}...")
    with py7zr.SevenZipFile(archivo, "r") as z:
        z.extractall(carpeta)
    return carpeta


def pares_imagen_etiqueta(carpeta: Path):
    """Imágenes que tienen un .txt YOLO con el mismo nombre en la misma carpeta."""
    pares = []
    for img in sorted(carpeta.rglob("*")):
        if img.suffix.lower() in EXT_IMG:
            txt = img.with_suffix(".txt")
            if txt.exists():
                pares.append((img, txt))
    return pares


def remapear(txt: Path, mapa: dict) -> list:
    """Líneas YOLO con la caja del .txt y la clase original (0-3, del .xml) remapeada."""
    partes = [ln.split() for ln in txt.read_text().splitlines() if ln.strip()]
    if any(len(p) != 5 for p in partes):
        raise ValueError(f"Línea mal formada en {txt}")
    return [" ".join([str(mapa[int(c)]), *p[1:]]) for c, p in zip(clases_de_txt(txt), partes)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archivo", type=Path, help="BlueberryDCM.7z ya descargado")
    ap.add_argument("--clases", type=int, choices=(1, 2, 4), default=2)
    ap.add_argument("--split", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--salida", type=Path, default=RAIZ / "datos")
    a = ap.parse_args()
    if abs(sum(a.split) - 1) > 1e-6:
        ap.error("--split debe sumar 1")

    archivo = a.archivo or descargar(a.salida / "BlueberryDCM.7z")
    crudo = extraer(archivo, a.salida / "crudo")
    pares = pares_imagen_etiqueta(crudo)
    if not pares:
        raise SystemExit(f"No encontré pares imagen/.txt dentro de {crudo}")

    random.Random(a.semilla).shuffle(pares)
    n = len(pares)
    n_tr, n_va = round(a.split[0] * n), round(a.split[1] * n)
    grupos = {"train": pares[:n_tr], "val": pares[n_tr:n_tr + n_va], "test": pares[n_tr + n_va:]}

    mapa, nombres = MAPAS[a.clases]
    destino = a.salida / f"blueberrydcm_{a.clases}c"
    if destino.exists():
        shutil.rmtree(destino)
    cajas, usados = {}, set()
    for split, lista in grupos.items():
        (destino / "images" / split).mkdir(parents=True)
        (destino / "labels" / split).mkdir(parents=True)
        cajas[split] = 0
        for img, txt in lista:
            nombre = img.stem if img.stem not in usados else f"{img.parent.name}_{img.stem}"
            usados.add(nombre)
            shutil.copy2(img, destino / "images" / split / f"{nombre}{img.suffix.lower()}")
            lineas = remapear(txt, mapa)
            cajas[split] += len(lineas)
            (destino / "labels" / split / f"{nombre}.txt").write_text("\n".join(lineas) + ("\n" if lineas else ""))

    yaml = destino / "data.yaml"
    yaml.write_text(
        f"path: {destino.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(nombres))
    )
    for split, lista in grupos.items():
        print(f"{split:5s}: {len(lista):3d} imágenes, {cajas[split]:5d} cajas")
    print(f"Listo: {yaml}")


if __name__ == "__main__":
    main()
