"""Clases originales de BlueberryDCM.

Los .txt (formato YOLO) del dataset traen solo dos ids: 0 para todo fruto verde
(Unblue) y 3 para todo fruto maduro (Blue), estén tapados o no. La oclusión
solo está en las anotaciones Pascal VOC (.xml), que tienen las mismas cajas en
el mismo orden. Este módulo lee el .xml para recuperar las cuatro clases.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

CLASES = ["Unblue_visible", "Unblue_occluded", "Blue_visible", "Blue_occluded"]
_ID = {nombre: i for i, nombre in enumerate(CLASES)}
_ID_TXT = {0: 0, 1: 0, 2: 3, 3: 3}   # clase del .xml -> id que usa el .txt del dataset


def clases_originales(xml: Path) -> np.ndarray:
    """Ids 0-3 (orden de CLASES) de cada objeto del .xml, en el orden del archivo."""
    nombres = [o.findtext("name", "").strip() for o in ET.parse(xml).getroot().iter("object")]
    desconocidas = sorted(set(nombres) - set(_ID))
    if desconocidas:
        raise ValueError(f"Clases inesperadas en {xml}: {desconocidas}")
    return np.array([_ID[n] for n in nombres], dtype=int)


def clases_de_txt(txt: Path) -> np.ndarray:
    """Las cuatro clases para cada línea del .txt, comprobando que el .xml le corresponde."""
    xml = Path(txt).with_suffix(".xml")
    c4 = clases_originales(xml)
    lineas = [ln.split() for ln in Path(txt).read_text().splitlines() if ln.strip()]
    ids_txt = np.array([int(float(p[0])) for p in lineas], dtype=int)
    esperado = np.array([_ID_TXT[c] for c in c4], dtype=int)
    if len(ids_txt) != len(c4) or np.any(ids_txt != esperado):
        raise ValueError(f"{txt.name} y {xml.name} no describen los mismos objetos")
    return c4
