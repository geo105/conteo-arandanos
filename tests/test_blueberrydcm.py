import numpy as np
import pytest

from arandanos.blueberrydcm import clases_de_txt, clases_originales


def _escribir(tmp_path, nombres, ids_txt):
    objetos = "".join(f"<object><name>{n}</name></object>" for n in nombres)
    (tmp_path / "f.xml").write_text(f"<annotation>{objetos}</annotation>")
    (tmp_path / "f.txt").write_text("".join(f"{c} 0.5 0.5 0.1 0.1\n" for c in ids_txt))
    return tmp_path / "f.txt"


def test_clases_originales_en_orden(tmp_path):
    txt = _escribir(tmp_path, ["Blue_occluded", "Unblue_visible", "Unblue_occluded", "Blue_visible"], [3, 0, 0, 3])
    assert clases_originales(txt.with_suffix(".xml")).tolist() == [3, 0, 1, 2]


def test_txt_solo_distingue_madurez(tmp_path):
    # El .txt del dataset usa 0 para todo verde y 3 para todo maduro: la oclusión sale del .xml
    txt = _escribir(tmp_path, ["Unblue_occluded", "Blue_visible"], [0, 3])
    assert np.array_equal(clases_de_txt(txt), [1, 2])


def test_txt_y_xml_que_no_corresponden(tmp_path):
    with pytest.raises(ValueError):
        clases_de_txt(_escribir(tmp_path, ["Unblue_visible", "Blue_visible"], [0, 0]))
    with pytest.raises(ValueError):
        clases_de_txt(_escribir(tmp_path, ["Unblue_visible"], [0, 0]))


def test_clase_desconocida(tmp_path):
    with pytest.raises(ValueError):
        clases_originales(_escribir(tmp_path, ["Purple"], [0]).with_suffix(".xml"))
