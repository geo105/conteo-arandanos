import numpy as np
import pytest

from arandanos.teselas import en_nucleo, factor_escala, recortar_cajas, ventanas


def test_ventanas_cubren_y_no_salen_de_la_imagen():
    ancho, alto, lado, solape = 2560, 1700, 1024, 256
    lista = ventanas(ancho, alto, lado, solape)
    for (x0, y0, x1, y1), _ in lista:
        assert 0 <= x0 < x1 <= ancho and 0 <= y0 < y1 <= alto
        assert x1 - x0 == lado and y1 - y0 == lado
    # la última ventana toca el borde derecho e inferior
    assert max(v[2] for v, _ in lista) == ancho
    assert max(v[3] for v, _ in lista) == alto


def test_nucleos_son_particion():
    lista = ventanas(2500, 1300, 1024, 256)
    rng = np.random.default_rng(0)
    puntos = rng.uniform([0, 0], [2500, 1300], size=(2000, 2))
    cajas = np.hstack([puntos - 1, puntos + 1])
    cuenta = sum(en_nucleo(cajas, n).astype(int) for _, n in lista)
    assert (cuenta == 1).all()          # cada punto pertenece a exactamente un núcleo


def test_nucleo_dentro_de_su_ventana_con_margen():
    # Un fruto de hasta `solape` px con centro en el núcleo cabe entero en su ventana.
    solape = 256
    for (x0, y0, x1, y1), (nx0, ny0, nx1, ny1) in ventanas(3000, 2000, 1024, solape):
        assert nx0 >= x0 and nx1 <= x1 and ny0 >= y0 and ny1 <= y1
        if x0 > 0:
            assert nx0 - x0 >= solape / 2
        if x1 < 3000:
            assert x1 - nx1 >= solape / 2


def test_imagen_mas_chica_que_la_ventana():
    lista = ventanas(800, 600, 1024, 256)
    assert lista == [((0, 0, 800, 600), (0.0, 0.0, 800.0, 600.0))]


def test_recortar_cajas_visibilidad():
    cajas = np.array([[10, 10, 30, 30],      # entera dentro
                      [90, 10, 130, 30],     # 25 % dentro -> fuera
                      [80, 50, 120, 70]])    # 50 % dentro -> se queda, recortada
    clases = np.array([0, 1, 1])
    rec, cls = recortar_cajas(cajas, clases, (0, 0, 100, 100), min_visible=0.5)
    assert cls.tolist() == [0, 1]
    assert rec[1].tolist() == [80, 50, 100, 70]


def test_recortar_cajas_coordenadas_relativas():
    rec, _ = recortar_cajas(np.array([[510, 520, 530, 540]]), np.array([0]), (500, 500, 1000, 1000))
    assert rec[0].tolist() == [10, 20, 30, 40]


def test_factor_escala():
    assert factor_escala(3840, 2160, 2560) == pytest.approx(2 / 3)
    assert factor_escala(800, 1280, 2560) == pytest.approx(2.0)


def test_factor_escala_con_tope():
    assert factor_escala(800, 1280, 2560, ampliacion_max=1.5) == pytest.approx(1.5)   # foto chica: se topa
    assert factor_escala(3840, 2160, 2560, ampliacion_max=1.5) == pytest.approx(2 / 3)  # grande: no cambia
    assert factor_escala(800, 1280, 2560, ampliacion_max=None) == pytest.approx(2.0)


def test_solape_invalido():
    with pytest.raises(ValueError):
        ventanas(2000, 2000, 1024, 1024)
