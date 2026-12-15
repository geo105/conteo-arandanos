import numpy as np
import pytest

from arandanos.metricas import (aciertos_por_iou, emparejar, error_conteo, iou_matriz,
                                matriz_confusion_imagen, prf_desde_matriz, umbral_por_conteo,
                                xywhn_a_xyxy)


def test_aciertos_por_iou_respeta_clase_y_umbral():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    gt_c = [0, 1]
    pred = np.array([[0, 0, 10, 10],     # exacta, misma clase
                     [0, 0, 10, 12],     # duplicada de la primera (IoU 0,83)
                     [20, 0, 30, 10]])   # exacta pero de otra clase
    pred_c = [0, 0, 0]
    c = aciertos_por_iou(gt, gt_c, pred, pred_c, [0.5, 0.9])
    assert c[:, 0].tolist() == [True, False, False]   # uno a uno y sin cruzar clases
    assert c[:, 1].tolist() == [True, False, False]


def test_aciertos_por_iou_sin_gt():
    assert not aciertos_por_iou(np.zeros((0, 4)), [], np.array([[0, 0, 1, 1]]), [0], [0.5]).any()


def test_iou_casos_basicos():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    iou = iou_matriz(a, b)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50 / 150)   # intersección 50, unión 150
    assert iou[0, 2] == 0.0


def test_iou_vacio():
    assert iou_matriz(np.zeros((0, 4)), np.array([[0, 0, 1, 1]])).shape == (0, 1)


def test_emparejar_uno_a_uno():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    pred = np.array([[1, 0, 11, 10], [0, 0, 10, 10], [50, 50, 60, 60]])
    pares, g_solos, p_solos = emparejar(gt, pred, 0.5)
    assert (0, 1) in pares          # la predicción exacta gana sobre la desplazada
    assert g_solos == [1]
    assert sorted(p_solos) == [0, 2]


def test_matriz_y_prf_a_mano():
    # 2 clases: 0 = verde, 1 = maduro
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]])
    gt_c = [0, 1, 1]
    pred = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [80, 80, 90, 90]])
    pred_c = [0, 0, 1]             # acierto, confusión maduro->verde, falso positivo
    M = matriz_confusion_imagen(gt, gt_c, pred, pred_c, n_clases=2)
    esperado = np.array([[1, 0, 0],
                         [1, 0, 1],
                         [0, 1, 0]])
    assert (M == esperado).all()
    r = prf_desde_matriz(M)
    verde, maduro = r["por_clase"]
    assert (verde["tp"], verde["fp"], verde["fn"]) == (1, 1, 0)
    assert verde["precision"] == pytest.approx(0.5) and verde["recall"] == pytest.approx(1.0)
    assert (maduro["tp"], maduro["fp"], maduro["fn"]) == (0, 1, 2)
    assert maduro["f1"] == 0.0
    assert r["micro"]["tp"] == 1 and r["micro"]["fp"] == 2 and r["micro"]["fn"] == 2


def test_error_conteo():
    e = error_conteo([10, 0, 4], [8, 1, 4])
    assert e["mae"] == pytest.approx(1.0)
    assert e["error_relativo"] == pytest.approx((0.2 + 0 + 0) / 3)


def test_umbral_por_conteo():
    confs = [[0.9, 0.8, 0.3], [0.7, 0.2]]          # 2 imágenes
    # con 0.5 se cuentan 2 y 1 (reales 2 y 1): error 0; con 0.25 se cuentan 3 y 1
    assert umbral_por_conteo(confs, [2, 1], [0.25, 0.5, 0.75]) == (0.5, 0.0)
    # empate: con 0.25 se cuentan 2 y 2, con 0.5, 1 y 1 (reales 2 y 1): error 0.5 en ambos; gana el más alto
    assert umbral_por_conteo([[0.9, 0.3], [0.9, 0.3]], [2, 1], [0.25, 0.5]) == (0.5, 0.5)


def test_xywhn_a_xyxy():
    c = xywhn_a_xyxy(np.array([[0.5, 0.5, 0.2, 0.4]]), 100, 50)
    assert c.tolist() == [[40.0, 15.0, 60.0, 35.0]]
