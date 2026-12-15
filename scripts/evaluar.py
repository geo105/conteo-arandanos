#!/usr/bin/env python3
"""Evalúa un modelo en el split de prueba de dos formas que se contrastan:

1. Ultralytics `val`: precisión, recall, mAP@0.5 y mAP@0.5:0.95 por clase.
2. Métricas propias (arandanos/metricas.py): umbral de confianza por clase
   elegido en validación (máximo F1), matriz de confusión de detección en
   prueba, precisión/recall/F1 desde esa matriz y error de conteo por imagen.

Salidas en resultados/: metricas_test.json, metricas_test.md,
matriz_confusion.png y conteo_por_imagen.csv. Con --actualizar-readme copia
la tabla al README.

Uso:
  python scripts/evaluar.py --pesos runs/yolo11s_1280_blueberrydcm_2c/weights/best.pt --actualizar-readme
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from arandanos.metricas import (aciertos_por_iou, emparejar, error_conteo,  # noqa: E402
                                matriz_confusion_imagen, prf_desde_matriz, umbral_por_conteo,
                                xywhn_a_xyxy)
from arandanos.teselas import predecir_teselas  # noqa: E402

UMBRALES = np.round(np.arange(0.05, 0.91, 0.05), 2)
NOMBRE_SPLIT = {"test": "prueba", "val": "validación"}
MAX_DET = 1000  # hay imágenes con cientos de frutos; el valor por defecto (300) se queda corto


def leer_yaml(ruta: Path) -> dict:
    import yaml
    d = yaml.safe_load(ruta.read_text())
    base = Path(d.get("path", ruta.parent))
    if not base.is_absolute():
        base = (ruta.parent / base).resolve()
    nombres = d["names"]
    if isinstance(nombres, dict):
        nombres = [nombres[k] for k in sorted(nombres)]
    return {"base": base, "nombres": nombres, "val": base / d["val"], "test": base / d["test"]}


def cargar_split(carpeta_img: Path):
    imgs = sorted(p for p in carpeta_img.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    etiquetas = []
    for p in imgs:
        txt = Path(str(p.parent).replace("images", "labels")) / f"{p.stem}.txt"
        arr = np.loadtxt(txt, ndmin=2) if txt.exists() and txt.stat().st_size else np.zeros((0, 5))
        etiquetas.append(arr)
    return imgs, etiquetas


def predecir(modelo, imgs, imgsz, dispositivo, teselas=0, lado=1024, solape=256, ampliacion_max=None):
    """Predicciones con confianza mínima (0,001) para poder barrer umbrales y calcular AP.

    Con `teselas` > 0 la foto se lleva a ese lado mayor y se recorre por ventanas
    de `lado` px, sin ampliarla más de `ampliacion_max` veces (ver arandanos/teselas.py);
    si no, se le pasa entera al modelo.
    """
    salida = []
    for img in imgs:
        if teselas:
            import cv2
            salida.append(predecir_teselas(modelo, cv2.imread(str(img)), teselas, lado, solape,
                                           max_det=MAX_DET, dispositivo=dispositivo,
                                           ampliacion_max=ampliacion_max))
            continue
        r = modelo.predict(source=str(img), imgsz=imgsz, conf=0.001, iou=0.6, max_det=MAX_DET,
                           device=dispositivo, verbose=False)[0]
        h, w = r.orig_shape
        salida.append({
            "cajas": r.boxes.xyxy.cpu().numpy(), "conf": r.boxes.conf.cpu().numpy(),
            "clases": r.boxes.cls.cpu().numpy().astype(int), "ancho": w, "alto": h,
        })
    return salida


def ap_desde_predicciones(preds, etiquetas, nombres):
    """Precisión, recall, mAP@0.5 y mAP@0.5:0.95 con el mismo criterio que `model.val`.

    Se usa cuando las predicciones no salen de Ultralytics (inferencia por teselas).
    """
    from ultralytics.utils.metrics import ap_per_class
    iouv = np.linspace(0.5, 0.95, 10)
    tp, conf, cls_p, cls_t = [], [], [], []
    for p, etq in zip(preds, etiquetas):
        g_cajas, g_cls = gt_de(etq, p)
        tp.append(aciertos_por_iou(g_cajas, g_cls, p["cajas"], p["clases"], iouv))
        conf.append(p["conf"])
        cls_p.append(p["clases"])
        cls_t.append(g_cls)
    tp, conf, cls_p, cls_t = (np.concatenate(x) for x in (tp, conf, cls_p, cls_t))
    _, _, p, r, _, ap, clases, *_ = ap_per_class(tp, conf, cls_p, cls_t,
                                                 names=dict(enumerate(nombres)))
    ul = {"global": {"precision": float(p.mean()), "recall": float(r.mean()),
                     "map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean())},
          "por_clase": {}}
    for i, c in enumerate(clases):
        ul["por_clase"][nombres[int(c)]] = {"precision": float(p[i]), "recall": float(r[i]),
                                            "ap50": float(ap[i, 0]), "ap50_95": float(ap[i].mean())}
    return ul


def gt_de(etq, pred):
    return xywhn_a_xyxy(etq[:, 1:5], pred["ancho"], pred["alto"]), etq[:, 0].astype(int)


def elegir_umbrales(preds, etiquetas, n_clases):
    """Por clase: el umbral que maximiza F1 en validación (emparejando solo esa clase)."""
    umbrales = []
    for c in range(n_clases):
        mejor = (0.25, -1.0)
        for u in UMBRALES:
            tp = fp = fn = 0
            for p, etq in zip(preds, etiquetas):
                g_cajas, g_cls = gt_de(etq, p)
                g = g_cajas[g_cls == c]
                q = p["cajas"][(p["clases"] == c) & (p["conf"] >= u)]
                pares, g_solos, p_solos = emparejar(g, q, 0.5)
                tp, fp, fn = tp + len(pares), fp + len(p_solos), fn + len(g_solos)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            if f1 > mejor[1]:
                mejor = (float(u), f1)
        umbrales.append(mejor[0])
    return umbrales


def elegir_umbrales_conteo(preds, etiquetas, n_clases):
    """Por clase: el umbral que minimiza el error de conteo por foto en validación."""
    return [umbral_por_conteo([p["conf"][p["clases"] == c] for p in preds],
                              [int((etq[:, 0] == c).sum()) for etq in etiquetas], UMBRALES)[0]
            for c in range(n_clases)]


def filtrar(p, umbrales):
    u = np.asarray(umbrales)[p["clases"]] if len(p["clases"]) else np.zeros(0)
    m = p["conf"] >= u
    return p["cajas"][m], p["clases"][m]


def graficar_matriz(M, nombres, ruta, split="test"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    etiquetas = [*nombres, "fondo"]
    fig, ax = plt.subplots(figsize=(1.6 + 1.2 * len(etiquetas), 1.2 + 1.2 * len(etiquetas)))
    ax.imshow(M, cmap="Blues")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, str(M[i, j]), ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xticks(range(len(etiquetas)), etiquetas, rotation=30, ha="right")
    ax.set_yticks(range(len(etiquetas)), etiquetas)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión de detección ({NOMBRE_SPLIT[split]}, IoU ≥ 0,5)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def tabla_md(res):
    n = res["nombres"]
    filas = ["| Clase | Precisión | Recall | F1 | AP@0.5 | AP@0.5:0.95 | MAE conteo |",
             "|---|---|---|---|---|---|---|"]
    for i, nm in enumerate(n):
        pr = res["propias"]["por_clase"][i]
        ul = res["ultralytics"]["por_clase"].get(nm, {})
        filas.append(f"| {nm} | {pr['precision']:.3f} | {pr['recall']:.3f} | {pr['f1']:.3f} | "
                     f"{ul.get('ap50', float('nan')):.3f} | {ul.get('ap50_95', float('nan')):.3f} | "
                     f"{res['conteo']['por_clase'][nm]['mae']:.2f} |")
    mi, ug = res["propias"]["micro"], res["ultralytics"]["global"]
    filas.append(f"| **Todas** | {mi['precision']:.3f} | {mi['recall']:.3f} | {mi['f1']:.3f} | "
                 f"{ug['map50']:.3f} | {ug['map50_95']:.3f} | {res['conteo']['total']['mae']:.2f} |")
    v = res["velocidad_ms"]
    if res.get("teselas"):
        t = res["teselas"]
        modo = (f"Inferencia por teselas (foto a {t['lado_largo']} px de lado mayor, ventanas de "
                f"{t['lado']} px con {t['solape']} px de solape"
                + (f", ampliación máxima {t['ampliacion_max']:g}×" if t.get("ampliacion_max") else "")
                + f"): {v['por_imagen']:.0f} ms por foto")
    else:
        modo = f"Inferencia: {v.get('inference', float('nan')):.1f} ms/imagen a {res['imgsz']} px"
    return ("\n".join(filas) +
            f"\n\n{NOMBRE_SPLIT[res['split']].capitalize()}: {res['n_imagenes']} imágenes, "
            f"{res['n_objetos']} arándanos anotados. Umbral por clase elegido en validación"
            f"{' por error de conteo' if res.get('criterio_umbral') == 'conteo' else ''}: " +
            ", ".join(f"{nm} {u:.2f}" for nm, u in zip(n, res["umbrales"])) +
            f". {modo} en {res['dispositivo']}.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", type=Path, required=True)
    ap.add_argument("--datos", type=Path, default=RAIZ / "datos" / "blueberrydcm_2c" / "data.yaml")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--dispositivo", default="0")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    ap.add_argument("--actualizar-readme", action="store_true")
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="'val' sirve para comparar modelos sin tocar la prueba")
    ap.add_argument("--teselas", type=int, default=0,
                    help="lado mayor de trabajo para inferir por teselas (0 = foto entera a --imgsz)")
    ap.add_argument("--lado-tesela", type=int, default=1024)
    ap.add_argument("--solape", type=int, default=256)
    ap.add_argument("--ampliacion-max", type=float, default=0,
                    help="con teselas, cuántas veces como máximo se amplía una foto chica (0 = sin tope)")
    ap.add_argument("--criterio", choices=["f1", "conteo"], default="f1",
                    help="umbral por clase que maximiza F1 (detectar) o minimiza el error de conteo (contar)")
    a = ap.parse_args()
    if a.actualizar_readme and a.split != "test":
        ap.error("--actualizar-readme solo tiene sentido con --split test")

    import time

    from ultralytics import YOLO
    cfg = leer_yaml(a.datos)
    nombres, n_cl = cfg["nombres"], len(cfg["nombres"])
    a.salida.mkdir(parents=True, exist_ok=True)
    modelo = YOLO(str(a.pesos))
    imgs_val, etq_val = cargar_split(cfg["val"])
    imgs_te, etq_te = cargar_split(cfg[a.split])
    pred = dict(imgsz=a.imgsz, dispositivo=a.dispositivo, teselas=a.teselas, lado=a.lado_tesela,
                solape=a.solape, ampliacion_max=a.ampliacion_max or None)

    # 1) AP con el criterio de Ultralytics
    if not a.teselas:
        m = modelo.val(data=str(a.datos), split=a.split, imgsz=a.imgsz, batch=1, device=a.dispositivo,
                       max_det=MAX_DET, plots=True, project=str(RAIZ / "runs"), name=f"evaluacion_{a.split}",
                       exist_ok=True, verbose=False)
        ul = {"global": {"precision": float(m.box.mp), "recall": float(m.box.mr),
                         "map50": float(m.box.map50), "map50_95": float(m.box.map)},
              "por_clase": {}}
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap_ = m.box.class_result(i)
            ul["por_clase"][nombres[int(c)]] = {"precision": float(p), "recall": float(r),
                                                "ap50": float(ap50), "ap50_95": float(ap_)}
        velocidad = {k: float(v) for k, v in m.speed.items()}

    # 2) Métricas propias (umbral por clase elegido siempre en validación)
    t0 = time.perf_counter()
    preds_val = predecir(modelo, imgs_val, **pred)
    ms_foto = (time.perf_counter() - t0) * 1e3 / len(imgs_val)
    elegir = elegir_umbrales_conteo if a.criterio == "conteo" else elegir_umbrales
    umbrales = elegir(preds_val, etq_val, n_cl)
    preds_te = preds_val
    if a.split != "val":
        t0 = time.perf_counter()
        preds_te = predecir(modelo, imgs_te, **pred)
        ms_foto = (time.perf_counter() - t0) * 1e3 / len(imgs_te)
    if a.teselas:
        ul = ap_desde_predicciones(preds_te, etq_te, nombres)
        velocidad = {"por_imagen": ms_foto}

    M = np.zeros((n_cl + 1, n_cl + 1), dtype=int)
    filas, reales, predichos = [], [], []
    for img, etq, p in zip(imgs_te, etq_te, preds_te):
        g_cajas, g_cls = gt_de(etq, p)
        q_cajas, q_cls = filtrar(p, umbrales)
        M += matriz_confusion_imagen(g_cajas, g_cls, q_cajas, q_cls, n_cl)
        r_c = np.bincount(g_cls, minlength=n_cl)
        p_c = np.bincount(q_cls, minlength=n_cl)
        reales.append(r_c)
        predichos.append(p_c)
        filas.append({"imagen": img.name, **{f"real_{nm}": int(r_c[i]) for i, nm in enumerate(nombres)},
                      **{f"pred_{nm}": int(p_c[i]) for i, nm in enumerate(nombres)},
                      "real_total": int(r_c.sum()), "pred_total": int(p_c.sum())})
    reales, predichos = np.array(reales), np.array(predichos)

    import torch
    disp = (torch.cuda.get_device_name(int(a.dispositivo))
            if a.dispositivo != "cpu" and torch.cuda.is_available() else "CPU")
    res = {
        "pesos": str(a.pesos), "split": a.split,
        "imgsz": None if a.teselas else a.imgsz,   # con teselas no se usa: manda --lado-tesela
        "dispositivo": disp, "nombres": nombres,
        "teselas": ({"lado_largo": a.teselas, "lado": a.lado_tesela, "solape": a.solape,
                     "ampliacion_max": a.ampliacion_max or None} if a.teselas else None),
        "n_imagenes": len(imgs_te), "n_objetos": int(reales.sum()), "umbrales": umbrales,
        "criterio_umbral": a.criterio,
        "ultralytics": ul,
        "propias": prf_desde_matriz(M),
        "matriz_confusion": M.tolist(),
        "conteo": {"por_clase": {nm: error_conteo(reales[:, i], predichos[:, i]) for i, nm in enumerate(nombres)},
                   "total": error_conteo(reales.sum(1), predichos.sum(1))},
        "velocidad_ms": velocidad,
    }

    (a.salida / f"metricas_{a.split}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    with open(a.salida / "conteo_por_imagen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    graficar_matriz(M, nombres, a.salida / "matriz_confusion.png", a.split)
    md = tabla_md(res)
    (a.salida / f"metricas_{a.split}.md").write_text(md)
    print(md)

    if a.actualizar_readme:
        readme = RAIZ / "README.md"
        txt = readme.read_text(encoding="utf-8")
        ini, fin = "<!-- RESULTADOS:INICIO -->", "<!-- RESULTADOS:FIN -->"
        if ini in txt and fin in txt:
            antes, resto = txt.split(ini, 1)
            _, despues = resto.split(fin, 1)
            readme.write_text(f"{antes}{ini}\n{md}{fin}{despues}", encoding="utf-8")
            print("README actualizado.")


if __name__ == "__main__":
    main()
