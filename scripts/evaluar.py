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
from arandanos.metricas import (emparejar, error_conteo, matriz_confusion_imagen,  # noqa: E402
                                prf_desde_matriz, xywhn_a_xyxy)

UMBRALES = np.round(np.arange(0.05, 0.91, 0.05), 2)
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


def predecir(modelo, imgs, imgsz, dispositivo):
    salida = []
    for img in imgs:
        r = modelo.predict(source=str(img), imgsz=imgsz, conf=0.001, iou=0.6, max_det=MAX_DET,
                           device=dispositivo, verbose=False)[0]
        h, w = r.orig_shape
        salida.append({
            "cajas": r.boxes.xyxy.cpu().numpy(), "conf": r.boxes.conf.cpu().numpy(),
            "clases": r.boxes.cls.cpu().numpy().astype(int), "ancho": w, "alto": h,
        })
    return salida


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


def filtrar(p, umbrales):
    u = np.asarray(umbrales)[p["clases"]] if len(p["clases"]) else np.zeros(0)
    m = p["conf"] >= u
    return p["cajas"][m], p["clases"][m]


def graficar_matriz(M, nombres, ruta):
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
    ax.set_title("Matriz de confusión de detección (prueba, IoU ≥ 0,5)")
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
    return ("\n".join(filas) +
            f"\n\nPrueba: {res['n_imagenes']} imágenes, {res['n_objetos']} arándanos anotados. "
            f"Umbral por clase elegido en validación: " +
            ", ".join(f"{nm} {u:.2f}" for nm, u in zip(n, res["umbrales"])) +
            f". Inferencia: {v.get('inference', float('nan')):.1f} ms/imagen a {res['imgsz']} px "
            f"en {res['dispositivo']}.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", type=Path, required=True)
    ap.add_argument("--datos", type=Path, default=RAIZ / "datos" / "blueberrydcm_2c" / "data.yaml")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--dispositivo", default="0")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    ap.add_argument("--actualizar-readme", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO
    cfg = leer_yaml(a.datos)
    nombres, n_cl = cfg["nombres"], len(cfg["nombres"])
    a.salida.mkdir(parents=True, exist_ok=True)
    modelo = YOLO(str(a.pesos))

    # 1) Métricas de Ultralytics en prueba
    m = modelo.val(data=str(a.datos), split="test", imgsz=a.imgsz, batch=1, device=a.dispositivo,
                   max_det=MAX_DET, plots=True, project=str(RAIZ / "runs"), name="evaluacion_test",
                   exist_ok=True, verbose=False)
    ul = {"global": {"precision": float(m.box.mp), "recall": float(m.box.mr),
                     "map50": float(m.box.map50), "map50_95": float(m.box.map)},
          "por_clase": {}}
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        ul["por_clase"][nombres[int(c)]] = {"precision": float(p), "recall": float(r),
                                            "ap50": float(ap50), "ap50_95": float(ap)}

    # 2) Métricas propias
    imgs_val, etq_val = cargar_split(cfg["val"])
    imgs_te, etq_te = cargar_split(cfg["test"])
    umbrales = elegir_umbrales(predecir(modelo, imgs_val, a.imgsz, a.dispositivo), etq_val, n_cl)
    preds_te = predecir(modelo, imgs_te, a.imgsz, a.dispositivo)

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
        "pesos": str(a.pesos), "imgsz": a.imgsz, "dispositivo": disp, "nombres": nombres,
        "n_imagenes": len(imgs_te), "n_objetos": int(reales.sum()), "umbrales": umbrales,
        "ultralytics": ul,
        "propias": prf_desde_matriz(M),
        "matriz_confusion": M.tolist(),
        "conteo": {"por_clase": {nm: error_conteo(reales[:, i], predichos[:, i]) for i, nm in enumerate(nombres)},
                   "total": error_conteo(reales.sum(1), predichos.sum(1))},
        "velocidad_ms": {k: float(v) for k, v in m.speed.items()},
    }

    (a.salida / "metricas_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    with open(a.salida / "conteo_por_imagen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    graficar_matriz(M, nombres, a.salida / "matriz_confusion.png")
    md = tabla_md(res)
    (a.salida / "metricas_test.md").write_text(md)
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
