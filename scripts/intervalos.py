#!/usr/bin/env python3
"""Intervalos de confianza por bootstrap para las métricas de prueba.

Con solo 21 fotos de prueba, una diferencia de 0,03 en F1 puede ser suerte de
la partición. Este script remuestrea las fotos (con reemplazo) muchas veces y
recalcula, en cada remuestreo, F1, mAP@0.5, mAP@0.5:0.95 y el error de conteo.
El intervalo al 95 % son los percentiles 2,5 y 97,5.

Todos los modelos usan los MISMOS remuestreos, así que también se obtiene el
intervalo de cada diferencia (bootstrap pareado): si no contiene el 0, la
mejora no se explica por qué fotos tocaron en la prueba.

Cada modelo se describe con el metricas_test.json que escribió evaluar.py
(pesos, resolución o teselas y umbrales elegidos en validación); aquí no se
elige nada nuevo. El AP se calcula siempre con el emparejamiento propio
(aciertos_por_iou + ap_per_class), también para los modelos de foto entera.

Uso:
  python scripts/intervalos.py --metricas resultados/v1_yolo11s_1280/metricas_test.json \\
      resultados/rapido_yolo11s_1920/metricas_test.json resultados/metricas_test.json
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))
sys.path.insert(0, str(RAIZ))
import evaluar as ev  # noqa: E402
from arandanos.metricas import aciertos_por_iou, error_conteo, matriz_confusion_imagen, prf_desde_matriz  # noqa: E402

IOUV = np.linspace(0.5, 0.95, 10)
METRICAS = ["precision", "recall", "f1", "map50", "map50_95", "mae", "error_relativo"]
MENOR_ES_MEJOR = {"mae", "error_relativo"}


def por_imagen(preds, etiquetas, umbrales, n_cl):
    """Lo que cada foto aporta a cada métrica, para poder sumarlo en cualquier remuestreo."""
    fotos = []
    for p, etq in zip(preds, etiquetas):
        g_cajas, g_cls = ev.gt_de(etq, p)
        q_cajas, q_cls = ev.filtrar(p, umbrales)
        fotos.append({
            "M": matriz_confusion_imagen(g_cajas, g_cls, q_cajas, q_cls, n_cl),
            "real": len(g_cls), "pred": len(q_cls),
            "tp": aciertos_por_iou(g_cajas, g_cls, p["cajas"], p["clases"], IOUV),
            "conf": p["conf"], "cls_p": p["clases"], "cls_t": g_cls,
        })
    return fotos


def metricas(fotos, idx, nombres):
    from ultralytics.utils.metrics import ap_per_class
    sel = [fotos[i] for i in idx]
    prf = prf_desde_matriz(sum(f["M"] for f in sel))["micro"]
    cat = {k: np.concatenate([f[k] for f in sel]) for k in ("tp", "conf", "cls_p", "cls_t")}
    _, _, _, _, _, ap, *_ = ap_per_class(cat["tp"], cat["conf"], cat["cls_p"], cat["cls_t"],
                                         names=dict(enumerate(nombres)))
    cont = error_conteo([f["real"] for f in sel], [f["pred"] for f in sel])
    return {"precision": prf["precision"], "recall": prf["recall"], "f1": prf["f1"],
            "map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
            "mae": cont["mae"], "error_relativo": cont["error_relativo"]}


def intervalo(valores):
    lo, hi = np.percentile(valores, [2.5, 97.5])
    return [float(lo), float(hi)]


def clave_cache(d: dict) -> str:
    """Nombre del caché según la configuración de predicción, no según la carpeta del JSON."""
    tes = d.get("teselas") or {}
    cfg = {"pesos": d["pesos"], "imgsz": None if tes else d.get("imgsz"),
           "teselas": {k: tes.get(k) for k in ("lado_largo", "lado", "solape", "ampliacion_max")} if tes else None}
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metricas", type=Path, nargs="+", required=True,
                    help="metricas_test.json de cada modelo, en el orden de la tabla (el primero es la referencia)")
    ap.add_argument("--datos", type=Path, default=RAIZ / "datos" / "blueberrydcm_2c" / "data.yaml")
    ap.add_argument("--n", type=int, default=2000, help="número de remuestreos")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--dispositivo", default="0")
    ap.add_argument("--cache", type=Path, default=RAIZ / "runs" / "intervalos",
                    help="guarda las predicciones para no repetir la inferencia")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados" / "intervalos_test.json")
    a = ap.parse_args()

    from ultralytics import YOLO
    cfg = ev.leer_yaml(a.datos)
    nombres = cfg["nombres"]
    imgs, etiquetas = ev.cargar_split(cfg["test"])
    a.cache.mkdir(parents=True, exist_ok=True)

    modelos = []
    for ruta in (p.resolve() for p in a.metricas):
        d = json.loads(ruta.read_text())
        nombre = ruta.parent.name if ruta.parent.name != "resultados" else "principal"
        tes = d.get("teselas") or {}
        cache = a.cache / f"{clave_cache(d)}.pkl"
        if cache.exists():
            preds = pickle.loads(cache.read_bytes())
        else:
            preds = ev.predecir(YOLO(str(RAIZ / d["pesos"])), imgs, d.get("imgsz") or 1280, a.dispositivo,
                                teselas=tes.get("lado_largo", 0), lado=tes.get("lado", 1024),
                                solape=tes.get("solape", 256), ampliacion_max=tes.get("ampliacion_max"))
            cache.write_bytes(pickle.dumps(preds))
        modelos.append({"nombre": nombre, "json": str(ruta.relative_to(RAIZ)), "umbrales": d["umbrales"],
                        "fotos": por_imagen(preds, etiquetas, d["umbrales"], len(nombres))})
        print(f"{nombre}: predicciones listas ({len(imgs)} fotos)")

    rng = np.random.default_rng(a.semilla)
    n_img = len(imgs)
    remuestreos = rng.integers(0, n_img, size=(a.n, n_img))
    todas = np.arange(n_img)
    res = {"n_fotos": n_img, "n_remuestreos": a.n, "semilla": a.semilla, "nivel": 0.95, "modelos": {},
           "diferencias": {}}
    muestras = {}
    for m in modelos:
        punto = metricas(m["fotos"], todas, nombres)
        boot = [metricas(m["fotos"], idx, nombres) for idx in remuestreos]
        muestras[m["nombre"]] = {k: np.array([b[k] for b in boot]) for k in METRICAS}
        res["modelos"][m["nombre"]] = {"json": m["json"], "umbrales": m["umbrales"],
                                      **{k: {"valor": punto[k], "ic95": intervalo(muestras[m["nombre"]][k])}
                                         for k in METRICAS}}
        print(f"{m['nombre']}: bootstrap listo")

    ref = modelos[0]["nombre"]
    # Cada modelo frente al primero (la referencia) y el último frente a cada uno de los demás.
    pares = [(m["nombre"], ref) for m in modelos[1:]]
    pares += [(modelos[-1]["nombre"], m["nombre"]) for m in modelos[1:-1]]
    for x, y in pares:
        clave = f"{x} - {y}"
        res["diferencias"][clave] = {}
        for k in METRICAS:
            dif = muestras[x][k] - muestras[y][k]
            valor = res["modelos"][x][k]["valor"] - res["modelos"][y][k]["valor"]
            ic = intervalo(dif)
            mejor = dif < 0 if k in MENOR_ES_MEJOR else dif > 0
            res["diferencias"][clave][k] = {"valor": valor, "ic95": ic, "excluye_cero": bool(ic[0] > 0 or ic[1] < 0),
                                            "remuestreos_a_favor": float(mejor.mean())}

    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    def f(v, k):
        return f"{v:.1f}" if k == "mae" else f"{v:.3f}"
    print(f"\nIntervalos al 95 % ({a.n} remuestreos de las {n_img} fotos de prueba)\n")
    print("| Modelo | " + " | ".join(METRICAS) + " |\n|---|" + "---|" * len(METRICAS))
    for nombre, r in res["modelos"].items():
        print(f"| {nombre} | " + " | ".join(f"{f(r[k]['valor'], k)} [{f(r[k]['ic95'][0], k)}, {f(r[k]['ic95'][1], k)}]"
                                         for k in METRICAS) + " |")
    print("\n| Diferencia | " + " | ".join(METRICAS) + " |\n|---|" + "---|" * len(METRICAS))
    for clave, r in res["diferencias"].items():
        print(f"| {clave} | " + " | ".join(
            f"{f(r[k]['valor'], k)} [{f(r[k]['ic95'][0], k)}, {f(r[k]['ic95'][1], k)}]{' *' if r[k]['excluye_cero'] else ''}"
            f" ({r[k]['remuestreos_a_favor']:.0%})"
            for k in METRICAS) + " |")
    print("\n* el intervalo no contiene el 0. Entre paréntesis: remuestreos en que gana el primer modelo.")
    print(f"Guardado en {a.salida}")


if __name__ == "__main__":
    main()
