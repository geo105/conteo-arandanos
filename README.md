# Detección y conteo de arándanos con YOLO

Detector de arándanos en fotos de campo que separa fruto **verde** y **maduro** y cuenta cuántos hay de cada uno por imagen. Los frutos son pequeños, están amontonados y muchos aparecen tapados por hojas, así que el repositorio cuida tres cosas además del entrenamiento:

- **Evaluación honesta:** el umbral de confianza se elige por clase en validación y se fija antes de tocar la prueba; las métricas se calculan dos veces (Ultralytics y código propio) para contrastarlas.
- **Métricas desde la matriz de confusión:** precisión, recall y F1 salen de una matriz de confusión de detección construida a mano (`arandanos/metricas.py`, con pruebas unitarias), y el conteo se evalúa con su error absoluto medio por imagen.
- **Velocidad según el hardware:** el mismo modelo se mide en PyTorch FP32 y FP16 en GPU, en CPU y exportado a ONNX Runtime.

## Resultados

<!-- RESULTADOS:INICIO -->
Se llenan solos al correr `python scripts/evaluar.py --pesos <best.pt> --actualizar-readme`.
<!-- RESULTADOS:FIN -->

![Matriz de confusión](resultados/matriz_confusion.png)

## Datos

[BlueberryDCM](https://doi.org/10.5281/zenodo.14002517) (Lu, 2024): 140 fotos RGB de plantas de arándano tomadas con celular en campo, con 17 955 cajas en cuatro clases (verde/maduro × visible/ocluido). Por defecto se agrupan en **verde** y **maduro**; `--clases 4` conserva las cuatro y `--clases 1` deja una sola para solo contar. La partición es 70/15/15 con semilla fija.

El dataset tiene licencia **CC BY-NC 4.0** y no se incluye en el repositorio: `preparar_datos.py` lo descarga de Zenodo y verifica su MD5. Referencia del dataset: Deng, B. y Lu, Y. (2024), *Detection, counting, and maturity assessment of blueberries in canopy images using YOLOv8 and YOLOv9*, Smart Agricultural Technology. https://doi.org/10.1016/j.atech.2024.100620

## Cómo correrlo (Linux / Bash)

```bash
python3 -m venv .venv && source .venv/bin/activate
# 1) PyTorch con CUDA según tu GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt

python scripts/preparar_datos.py                       # descarga, separa y escribe data.yaml
python scripts/entrenar.py --modelo yolo11s.pt --imgsz 1280 --batch 4
python scripts/evaluar.py --pesos runs/yolo11s_1280_blueberrydcm_2c/weights/best.pt --actualizar-readme
python scripts/inferir.py --pesos runs/yolo11s_1280_blueberrydcm_2c/weights/best.pt \
       --fuente datos/blueberrydcm_2c/images/test --conf 0.30   # usa el umbral que dio evaluar.py
python scripts/velocidad.py --pesos runs/yolo11s_1280_blueberrydcm_2c/weights/best.pt
python -m pytest -q                                    # pruebas de las métricas
```

Con Docker (requiere NVIDIA Container Toolkit):

```bash
docker compose build
docker compose run --rm yolo python scripts/preparar_datos.py
docker compose run --rm yolo python scripts/entrenar.py --batch 4
```

## Cómo se calculan las métricas

Para cada imagen se emparejan cajas reales y predichas uno a uno, de mayor a menor IoU, aceptando pares con IoU ≥ 0,5. Con eso se llena una matriz de confusión con una fila y una columna extra para el **fondo**:

- `M[c, k]`: arándano real de clase *c* detectado como *k* (en la diagonal, acierto).
- `M[c, fondo]`: arándano que nadie detectó (falso negativo).
- `M[fondo, k]`: detección que no corresponde a ningún fruto (falso positivo).

Para cada clase, TP es la diagonal, FP es el resto de su columna y FN es el resto de su fila; de ahí precisión = TP/(TP+FP), recall = TP/(TP+FN) y F1. El AP@0.5 y el AP@0.5:0.95 vienen de Ultralytics y no dependen del umbral. El error de conteo es |predichos − reales| por imagen, promediado.

## Estructura

```
├── arandanos/metricas.py   IoU, emparejamiento, matriz de confusión, P/R/F1 y error de conteo
├── scripts/
│   ├── preparar_datos.py   Descarga BlueberryDCM, remapea clases y arma train/val/test
│   ├── entrenar.py         Entrenamiento con Ultralytics (YOLO11 preentrenado en COCO)
│   ├── evaluar.py          Métricas de Ultralytics + propias, tablas y matriz de confusión
│   ├── inferir.py          Imágenes anotadas con el conteo por clase y conteos.csv
│   └── velocidad.py        Latencia en GPU FP32/FP16, CPU y ONNX Runtime
├── tests/                  Pruebas unitarias de las métricas (pytest)
├── resultados/             Métricas y figuras generadas
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

---

**English summary.** Blueberry detection and counting in field images with Ultralytics YOLO on the public BlueberryDCM dataset (ripe vs. unripe). Per-class confidence thresholds are tuned on the validation split; precision, recall and F1 are computed from a hand-built detection confusion matrix (unit-tested) and cross-checked against Ultralytics, together with per-image counting error and a latency benchmark across GPU FP32/FP16, CPU and ONNX Runtime. Code under MIT license; the dataset (CC BY-NC 4.0) is downloaded, not redistributed.
