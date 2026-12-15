# Detección y conteo de arándanos con YOLO

Detector de arándanos en fotos de campo que separa fruto **verde** y **maduro** y cuenta cuántos hay de cada uno por imagen. Los frutos son pequeños, están amontonados y muchos aparecen tapados por hojas, así que el repositorio cuida tres cosas además del entrenamiento:

- **Evaluación honesta:** el umbral de confianza se elige por clase en validación y se fija antes de tocar la prueba; las métricas se calculan dos veces (Ultralytics y código propio) para contrastarlas.
- **Métricas desde la matriz de confusión:** precisión, recall y F1 salen de una matriz de confusión de detección construida a mano (`arandanos/metricas.py`, con pruebas unitarias), y el conteo se evalúa con su error absoluto medio por imagen.
- **Velocidad según el hardware:** el mismo modelo se mide en PyTorch FP32 y FP16 en GPU, en CPU y exportado a ONNX Runtime.

## Resultados

<!-- RESULTADOS:INICIO -->
| Clase | Precisión | Recall | F1 | AP@0.5 | AP@0.5:0.95 | MAE conteo |
|---|---|---|---|---|---|---|
| verde | 0.877 | 0.769 | 0.819 | 0.836 | 0.513 | 11.00 |
| maduro | 0.877 | 0.773 | 0.822 | 0.838 | 0.505 | 7.33 |
| **Todas** | 0.877 | 0.770 | 0.820 | 0.837 | 0.509 | 17.76 |

Prueba: 21 imágenes, 2644 arándanos anotados. Umbral por clase elegido en validación: verde 0.35, maduro 0.30. Inferencia: 17.9 ms/imagen a 1280 px en NVIDIA GeForce RTX 4060 Laptop GPU.
<!-- RESULTADOS:FIN -->

![Matriz de confusión](resultados/matriz_confusion.png)

Modelo: YOLO11s (9,4 M parámetros) preentrenado en COCO y ajustado 150 épocas a 1280 px con batch 4; el entrenamiento tomó 14 min en una RTX 4060 Laptop (8 GB).

Qué dice la matriz:

- **Casi no confunde la madurez:** solo 40 de 2644 frutos (1,5 %) salen con la clase cambiada.
- **El error principal son frutos no detectados:** 567 (21 %), sobre todo en racimos densos y tapados por hojas. En la foto más cargada (549 frutos) el modelo cuenta 383. Por eso el conteo tiende a quedarse corto: el total por foto se desvía en promedio 9,8 % del real ([conteo_por_imagen.csv](resultados/conteo_por_imagen.csv)).
- Hay 246 detecciones sin fruto anotado (falsos positivos), menos que los no detectados, coherente con una precisión (0,88) mayor que el recall (0,77).

### Velocidad

Latencia de extremo a extremo por imagen (lectura, preprocesado, inferencia y NMS), mediana sobre 10 fotos de prueba a 1280 px, en una Lenovo LOQ (RTX 4060 Laptop, Ryzen 7 7435HS):

| Formato | Dispositivo | ms/imagen | img/s |
|---|---|---|---|
| PyTorch FP32 | GPU | 26.4 | 37.9 |
| PyTorch FP16 | GPU | 18.4 | 54.3 |
| PyTorch FP32 | CPU | 245.6 | 4.1 |
| ONNX Runtime | CPU | 258.4 | 3.9 |

FP16 reduce la latencia en GPU un 30 %. En CPU, exportar a ONNX Runtime no gana frente a PyTorch en esta máquina; sin GPU, el modelo procesa unas 4 fotos por segundo. Datos en [velocidad.json](resultados/velocidad.json).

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
