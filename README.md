# Detección y conteo de arándanos con YOLO

Detector de arándanos en fotos de campo que separa fruto **verde** y **maduro** y cuenta cuántos hay de cada uno por imagen. Los frutos son pequeños, están amontonados y muchos aparecen tapados por hojas, así que el repositorio cuida cuatro cosas además del entrenamiento:

- **Evaluación honesta:** el umbral de confianza se elige por clase en validación; los modelos se comparan solo en validación y la prueba se corre una vez, al final, con la configuración ya fijada, y las diferencias entre modelos se ponen a prueba con bootstrap.
- **Métricas desde la matriz de confusión:** precisión, recall y F1 salen de una matriz de confusión de detección construida a mano (`arandanos/metricas.py`, con pruebas unitarias), y el conteo se evalúa con su error absoluto medio por imagen.
- **Objetos pequeños y tapados:** un análisis de errores mostró que el recall más bajo estaba en los frutos de menos de 12 px (0,54) y en los tapados por hojas (0,73). Inferir por teselas (`arandanos/teselas.py`) los subió a 0,79 y 0,80.
- **Velocidad según el hardware:** se mide en PyTorch FP32 y FP16 en GPU, en CPU y exportado a ONNX Runtime, y se ofrece una variante rápida para cuando importa más la latencia.

## Resultados

<!-- RESULTADOS:INICIO -->
| Clase | Precisión | Recall | F1 | AP@0.5 | AP@0.5:0.95 | MAE conteo |
|---|---|---|---|---|---|---|
| verde | 0.876 | 0.829 | 0.852 | 0.893 | 0.556 | 8.86 |
| maduro | 0.876 | 0.830 | 0.852 | 0.891 | 0.556 | 4.10 |
| **Todas** | 0.876 | 0.829 | 0.852 | 0.892 | 0.556 | 10.86 |

Prueba: 21 imágenes, 2644 arándanos anotados. Umbral por clase elegido en validación: verde 0.35, maduro 0.45. Inferencia por teselas (foto a 3072 px de lado mayor, ventanas de 1024 px con 256 px de solape): 556 ms por foto en NVIDIA GeForce RTX 4060 Laptop GPU.
<!-- RESULTADOS:FIN -->

![Matriz de confusión](resultados/matriz_confusion.png)

Modelo principal: YOLO11m (20 M parámetros) preentrenado en COCO y entrenado 100 épocas sobre 792 teselas de 1024 px, cortadas de las fotos de entrenamiento llevadas a 2560 px de lado mayor (1 h 22 min en una RTX 4060 Laptop de 8 GB). En inferencia la foto se lleva a 3072 px y se recorre por teselas.

![Ejemplo de conteo](resultados/ejemplo_conteo.jpg)

*Recorte de una foto de prueba con 549 frutos anotados; el modelo cuenta 497 (azul: maduro, verde: verde). Imagen de BlueberryDCM (CC BY-NC 4.0) con las detecciones dibujadas encima.*

Qué dice la matriz:

- **Casi no confunde la madurez:** solo 44 de 2644 frutos (1,7 %) salen con la clase cambiada.
- **El error principal sigue siendo no detectar:** 407 frutos (15 %), sobre todo en racimos muy densos. En la foto más cargada (549 frutos) el modelo cuenta 497. El total por foto se desvía en promedio 9,1 % del real ([conteo_por_imagen.csv](resultados/conteo_por_imagen.csv)).
- Hay 267 detecciones sin fruto anotado (falsos positivos), menos que los no detectados, coherente con una precisión (0,88) mayor que el recall (0,83).

### Cómo se mejoró

La primera versión (YOLO11s con la foto entera a 1280 px) dio en prueba F1 0,820, mAP@0.5 0,837 y un error de conteo de 17,8 frutos por foto. Para mejorarla sin agregar datos:

**1. Diagnóstico en validación.** El recall dependía del tamaño y de la oclusión ([analizar_errores.py](scripts/analizar_errores.py)). Al reducir fotos de hasta 3800 px a 1280, un 17 % de los arándanos queda con menos de 12 px y ahí el recall caía a 0,54. Además, dos de cada tres frutos están tapados por hojas u otros frutos, y en ellos el recall era 0,73, frente a 0,93 en los visibles: el 88 % de los frutos perdidos estaban tapados. La referencia del dataset llega a ~91 % de mAP@0.5 trabajando a 2560 px con YOLOv8l, así que la resolución era la palanca más directa.

**2. Experimentos, comparados solo en validación** (21 fotos, 3042 frutos; [métricas](resultados/validacion/)):

| Configuración | F1 | mAP@0.5 | mAP@0.5:0.95 | MAE conteo |
|---|---|---|---|---|
| YOLO11s, entrenado e inferido a 1280 px (v1) | 0.817 | 0.835 | 0.516 | 14.3 |
| Mismo modelo, inferido a 1920 px | 0.846 | 0.877 | 0.556 | 12.7 |
| YOLO11s entrenado e inferido a 1920 px (200 épocas, batch 2) | 0.842 | 0.875 | 0.556 | 12.4 |
| + aumentos en inferencia (TTA) | — | 0.867 | 0.556 | — |
| YOLO11m por teselas, inferido a 2560 px | 0.851 | 0.883 | 0.562 | 14.9 |
| **YOLO11m por teselas, inferido a 3072 px** | **0.853** | **0.887** | **0.566** | **8.1** |

Lo que se aprendió: casi toda la ganancia viene de que el modelo *vea* la foto a más resolución; entrenar a 1920 px no le ganó a inferir a 1920 px con el modelo de 1280. El TTA de Ultralytics empeora porque incluye escalas reducidas, justo lo que perjudica a los frutos chicos. Con 21 fotos de validación, diferencias de menos de 0,01 no son concluyentes.

**3. Resultado.** Con el modelo por teselas, el recall en frutos de menos de 12 px subió de 0,54 a 0,79, y en frutos tapados de 0,73 a 0,80 (en los visibles, de 0,93 a 0,97). Los tapados siguen siendo la mayor fuente de pérdidas. En prueba, frente a la v1:

| Versión | Precisión | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | MAE conteo | Tiempo por foto (GPU) |
|---|---|---|---|---|---|---|---|
| v1: YOLO11s a 1280 px | 0.877 | 0.770 | 0.820 | 0.837 | 0.509 | 17.8 | 26 ms |
| Rápida: YOLO11s a 1920 px | **0.894** | 0.813 | **0.852** | 0.876 | 0.548 | 12.0 | 57 ms |
| **Principal: YOLO11m por teselas** | 0.876 | **0.829** | **0.852** | **0.892** | **0.556** | **10.9** | 556 ms |

Las dos configuraciones nuevas se fijaron en validación antes de mirar la prueba ([métricas de la rápida](resultados/rapido_yolo11s_1920/), [de la v1](resultados/v1_yolo11s_1280/)).

**4. ¿La mejora es real?** Con 21 fotos de prueba, parte de una diferencia puede deberse a qué fotos tocaron. [intervalos.py](scripts/intervalos.py) remuestrea las fotos 2000 veces (bootstrap pareado: los mismos remuestreos para los tres modelos) y da intervalos al 95 % ([intervalos_test.json](resultados/intervalos_test.json)):

| Comparación | F1 | mAP@0.5 | MAE conteo | Remuestreos en que gana el primero (F1 · mAP · MAE) |
|---|---|---|---|---|
| Rápida − v1 | +0.031 [+0.005, +0.062] | +0.040 [+0.005, +0.075] | −5.9 [−13.6, −0.9] | 100 % · 100 % · 100 % |
| Principal − v1 | +0.032 [−0.022, +0.078] | +0.058 [−0.014, +0.116] | −6.9 [−20.4, +2.2] | 82 % · 90 % · 88 % |
| Principal − rápida | +0.000 [−0.032, +0.020] | +0.018 [−0.021, +0.043] | −1.0 [−7.1, +4.0] | 48 % · 78 % · 61 % |

- La mejora de la **rápida** sobre la v1 es firme: ningún intervalo contiene el 0, en las siete métricas.
- La **principal** mejora más en promedio, pero con más variación de foto a foto, y sus intervalos frente a la v1 contienen el 0: es una tendencia, no una diferencia demostrada con 21 fotos.
- **Principal y rápida no se distinguen** en F1, mAP ni conteo. La rápida tiene más precisión (diferencia significativa de 0,018) y es diez veces más rápida.

Foto por foto, la principal gana con claridad en las fotos grandes y densas: en la de 549 frutos, la v1 cuenta 166 de menos y la principal 52. Pero pierde en 8 de las 10 fotos de 1400 px o menos. La causa probable es que el teselado lleva toda foto a 3072 px, y una de 782 px queda ampliada casi 4 veces. Limitar esa ampliación es la siguiente mejora a probar, eligiendo la regla en validación (la hipótesis salió de mirar la prueba, así que esa prueba ya no sirve para confirmarla sola).

### Velocidad

Latencia de extremo a extremo por imagen (lectura, preprocesado, inferencia y NMS) de la variante rápida, mediana sobre 10 fotos de prueba a 1920 px, en una Lenovo LOQ (RTX 4060 Laptop, Ryzen 7 7435HS):

| Formato | Dispositivo | ms/imagen | img/s |
|---|---|---|---|
| PyTorch FP32 | GPU | 57.2 | 17.5 |
| PyTorch FP16 | GPU | 36.1 | 27.7 |
| PyTorch FP32 | CPU | 638.8 | 1.6 |
| ONNX Runtime | CPU | 673.1 | 1.5 |

FP16 reduce la latencia en GPU un 37 %. En CPU, exportar a ONNX Runtime no gana frente a PyTorch en esta máquina. El modelo principal por teselas tarda unos 556 ms por foto en GPU porque procesa ~12 ventanas de 1024 px. Datos en [velocidad.json](resultados/velocidad.json).

## Datos

[BlueberryDCM](https://doi.org/10.5281/zenodo.14002517) (Lu, 2024): 140 fotos RGB de plantas de arándano tomadas con celular en campo, con 17 955 cajas en cuatro clases (verde/maduro × visible/ocluido). Por defecto se agrupan en **verde** y **maduro**; `--clases 4` conserva las cuatro y `--clases 1` deja una sola para solo contar. Los `.txt` del dataset solo distinguen verde de maduro; la oclusión está en los `.xml`, que tienen las mismas cajas en el mismo orden, así que la clase se toma de ahí (`arandanos/blueberrydcm.py`). La partición es 70/15/15 con semilla fija.

El dataset tiene licencia **CC BY-NC 4.0** y no se incluye en el repositorio (salvo la imagen de ejemplo anotada, con su atribución): `preparar_datos.py` lo descarga de Zenodo y verifica su MD5. Referencia del dataset: Deng, B. y Lu, Y. (2024), *Detection, counting, and maturity assessment of blueberries in canopy images using YOLOv8 and YOLOv9*, Smart Agricultural Technology. https://doi.org/10.1016/j.atech.2024.100620

## Cómo correrlo (Linux / Bash)

```bash
python3 -m venv .venv && source .venv/bin/activate
# 1) PyTorch con CUDA según tu GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt

python scripts/preparar_datos.py                       # descarga, separa y escribe data.yaml

# Modelo principal: YOLO11m por teselas
python scripts/preparar_teselas.py                     # teselas de 1024 px desde fotos a 2560 px
python scripts/entrenar.py --datos datos/blueberrydcm_2c_teselas2560/data.yaml \
       --modelo yolo11m.pt --imgsz 1024 --batch 4 --epocas 100 --nombre yolo11m_teselas2560
python scripts/evaluar.py --pesos runs/yolo11m_teselas2560/weights/best.pt --teselas 3072 --actualizar-readme
python scripts/inferir.py --pesos runs/yolo11m_teselas2560/weights/best.pt --teselas 3072 \
       --conf 0.35 0.45 --fuente datos/blueberrydcm_2c/images/test   # umbrales que dio evaluar.py

# Variante rápida: YOLO11s con la foto entera a 1920 px
python scripts/entrenar.py --modelo yolo11s.pt --imgsz 1920 --batch 2 --epocas 200
python scripts/evaluar.py --pesos runs/yolo11s_1920_blueberrydcm_2c/weights/best.pt --imgsz 1920 \
       --salida resultados/rapido_yolo11s_1920
python scripts/velocidad.py --pesos runs/yolo11s_1920_blueberrydcm_2c/weights/best.pt --imgsz 1920

# Comparar configuraciones sin tocar la prueba, y ver qué frutos se pierden
python scripts/evaluar.py --pesos <best.pt> --split val --salida runs/comparacion/<nombre> [--imgsz N | --teselas N]
python scripts/analizar_errores.py --pesos <best.pt> --conf 0.35 0.45 [--teselas 3072]
python scripts/intervalos.py --metricas resultados/v1_yolo11s_1280/metricas_test.json \
       resultados/rapido_yolo11s_1920/metricas_test.json resultados/metricas_test.json   # bootstrap
python -m pytest -q                                    # pruebas de métricas y teselado
```

Con Docker (requiere NVIDIA Container Toolkit):

```bash
docker compose build
docker compose run --rm yolo python scripts/preparar_datos.py
docker compose run --rm yolo python scripts/preparar_teselas.py
docker compose run --rm yolo python scripts/entrenar.py --datos datos/blueberrydcm_2c_teselas2560/data.yaml \
       --modelo yolo11m.pt --imgsz 1024 --batch 4 --epocas 100 --nombre yolo11m_teselas2560
```

La imagen solo lleva el código (ver `.dockerignore`); `datos/`, `runs/` y `resultados/` se montan desde tu disco.

## Cómo se calculan las métricas

Para cada imagen se emparejan cajas reales y predichas uno a uno, de mayor a menor IoU, aceptando pares con IoU ≥ 0,5. Con eso se llena una matriz de confusión con una fila y una columna extra para el **fondo**:

- `M[c, k]`: arándano real de clase *c* detectado como *k* (en la diagonal, acierto).
- `M[c, fondo]`: arándano que nadie detectó (falso negativo).
- `M[fondo, k]`: detección que no corresponde a ningún fruto (falso positivo).

Para cada clase, TP es la diagonal, FP es el resto de su columna y FN es el resto de su fila; de ahí precisión = TP/(TP+FP), recall = TP/(TP+FN) y F1. El AP@0.5 y el AP@0.5:0.95 no dependen del umbral: con la foto entera vienen de `model.val` de Ultralytics; por teselas se calculan con el mismo criterio de emparejamiento (`aciertos_por_iou`) y la función `ap_per_class` de Ultralytics (verificado: sobre el mismo modelo dan 0,838 frente a 0,835 de `model.val`). El error de conteo es |predichos − reales| por imagen, promediado.

## Cómo funciona el teselado

La foto se lleva a un lado mayor fijo (3072 px) y se recorre con ventanas de 1024 px que se solapan 256 px; cada ventana pasa por el modelo en un lote. Para no contar dos veces un fruto que cae en dos ventanas, cada ventana tiene un **núcleo**: la frontera entre dos ventanas vecinas pasa por la mitad de su solape, y una detección se queda solo en la ventana cuyo núcleo contiene su centro. Los núcleos forman una partición de la foto (hay una prueba unitaria que lo comprueba), y como el solape es mayor que el 99,4 % de los frutos a esa escala, cada fruto queda entero en la ventana que se lo queda. Al final se aplica un NMS por clase sobre la foto completa para los pocos frutos más grandes que el solape.

## Estructura

```
├── arandanos/
│   ├── blueberrydcm.py     Clases originales (con oclusión) desde las anotaciones .xml
│   ├── metricas.py         IoU, emparejamiento, matriz de confusión, P/R/F1, aciertos para AP y error de conteo
│   └── teselas.py          Ventanas con núcleo, recorte de etiquetas y predicción por teselas
├── scripts/
│   ├── preparar_datos.py   Descarga BlueberryDCM, remapea clases y arma train/val/test
│   ├── preparar_teselas.py Corta train/val en teselas para entrenar a alta resolución
│   ├── entrenar.py         Entrenamiento con Ultralytics (YOLO11 preentrenado en COCO)
│   ├── evaluar.py          AP + métricas propias en prueba o validación, foto entera o por teselas
│   ├── analizar_errores.py Recall por tamaño de fruto y por oclusión
│   ├── intervalos.py       Intervalos de confianza por bootstrap y diferencias entre modelos
│   ├── inferir.py          Imágenes anotadas con el conteo por clase y conteos.csv
│   └── velocidad.py        Latencia en GPU FP32/FP16, CPU y ONNX Runtime
├── tests/                  Pruebas unitarias de métricas, teselado y lectura del dataset (pytest)
├── resultados/             Métricas de prueba (principal, rápida y v1), intervalos de confianza y experimentos en validación
├── Dockerfile, docker-compose.yml, .dockerignore
└── requirements.txt
```

---

**English summary.** Blueberry detection and counting in field images with Ultralytics YOLO on the public BlueberryDCM dataset (ripe vs. unripe). An error analysis showed that recall was lowest for berries under 12 px after downscaling (0.54) and for occluded berries (0.73), so the final model is YOLO11m trained and run on overlapping 1024 px tiles (with a core-region rule so no berry is counted twice): test mAP@0.5 rose from 0.837 to 0.892, F1 from 0.820 to 0.852 and the mean counting error from 17.8 to 10.9 berries per image; recall on small berries rose to 0.79 and on occluded ones to 0.80. Configurations were compared on the validation split only and the test split was run once; a paired bootstrap over the 21 test images confirms the gain of the fast variant over v1, while the tiled model's larger average gain is not significant with so few images. Precision, recall and F1 come from a hand-built detection confusion matrix (unit-tested) cross-checked against Ultralytics; a faster YOLO11s variant at 1920 px and a GPU/CPU/ONNX latency benchmark are included. Code under MIT license; the dataset (CC BY-NC 4.0) is downloaded, not redistributed, apart from one annotated sample image.
