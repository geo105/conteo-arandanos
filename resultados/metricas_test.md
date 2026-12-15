| Clase | Precisión | Recall | F1 | AP@0.5 | AP@0.5:0.95 | MAE conteo |
|---|---|---|---|---|---|---|
| verde | 0.876 | 0.829 | 0.852 | 0.893 | 0.556 | 8.86 |
| maduro | 0.876 | 0.830 | 0.852 | 0.891 | 0.556 | 4.10 |
| **Todas** | 0.876 | 0.829 | 0.852 | 0.892 | 0.556 | 10.86 |

Prueba: 21 imágenes, 2644 arándanos anotados. Umbral por clase elegido en validación: verde 0.35, maduro 0.45. Inferencia por teselas (foto a 3072 px de lado mayor, ventanas de 1024 px con 256 px de solape): 556 ms por foto en NVIDIA GeForce RTX 4060 Laptop GPU.
