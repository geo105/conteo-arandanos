| Clase | Precisión | Recall | F1 | AP@0.5 | AP@0.5:0.95 | MAE conteo |
|---|---|---|---|---|---|---|
| verde | 0.850 | 0.868 | 0.859 | 0.896 | 0.567 | 4.81 |
| maduro | 0.878 | 0.828 | 0.852 | 0.899 | 0.560 | 3.76 |
| **Todas** | 0.861 | 0.852 | 0.856 | 0.898 | 0.563 | 4.67 |

Prueba: 21 imágenes, 2644 arándanos anotados. Umbral por clase elegido en validación por error de conteo: verde 0.20, maduro 0.45. Inferencia por teselas (foto a 3072 px de lado mayor, ventanas de 1024 px con 256 px de solape, ampliación máxima 2×): 416 ms por foto en NVIDIA GeForce RTX 4060 Laptop GPU.
