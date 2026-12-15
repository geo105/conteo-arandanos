| Clase | Precisión | Recall | F1 | AP@0.5 | AP@0.5:0.95 | MAE conteo |
|---|---|---|---|---|---|---|
| verde | 0.902 | 0.832 | 0.866 | 0.896 | 0.567 | 7.62 |
| maduro | 0.902 | 0.815 | 0.856 | 0.899 | 0.560 | 5.00 |
| **Todas** | 0.902 | 0.825 | 0.862 | 0.898 | 0.563 | 11.57 |

Prueba: 21 imágenes, 2644 arándanos anotados. Umbral por clase elegido en validación: verde 0.35, maduro 0.50. Inferencia por teselas (foto a 3072 px de lado mayor, ventanas de 1024 px con 256 px de solape, ampliación máxima 2×): 416 ms por foto en NVIDIA GeForce RTX 4060 Laptop GPU.
