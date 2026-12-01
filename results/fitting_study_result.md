## Ajuste das caixas: erros médios por nível (poses estimadas)

| Nível | Método | Cenas | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) |
|---|---|---|---|---|---|---|---|---|---|
| Nível 1 | bounding box | 2 | 0.88 | 4.53 | 5.68 | 0.07 | 8.57 | 10.88 | 3.56 |
| Nível 1 | otimização | 2 | 0.96 | 1.71 | 0.15 | 0.07 | 3.33 | 5.04 | 0.18 |
| Nível 2 | bounding box | 2 | 0.86 | 4.79 | 5.82 | 0.11 | 9.91 | 10.81 | 3.42 |
| Nível 2 | otimização | 2 | 0.96 | 1.89 | 0.16 | 0.09 | 4.41 | 4.37 | 0.25 |
| Nível 3 | bounding box | 12 | 0.24 | 213.99 | 33.44 | 6.26 | 51.57 | 81.22 | 22.07 |
| Nível 3 | otimização | 12 | 0.90 | 10.61 | 0.14 | 0.13 | 20.28 | 5.67 | 0.15 |
| Nível 4 | bounding box | 4 | 0.85 | 5.00 | 4.87 | 0.08 | 11.51 | 9.55 | 3.05 |
| Nível 4 | otimização | 4 | 0.94 | 2.76 | 0.18 | 0.07 | 4.43 | 5.33 | 0.18 |

## Ajuste das caixas: por cena (poses estimadas)

| Cena | Método | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) | Tempo (s) |
|---|---|---|---|---|---|---|---|---|---|
| level_1 | bounding box | 0.81 | 5.87 | 5.12 | 0.12 | 15.98 | 20.47 | 1.00 | 0.09 |
| level_1 | otimização | 0.94 | 3.18 | 0.05 | 0.13 | 6.07 | 9.22 | 0.13 | 0.14 |
| level_1_no_noise | bounding box | 0.95 | 3.20 | 6.24 | 0.01 | 1.16 | 1.28 | 6.11 | 0.07 |
| level_1_no_noise | otimização | 0.99 | 0.23 | 0.25 | 0.01 | 0.60 | 0.86 | 0.23 | 0.06 |
| level_2 | bounding box | 0.78 | 6.24 | 5.31 | 0.21 | 18.55 | 20.54 | 0.76 | 0.20 |
| level_2 | otimização | 0.92 | 3.25 | 0.25 | 0.16 | 7.93 | 8.29 | 0.45 | 0.67 |
| level_2_no_noise | bounding box | 0.94 | 3.34 | 6.33 | 0.01 | 1.27 | 1.07 | 6.08 | 0.13 |
| level_2_no_noise | otimização | 0.99 | 0.54 | 0.07 | 0.01 | 0.89 | 0.44 | 0.05 | 0.53 |
| level_3_aligned | bounding box | 0.29 | 199.84 | 35.49 | 1.75 | 9.54 | 83.33 | 0.40 | 0.09 |
| level_3_aligned | otimização | 0.60 | 57.42 | 0.07 | 0.15 | 108.58 | 9.23 | 0.08 | 4.36 |
| level_3_aligned_no_noise | bounding box | 0.34 | 201.28 | 35.74 | 1.70 | 0.80 | 75.57 | 2.29 | 0.06 |
| level_3_aligned_no_noise | otimização | 0.65 | 50.29 | 0.30 | 0.01 | 100.03 | 1.21 | 0.30 | 3.05 |
| level_3_heights | bounding box | 0.28 | 196.08 | 35.90 | 1.76 | 89.28 | 14.73 | 25.57 | 0.10 |
| level_3_heights | otimização | 0.94 | 2.84 | 0.11 | 0.07 | 5.19 | 8.40 | 0.31 | 10.05 |
| level_3_heights_no_noise | bounding box | 0.32 | 197.88 | 35.85 | 1.70 | 0.75 | 85.70 | 27.37 | 0.06 |
| level_3_heights_no_noise | otimização | 0.99 | 0.59 | 0.24 | 0.01 | 0.26 | 1.09 | 0.23 | 2.73 |
| level_3_rotated | bounding box | 0.19 | 223.99 | 35.66 | 18.28 | 48.25 | 179.69 | 0.04 | 0.09 |
| level_3_rotated | otimização | 0.94 | 2.63 | 0.10 | 0.39 | 2.43 | 8.04 | 0.06 | 12.90 |
| level_3_rotated_no_noise | bounding box | 0.21 | 225.53 | 35.81 | 18.44 | 41.02 | 172.93 | 2.32 | 0.06 |
| level_3_rotated_no_noise | otimização | 0.99 | 0.35 | 0.14 | 0.04 | 0.45 | 1.03 | 0.15 | 3.89 |
| level_3_stacked | bounding box | 0.22 | 133.57 | 55.44 | 11.34 | 38.88 | 26.03 | 73.99 | 0.09 |
| level_3_stacked | otimização | 0.91 | 3.70 | 0.17 | 0.06 | 4.91 | 10.09 | 0.09 | 8.91 |
| level_3_stacked_no_noise | bounding box | 0.26 | 132.98 | 55.86 | 11.31 | 30.48 | 15.78 | 72.11 | 0.06 |
| level_3_stacked_no_noise | otimização | 0.99 | 0.38 | 0.07 | 0.01 | 0.70 | 1.02 | 0.08 | 7.95 |
| level_3_three | bounding box | 0.08 | 341.75 | 1.87 | 2.67 | 156.71 | 35.47 | 29.70 | 0.10 |
| level_3_three | otimização | 0.87 | 4.18 | 0.18 | 0.45 | 11.39 | 14.66 | 0.13 | 40.74 |
| level_3_three_no_noise | bounding box | 0.09 | 343.49 | 1.93 | 2.65 | 23.92 | 153.76 | 28.41 | 0.07 |
| level_3_three_no_noise | otimização | 0.97 | 1.68 | 0.04 | 0.11 | 3.28 | 1.42 | 0.13 | 24.34 |
| level_3_widths | bounding box | 0.26 | 185.07 | 35.90 | 1.77 | 138.55 | 26.05 | 0.25 | 0.09 |
| level_3_widths | otimização | 0.91 | 2.44 | 0.10 | 0.18 | 4.82 | 10.83 | 0.09 | 13.45 |
| level_3_widths_no_noise | bounding box | 0.30 | 186.47 | 35.84 | 1.70 | 40.69 | 105.53 | 2.38 | 0.06 |
| level_3_widths_no_noise | otimização | 0.98 | 0.86 | 0.21 | 0.01 | 1.30 | 1.04 | 0.19 | 8.00 |
| level_4 | bounding box | 0.81 | 7.46 | 5.21 | 0.18 | 20.54 | 10.01 | 0.99 | 0.15 |
| level_4 | otimização | 0.91 | 5.25 | 0.16 | 0.14 | 5.64 | 8.10 | 0.06 | 2.71 |
| level_4_mixed | bounding box | 0.70 | 6.71 | 3.59 | 0.12 | 22.94 | 26.15 | 1.31 | 0.20 |
| level_4_mixed | otimização | 0.86 | 4.79 | 0.26 | 0.12 | 10.66 | 11.73 | 0.37 | 11.88 |
| level_4_mixed_no_noise | bounding box | 0.94 | 3.00 | 5.46 | 0.01 | 0.98 | 1.03 | 4.95 | 0.17 |
| level_4_mixed_no_noise | otimização | 0.99 | 0.33 | 0.09 | 0.01 | 0.60 | 0.66 | 0.09 | 1.58 |
| level_4_no_noise | bounding box | 0.95 | 2.84 | 5.21 | 0.02 | 1.58 | 1.02 | 4.97 | 0.11 |
| level_4_no_noise | otimização | 0.99 | 0.66 | 0.22 | 0.01 | 0.82 | 0.82 | 0.20 | 1.87 |
