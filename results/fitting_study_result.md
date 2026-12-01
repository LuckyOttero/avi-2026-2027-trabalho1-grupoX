## Ajuste das caixas: erros médios por nível (poses estimadas)

| Nível | Método | Cenas | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) |
|---|---|---|---|---|---|---|---|---|---|
| Nível 1 | bounding box | 2 | 0.88 | 4.99 | 5.98 | 0.06 | 10.16 | 8.46 | 3.72 |
| Nível 1 | otimização | 2 | 0.97 | 2.36 | 0.27 | 0.02 | 3.36 | 4.45 | 0.15 |
| Nível 2 | bounding box | 2 | 0.85 | 4.89 | 4.92 | 0.12 | 12.13 | 12.48 | 2.84 |
| Nível 2 | otimização | 2 | 0.94 | 3.04 | 0.64 | 0.10 | 4.90 | 5.02 | 0.25 |
| Nível 3 | bounding box | 12 | 0.24 | 213.92 | 33.42 | 6.25 | 68.94 | 63.74 | 22.12 |
| Nível 3 | otimização | 12 | 0.89 | 11.07 | 0.35 | 0.12 | 19.73 | 5.49 | 0.15 |
| Nível 4 | bounding box | 4 | 0.84 | 5.55 | 4.70 | 0.07 | 12.01 | 11.16 | 2.93 |
| Nível 4 | otimização | 4 | 0.93 | 3.02 | 0.34 | 0.11 | 4.27 | 6.09 | 0.36 |

## Ajuste das caixas: por cena (poses estimadas)

| Cena | Método | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) | Tempo (s) |
|---|---|---|---|---|---|---|---|---|---|
| level_1 | bounding box | 0.82 | 6.43 | 5.07 | 0.10 | 18.04 | 14.66 | 0.64 | 0.09 |
| level_1 | otimização | 0.95 | 4.18 | 0.15 | 0.04 | 5.33 | 7.48 | 0.08 | 0.11 |
| level_1_no_noise | bounding box | 0.94 | 3.54 | 6.90 | 0.02 | 2.28 | 2.26 | 6.80 | 0.08 |
| level_1_no_noise | otimização | 0.98 | 0.54 | 0.38 | 0.00 | 1.40 | 1.42 | 0.22 | 0.06 |
| level_2 | bounding box | 0.77 | 6.23 | 3.99 | 0.21 | 21.81 | 22.61 | 0.25 | 0.21 |
| level_2 | otimização | 0.90 | 4.32 | 0.94 | 0.18 | 8.23 | 9.76 | 0.31 | 0.95 |
| level_2_no_noise | bounding box | 0.93 | 3.56 | 5.85 | 0.03 | 2.45 | 2.36 | 5.44 | 0.14 |
| level_2_no_noise | otimização | 0.97 | 1.77 | 0.35 | 0.03 | 1.58 | 0.28 | 0.19 | 0.49 |
| level_3_aligned | bounding box | 0.30 | 200.14 | 35.84 | 1.72 | 8.66 | 82.15 | 0.14 | 0.10 |
| level_3_aligned | otimização | 0.63 | 52.05 | 0.03 | 0.08 | 99.08 | 7.07 | 0.03 | 7.10 |
| level_3_aligned_no_noise | bounding box | 0.34 | 201.20 | 35.73 | 1.71 | 1.39 | 76.01 | 2.24 | 0.06 |
| level_3_aligned_no_noise | otimização | 0.64 | 51.21 | 0.26 | 0.02 | 101.27 | 2.11 | 0.20 | 2.46 |
| level_3_heights | bounding box | 0.28 | 196.06 | 35.75 | 1.78 | 8.38 | 94.06 | 25.43 | 0.09 |
| level_3_heights | otimização | 0.94 | 3.19 | 0.27 | 0.01 | 6.81 | 5.16 | 0.37 | 6.64 |
| level_3_heights_no_noise | bounding box | 0.32 | 197.75 | 35.70 | 1.70 | 80.99 | 6.40 | 27.27 | 0.07 |
| level_3_heights_no_noise | otimização | 0.98 | 1.04 | 0.34 | 0.03 | 0.62 | 2.06 | 0.26 | 3.74 |
| level_3_rotated | bounding box | 0.19 | 224.17 | 35.38 | 18.32 | 162.66 | 62.49 | 0.17 | 0.09 |
| level_3_rotated | otimização | 0.95 | 3.40 | 0.32 | 0.31 | 1.98 | 6.01 | 0.02 | 10.52 |
| level_3_rotated_no_noise | bounding box | 0.21 | 225.28 | 35.87 | 18.43 | 41.40 | 173.23 | 2.33 | 0.06 |
| level_3_rotated_no_noise | otimização | 0.98 | 0.81 | 0.22 | 0.05 | 0.74 | 1.69 | 0.17 | 5.44 |
| level_3_stacked | bounding box | 0.22 | 133.79 | 55.56 | 11.32 | 41.43 | 23.17 | 74.20 | 0.09 |
| level_3_stacked | otimização | 0.91 | 3.06 | 0.43 | 0.04 | 4.17 | 10.38 | 0.12 | 14.16 |
| level_3_stacked_no_noise | bounding box | 0.26 | 132.85 | 55.50 | 11.31 | 30.83 | 16.25 | 72.56 | 0.07 |
| level_3_stacked_no_noise | otimização | 0.98 | 0.72 | 0.13 | 0.01 | 1.20 | 1.63 | 0.14 | 5.18 |
| level_3_three | bounding box | 0.08 | 340.66 | 2.39 | 2.65 | 159.07 | 36.11 | 30.20 | 0.11 |
| level_3_three | otimização | 0.81 | 10.36 | 1.58 | 0.42 | 13.71 | 16.52 | 0.20 | 33.71 |
| level_3_three_no_noise | bounding box | 0.09 | 343.34 | 1.95 | 2.65 | 24.29 | 154.12 | 28.41 | 0.09 |
| level_3_three_no_noise | otimização | 0.96 | 2.34 | 0.05 | 0.22 | 0.84 | 2.29 | 0.11 | 15.18 |
| level_3_widths | bounding box | 0.27 | 185.49 | 35.68 | 1.75 | 137.24 | 24.70 | 0.14 | 0.09 |
| level_3_widths | otimização | 0.92 | 3.47 | 0.23 | 0.21 | 5.00 | 9.15 | 0.07 | 5.40 |
| level_3_widths_no_noise | bounding box | 0.30 | 186.35 | 35.74 | 1.70 | 130.90 | 16.19 | 2.29 | 0.07 |
| level_3_widths_no_noise | otimização | 0.98 | 1.21 | 0.28 | 0.02 | 1.31 | 1.82 | 0.16 | 6.36 |
| level_4 | bounding box | 0.81 | 8.42 | 4.78 | 0.15 | 15.60 | 11.92 | 0.47 | 0.15 |
| level_4 | otimização | 0.92 | 5.71 | 0.39 | 0.10 | 4.06 | 6.31 | 0.20 | 1.47 |
| level_4_mixed | bounding box | 0.66 | 7.85 | 3.68 | 0.11 | 28.58 | 29.50 | 1.97 | 0.21 |
| level_4_mixed | otimização | 0.83 | 4.94 | 0.64 | 0.31 | 11.44 | 15.42 | 0.93 | 6.72 |
| level_4_mixed_no_noise | bounding box | 0.93 | 3.14 | 5.36 | 0.01 | 1.84 | 1.64 | 4.55 | 0.17 |
| level_4_mixed_no_noise | otimização | 0.98 | 0.63 | 0.12 | 0.03 | 0.99 | 1.08 | 0.23 | 1.81 |
| level_4_no_noise | bounding box | 0.95 | 2.78 | 4.95 | 0.01 | 2.02 | 1.56 | 4.75 | 0.12 |
| level_4_no_noise | otimização | 0.98 | 0.80 | 0.22 | 0.02 | 0.57 | 1.53 | 0.08 | 2.58 |
