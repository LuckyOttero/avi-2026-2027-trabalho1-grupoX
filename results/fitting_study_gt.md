## Ajuste das caixas: erros médios por nível (poses verdadeiras)

| Nível | Método | Cenas | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) |
|---|---|---|---|---|---|---|---|---|---|
| Nível 1 | bounding box | 2 | 0.91 | 3.96 | 5.79 | 0.04 | 5.02 | 4.98 | 3.66 |
| Nível 1 | otimização | 2 | 1.00 | 0.09 | 0.15 | 0.01 | 0.26 | 0.18 | 0.13 |
| Nível 2 | bounding box | 2 | 0.90 | 3.94 | 5.60 | 0.04 | 5.31 | 5.45 | 3.46 |
| Nível 2 | otimização | 2 | 1.00 | 0.12 | 0.10 | 0.02 | 0.29 | 0.21 | 0.16 |
| Nível 3 | bounding box | 12 | 0.22 | 217.70 | 33.36 | 6.25 | 76.24 | 65.83 | 26.12 |
| Nível 3 | otimização | 12 | 0.94 | 8.96 | 0.15 | 0.01 | 17.64 | 0.25 | 0.16 |
| Nível 4 | bounding box | 4 | 0.90 | 3.74 | 5.00 | 0.08 | 4.78 | 5.27 | 3.27 |
| Nível 4 | otimização | 4 | 0.99 | 0.28 | 0.13 | 0.02 | 0.46 | 0.45 | 0.15 |

## Ajuste das caixas: por cena (poses verdadeiras)

| Cena | Método | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) | Tempo (s) |
|---|---|---|---|---|---|---|---|---|---|
| level_1 | bounding box | 0.87 | 4.58 | 4.90 | 0.08 | 10.05 | 9.96 | 0.65 | 0.07 |
| level_1 | otimização | 1.00 | 0.11 | 0.16 | 0.02 | 0.49 | 0.35 | 0.13 | 0.09 |
| level_1_no_noise | bounding box | 0.96 | 3.33 | 6.67 | 0.00 | 0.00 | 0.00 | 6.67 | 0.06 |
| level_1_no_noise | otimização | 1.00 | 0.07 | 0.13 | 0.00 | 0.03 | 0.01 | 0.12 | 0.06 |
| level_2 | bounding box | 0.85 | 4.72 | 4.87 | 0.07 | 10.62 | 10.90 | 0.60 | 0.16 |
| level_2 | otimização | 0.99 | 0.20 | 0.10 | 0.03 | 0.57 | 0.40 | 0.23 | 0.76 |
| level_2_no_noise | bounding box | 0.95 | 3.16 | 6.33 | 0.00 | 0.00 | 0.00 | 6.33 | 0.16 |
| level_2_no_noise | otimização | 1.00 | 0.05 | 0.09 | 0.00 | 0.01 | 0.01 | 0.09 | 0.50 |
| level_3_aligned | bounding box | 0.31 | 201.40 | 35.67 | 1.76 | 6.01 | 79.79 | 0.22 | 0.07 |
| level_3_aligned | otimização | 0.63 | 54.17 | 0.10 | 0.03 | 108.16 | 0.53 | 0.07 | 6.30 |
| level_3_aligned_no_noise | bounding box | 0.34 | 201.35 | 36.19 | 1.69 | 0.00 | 75.00 | 2.84 | 0.06 |
| level_3_aligned_no_noise | otimização | 0.66 | 49.10 | 0.11 | 0.00 | 98.21 | 0.00 | 0.10 | 2.95 |
| level_3_heights | bounding box | 0.29 | 198.09 | 35.82 | 1.70 | 85.04 | 10.27 | 25.76 | 0.08 |
| level_3_heights | otimização | 0.99 | 0.50 | 0.22 | 0.03 | 0.16 | 0.23 | 0.39 | 16.26 |
| level_3_heights_no_noise | bounding box | 0.00 | 233.70 | 33.44 | 1.69 | 80.00 | 175.00 | 75.00 | 0.03 |
| level_3_heights_no_noise | otimização | 1.00 | 0.09 | 0.17 | 0.00 | 0.02 | 0.01 | 0.16 | 3.32 |
| level_3_rotated | bounding box | 0.20 | 225.06 | 35.75 | 18.39 | 160.35 | 59.45 | 0.29 | 0.07 |
| level_3_rotated | otimização | 0.99 | 0.19 | 0.10 | 0.02 | 0.35 | 0.70 | 0.11 | 8.85 |
| level_3_rotated_no_noise | bounding box | 0.21 | 225.63 | 36.31 | 18.41 | 40.16 | 172.44 | 2.95 | 0.06 |
| level_3_rotated_no_noise | otimização | 1.00 | 0.05 | 0.09 | 0.01 | 0.02 | 0.01 | 0.08 | 4.33 |
| level_3_stacked | bounding box | 0.24 | 133.42 | 55.28 | 11.34 | 34.83 | 20.20 | 74.14 | 0.08 |
| level_3_stacked | otimização | 0.99 | 0.08 | 0.13 | 0.02 | 0.37 | 0.34 | 0.15 | 12.65 |
| level_3_stacked_no_noise | bounding box | 0.26 | 133.16 | 56.29 | 11.31 | 30.09 | 15.02 | 71.62 | 0.06 |
| level_3_stacked_no_noise | otimização | 1.00 | 0.05 | 0.10 | 0.00 | 0.02 | 0.01 | 0.10 | 5.30 |
| level_3_three | bounding box | 0.09 | 343.73 | 1.88 | 2.67 | 153.24 | 30.54 | 29.69 | 0.08 |
| level_3_three | otimização | 0.99 | 0.72 | 0.11 | 0.02 | 0.56 | 0.81 | 0.17 | 34.47 |
| level_3_three_no_noise | bounding box | 0.09 | 343.63 | 2.00 | 2.65 | 150.04 | 26.67 | 28.21 | 0.10 |
| level_3_three_no_noise | otimização | 0.99 | 0.41 | 0.18 | 0.02 | 0.37 | 0.01 | 0.17 | 10.45 |
| level_3_widths | bounding box | 0.28 | 186.69 | 35.67 | 1.69 | 45.15 | 110.54 | 0.10 | 0.07 |
| level_3_widths | otimização | 0.97 | 1.77 | 0.21 | 0.02 | 2.77 | 0.29 | 0.14 | 17.57 |
| level_3_widths_no_noise | bounding box | 0.31 | 186.53 | 35.98 | 1.69 | 130.00 | 15.00 | 2.63 | 0.08 |
| level_3_widths_no_noise | otimização | 0.99 | 0.45 | 0.25 | 0.00 | 0.74 | 0.01 | 0.24 | 6.14 |
| level_4 | bounding box | 0.88 | 5.02 | 4.85 | 0.12 | 6.46 | 9.24 | 0.56 | 0.14 |
| level_4 | otimização | 0.99 | 0.49 | 0.09 | 0.03 | 0.63 | 1.01 | 0.09 | 1.24 |
| level_4_mixed | bounding box | 0.81 | 4.11 | 3.80 | 0.21 | 11.97 | 11.69 | 1.46 | 0.16 |
| level_4_mixed | otimização | 0.99 | 0.25 | 0.21 | 0.06 | 0.86 | 0.46 | 0.31 | 7.50 |
| level_4_mixed_no_noise | bounding box | 0.95 | 2.83 | 5.36 | 0.00 | 0.00 | 0.13 | 5.07 | 0.17 |
| level_4_mixed_no_noise | otimização | 1.00 | 0.04 | 0.06 | 0.00 | 0.02 | 0.01 | 0.05 | 1.88 |
| level_4_no_noise | bounding box | 0.96 | 3.01 | 5.98 | 0.00 | 0.68 | 0.00 | 5.99 | 0.12 |
| level_4_no_noise | otimização | 1.00 | 0.34 | 0.15 | 0.00 | 0.34 | 0.32 | 0.15 | 1.64 |
