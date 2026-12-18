# Experimento A — Efecto de la fuga de datos (partición aleatoria vs. por mazorca)

- Partición aleatoria: 266 de 913 mazorcas quedan repartidas en más de un subconjunto; 187 de 288 imágenes de prueba (64.9 %) tienen otra foto de la misma mazorca en entrenamiento.

## Tabla 1. Prueba con partición por mazorca vs. aleatoria

| modelo   | mAP_por_mazorca   | m1_por_mazorca   |   n_por_mazorca | mAP_aleatoria   | m1_aleatoria   |   n_aleatoria |   brecha_mAP |   brecha_mAP_pct |   brecha_m1 |   brecha_m1_pct |   p_welch_mAP |
|:---------|:------------------|:-----------------|----------------:|:----------------|:---------------|--------------:|-------------:|-----------------:|------------:|----------------:|--------------:|
| yolov8n  | 0.827 ± 0.019     | 0.711 ± 0.042    |               3 | 0.917 ± 0.011   | 0.896 ± 0.030  |             3 |        0.09  |             10.9 |       0.185 |            26   |        0.0048 |
| yolo11n  | 0.805 ± 0.036     | 0.681 ± 0.075    |               3 | 0.924 ± 0.012   | 0.909 ± 0.010  |             3 |        0.118 |             14.7 |       0.228 |            33.5 |        0.0214 |
| yolo26n  | 0.791 ± 0.029     | 0.657 ± 0.066    |               3 | 0.920 ± 0.011   | 0.880 ± 0.033  |             3 |        0.129 |             16.3 |       0.223 |            34   |        0.0095 |

## Tabla 1b. Brecha por estadio (AP50-95, media de semillas)

| modelo   |   h0_mazorca |   h0_aleatoria |   h0_brecha_pct |   m1_mazorca |   m1_aleatoria |   m1_brecha_pct |   m2_mazorca |   m2_aleatoria |   m2_brecha_pct |   m3_mazorca |   m3_aleatoria |   m3_brecha_pct |
|:---------|-------------:|---------------:|----------------:|-------------:|---------------:|----------------:|-------------:|---------------:|----------------:|-------------:|---------------:|----------------:|
| yolov8n  |        0.801 |          0.897 |            11.9 |        0.711 |          0.896 |            26   |        0.877 |          0.938 |             7   |        0.921 |          0.938 |             1.9 |
| yolo11n  |        0.768 |          0.91  |            18.5 |        0.681 |          0.909 |            33.5 |        0.859 |          0.941 |             9.6 |        0.913 |          0.934 |             2.2 |
| yolo26n  |        0.73  |          0.897 |            22.9 |        0.657 |          0.88  |            34   |        0.865 |          0.954 |            10.4 |        0.912 |          0.948 |             4   |

## ADEVA de dos factores — mAP50-95 (h0-m3)

| fuente             |   gl |      SC |        CM |         F | p        |
|:-------------------|-----:|--------:|----------:|----------:|:---------|
| Modelo             |    2 | 0.00087 |   0.00043 |   0.88545 | 0.4378   |
| Particion          |    1 | 0.05689 |   0.05689 | 116.131   | < 0.0001 |
| Modelo x Particion |    2 | 0.00124 |   0.00062 |   1.26193 | 0.3181   |
| Error              |   12 | 0.00588 |   0.00049 | nan       |          |
| Total              |   17 | 0.06487 | nan       | nan       |          |

## ADEVA de dos factores — AP50-95 m1

| fuente             |   gl |      SC |        CM |         F | p        |
|:-------------------|-----:|--------:|----------:|----------:|:---------|
| Modelo             |    2 | 0.004   |   0.002   |   0.86663 | 0.4451   |
| Particion          |    1 | 0.20254 |   0.20254 |  87.8302  | < 0.0001 |
| Modelo x Particion |    2 | 0.0017  |   0.00085 |   0.36845 | 0.6994   |
| Error              |   12 | 0.02767 |   0.00231 | nan       |          |
| Total              |   17 | 0.23591 | nan       | nan       |          |

## Tabla 2. Modelos de partición aleatoria: prueba completa, fugada y limpia

| model   | sub      | mAP           | m1            |   n |
|:--------|:---------|:--------------|:--------------|----:|
| yolo11n | completa | 0.924 ± 0.012 | 0.909 ± 0.010 |   3 |
| yolo11n | fugada   | 0.954 ± 0.015 | 0.970 ± 0.012 |   3 |
| yolo11n | limpia   | 0.851 ± 0.016 | 0.789 ± 0.034 |   3 |
| yolo26n | completa | 0.920 ± 0.011 | 0.880 ± 0.033 |   3 |
| yolo26n | fugada   | 0.964 ± 0.002 | 0.969 ± 0.006 |   3 |
| yolo26n | limpia   | 0.829 ± 0.020 | 0.701 ± 0.044 |   3 |
| yolov8n | completa | 0.917 ± 0.011 | 0.896 ± 0.030 |   3 |
| yolov8n | fugada   | 0.955 ± 0.012 | 0.964 ± 0.022 |   3 |
| yolov8n | limpia   | 0.842 ± 0.016 | 0.777 ± 0.036 |   3 |

- Diferencia fugada − limpia (mAP, pareada por modelo y semilla): media 0.117, n = 9, t pareada p = 0.0000

## Validación vs. prueba (mAP50-95 h0-m3)

| model   | particion   |   val |   test |   val_menos_test |
|:--------|:------------|------:|-------:|-----------------:|
| yolo11n | aleatoria   | 0.897 |  0.924 |           -0.026 |
| yolo11n | por_mazorca | 0.81  |  0.805 |            0.004 |
| yolo26n | aleatoria   | 0.9   |  0.92  |           -0.02  |
| yolo26n | por_mazorca | 0.79  |  0.791 |           -0.001 |
| yolov8n | aleatoria   | 0.884 |  0.917 |           -0.033 |
| yolov8n | por_mazorca | 0.814 |  0.827 |           -0.013 |
