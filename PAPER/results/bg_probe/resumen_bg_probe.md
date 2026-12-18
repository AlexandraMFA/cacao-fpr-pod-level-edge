# Prueba de atajo por fondo

## B. Detectores E1 (sin reentrenar) con el fondo o la mazorca tapados

### Original vs sin fondo (AP50-95, pycocotools)

| modelo   |   semilla | condicion   |   mAP_core |   AP_h0 |   AP_m1 |   AP_m2 |   AP_m3 |
|:---------|----------:|:------------|-----------:|--------:|--------:|--------:|--------:|
| yolov8n  |         0 | original    |      0.766 |   0.699 |   0.677 |   0.755 |   0.933 |
| yolov8n  |         0 | sin_fondo   |      0.794 |   0.757 |   0.568 |   0.934 |   0.917 |
| yolov8n  |         1 | original    |      0.765 |   0.715 |   0.664 |   0.758 |   0.922 |
| yolov8n  |         1 | sin_fondo   |      0.788 |   0.710 |   0.710 |   0.825 |   0.906 |
| yolov8n  |         2 | original    |      0.711 |   0.708 |   0.495 |   0.782 |   0.860 |
| yolov8n  |         2 | sin_fondo   |      0.756 |   0.804 |   0.538 |   0.843 |   0.839 |
| yolo11n  |         0 | original    |      0.743 |   0.659 |   0.690 |   0.710 |   0.915 |
| yolo11n  |         0 | sin_fondo   |      0.768 |   0.723 |   0.621 |   0.860 |   0.870 |
| yolo11n  |         1 | original    |      0.685 |   0.651 |   0.521 |   0.722 |   0.848 |
| yolo11n  |         1 | sin_fondo   |      0.681 |   0.708 |   0.494 |   0.712 |   0.809 |
| yolo11n  |         2 | original    |      0.720 |   0.683 |   0.568 |   0.745 |   0.884 |
| yolo11n  |         2 | sin_fondo   |      0.774 |   0.768 |   0.622 |   0.803 |   0.901 |
| yolo26n  |         0 | original    |      0.707 |   0.661 |   0.459 |   0.785 |   0.922 |
| yolo26n  |         0 | sin_fondo   |      0.751 |   0.798 |   0.549 |   0.784 |   0.872 |
| yolo26n  |         1 | original    |      0.711 |   0.749 |   0.446 |   0.739 |   0.910 |
| yolo26n  |         1 | sin_fondo   |      0.740 |   0.742 |   0.628 |   0.733 |   0.855 |
| yolo26n  |         2 | original    |      0.691 |   0.459 |   0.584 |   0.835 |   0.887 |
| yolo26n  |         2 | sin_fondo   |      0.730 |   0.539 |   0.684 |   0.840 |   0.856 |

### Diferencia sin fondo - original (bootstrap jerarquico)

| modelo   | metrica   |   original |   sin_fondo |   diferencia |   ic95_inf |   ic95_sup |   p_bootstrap |
|:---------|:----------|-----------:|------------:|-------------:|-----------:|-----------:|--------------:|
| yolov8n  | core      |      0.747 |       0.779 |        0.032 |     -0.008 |      0.069 |         0.101 |
| yolov8n  | AP_m1     |      0.612 |       0.605 |       -0.007 |     -0.139 |      0.119 |         0.987 |
| yolo11n  | core      |      0.716 |       0.741 |        0.025 |     -0.020 |      0.073 |         0.275 |
| yolo11n  | AP_m1     |      0.593 |       0.579 |       -0.014 |     -0.122 |      0.106 |         0.872 |
| yolo26n  | core      |      0.703 |       0.740 |        0.037 |     -0.002 |      0.080 |         0.061 |
| yolo26n  | AP_m1     |      0.496 |       0.621 |        0.124 |      0.006 |      0.245 |         0.037 |

### Sin mazorca: detecciones que sobreviven (conf >= 0.25)

| modelo   |   semilla | condicion   |   det_conf025_por_imagen |   imagenes_con_deteccion |   clase_top_coincide_con_etiqueta |   n_imagenes_con_deteccion |
|:---------|----------:|:------------|-------------------------:|-------------------------:|----------------------------------:|---------------------------:|
| yolov8n  |         0 | original    |                    1.431 |                    1.000 |                             0.816 |                        288 |
| yolov8n  |         0 | sin_mazorca |                    0.399 |                    0.274 |                             0.354 |                         79 |
| yolov8n  |         1 | original    |                    1.403 |                    1.000 |                             0.812 |                        288 |
| yolov8n  |         1 | sin_mazorca |                    0.250 |                    0.191 |                             0.400 |                         55 |
| yolov8n  |         2 | original    |                    1.312 |                    1.000 |                             0.792 |                        288 |
| yolov8n  |         2 | sin_mazorca |                    0.292 |                    0.201 |                             0.345 |                         58 |
| yolo11n  |         0 | original    |                    1.319 |                    0.993 |                             0.794 |                        286 |
| yolo11n  |         0 | sin_mazorca |                    0.361 |                    0.264 |                             0.329 |                         76 |
| yolo11n  |         1 | original    |                    1.448 |                    0.997 |                             0.787 |                        287 |
| yolo11n  |         1 | sin_mazorca |                    0.493 |                    0.326 |                             0.372 |                         94 |
| yolo11n  |         2 | original    |                    1.222 |                    1.000 |                             0.750 |                        288 |
| yolo11n  |         2 | sin_mazorca |                    0.285 |                    0.222 |                             0.312 |                         64 |
| yolo26n  |         0 | original    |                    1.229 |                    1.000 |                             0.743 |                        288 |
| yolo26n  |         0 | sin_mazorca |                    0.274 |                    0.222 |                             0.328 |                         64 |
| yolo26n  |         1 | original    |                    1.333 |                    1.000 |                             0.760 |                        288 |
| yolo26n  |         1 | sin_mazorca |                    0.340 |                    0.243 |                             0.329 |                         70 |
| yolo26n  |         2 | original    |                    1.253 |                    1.000 |                             0.757 |                        288 |
| yolo26n  |         2 | sin_mazorca |                    0.330 |                    0.229 |                             0.348 |                         66 |

## A. Clasificadores que solo ven el fondo (bg_only) o solo la mazorca (obj_only)

- Prueba: {'h0': 98, 'm1': 62, 'm2': 59, 'm3': 67, 'm4': 2}; clase mayoritaria = 0.340; azar balanceado = 0.200 (5 clases) / 0.250 (h0-m3).
- Area media de la imagen cubierta por cajas: 0.23 (mediana 0.22).

| prueba    |   semilla |   n_test |   exactitud |   exactitud_balanceada |   f1_macro |   bacc_ic95_inf |   bacc_ic95_sup |   bacc_h0_m3 |   bacc_h0_m3_ic95_inf |   bacc_h0_m3_ic95_sup |   f1_macro_h0_m3 |
|:----------|----------:|---------:|------------:|-----------------------:|-----------:|----------------:|----------------:|-------------:|----------------------:|----------------------:|-----------------:|
| bg_only   |         0 |      288 |       0.469 |                  0.363 |      0.357 |           0.321 |           0.481 |        0.454 |                 0.399 |                 0.510 |            0.448 |
| bg_only   |         1 |      288 |       0.528 |                  0.394 |      0.386 |           0.356 |           0.517 |        0.492 |                 0.438 |                 0.547 |            0.485 |
| bg_only   |         2 |      288 |       0.542 |                  0.423 |      0.420 |           0.379 |           0.557 |        0.528 |                 0.470 |                 0.589 |            0.527 |
| obj_only  |         0 |      288 |       0.795 |                  0.629 |      0.633 |           0.590 |           0.809 |        0.786 |                 0.740 |                 0.829 |            0.795 |
| obj_only  |         1 |      288 |       0.819 |                  0.657 |      0.657 |           0.622 |           0.844 |        0.822 |                 0.777 |                 0.864 |            0.824 |
| obj_only  |         2 |      288 |       0.812 |                  0.652 |      0.652 |           0.616 |           0.838 |        0.815 |                 0.770 |                 0.860 |            0.818 |
| geom_only |         0 |      288 |       0.417 |                  0.284 |      0.238 |           0.251 |           0.375 |        0.355 |                 0.314 |                 0.397 |            0.299 |
| geom_only |         1 |      288 |       0.420 |                  0.303 |      0.285 |           0.264 |           0.400 |        0.378 |                 0.330 |                 0.427 |            0.357 |
| geom_only |         2 |      288 |       0.413 |                  0.300 |      0.263 |           0.263 |           0.402 |        0.375 |                 0.329 |                 0.422 |            0.330 |

### Media y DE por prueba

          exactitud        exactitud_balanceada        bacc_h0_m3        f1_macro_h0_m3       
               mean    std                 mean    std       mean    std           mean    std
prueba                                                                                        
bg_only       0.513  0.039                0.393  0.030      0.491  0.037          0.487  0.039
geom_only     0.417  0.003                0.295  0.010      0.369  0.013          0.329  0.029
obj_only      0.809  0.013                0.646  0.015      0.808  0.019          0.812  0.015

### Matriz de confusion bg_only (3 semillas juntas; filas = real)

predicha   h0  m1  m2  m3
real                     
h0        201  62  16  15
m1         35  96  23  32
m2         50  19  59  49
m3         44  26  44  87
m4          0   0   0   6

### Matriz de confusion obj_only (3 semillas juntas; filas = real)

predicha   h0   m1   m2   m3
real                        
h0        247   39    5    3
m1         60  125    1    0
m2         12    1  136   28
m3          2    0    8  191
m4          0    0    0    6

### Matriz de confusion geom_only (3 semillas juntas; filas = real)

predicha   h0  m1  m2  m3
real                     
h0        216  43   1  34
m1         82  55   0  49
m2         76   3   6  92
m3         89  25   4  83
m4          0   2   0   4
