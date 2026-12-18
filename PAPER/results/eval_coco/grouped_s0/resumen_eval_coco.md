# Evaluacion unificada con pycocotools — grouped_s0

- 288 imagenes de prueba (226 con orientacion EXIF distinta de 1); 9 corridas; 1000 remuestreos bootstrap de imagenes (semilla 0).
- Diferencia pycocotools − Ultralytics en AP50-95 por estadio (h0–m3): media -0.0014, maxima absoluta 0.0038.
- Verificacion bootstrap vs pycocotools (debe ser ~0): max 2.2e-16.

## Media ± DE por modelo (semillas), pycocotools

| model   | mAP_core      | mAP50_core    | AP_h0         | AP_m1         | AP_m2         | AP_m3         | m1_rp         | enf_AP50      | enf_rp        |
|:--------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| yolov8n | 0.826 ± 0.019 | 0.851 ± 0.022 | 0.799 ± 0.034 | 0.709 ± 0.042 | 0.873 ± 0.005 | 0.922 ± 0.022 | 0.510 ± 0.157 | 0.900 ± 0.004 | 0.897 ± 0.008 |
| yolo11n | 0.804 ± 0.036 | 0.832 ± 0.030 | 0.766 ± 0.012 | 0.680 ± 0.074 | 0.857 ± 0.041 | 0.913 ± 0.028 | 0.312 ± 0.276 | 0.911 ± 0.010 | 0.898 ± 0.008 |
| yolo26n | 0.790 ± 0.029 | 0.811 ± 0.030 | 0.728 ± 0.085 | 0.655 ± 0.066 | 0.863 ± 0.044 | 0.912 ± 0.008 | 0.312 ± 0.272 | 0.883 ± 0.033 | 0.868 ± 0.023 |

## IC 95 % bootstrap (promedio de semillas por remuestreo)

| modelo   | metrica   |   n_semillas |   estimacion |   ic95_inf |   ic95_sup |
|:---------|:----------|-------------:|-------------:|-----------:|-----------:|
| yolov8n  | core      |            3 |       0.8256 |     0.7871 |     0.8688 |
| yolov8n  | AP_h0     |            3 |       0.7986 |     0.7242 |     0.8663 |
| yolov8n  | AP_m1     |            3 |       0.7088 |     0.6175 |     0.8070 |
| yolov8n  | AP_m2     |            3 |       0.8734 |     0.8233 |     0.9263 |
| yolov8n  | AP_m3     |            3 |       0.9216 |     0.8791 |     0.9584 |
| yolov8n  | m1_rp     |            3 |       0.5104 |     0.1732 |     0.7644 |
| yolov8n  | enf       |            3 |       0.8999 |     0.8684 |     0.9304 |
| yolo11n  | core      |            3 |       0.8040 |     0.7650 |     0.8477 |
| yolo11n  | AP_h0     |            3 |       0.7658 |     0.6856 |     0.8401 |
| yolo11n  | AP_m1     |            3 |       0.6803 |     0.5898 |     0.7832 |
| yolo11n  | AP_m2     |            3 |       0.8569 |     0.7975 |     0.9145 |
| yolo11n  | AP_m3     |            3 |       0.9130 |     0.8749 |     0.9483 |
| yolo11n  | m1_rp     |            3 |       0.3125 |     0.1714 |     0.6463 |
| yolo11n  | enf       |            3 |       0.9109 |     0.8812 |     0.9382 |
| yolo26n  | core      |            3 |       0.7896 |     0.7544 |     0.8317 |
| yolo26n  | AP_h0     |            3 |       0.7280 |     0.6510 |     0.8056 |
| yolo26n  | AP_m1     |            3 |       0.6554 |     0.5756 |     0.7472 |
| yolo26n  | AP_m2     |            3 |       0.8634 |     0.8044 |     0.9165 |
| yolo26n  | AP_m3     |            3 |       0.9116 |     0.8660 |     0.9505 |
| yolo26n  | m1_rp     |            3 |       0.3125 |     0.1641 |     0.4431 |
| yolo26n  | enf       |            3 |       0.8833 |     0.8531 |     0.9143 |

## Diferencias pareadas entre modelos (mismos remuestreos)

| comparacion       | metrica   |   diferencia_media |   ic95_inf |   ic95_sup |   p_bootstrap |
|:------------------|:----------|-------------------:|-----------:|-----------:|--------------:|
| yolov8n - yolo11n | core      |             0.0214 |     0.0017 |     0.0421 |        0.0460 |
| yolov8n - yolo11n | AP_m1     |             0.0267 |    -0.0187 |     0.0748 |        0.2720 |
| yolov8n - yolo11n | m1_rp     |             0.1205 |    -0.1275 |     0.3081 |        0.2300 |
| yolov8n - yolo11n | enf       |            -0.0101 |    -0.0257 |     0.0063 |        0.2080 |
| yolov8n - yolo26n | core      |             0.0355 |     0.0120 |     0.0568 |        0.0020 |
| yolov8n - yolo26n | AP_m1     |             0.0529 |    -0.0035 |     0.1057 |        0.0600 |
| yolov8n - yolo26n | m1_rp     |             0.2018 |    -0.0820 |     0.3984 |        0.1220 |
| yolov8n - yolo26n | enf       |             0.0163 |    -0.0056 |     0.0372 |        0.1320 |
| yolo11n - yolo26n | core      |             0.0141 |    -0.0107 |     0.0366 |        0.2500 |
| yolo11n - yolo26n | AP_m1     |             0.0262 |    -0.0248 |     0.0820 |        0.3580 |
| yolo11n - yolo26n | m1_rp     |             0.0813 |    -0.0762 |     0.2838 |        0.3860 |
| yolo11n - yolo26n | enf       |             0.0264 |     0.0069 |     0.0458 |        0.0060 |

## pycocotools vs Ultralytics por corrida y estadio

| run                            | clase   |   ultralytics |   pycocotools |   diferencia |
|:-------------------------------|:--------|--------------:|--------------:|-------------:|
| E1_yolo11n_640px_grouped_s0_s0 | h0      |        0.7601 |        0.7576 |      -0.0025 |
| E1_yolo11n_640px_grouped_s0_s0 | m1      |        0.7562 |        0.7548 |      -0.0014 |
| E1_yolo11n_640px_grouped_s0_s0 | m2      |        0.8997 |        0.8974 |      -0.0023 |
| E1_yolo11n_640px_grouped_s0_s0 | m3      |        0.9356 |        0.9348 |      -0.0008 |
| E1_yolo11n_640px_grouped_s0_s0 | m4      |        0.2050 |        0.2079 |       0.0029 |
| E1_yolo11n_640px_grouped_s0_s1 | h0      |        0.7622 |        0.7601 |      -0.0021 |
| E1_yolo11n_640px_grouped_s0_s1 | m1      |        0.6058 |        0.6062 |       0.0004 |
| E1_yolo11n_640px_grouped_s0_s1 | m2      |        0.8174 |        0.8160 |      -0.0014 |
| E1_yolo11n_640px_grouped_s0_s1 | m3      |        0.8792 |        0.8809 |       0.0018 |
| E1_yolo11n_640px_grouped_s0_s1 | m4      |        0.0017 |        0.0018 |       0.0000 |
| E1_yolo11n_640px_grouped_s0_s2 | h0      |        0.7823 |        0.7797 |      -0.0025 |
| E1_yolo11n_640px_grouped_s0_s2 | m1      |        0.6806 |        0.6800 |      -0.0006 |
| E1_yolo11n_640px_grouped_s0_s2 | m2      |        0.8591 |        0.8573 |      -0.0018 |
| E1_yolo11n_640px_grouped_s0_s2 | m3      |        0.9257 |        0.9232 |      -0.0025 |
| E1_yolo11n_640px_grouped_s0_s2 | m4      |        0.0868 |        0.0880 |       0.0013 |
| E1_yolo26n_640px_grouped_s0_s0 | h0      |        0.7649 |        0.7623 |      -0.0026 |
| E1_yolo26n_640px_grouped_s0_s0 | m1      |        0.6873 |        0.6867 |      -0.0005 |
| E1_yolo26n_640px_grouped_s0_s0 | m2      |        0.8688 |        0.8681 |      -0.0006 |
| E1_yolo26n_640px_grouped_s0_s0 | m3      |        0.9204 |        0.9210 |       0.0006 |
| E1_yolo26n_640px_grouped_s0_s0 | m4      |        0.0020 |        0.0020 |       0.0000 |
| E1_yolo26n_640px_grouped_s0_s1 | h0      |        0.7928 |        0.7904 |      -0.0024 |
| E1_yolo26n_640px_grouped_s0_s1 | m1      |        0.7016 |        0.6996 |      -0.0019 |
| E1_yolo26n_640px_grouped_s0_s1 | m2      |        0.8176 |        0.8170 |      -0.0006 |
| E1_yolo26n_640px_grouped_s0_s1 | m3      |        0.9078 |        0.9063 |      -0.0015 |
| E1_yolo26n_640px_grouped_s0_s1 | m4      |        0.0000 |        0.0000 |       0.0000 |
| E1_yolo26n_640px_grouped_s0_s2 | h0      |        0.6313 |        0.6314 |       0.0000 |
| E1_yolo26n_640px_grouped_s0_s2 | m1      |        0.5810 |        0.5799 |      -0.0011 |
| E1_yolo26n_640px_grouped_s0_s2 | m2      |        0.9073 |        0.9052 |      -0.0021 |
| E1_yolo26n_640px_grouped_s0_s2 | m3      |        0.9075 |        0.9074 |      -0.0001 |
| E1_yolo26n_640px_grouped_s0_s2 | m4      |        0.0134 |        0.0135 |       0.0001 |
| E1_yolov8n_640px_grouped_s0_s0 | h0      |        0.7740 |        0.7718 |      -0.0022 |
| E1_yolov8n_640px_grouped_s0_s0 | m1      |        0.7094 |        0.7067 |      -0.0028 |
| E1_yolov8n_640px_grouped_s0_s0 | m2      |        0.8691 |        0.8674 |      -0.0018 |
| E1_yolov8n_640px_grouped_s0_s0 | m3      |        0.9446 |        0.9463 |       0.0017 |
| E1_yolov8n_640px_grouped_s0_s0 | m4      |        0.0209 |        0.0211 |       0.0001 |
| E1_yolov8n_640px_grouped_s0_s1 | h0      |        0.8401 |        0.8372 |      -0.0029 |
| E1_yolov8n_640px_grouped_s0_s1 | m1      |        0.7532 |        0.7517 |      -0.0015 |
| E1_yolov8n_640px_grouped_s0_s1 | m2      |        0.8815 |        0.8778 |      -0.0038 |
| E1_yolov8n_640px_grouped_s0_s1 | m3      |        0.9162 |        0.9160 |      -0.0002 |
| E1_yolov8n_640px_grouped_s0_s1 | m4      |        0.0421 |        0.0423 |       0.0003 |
| E1_yolov8n_640px_grouped_s0_s2 | h0      |        0.7895 |        0.7867 |      -0.0029 |
| E1_yolov8n_640px_grouped_s0_s2 | m1      |        0.6696 |        0.6679 |      -0.0017 |
| E1_yolov8n_640px_grouped_s0_s2 | m2      |        0.8789 |        0.8751 |      -0.0038 |
| E1_yolov8n_640px_grouped_s0_s2 | m3      |        0.9017 |        0.9023 |       0.0006 |
| E1_yolov8n_640px_grouped_s0_s2 | m4      |        0.0391 |        0.0391 |       0.0001 |
