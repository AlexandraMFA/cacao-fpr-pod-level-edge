# Evaluacion unificada con pycocotools — random_s0

- 288 imagenes de prueba (202 con orientacion EXIF distinta de 1); 9 corridas; 1000 remuestreos bootstrap de imagenes (semilla 0).
- Diferencia pycocotools − Ultralytics en AP50-95 por estadio (h0–m3): media -0.0026, maxima absoluta 0.0045.
- Verificacion bootstrap vs pycocotools (debe ser ~0): max 4.4e-16.

## Media ± DE por modelo (semillas), pycocotools

| model   | mAP_core      | mAP50_core    | AP_h0         | AP_m1         | AP_m2         | AP_m3         | m1_rp         | enf_AP50      | enf_rp        |
|:--------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| yolov8n | 0.914 ± 0.011 | 0.934 ± 0.006 | 0.894 ± 0.005 | 0.892 ± 0.030 | 0.935 ± 0.015 | 0.936 ± 0.010 | 0.948 ± 0.009 | 0.961 ± 0.004 | 0.977 ± 0.006 |
| yolo11n | 0.922 ± 0.013 | 0.937 ± 0.010 | 0.907 ± 0.020 | 0.908 ± 0.010 | 0.938 ± 0.002 | 0.932 ± 0.023 | 0.922 ± 0.047 | 0.967 ± 0.010 | 0.972 ± 0.003 |
| yolo26n | 0.917 ± 0.012 | 0.927 ± 0.016 | 0.894 ± 0.019 | 0.877 ± 0.034 | 0.951 ± 0.008 | 0.945 ± 0.021 | 0.901 ± 0.050 | 0.958 ± 0.010 | 0.974 ± 0.012 |

## IC 95 % bootstrap (promedio de semillas por remuestreo)

| modelo   | metrica   |   n_semillas |   estimacion |   ic95_inf |   ic95_sup |
|:---------|:----------|-------------:|-------------:|-----------:|-----------:|
| yolov8n  | core      |            3 |       0.9145 |     0.8888 |     0.9425 |
| yolov8n  | AP_h0     |            3 |       0.8942 |     0.8588 |     0.9326 |
| yolov8n  | AP_m1     |            3 |       0.8923 |     0.8308 |     0.9513 |
| yolov8n  | AP_m2     |            3 |       0.9355 |     0.8921 |     0.9717 |
| yolov8n  | AP_m3     |            3 |       0.9358 |     0.9034 |     0.9659 |
| yolov8n  | m1_rp     |            3 |       0.9479 |     0.7850 |     0.9901 |
| yolov8n  | enf       |            3 |       0.9613 |     0.9394 |     0.9795 |
| yolo11n  | core      |            3 |       0.9215 |     0.8978 |     0.9471 |
| yolo11n  | AP_h0     |            3 |       0.9072 |     0.8720 |     0.9391 |
| yolo11n  | AP_m1     |            3 |       0.9084 |     0.8573 |     0.9576 |
| yolo11n  | AP_m2     |            3 |       0.9382 |     0.8940 |     0.9742 |
| yolo11n  | AP_m3     |            3 |       0.9323 |     0.9014 |     0.9607 |
| yolo11n  | m1_rp     |            3 |       0.9219 |     0.8242 |     0.9765 |
| yolo11n  | enf       |            3 |       0.9668 |     0.9491 |     0.9811 |
| yolo26n  | core      |            3 |       0.9169 |     0.8918 |     0.9458 |
| yolo26n  | AP_h0     |            3 |       0.8943 |     0.8515 |     0.9330 |
| yolo26n  | AP_m1     |            3 |       0.8772 |     0.8197 |     0.9383 |
| yolo26n  | AP_m2     |            3 |       0.9506 |     0.9095 |     0.9838 |
| yolo26n  | AP_m3     |            3 |       0.9455 |     0.9164 |     0.9722 |
| yolo26n  | m1_rp     |            3 |       0.9010 |     0.7123 |     0.9661 |
| yolo26n  | enf       |            3 |       0.9577 |     0.9380 |     0.9774 |

## Diferencias pareadas entre modelos (mismos remuestreos)

| comparacion       | metrica   |   diferencia_media |   ic95_inf |   ic95_sup |   p_bootstrap |
|:------------------|:----------|-------------------:|-----------:|-----------:|--------------:|
| yolov8n - yolo11n | core      |            -0.0057 |    -0.0194 |     0.0078 |        0.4120 |
| yolov8n - yolo11n | AP_m1     |            -0.0147 |    -0.0386 |     0.0077 |        0.2020 |
| yolov8n - yolo11n | m1_rp     |             0.0152 |    -0.0677 |     0.0741 |        0.5000 |
| yolov8n - yolo11n | enf       |            -0.0045 |    -0.0158 |     0.0054 |        0.4180 |
| yolov8n - yolo26n | core      |            -0.0027 |    -0.0167 |     0.0101 |        0.6860 |
| yolov8n - yolo26n | AP_m1     |             0.0129 |    -0.0123 |     0.0388 |        0.2980 |
| yolov8n - yolo26n | m1_rp     |             0.0368 |    -0.0371 |     0.1073 |        0.2320 |
| yolov8n - yolo26n | enf       |             0.0025 |    -0.0067 |     0.0119 |        0.5820 |
| yolo11n - yolo26n | core      |             0.0030 |    -0.0108 |     0.0173 |        0.6760 |
| yolo11n - yolo26n | AP_m1     |             0.0276 |     0.0021 |     0.0570 |        0.0380 |
| yolo11n - yolo26n | m1_rp     |             0.0217 |    -0.0380 |     0.1074 |        0.6080 |
| yolo11n - yolo26n | enf       |             0.0070 |    -0.0025 |     0.0181 |        0.1800 |

## pycocotools vs Ultralytics por corrida y estadio

| run                           | clase   |   ultralytics |   pycocotools |   diferencia |
|:------------------------------|:--------|--------------:|--------------:|-------------:|
| E1_yolo11n_640px_random_s0_s0 | h0      |        0.8884 |        0.8846 |      -0.0038 |
| E1_yolo11n_640px_random_s0_s0 | m1      |        0.8973 |        0.8964 |      -0.0009 |
| E1_yolo11n_640px_random_s0_s0 | m2      |        0.9436 |        0.9392 |      -0.0044 |
| E1_yolo11n_640px_random_s0_s0 | m3      |        0.9099 |        0.9059 |      -0.0041 |
| E1_yolo11n_640px_random_s0_s0 | m4      |        0.4307 |        0.4326 |       0.0019 |
| E1_yolo11n_640px_random_s0_s1 | h0      |        0.9225 |        0.9210 |      -0.0015 |
| E1_yolo11n_640px_random_s0_s1 | m1      |        0.9160 |        0.9151 |      -0.0009 |
| E1_yolo11n_640px_random_s0_s1 | m2      |        0.9376 |        0.9355 |      -0.0022 |
| E1_yolo11n_640px_random_s0_s1 | m3      |        0.9464 |        0.9460 |      -0.0004 |
| E1_yolo11n_640px_random_s0_s1 | m4      |        0.2639 |        0.2756 |       0.0117 |
| E1_yolo11n_640px_random_s0_s2 | h0      |        0.9203 |        0.9161 |      -0.0042 |
| E1_yolo11n_640px_random_s0_s2 | m1      |        0.9142 |        0.9137 |      -0.0006 |
| E1_yolo11n_640px_random_s0_s2 | m2      |        0.9416 |        0.9400 |      -0.0017 |
| E1_yolo11n_640px_random_s0_s2 | m3      |        0.9449 |        0.9451 |       0.0002 |
| E1_yolo11n_640px_random_s0_s2 | m4      |        0.4286 |        0.4333 |       0.0047 |
| E1_yolo26n_640px_random_s0_s0 | h0      |        0.9165 |        0.9163 |      -0.0002 |
| E1_yolo26n_640px_random_s0_s0 | m1      |        0.9162 |        0.9151 |      -0.0011 |
| E1_yolo26n_640px_random_s0_s0 | m2      |        0.9598 |        0.9575 |      -0.0023 |
| E1_yolo26n_640px_random_s0_s0 | m3      |        0.9388 |        0.9357 |      -0.0031 |
| E1_yolo26n_640px_random_s0_s0 | m4      |        0.3010 |        0.3123 |       0.0114 |
| E1_yolo26n_640px_random_s0_s1 | h0      |        0.8894 |        0.8855 |      -0.0039 |
| E1_yolo26n_640px_random_s0_s1 | m1      |        0.8723 |        0.8687 |      -0.0036 |
| E1_yolo26n_640px_random_s0_s1 | m2      |        0.9568 |        0.9523 |      -0.0045 |
| E1_yolo26n_640px_random_s0_s1 | m3      |        0.9358 |        0.9315 |      -0.0043 |
| E1_yolo26n_640px_random_s0_s1 | m4      |        0.3230 |        0.3287 |       0.0057 |
| E1_yolo26n_640px_random_s0_s2 | h0      |        0.8850 |        0.8812 |      -0.0038 |
| E1_yolo26n_640px_random_s0_s2 | m1      |        0.8514 |        0.8479 |      -0.0035 |
| E1_yolo26n_640px_random_s0_s2 | m2      |        0.9466 |        0.9422 |      -0.0044 |
| E1_yolo26n_640px_random_s0_s2 | m3      |        0.9698 |        0.9692 |      -0.0006 |
| E1_yolo26n_640px_random_s0_s2 | m4      |        0.4414 |        0.4442 |       0.0028 |
| E1_yolov8n_640px_random_s0_s0 | h0      |        0.9018 |        0.9000 |      -0.0018 |
| E1_yolov8n_640px_random_s0_s0 | m1      |        0.9144 |        0.9119 |      -0.0024 |
| E1_yolov8n_640px_random_s0_s0 | m2      |        0.9222 |        0.9195 |      -0.0027 |
| E1_yolov8n_640px_random_s0_s0 | m3      |        0.9361 |        0.9343 |      -0.0018 |
| E1_yolov8n_640px_random_s0_s0 | m4      |        0.2217 |        0.2274 |       0.0057 |
| E1_yolov8n_640px_random_s0_s1 | h0      |        0.8969 |        0.8930 |      -0.0039 |
| E1_yolov8n_640px_random_s0_s1 | m1      |        0.9113 |        0.9073 |      -0.0040 |
| E1_yolov8n_640px_random_s0_s1 | m2      |        0.9517 |        0.9493 |      -0.0025 |
| E1_yolov8n_640px_random_s0_s1 | m3      |        0.9492 |        0.9470 |      -0.0022 |
| E1_yolov8n_640px_random_s0_s1 | m4      |        0.3381 |        0.3446 |       0.0065 |
| E1_yolov8n_640px_random_s0_s2 | h0      |        0.8920 |        0.8897 |      -0.0023 |
| E1_yolov8n_640px_random_s0_s2 | m1      |        0.8610 |        0.8577 |      -0.0034 |
| E1_yolov8n_640px_random_s0_s2 | m2      |        0.9397 |        0.9377 |      -0.0020 |
| E1_yolov8n_640px_random_s0_s2 | m3      |        0.9300 |        0.9263 |      -0.0037 |
| E1_yolov8n_640px_random_s0_s2 | m4      |        0.3434 |        0.3463 |       0.0029 |
