# Bootstrap jerarquico (semillas + imagenes de prueba)

- 10000 replicas; semillas por modelo -> por_mazorca: yolov8n 3, yolo11n 3, yolo26n 3; aleatoria: yolov8n 3, yolo11n 3, yolo26n 3.
- En cada replica: un remuestreo de imagenes comun a los modelos de la misma particion y remuestreo con reemplazo de las semillas de cada modelo (independiente entre modelos).
- Metricas: core = mAP50-95 (h0-m3); AP_x = AP50-95 del estadio; m1_rp = recall de m1 con precision >= 0.80; enf = AP50 enferma (m1-m3) vs sana.
- Limitacion: con 3 semillas solo hay 10 combinaciones distintas de semillas.

## IC 95 % jerarquico por modelo

| particion   | modelo   | metrica   |   n_semillas |   estimacion |   ic95_inf |   ic95_sup |
|:------------|:---------|:----------|-------------:|-------------:|-----------:|-----------:|
| por_mazorca | yolov8n  | core      |            3 |       0.8256 |     0.7815 |     0.8718 |
| por_mazorca | yolov8n  | AP_h0     |            3 |       0.7986 |     0.7175 |     0.8727 |
| por_mazorca | yolov8n  | AP_m1     |            3 |       0.7088 |     0.6029 |     0.8153 |
| por_mazorca | yolov8n  | AP_m2     |            3 |       0.8734 |     0.8192 |     0.9296 |
| por_mazorca | yolov8n  | AP_m3     |            3 |       0.9216 |     0.8690 |     0.9613 |
| por_mazorca | yolov8n  | m1_rp     |            3 |       0.5104 |     0.1384 |     0.7851 |
| por_mazorca | yolov8n  | enf       |            3 |       0.8999 |     0.8657 |     0.9326 |
| por_mazorca | yolo11n  | core      |            3 |       0.8040 |     0.7540 |     0.8586 |
| por_mazorca | yolo11n  | AP_h0     |            3 |       0.7658 |     0.6849 |     0.8423 |
| por_mazorca | yolo11n  | AP_m1     |            3 |       0.6803 |     0.5630 |     0.8002 |
| por_mazorca | yolo11n  | AP_m2     |            3 |       0.8569 |     0.7795 |     0.9245 |
| por_mazorca | yolo11n  | AP_m3     |            3 |       0.9130 |     0.8594 |     0.9548 |
| por_mazorca | yolo11n  | m1_rp     |            3 |       0.3125 |     0.0833 |     0.7273 |
| por_mazorca | yolo11n  | enf       |            3 |       0.9109 |     0.8785 |     0.9399 |
| por_mazorca | yolo26n  | core      |            3 |       0.7896 |     0.7444 |     0.8399 |
| por_mazorca | yolo26n  | AP_h0     |            3 |       0.7280 |     0.6119 |     0.8339 |
| por_mazorca | yolo26n  | AP_m1     |            3 |       0.6554 |     0.5472 |     0.7650 |
| por_mazorca | yolo26n  | AP_m2     |            3 |       0.8634 |     0.7881 |     0.9276 |
| por_mazorca | yolo26n  | AP_m3     |            3 |       0.9116 |     0.8624 |     0.9535 |
| por_mazorca | yolo26n  | m1_rp     |            3 |       0.3125 |     0.0000 |     0.5926 |
| por_mazorca | yolo26n  | enf       |            3 |       0.8833 |     0.8365 |     0.9226 |
| aleatoria   | yolov8n  | core      |            3 |       0.9145 |     0.8853 |     0.9438 |
| aleatoria   | yolov8n  | AP_h0     |            3 |       0.8942 |     0.8546 |     0.9329 |
| aleatoria   | yolov8n  | AP_m1     |            3 |       0.8923 |     0.8210 |     0.9545 |
| aleatoria   | yolov8n  | AP_m2     |            3 |       0.9355 |     0.8851 |     0.9734 |
| aleatoria   | yolov8n  | AP_m3     |            3 |       0.9358 |     0.9001 |     0.9679 |
| aleatoria   | yolov8n  | m1_rp     |            3 |       0.9479 |     0.7636 |     0.9937 |
| aleatoria   | yolov8n  | enf       |            3 |       0.9613 |     0.9391 |     0.9807 |
| aleatoria   | yolo11n  | core      |            3 |       0.9215 |     0.8927 |     0.9487 |
| aleatoria   | yolo11n  | AP_h0     |            3 |       0.9072 |     0.8646 |     0.9438 |
| aleatoria   | yolo11n  | AP_m1     |            3 |       0.9084 |     0.8531 |     0.9588 |
| aleatoria   | yolo11n  | AP_m2     |            3 |       0.9382 |     0.8911 |     0.9751 |
| aleatoria   | yolo11n  | AP_m3     |            3 |       0.9323 |     0.8863 |     0.9647 |
| aleatoria   | yolo11n  | m1_rp     |            3 |       0.9219 |     0.8030 |     0.9844 |
| aleatoria   | yolo11n  | enf       |            3 |       0.9668 |     0.9441 |     0.9826 |
| aleatoria   | yolo26n  | core      |            3 |       0.9169 |     0.8878 |     0.9470 |
| aleatoria   | yolo26n  | AP_h0     |            3 |       0.8943 |     0.8463 |     0.9365 |
| aleatoria   | yolo26n  | AP_m1     |            3 |       0.8772 |     0.8026 |     0.9425 |
| aleatoria   | yolo26n  | AP_m2     |            3 |       0.9506 |     0.9051 |     0.9848 |
| aleatoria   | yolo26n  | AP_m3     |            3 |       0.9455 |     0.9088 |     0.9765 |
| aleatoria   | yolo26n  | m1_rp     |            3 |       0.9010 |     0.7323 |     0.9744 |
| aleatoria   | yolo26n  | enf       |            3 |       0.9577 |     0.9341 |     0.9790 |

## Diferencias entre modelos (misma particion)

| particion   | comparacion       | metrica   |   diferencia |   ic95_inf |   ic95_sup |   p_bootstrap |
|:------------|:------------------|:----------|-------------:|-----------:|-----------:|--------------:|
| por_mazorca | yolov8n - yolo11n | core      |       0.0216 |    -0.0203 |     0.0677 |        0.3324 |
| por_mazorca | yolov8n - yolo11n | AP_m1     |       0.0284 |    -0.0655 |     0.1240 |        0.5630 |
| por_mazorca | yolov8n - yolo11n | m1_rp     |       0.1979 |    -0.2260 |     0.4463 |        0.4582 |
| por_mazorca | yolov8n - yolo11n | enf       |      -0.0110 |    -0.0323 |     0.0124 |        0.3574 |
| por_mazorca | yolov8n - yolo26n | core      |       0.0360 |    -0.0054 |     0.0772 |        0.0916 |
| por_mazorca | yolov8n - yolo26n | AP_m1     |       0.0533 |    -0.0402 |     0.1526 |        0.2766 |
| por_mazorca | yolov8n - yolo26n | m1_rp     |       0.1979 |    -0.1765 |     0.5681 |        0.2812 |
| por_mazorca | yolov8n - yolo26n | enf       |       0.0166 |    -0.0183 |     0.0601 |        0.3866 |
| por_mazorca | yolo11n - yolo26n | core      |       0.0144 |    -0.0382 |     0.0637 |        0.5648 |
| por_mazorca | yolo11n - yolo26n | AP_m1     |       0.0249 |    -0.0787 |     0.1351 |        0.6444 |
| por_mazorca | yolo11n - yolo26n | m1_rp     |       0.0000 |    -0.2794 |     0.4734 |        0.7066 |
| por_mazorca | yolo11n - yolo26n | enf       |       0.0276 |    -0.0070 |     0.0705 |        0.1386 |
| aleatoria   | yolov8n - yolo11n | core      |      -0.0071 |    -0.0284 |     0.0173 |        0.6002 |
| aleatoria   | yolov8n - yolo11n | AP_m1     |      -0.0161 |    -0.0614 |     0.0244 |        0.4764 |
| aleatoria   | yolov8n - yolo11n | m1_rp     |       0.0260 |    -0.0988 |     0.0984 |        0.6396 |
| aleatoria   | yolov8n - yolo11n | enf       |      -0.0055 |    -0.0202 |     0.0121 |        0.5390 |
| aleatoria   | yolov8n - yolo26n | core      |      -0.0024 |    -0.0260 |     0.0195 |        0.8026 |
| aleatoria   | yolov8n - yolo26n | AP_m1     |       0.0151 |    -0.0419 |     0.0647 |        0.5744 |
| aleatoria   | yolov8n - yolo26n | m1_rp     |       0.0469 |    -0.0710 |     0.1538 |        0.3658 |
| aleatoria   | yolov8n - yolo26n | enf       |       0.0036 |    -0.0132 |     0.0176 |        0.7106 |
| aleatoria   | yolo11n - yolo26n | core      |       0.0046 |    -0.0209 |     0.0259 |        0.7870 |
| aleatoria   | yolo11n - yolo26n | AP_m1     |       0.0312 |    -0.0160 |     0.0770 |        0.2112 |
| aleatoria   | yolo11n - yolo26n | m1_rp     |       0.0208 |    -0.0751 |     0.1436 |        0.7206 |
| aleatoria   | yolo11n - yolo26n | enf       |       0.0091 |    -0.0104 |     0.0254 |        0.4014 |

## Brecha por fuga de datos: aleatoria - por mazorca

| modelo   | metrica   |   por_mazorca |   aleatoria |   brecha |   brecha_pct |   ic95_inf |   ic95_sup |   p_bootstrap |
|:---------|:----------|--------------:|------------:|---------:|-------------:|-----------:|-----------:|--------------:|
| yolov8n  | core      |        0.8256 |      0.9145 |   0.0889 |      10.7677 |     0.0341 |     0.1436 |        0.0014 |
| yolov8n  | AP_h0     |        0.7986 |      0.8942 |   0.0957 |      11.9790 |     0.0125 |     0.1866 |        0.0218 |
| yolov8n  | AP_m1     |        0.7088 |      0.8923 |   0.1835 |      25.8972 |     0.0566 |     0.3093 |        0.0038 |
| yolov8n  | AP_m2     |        0.8734 |      0.9355 |   0.0621 |       7.1080 |    -0.0119 |     0.1281 |        0.0994 |
| yolov8n  | AP_m3     |        0.9216 |      0.9358 |   0.0143 |       1.5508 |    -0.0394 |     0.0767 |        0.6176 |
| yolov8n  | m1_rp     |        0.5104 |      0.9479 |   0.4375 |      85.7143 |     0.1056 |     0.8050 |        0.0110 |
| yolov8n  | enf       |        0.8999 |      0.9613 |   0.0615 |       6.8316 |     0.0219 |     0.1011 |        0.0026 |
| yolo11n  | core      |        0.8040 |      0.9215 |   0.1175 |      14.6197 |     0.0553 |     0.1737 |        0.0000 |
| yolo11n  | AP_h0     |        0.7658 |      0.9072 |   0.1414 |      18.4691 |     0.0548 |     0.2325 |        0.0010 |
| yolo11n  | AP_m1     |        0.6803 |      0.9084 |   0.2281 |      33.5224 |     0.0979 |     0.3571 |        0.0006 |
| yolo11n  | AP_m2     |        0.8569 |      0.9382 |   0.0813 |       9.4908 |    -0.0009 |     0.1677 |        0.0522 |
| yolo11n  | AP_m3     |        0.9130 |      0.9323 |   0.0193 |       2.1191 |    -0.0420 |     0.0824 |        0.5454 |
| yolo11n  | m1_rp     |        0.3125 |      0.9219 |   0.6094 |     195.0000 |     0.1809 |     0.8483 |        0.0010 |
| yolo11n  | enf       |        0.9109 |      0.9668 |   0.0559 |       6.1385 |     0.0193 |     0.0930 |        0.0024 |
| yolo26n  | core      |        0.7896 |      0.9169 |   0.1273 |      16.1211 |     0.0689 |     0.1831 |        0.0000 |
| yolo26n  | AP_h0     |        0.7280 |      0.8943 |   0.1663 |      22.8452 |     0.0521 |     0.2921 |        0.0018 |
| yolo26n  | AP_m1     |        0.6554 |      0.8772 |   0.2218 |      33.8389 |     0.0947 |     0.3528 |        0.0006 |
| yolo26n  | AP_m2     |        0.8634 |      0.9506 |   0.0872 |      10.0978 |     0.0067 |     0.1710 |        0.0322 |
| yolo26n  | AP_m3     |        0.9116 |      0.9455 |   0.0339 |       3.7171 |    -0.0209 |     0.0928 |        0.2288 |
| yolo26n  | m1_rp     |        0.3125 |      0.9010 |   0.5885 |     188.3333 |     0.2523 |     0.8817 |        0.0068 |
| yolo26n  | enf       |        0.8833 |      0.9577 |   0.0744 |       8.4242 |     0.0295 |     0.1271 |        0.0010 |
