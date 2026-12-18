#!/bin/bash
# ===== ARTICULO IEEE Access - NCNN FP32 / FP16 / INT8 en la Raspberry Pi (sin PyTorch) =====
# Uso, dentro de la carpeta edge_quant_kit copiada a la Pi:
#   bash run_quant_pi.sh              (3 modelos x 3 semillas: unas 2-3 h en la Pi 4B)
#   bash run_quant_pi.sh --seeds 0    (solo semilla 0: unos 45-60 min)
# Se puede interrumpir y volver a lanzar: continua donde se quedo.
set -e
cd "$(dirname "$0")"
MODEL=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null)
case "$MODEL" in
  *"Pi 3"*) LABEL=RPi3B ;;
  *"Pi 4"*) LABEL=RPi4B ;;
  *"Pi 5"*) LABEL=RPi5 ;;
  *) LABEL=RPi ;;
esac
if [ -f "$HOME/ncnn-venv/bin/activate" ]; then
  source "$HOME/ncnn-venv/bin/activate"
else
  sudo apt-get install -y python3-numpy python3-opencv python3-pil python3-venv
  python3 -m venv --system-site-packages "$HOME/ncnn-venv"
  source "$HOME/ncnn-venv/bin/activate"
fi
python -c "import ncnn" 2>/dev/null || pip install ncnn
IMG=data/test/images
[ -d "$IMG" ] || IMG="$HOME/edge_kit/data/grouped_s0/test/images"
[ -d "$IMG" ] || { echo "No encuentro las imagenes de prueba (ni data/test/images ni ~/edge_kit/data/grouped_s0/test/images)"; exit 1; }
echo "Imagenes de prueba: $IMG ($(ls "$IMG" | wc -l) archivos; deben ser 288)"
mkdir -p results/$LABEL
{ echo "Equipo: $MODEL"; echo "RAM: $(free -h | awk '/Mem/{print $2}')"; echo "SO: $(uname -srm)";
  python -c "import ncnn, numpy, cv2; print('ncnn', ncnn.__version__, '| numpy', numpy.__version__, '| opencv', cv2.__version__)";
  echo "Temperatura inicial: $(vcgencmd measure_temp) | $(vcgencmd get_throttled)"; } | tee results/$LABEL/equipo_${LABEL}.txt
python scripts/c2_quant_bench.py --label $LABEL --images "$IMG" --threads 4 --out results "$@" 2>&1 | tee -a results/$LABEL/log_${LABEL}.txt
echo "Temperatura final: $(vcgencmd measure_temp) | $(vcgencmd get_throttled)" | tee -a results/$LABEL/equipo_${LABEL}.txt
echo "Listo. Copia la carpeta results/$LABEL a la laptop en PAPER\\results\\edge_quant\\$LABEL"
