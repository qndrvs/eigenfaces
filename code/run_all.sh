#!/usr/bin/env bash
# Ejecuta las pruebas y todos los scripts.
# Uso (desde code/):  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results

python - <<'PY' > results/entorno.txt
import os, platform, sys
import numpy
print("Python", sys.version.split()[0])
print("NumPy", numpy.__version__)
print("CPU logicas", os.cpu_count())
PY

echo ""
echo "Ejecutando pruebas..."
python -m pytest -v 2>&1 | tee results/log_pytest.txt

echo ""
echo "Ejecutando 'experiments.show_faces.py'..."
python -m experiments.show_faces

echo ""
echo "Ejecutando 'experiments.run_single_split.py'..."
python -m experiments.run_single_split --seed 0 2>&1 | tee results/log_single_split.txt

echo ""
echo "Ejecutando 'experiments.run_repeated.py'..."
python -m experiments.run_repeated --n-train 5 --repeats 20 --seed 0 2>&1 | tee results/log_repeated_n5.txt

echo ""
echo "Ejecutando 'experiments.run_sweep.py'..."
python -m experiments.run_sweep --repeats 20 --seed 0 2>&1 | tee results/log_sweep.txt

echo ""
echo "Ejecutando 'experiments.run_cosine.py'..."
python -m experiments.run_cosine --n-train 5 --repeats 20 --seed 0 2>&1 | tee results/log_cosine.txt

echo ""
echo ""
echo ""
echo "===== EJECUCIÓN TOTAL EXITOSA ====="
echo "Listo, resultados guardados en: code/results/"