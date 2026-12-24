# Manual de usuario

Guía para instalar, ejecutar y leer los resultados del sistema de reconocimiento facial
con Eigenfaces. Para el detalle interno (módulos, decisiones técnicas, pruebas), véase
`docs/implementation.md`.

## 1. Qué hace el sistema

Dada la base AT&T Database of Faces (40 personas, 10 imágenes de cada una), el sistema
determina las eigenfaces con una parte de las imágenes, reconoce las demás buscando el
vecino más cercano en un espacio de pocas dimensiones y mide la tasa de reconocimiento
(TR). Los experimentos comparan Eigenfaces con el 1-NN en píxeles, repiten las divisiones
al azar con semillas fijas y estudian el efecto de la cantidad de imágenes de
entrenamiento.

## 2. Instalación

Requisitos: Python 3.12 o superior.

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
```

## 3. Preparar los datos

La base no está en el repositorio. Descárgala de AT&T Laboratories Cambridge y déjala así:

```
code/data/att_faces/
├── s1/     1.pgm ... 10.pgm
├── s2/     1.pgm ... 10.pgm
├── ... 
└── s40/
```

Si la guardas en otra ruta, pásala con `--data <carpeta>` a cualquier script.

## 4. Comprobar que todo funciona

```bash
cd code
source .venv/bin/activate
python -m pytest -q
```

Debe terminar con `44 passed`. Si ves algunas pruebas como `skipped`, falta la base de
datos o alguna biblioteca opcional (Pillow, scikit-learn); el resto de las pruebas sigue
siendo válido.

## 5. Ejecutar

**Todos los experimentos a la vez.** (pruebas, figuras y experimentos; es lo que reproduce
los resultados del informe):

```bash
cd code
source .venv/bin/activate
bash run_all.sh
```

**Un experimento por separado.** (siempre desde `code/`):

| Fin                                                        | Comando                                  |
|------------------------------------------------------------|------------------------------------------|
| ver el rostro promedio, las eigenfaces y reconstrucciones  | `python -m experiments.show_faces`       |
| una sola división 5/5 y su curva TR(k)                     | `python -m experiments.run_single_split` |
| 20 divisiones: $media \pm desviación$ y diferencia pareada | `python -m experiments.run_repeated`     |
| efecto del tamaño del entrenamiento (2 a 8 por persona)    | `python -m experiments.run_sweep`        |
| la distancia coseno frente a la euclídea                   | `python -m experiments.run_cosine`       |

**Extra.**
- Todos los comandos aceptan `--seed` (por defecto `0`), representa la semilla de
identidad de la ejecución.
- Todos los comandos aceptan `--data` (por defecto `data/att_faces`), representa la
carpeta en la cual se buscarán y tratarán las imágenes.
- Todos los comandos menos `run_sweep` aceptan `--n-train` (por defecto `5`), representa
la cantidad de imágenes de entrenamiento por persona.
- `run_cosine`, `run_repeated` y `run_sweep` aceptan `--repeats` (por defecto `20`),
representa la cantidad de repeticiones por ejecución.
- `run_sweep` acepta `--n-train-list` (por defecto `[2, 3, 4, 5, 6, 7, 8]`), representa los
números de imágenes de entrenamiento por persona para el barrido de ejecuciones.
- `run_sweep` acepta `--tau` (por defecto `0.95`), representa el umbral a superar en cada
ejecución.
- Todos los comandos aceptan `--help` para ver todas las opciones.
- No abren ventanas; por tanto, funcionan sin entorno gráfico.

## 6. Leer los resultados

Los scripts escriben en `code/results/` y no abren ventanas.

### En la consola

`run_repeated` imprime tres bloques:
- **Probabilidades según método usado:** la TR del azar, del 1-NN en píxeles y de
Eigenfaces para cada $\tau$, con el $k$ elegido ($media \pm desviación$ sobre las
divisiones).
- **Diferencia pareada:** $media \pm desviación$ de la diferencia entre métodos, calculada
división a división. Entre paréntesis se tiene lo siguiente: divisiones que gana el
primer método, empates y divisiones que gana el segundo.
- **Tiempos medidos:** ajuste del modelo y tiempo medio por imagen. Son órdenes de
magnitud y dependen del equipo.

`run_cosine` imprime el mismo tipo de bloques para la distancia coseno frente a la
euclidiana.

### Archivos generados

- **Una división:** `single_split_curve.csv` y `.png` (TR y varianza explicada para cada $k$).
- **20 divisiones:** `repeated_curve_n5.csv` y `.png` (curva con su variación),
  `repeated_summary_n5.csv` (resumen) y `repeated_gap_n5.csv` (diferencia pareada).
- **Tamaño del entrenamiento:** `sweep_train_size.csv` y `.png` (una fila por tamaño).
- **Distancia coseno:** `cosine_curve_n5.csv` y `.png`, y `cosine_summary_n5.csv`.
- **Figuras ilustrativas:** `mean_and_samples.png`, `eigenfaces.png` y
  `reconstructions.png` (usan imágenes de la base AT&T).
- **Registro de la última corrida:** `log_*.txt` y `entorno.txt` (versiones y equipo).

### Cómo leer los números

- **$Media \pm desviación$:** la desviación indica cuánto varía el resultado entre
divisiones. No es un intervalo de confianza, porque las divisiones comparten las mismas
imágenes.
- **Signo de la diferencia pareada:** en `run_repeated` es *píxeles − Eigenfaces*
(positiva si gana el 1-NN en píxeles); en `run_cosine`, *coseno − euclidiana* (positiva
si gana el coseno).

## 7. Usar el sistema desde Python

Desde `code/`:

```python
import numpy as np
from eigenfaces.data import load_dataset, stratified_split
from eigenfaces.model import Eigenfaces

X, labels, shape = load_dataset("data/att_faces")                    # cargar todas las imágenes
train, test = stratified_split(labels, 5, np.random.default_rng(0))  # 5 imágenes por persona para entrenar; semilla 0
model = Eigenfaces().fit(X[train], labels[train])
pred = model.predict(X[test], k = 100)                               # identidad de cada imagen de prueba
print((pred == labels[test]).mean())                                 # tasa de reconocimiento
```

## 8. Compilar el informe

Desde la raíz del repositorio:

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Las figuras de resultados se leen de `code/results/`, así que conviene ejecutar antes
`run_all.sh`.

## 9. Problemas frecuentes

- **No encuentra la base de datos** (`No existe la carpeta de datos...`): Descárgala en
`code/data/att_faces` o indica otra carpeta con `--data`.

- **Falta una imagen** (`Falta la imagen...`): Revisa que existan las carpetas
`s1, ..., s40`, cada una con `1.pgm, ..., 10.pgm`.

- **Archivo de imagen no válido** (`No es un PGM binario P5...`): Usa los PGM originales,
sin convertir.

- **`No module named 'eigenfaces'`**: Estás fuera de `code/`. Entra en esa carpeta y usa
`python -m experiments.<script>`.

- **`SyntaxError` en `run_sweep.py`**: Tu Python es anterior a 3.12. Debes actualizarlo.

- **`'k' debe estar entre 1 y r`**: Pediste más componentes de las que tiene el modelo.
Usa un $k$ entre 1 y el número de componentes.

- **`n_train inválido`**: `--n-train` debe estar entre 1 y 9.

- **Pruebas `skipped`**: Falta la base, Pillow o scikit-learn. Debes instalar con
`pip install -r ../requirements.txt` y descarga la base.

- **Los tiempos no coinciden con los del informe**: Es normal; pues, dependen del equipo
y de su estado. Compáralos solo como órdenes de magnitud.