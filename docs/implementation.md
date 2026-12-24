# Documentación de la implementación

Sistema de reconocimiento facial **Eigenfaces** (PCA mediante SVD) sobre la base AT&T
Database of Faces, escrito en Python con NumPy. Este documento describe
**cómo está construido**: estructura, flujo de datos, referencia de cada módulo,
decisiones técnicas, verificación y reproducibilidad. Los fundamentos matemáticos están
en el artículo (`paper/`); los resultados, en el `README.md` y en `code/results/`. Para
usar el sistema sin leer el detalle, véase `docs/user_manual.md`.

## 1. Puesta en marcha

**Requisitos.** Python 3.12 o superior. Dependencias fijadas en `requirements.txt`: NumPy
2.5.5 (sistema), Matplotlib 3.11.2 (solo figuras), pytest 9.2.0 (pruebas) y, solo para
pruebas, scikit-learn 1.9.1 y Pillow 13.0.0 (si no están instaladas, esas pruebas se
omiten).

```bash
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r ../requirements.txt
```

**Datos.** La base no se versiona: descárgala de AT&T Laboratories Cambridge y déjala en
`code/data/att_faces/`, con las carpetas `s1/ ... s40/`, cada una con `1.pgm ... 10.pgm`
(92 × 112 píxeles, 256
niveles de gris).

**Comprobar la instalación.** `python -m pytest -q` (desde `code/` y con el entorno
virtual activado) debe terminar con `44 passed` si la base y las bibliotecas opcionales
están instaladas.

## 2. Estructura del repositorio

```bash
code/
├── eigenfaces/             # sistema (solo NumPy)
│   ├── data.py             # lector PGM, carga y partición por persona
│   ├── model.py            # clase Eigenfaces
│   └── evaluation.py       # curva TR contra k, líneas base, tiempos, repeticiones y resumen
├── experiments/            # scripts que producen resultados y figuras en code/results/
├── tests/                  # pruebas automáticas (PyTest)
├── results/                # CSV, figuras y registros de la corrida completa
├── data/att_faces/         # base de datos
└── run_all.sh              # ejecuta todas las pruebas y experimentos (scripts)
docs/                       # documentación (manual de usuario, implementación y proceso de aprendizaje)
paper/                      # artículo (LaTeX, formato IEEE)
.gitignore                  # archivo para que git ignore ciertos elementos
pytest.ini                  # archivo para que PyTest realice todas las pruebas encontradas en el repo
README.md                   # descripción, uso y resultados
requirements.txt            # dependencias
```

## 3. Flujo de datos

```bash
1: archivos PGM: code/data/att_faces = path
   load_dataset(path)  =>  X (400 x 10304, float 64)  +  labels (0, ..., 39)  +  shape (112, 92)

2: stratified_split(labels, n_train, rng)  =>  índices: train / test

3: Eigenfaces.fit(X[train], labels[train])  =>  media -> centrado -> SVD económica -> r = N - 1 componentes

4: transform(X[test])  =>  coordenadas (n_test x r) -> accuracy_vs_k  -> curva TR(k), k = 1, ..., r

5: VE(k)  =>  choose_k_by_variance -> k_tau -> TR(tau)

6: Por cada división pareada: pixel_tr − tr_tau[tau] -> summarize (media, std, conteos)

7: distancia coseno: accuracy_vs_k_cosine(coordenadas) -> TR_cos(k)  =>  paired_gap(cos, euc) en cada k_tau
```

Una imagen es un arreglo `(112, 92)` (alto, ancho); por tanto, su vectorización concatena
las filas y mide 10304; `X` tiene una imagen por fila. Las eigenfaces se guardan como 
**filas** (`components_` es la representación de $V^{T}$).

## 4. Referencia de los módulos

### 4.1 `eigenfaces/data.py`

| Función                                                | Descripción                                                                                            |
|--------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| `read_pgm(path)`                                       | Lee un PGM binario (P5) de 8 bits y devuelve un arreglo `uint8` de forma `(alto, ancho)`.              |
| `load_dataset(root, n_people = 40, n_per_person = 10)` | Carga `root/s1/1.pgm ... root/s{n_people}/{n_per_person}.pgm`. Devuelve `(X, labels, shape)`: `X` en `float64` con forma `(n_people x n_per_person, alto x ancho)`, `labels` de 0 a `n_people − 1` y `shape = (alto, ancho)`. |
| `stratified_split(labels, n_train, rng)`               | Elige al azar `n_train` imágenes de cada persona para entrenar y deja el resto para prueba. Devuelve `(train_idx, test_idx)`, disjuntos y reproducibles con la semilla del generador `rng` (`numpy.random.Generator`). |

**Detalles.**
- `read_pgm`: El encabezado (`P5`, ancho, alto, `maxval`) se analiza campo por campo, con
saltos de espacios y comentarios `#`; los píxeles se toman por **posición** a partir del
final del encabezado (un píxel puede valer 10, 13, 32, 9 o 35, igual que un separador).
Lanza `ValueError` si el archivo no es P5, si `maxval` no corresponde a 8 bits, si el
encabezado está incompleto o si faltan datos de píxeles.
- `load_dataset` lanza `FileNotFoundError` si falta la carpeta o una imagen y
`ValueError` si una imagen tiene otro tamaño.
- `stratified_split` lanza `ValueError` si `labels` no es un vector o si `n_train` no
cumple `0 < n_train < imágenes de la persona`.

### 4.2 `eigenfaces/model.py`

**`Eigenfaces`** - con *$N$* imágenes de entrenamiento y *$mn$* píxeles, tras `fit` conserva *$r = min(N − 1, mn)$* componentes:

| Atributo                         | Contenido                                                                                               | Forma     |
|----------------------------------|---------------------------------------------------------------------------------------------------------|-----------|
| `mean_`                          | rostro promedio \bar{x}                                                                                 | `(mn,)`   |
| `singular_values_`               | $\sigma{1} \geq ... \geq \sigma{r}$                                                                     | `(r,)`    |
| `components_`                    | eigenfaces $v_{i}$ como filas ($= V^{T}$)                                                               | `(r, mn)` |
| `left_vectors_`                  | vectores singulares izquierdos $u_{i}$                                                                  | `(N, r)`  |
| `explained_variance_ratio_`      | $VE(k)$ para $k = 1, ..., r$. **Es acumulada**: en scikit-learn el atributo homónimo es por componente. | `(r,)`    |
| `train_coords_`                  | coordenadas de las imágenes de entrenamiento ($= \tilde{X}V$)                                           | `(N, r)`  |
| `n_components_`, `train_labels_` | $r$ y las etiquetas (o `None` si no se pasaron a `fit`)                                                 | --        |

| Método                     | Qué hace                                                                                                                           |
|----------------------------|------------------------------------------------------------------------------------------------------------------------------------|
| `fit(X, labels = None)`    | Calcula $\bar{x}$, centra y aplica la SVD económica (`numpy.linalg.svd(..., full_matrices = False)`). Devuelve `self`. `ValueError` si `X` no es una matriz, hay menos de 2 imágenes o todas son iguales. |
| `transform(X, k = None)`   | Coordenadas $y = V^{T}_{k} (x - \bar{x})$ de cada fila, forma `(n, k)`. `k=None` usa las $r$ componentes.                          |
| `reconstruct(X, k = None)` | $\bar{x} + P_{k} (x - \bar{x})$ con $P_{k} = V_{k} V^{T}_{k}$.                                                                     |
| `predict(X, k =  None)`    | Identidad del rostro de entrenamiento más cercano (1-NN euclídeo en el espacio de coordenadas). `RuntimeError` si el modelo se ajustó sin `labels`. |
| `eigenfaces(k = None)`     | Las primeras $k$ eigenfaces como filas `(k, mn)`.                                                                                  |

Usar cualquier método antes de `fit` lanza
`RuntimeError("Primero hay que realizar fit()")`, y un `k` fuera de `[1, r]` lanza
`ValueError`.

**`pairwise_sq_dists(A, B)`**: distancias euclídeas al cuadrado entre cada fila de `A` y
cada fila de `B`, con $\|\|a - b\|\|^{2} = \|\|a\|\|^{2} + \|\|b\|\|^2 - 2(a.b)$. Evita
construir un arreglo `(n_A, n_B, dimensión)` de unos $3.3 GB$ con
$200 \times 200 \times 10304$ valores de 8 bytes; los negativos mínimos por redondeo se
recortan a 0.

**Complejidad.** `fit`: $O(N^{2} \times mn)$ (SVD económica de una matriz $N \times mn$).
`transform` de $n$ imágenes: $O(n \times mn \times k)$. `predict`: la proyección más
$O(n \times N \times k)$ para las distancias.

**Uso como biblioteca:**
```python
import numpy as np
from eigenfaces.data import load_dataset, stratified_split
from eigenfaces.model import Eigenfaces

X, labels, shape = load_dataset("data/att_faces")
train, test = stratified_split(labels, 5, np.random.default_rng(0))
model = Eigenfaces().fit(X[train], labels[train])
pred = model.predict(X[test], k = 100)            # identidades predichas
print((pred == labels[test]).mean())              # tasa de reconocimiento con k = 100
face1 = model.eigenfaces(1)[0].reshape(shape)     # la primera eigenface, como imagen 112 x 92
```

### 4.3 `eigenfaces/evaluation.py`

| Función                                                                                | Descripción                                                            |
|----------------------------------------------------------------------------------------|------------------------------------------------------------------------|
| `accuracy_vs_k(train_coords, train_labels, test_coords, test_labels)`                  | TR para $k = 1, ..., r$ en **una sola pasada**: $d^{2}_{j}(k) = \sum_{i \leq k} (y_{i} - y_{ji})^{2}$, así que cada $k$ suma un término a las distancias ya acumuladas. Devuelve un arreglo de longitud $r$ (la posición $k − 1$ es la TR con $k$ eigenfaces). |
| `choose_k_by_variance(vector, tau)`                                                    | Menor $k$ con $VE(k) \geq \tau$; si ningún valor alcanza el umbral, devuelve `len(vector)`. Usa solo datos de entrenamiento. |
| `chance_accuracy(n_persons)`                                                           | TR de adivinar al azar, 1/n_persons.                                   |
| `pixel_nn_accuracy(X_train, labels_train, X_test, labels_test)`                        | Línea base: vecino más cercano directamente en píxeles.                |
| `evaluate_split(X, labels, n_train, seed, taus = DEFAULT_TAUS)`                        | Una división completa: partición con `default_rng(seed)`, ajuste **solo con el entrenamiento**, curva, $k$ y TR por $\tau$, línea base y tiempos. Devuelve un diccionario (ver abajo). `DEFAULT_TAUS = (0.90, 0.95, 0.99)`.               |
| `repeated_evaluation(X, labels, n_train, repeats, base_seed = 0, taus = DEFAULT_TAUS)` | Repite `evaluate_split` con semillas `base_seed, base_seed + 1, ...`.  |
| `accuracy_vs_k_cosine(train_coords, train_labels, test_coords, test_labels)`           | Igual que `accuracy_vs_k`, pero con similitud coseno: acumula el producto escalar y las normas de las primeras $k$ coordenadas y elige el vecino de mayor similitud. |
| `paired_gap(a, b)`                                                                     | Media y desviación estándar muestral de $a - b$ por división, y la tupla (gana `a`, empatan, gana `b`), con tolerancia $10^{-12}$. |
| `summarize(results)`                                                                   | Resume una lista de resultados: media y desviación estándar **muestral (ddof = 1)** de cada magnitud (con una sola repetición, la desviación es 0), más la diferencia pareada y su recuento. |

Claves del diccionario de `evaluate_split`: `n_train`, `seed`, `n_test`; `curve` (TR para
$k = 1, ..., r$) y `ve` ($VE(k)$); `chance`; `pixel_tr`; `k_tau` y `tr_tau` (`{tau: k}` y
`{tau: TR en ese k}`); `fit_time`; `predict_k` y `predict_time`; `pixel_time`.

Claves del diccionario de `summarize`: `curve_mean`, `curve_std`, `ve_mean`, `chance`,
`pixel_tr`, `k_tau`, `tr_tau`, `gap_tau`, `wins_tau`, `fit_time`, `predict_time`,
`pixel_time`. Todas son tuplas `(media, desviación)` salvo `curve_mean`, `curve_std`,
`ve_mean`, `chance` y `wins_tau`. **`gap_tau[τ]`** es la **diferencia pareada** por
división, `pixel_tr − tr_tau[τ]` (positiva si el 1-NN en píxeles supera a Eigenfaces), y
**`wins_tau[τ]`** es la tupla
`(divisiones con ventaja de píxeles, empates, divisionescon ventaja de Eigenfaces)`. Un
empate es una diferencia con valor absoluto menor que $10^{-12}$: las TR son múltiplos de
1/n_prueba, de modo que esa tolerancia separa el ruido de coma flotante (
$\approx 10^{-16}$) de cualquier diferencia real (al menos $1/320$).

**Tiempos.** `fit_time` es el ajuste completo. `predict_time` y `pixel_time` son el
tiempo **medio por imagen dentro de un lote** (tiempo del lote entre el número de
imágenes de prueba), tras una llamada de calentamiento sin medir; **no** son la latencia
de una sola imagen. El de Eigenfaces incluye la proyección y la búsqueda del vecino, y 
usa el $k$ del umbral $\tau$ intermedio.

**Costo relativo.** Por imagen de prueba, Eigenfaces cuesta
$\approx k \times mn + N \times k$ operaciones y los píxeles $N \times mn$: una razón de
$k/N + k/mn$. Con $N = 200$ y $k \approx 115$ resultan $1.2 \times 10^{6}$ frente a
$2.1 \times 10^{6}$ ($cociente 1.7$), y para los tamaños del barrido el cociente teórico
va de 1.4 a 1.9. La ventaja es grande solo si $k \ll N$ (lo mismo vale para el
almacenamiento de la galería).

## 5. Experimentos (`code/experiments/`)

Se tienen las siguientes especificaciones:
- Todos los comandos aceptan `--seed` (por defecto `0`), representa la semilla de
identidad de la ejecución.
- Todos los comandos aceptan `--data` (por defecto `code/data/att_faces`), representa la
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

| Script             | Opciones                                                                 | Salidas                                                         |
|--------------------|--------------------------------------------------------------------------|-----------------------------------------------------------------|
| `show_faces`       | `--n-train` (5), `--seed` (0)                                            | `mean_and_samples.png`, `eigenfaces.png`, `reconstructions.png` |
| `run_single_split` | `--n-train` (5), `--seed` (0)                                            | `single_split_curve.csv` (`k, recognition_rate, variance_explained`), `single_split_curve.png`, resumen en consola |
| `run_repeated`     | `--n-train` (5), `--repeats` (20), `--seed` (0)                          | `repeated_curve_n{n}.csv` (`k, rate_mean, rate_std, ve_mean`), `repeated_summary_n{n}.csv` (`metric, mean, std`: `chance`, `pixel_nn_rate`, `k_at_tau_*`, `rate_at_tau_*`, `fit_time_s`, `predict_time_per_image_s`, `pixel_time_per_image_s`), `repeated_gap_n{n}.csv` (`tau, gap_mean, gap_std, pixel_better, equal, eigenfaces_better`), `repeated_curve_n{n}.png` |
| `run_sweep`        | `--repeats` (20), `--n-train-list` (2 … 8), `--tau` (0.95), `--seed` (0) | `sweep_train_size.csv` (`n_train`, `k_at_tau_*`, tasas medias y desviaciones de Eigenfaces y de píxeles, `fit_time_s` y las columnas de la diferencia pareada: `gap_mean, gap_std, pixel_better, equal, eigenfaces_better`), `sweep_train_size.png` |
| `run_cosine`       | `--n-train` (5), `--repeats` (20), `--seed` (0)                          | `cosine_curve_n{n}.csv`(`k, euclidean_mean, euclidean_std, cosine_mean, cosine_std`), `cosine_summary_n{n}.csv` (`tau, euclidean_mean, euclidean_std, cosine_mean, cosine_std, gap_mean, gap_std, cosine_better, equal, euclidean_better`), `cosine_curve_n{n}.png` |

`bash run_all.sh` (desde `code/` y con el entorno activado) ejecuta las pruebas y todos
los experimentos con las semillas por defecto; además, guarda en `results/entorno.txt`
versiones y equipo, y los registros en `results/log_*.txt`. Los tiempos de ejecución
dependen del equipo.

## 6. Decisiones técnicas y justificación

| Decisión                                                             | Alternativa descartada                                | Por qué                          |
|----------------------------------------------------------------------|-------------------------------------------------------|----------------------------------|
| SVD económica de $\tilde{X}$                                         | eigenvectores de $C = \tilde{X}^T\tilde{X}/(N − 1)$   | $C$ tendría aproximadamente $1.06 × 10⁸$ entradas ($\approx 0.85 GB$); además, formar $\tilde{X}^T\tilde{X}$ eleva al cuadrado el número de condición. |
| Conservar $r = N − 1$ componentes                                    | conservar $N$                                         | $1^T\tilde{X} = 0 \implies rango \leq N − 1$; la última dirección es ruido numérico. |
| Media y SVD solo con el entrenamiento                                | usar todas las imágenes                               | evita fuga de información; pues, las imágenes nuevas se centran con la misma media. |
| `float64` antes de centrar                                           | trabajar en `uint8`                                   | con `uint8`, $5 − 10 = 251$ en arreglos. |
| Sin normalizar a $[0, 1]$                                            | dividir entre 255                                     | escalar por $c > 0$ multiplica las distancias por $c$; por tanto, el vecino más cercano y $VE(k)$ no cambian. |
| 1-NN euclídeo con distancias al cuadrado                             | distancias sin cuadrado                               | la raíz es creciente; por tanto, mismo `argmin`, menos cálculo. |
| Identidad $\|\|a - b\|\|^{2} = \|\|a\|\|^{2} + \|\|b\|\|^2 - 2(a.b)$ | restar fila por fila                                  | evita $\approx 3.3 GB$ de memoria temporal. |
| Curva completa con una sola SVD                                      | recalcular para cada $k$                              | las coordenadas están anidadas; por tanto, cada k añade un término. |
| $k$ por umbral de varianza explicada                                 | $k$ que maximiza la TR                                | depende solo del entrenamiento; por tanto, el máximo de la curva se elegiría mirando las etiquetas de prueba. |
| 20 divisiones con semillas fijas; desviación con ddof = 1            | una sola división                                     | reproducibilidad y menor dependencia de la partición. |
| Diferencia pareada por división                                      | comparar las medias con sus desviaciones por separado | ambos métodos se evalúan en la misma división y comparten su dificultad; al restar dentro de cada división ese efecto se cancela (con $n = 5$ y $\tau = 0.95$, la desviación baja de 0.031 a 0.0055). |
| Tolerancia de $10^{-12}$ para el empate                              | comparar con `==`                                     | protege el recuento de empates frente al ruido de coma flotante. |
| Lector PGM propio                                                    | Pillow / `imread`                                     | transparencia del sistema (NumPy exclusivo); pues recordemos que Pillow solo verifica en pruebas. |
| Identificadores en inglés; comentarios y docstrings en español       | --                                                    | legibilidad para quien aprende.  |

## 7. Verificación

Las pruebas (`python -m pytest -v`, desde `code/`) están en tres archivos, 44 en total:

| Archivo              | N° de Pruebas | Verifica                                                                                                                 |
|----------------------|---------------|--------------------------------------------------------------------------------------------------------------------------|
| `test_data.py`       | 17            | lector PGM (valores, forma, comentarios, píxeles con valor de espacio en blanco, errores), `load_dataset` (orden, etiquetas, `float64`, carpeta o imagen ausente), partición (cuentas, disjunta, reproducible, `n_train` inválido), y comparación con Pillow y base real. |
| `test_model.py`      | 15            | cada resultado del artículo: $V^TV = I, \tilde{X}V = U\Sigma$,$rango \leq N − 1$, $\|\|\tilde{X} − \tilde{X}_{k}\|\|^{2}_{F} = \sum\sigma^{2}_{i}$, $VE(k)$ y $VE(r) = 1$, distancias que no aumentan al proyectar, $P_{k}$ proyector ortogonal, $\sigma^{2}_{i}$ son los eigenvalores de $\tilde{X}^T\tilde{X}$ (también en un subconjunto de 60 píxeles de las imágenes reales), contraste con scikit-learn salvo el signo, reconstrucción exacta del entrenamiento con $r$ componentes, errores de uso y `pairwise_sq_dists`. |
| `test_evaluation.py` | 12            | curva frente a fuerza bruta, línea base en píxeles frente a fuerza bruta, elección de k, una división completa ($TR(\tau)$ es la curva evaluada en $k$), repeticiones y resumen, desviación con ddof = 1, la identidad $TR(k = r) =$ 1-NN en píxeles, datos ruidosos donde la curva varía, la diferencia pareada, la curva coseno frente a fuerza bruta, la equivalencia con el coseno en píxeles centrados cuando $k = r$, y el signo y los conteos de `paired_gap`. |

**Pruebas que se omiten.** Sin la base real instalada se omiten 3 pruebas; sin Pillow,
las que comparan el lector PGM con Pillow; sin scikit-learn, la que compara con `PCA`.

**Prueba de la diferencia pareada.** Usa 5 divisiones inventadas con diferencias
conocidas a mano (+0.1, 0, −0.2, +0.1 y un empate con ruido de coma flotante, `0.1 + 0.2`
frente a `0.3`) y exige el signo, la desviación con ddof = 1 y los conteos `(2, 2, 1)`.
Para comprobar que *detecta* errores se rompió el código a propósito (signo invertido,
conteos intercambiados, ddof = 0 y comparación exacta sin tolerancia) y la prueba falló
en cada caso.

Una prueba numérica **no demuestra** un teorema: lo verifica en casos concretos y atrapa
errores de implementación. Las demostraciones están en el artículo.

## 8. Reproducibilidad

- **Semillas explícitas.** Se genera con `numpy.random.default_rng(seed)`. Es útil
pues, al momento de querer hacer pruebas con las mismas particiones es fundamental tener
el poder de reproducirlo de manera sencilla, acá es donde entra el concepto de "semilla",
ya que hacer uso de la misma semilla implica la misma partición. Además,
`run_single_split` y `show_faces` usan la semilla 0, las repeticiones usan
`base_seed + rep` (rep varía de 0 a 19, por defecto).
- **Dependencias.** Fijadas en `requirements.txt`; además, `run_all.sh` guarda versiones
y equipo en `results/entorno.txt`.
- **Resultados deterministas.** Con la misma semilla las exactitudes, los $k$ y las
diferencias pareadas se repiten exactamente de una ejecución a otra.
- **Tiempos.** Son dependientes del equipo y del estado de la máquina; por tanto, se
interpretan como órdenes de magnitud y se comparan solo dentro de la misma máquina.
- **Cómo repetir todo.** Ejecutando el siguiente comando desde la raíz del repositorio:
`cd code && source .venv/bin/activate && bash run_all.sh`.

## 9. Problemas encontrados y soluciones

| Problema                                                                                                                                       | Solución       |
|------------------------------------------------------------------------------------------------|----------------------------------------------------------------|
| Píxeles con valor 10, 13, 32, 9 o 35 se confundían con separadores al leer los PGM como texto.                                                 | Analizar el encabezado campo por campo y tomar los píxeles por posición; pruebas con esos valores y comparación con Pillow sobre las 400 imágenes. |
| `uint8` desborda en las restas ($5 − 10 = 251$).                                                                                               | Convertir a `float64` antes de cualquier operación. |
| Calcular distancias restando fila por fila necesitaría $\approx 3.3 GB$.                                                                       | Usar $\|\|a - b\|\|^{2} = \|\|a\|\|^{2} + \|\|b\|\|^2 - 2(a.b)$ y recortar los negativos por redondeo. |
| Riesgo de fuga de información al centrar o elegir $k$.                                                                                         | Media y SVD solo con el entrenamiento; $k$ por varianza explicada. |
| El máximo de la curva podía presentarse como "mejor TR".                                                                                       | Reportar $TR(\tau)$; el máximo se imprime marcado como cota optimista. |
| Una prueba no detectaba leer $TR(\tau)$ en el $k$ equivocado.                                                                                  | Nueva prueba con datos ruidosos donde la curva varía.          |
| `eigenfaces()` evaluaba `components_` antes de validar `k`, así que un modelo sin ajustar lanzaba `AttributeError` en lugar de `RuntimeError`. | Calcular primero `k` con la validación y solo después acceder a `components_`; se añadió una prueba que lo exige. |
| Al comparar los métodos por separado, las barras de $media \pm desviación$ se solapaban por completo y no permitían saber cuál era mejor.      | Calcular la diferencia dentro de cada división (diferencia pareada), con la media, la desviación y el recuento de divisiones. |
| Un empate podía contarse como victoria por el ruido de coma flotante ($0.1 + 0.2 − 0.3 \approx 5.6 \times 10^{-17}$).                          | Tolerancia de $10^{-12}$ en el recuento y una prueba con un empate con ruido. |
| `run_sweep.py` usa f-strings anidados, que fallan antes de Python 3.12.                                                                        | Declarar Python $\geq 3.12$ como requisito. |

## 10. Limitaciones y trabajo futuro

**Limitaciones.** Se enumeran y presentan las siguientes limitaciones del presente
trabajo:
- No se rechaza a personas desconocidas.
- Se tratan imágenes en condiciones controladas (rostros recortados y alineados, fondo
homogéneo).
- No hay detección facial en tiempo real.
- No hay comparación con redes neuronales.

**Trabajo futuro.** Se enumeran y presentan las siguientes propuestas a futuro del
presente trabajo:
- Evaluar con bases más exigentes.
- Distancia ponderada (dividir cada coordenada entre su valor singular).
- Fisherfaces.
- Vecino más cercano con $k > 1$ (voto mayoritario).
- Umbral de rechazo para rostros desconocidos.
- Comparación con un método basado en redes neuronales bajo el mismo protocolo.
- Inferencia estadística que considere que las divisiones comparten imágenes.
- Medición con galerías más grandes y SVD aleatorizada o incremental.

## 11. Mapa del artículo al código

| Artículo                                                             | Código                                                                             |
|----------------------------------------------------------------------|------------------------------------------------------------------------------------|
| Representación Matricial de Imágenes, Vectorización, Matriz de Datos | `read_pgm`, `load_dataset` (`reshape(-1)` por filas)                               |
| Rostro Promedio, Centrado de Datos                                   | `Eigenfaces.fit` (`mean_`, `X_tilde`)                                              |
| Covarianza entre Píxeles, Matriz de Covarianza                       | No se construye, pues se evita con la SVD económica                                |
| Valores Singulares, Existencia de la SVD, Vectores Singulares        | `fit` (`singular_values_`, `components_`, `left_vectors_`)                         |
| Eigenfaces y Subespacio de Rostros                                   | `components_`, `transform`, `train_coords_`                                        |
| Aproximación de Rango k y Varianza Explicada                         | `reconstruct`, `explained_variance_ratio_`                                         |
| Reconocimiento Facial                                                | `predict`, `pairwise_sq_dists`                                                     |
| Protocolo Experimental                                               | `stratified_split`, `repeated_evaluation`, `choose_k_by_variance`, `accuracy_vs_k` |
| Métricas y Líneas Base                                               | `evaluate_split`, `chance_accuracy`, `pixel_nn_accuracy`, `summarize`              |
| Implementación y Verificación                                        | `tests/`                                                                           |
| Distancia coseno (Metodología y Results)                             | `accuracy_vs_k_cosine`, `paired_gap`, `experiments/run_cosine.py`                  |
| Results                                                              | `experiments/` y `code/results/`                                                   |

## 12. Referencias

[1] M. Turk and A. Pentland, “Eigenfaces for recognition,” *Journal of CognitiveNeuroscience*, vol. 3, no. 1, pp. 71–86, 1991.

[2] F. S. Samaria and A. C. Harter, “Parameterisation of a stochastic model for human face identification,” in *Proc. 2nd IEEE Workshop on Applications of Computer Vision*, Sarasota, FL, USA, Dec. 1994, pp. 138–142.

[3] P. N. Belhumeur, J. P. Hespanha, and D. J. Kriegman, “Eigenfaces vs. Fisherfaces: Recognition using class specific linear projection,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 19, no. 7, pp. 711–720, 1997.

[4] C. Eckart and G. Young, “The approximation of one matrix by another of lower rank,” *Psychometrika*, vol. 1, no. 3, pp. 211–218, 1936.

[5] C. R. Harris *et al.*, “Array programming with NumPy,” *Nature*, vol. 585, pp. 357–362, 2020.

[6] J. D. Hunter, “Matplotlib: A 2D graphics environment,” *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.

[7] F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.