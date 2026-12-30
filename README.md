# Eigenfaces - Reconocimiento Facial

Desarrollo de un sistema de reconocimiento facial basado en Eigenfaces, implementado en
Python.
Proyecto realizado para ACECOM - Área de IA (UNI, Perú).

## Estado

| Entrega | Estado |
|---------|--------|
| E1      | ✅     |
| E2      | ✅     |
| EF      | ✅     |

- **E1:** paper con abstract, introduction, theoretical framework y methodology (`paper/`).
- **E2:** código base y resultados preliminares (`code/`).
- **EF:** código final (`code/`), resultados completos (`code/results/`) y paper final
(`paper/`).

## Estructura

``` bash
eigenfaces/
├── code/
│   ├── eigenfaces/
│   │   ├── data.py               # lector PGM, carga de la base y partición estratificada por persona
│   │   ├── model.py              # clase Eigenfaces: centrado, SVD económica, proyección, reconstrucción y 1-NN
│   │   └── evaluation.py         # curva TR(k), elección de k por varianza explicada, repeticiones y resumen (media ± std, diferencia pareada)
│   ├── experiments/
│   │   ├── common.py             # rutas compartidas, parser base y exportación a CSV
│   │   ├── run_single_split.py   # una división 5/5 (semilla 0): curva TR(k) y VE(k)
│   │   ├── run_repeated.py       # 20 divisiones aleatorias: media ± std, curva con banda y diferencia pareada
│   │   ├── run_sweep.py          # barrido del número de imágenes de entrenamiento por persona (2 a 8)
│   │   ├── run_cosine.py         # distancia coseno frente a euclidiana en las coordenadas de Eigenfaces
│   │   └── show_faces.py         # rostro promedio, primeras eigenfaces y reconstrucciones
│   ├── results/                  # CSV, figuras, registros y entorno de la corrida completa
│   ├── tests/                    # pruebas unitarias (datos, modelo y evaluación)
│   └── run_all.sh                # pruebas + todos los experimentos, en orden
├── docs/
│   ├── implementation.md         # estructura, módulos, decisiones técnicas y verificación
│   ├── user_manual.md            # instalación, ejecución y lectura de resultados
│   └── learning_process.md       # proceso de aprendizaje y problemas resueltos
├── paper/
│   ├── images/
│   │   └── ...
│   ├── sections/
│   │   ├── introduction.tex
│   │   ├── theoretical_framework.tex
│   │   ├── methodology.tex
│   │   ├── results.tex
│   │   ├── conclusions.tex
│   │   └── future_work.tex
│   ├── main.tex
│   └── references.bib
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

## Documentación

- [Informe final (PDF)](paper/main.pdf)
- [Manual de usuario](docs/user_manual.md): instalación, ejecución y lectura de resultados.
- [Documentación de la implementación](docs/implementation.md): módulos, decisiones
técnicas, pruebas y reproducibilidad.
- [Proceso de aprendizaje](docs/learning_process.md): qué se aprendió y qué problemas se
resolvieron.

## Instalación

Se desarrolló y probó con Python 3.14.4; el código requiere Python 3.12 o superior.

``` bash
cd code
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
```

## Datos

La base AT&T Database of Faces no se versiona. Descárgala de su fuente original (AT&T
Laboratories Cambridge,
https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html) y descomprímela en
`code/data/att_faces/` (carpetas `s1` a `s40`, con `1.pgm` a `10.pgm`; 40 personas, cada
una con 10 imágenes de 92 x 112 píxeles en 256 niveles de gris).

Créditos: imágenes de AT&T Laboratories Cambridge. Referencia: F. S. Samaria y A. C.
Harter, «Parameterisation of a stochastic model for human face identification», 1994.

Las figuras `code/results/mean_and_samples.png` y `code/results/reconstructions.png`
incluyen imágenes de la AT&T Database of Faces (AT&T Laboratories Cambridge).

## Demostración

Reconoce una foto de prueba de la división principal (semilla 0, $\tau = 0.95$) y guarda
una imagen con la cara más cercana. Desde `code/`:

```bash
python demo.py --persona 1 --foto 1
```

## Ejecución

**Todos los experimentos a la vez.** (pruebas, figuras y experimentos; es lo que reproduce
los resultados del informe):

```bash
cd code
source .venv/bin/activate
bash run_all.sh
```

**Por separado.**

```bash
python -m pytest -v                                        # 44 pruebas unitarias
python -m experiments.show_faces                           # rostro promedio, eigenfaces y reconstrucciones
python -m experiments.run_single_split                     # una división 5/5: curva TR(k)
python -m experiments.run_repeated                         # 20 divisiones: media ± std y diferencia pareada
python -m experiments.run_sweep                            # barrido de 2 a 8 imágenes de entrenamiento por persona
python -m experiments.run_cosine                           # distancia coseno frente a euclídea en las coordenadas de Eigenfaces, 20 divisiones: media ± std y diferencia pareada
```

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

## Resultados (EF)

**Configuración.** Divisiones aleatorias por persona con semillas fijas `0, 1, ..., 19`.
La elección de $k$ usa únicamente el entrenamiento, con $\tau \in \{0.90, 0.95, 0.99\}$
(menor $k$ con $\text{VE}(k) \geq \tau$). Los resultados se dan como
$media \pm desviación$ estándar muestral sobre las 20 divisiones; esa desviación mide
cuánto varía el resultado entre divisiones y no es un intervalo de confianza, porque las
divisiones reutilizan las mismas 400 imágenes.

**Tabla 1 - División principal ($n_{\text{ent}} = 5$, $N = 200$ de entrenamiento y 200 de prueba, 20 divisiones).**
$\Delta = \text{TR}_{\text{píxeles}} - \text{TR}_{\text{Eigenfaces}}$, calculada división
a división. La última columna cuenta divisiones con ventaja de píxeles / empate / ventaja
de Eigenfaces.

| Método                    | Dimensión ($k$) | TR                | $\Delta$              | Divisiones   |
|---------------------------|-----------------|-------------------|-----------------------|--------------|
| Azar ($1/40$)             | -               | 0.025             | -                     | -            |
| 1-NN en píxeles           | 10 304          | 0.939 ± 0.021     | -                     | -            |
| Eigenfaces, $\tau = 0.90$ | 75.7 ± 0.9      | 0.935 ± 0.022     | +0.0035 ± 0.0086      | 11 / 5 / 4   |
| Eigenfaces, $\tau = 0.95$ | 115.5 ± 0.8     | 0.933 ± 0.022     | +0.0052 ± 0.0055      | 13 / 6 / 1   |
| Eigenfaces, $\tau = 0.99$ | 172.9 ± 0.5     | 0.937 ± 0.022     | +0.0017 ± 0.0044      | 8 / 9 / 3    |

**Tabla 2 - Tamaño del entrenamiento ($\tau = 0.95$, 20 divisiones por tamaño).**

| Imágenes de entrenamiento por persona | $k$           | TR Eigenfaces | TR píxeles    | $\Delta$              | Divisiones   |
|---------------------------------------|---------------|---------------|---------------|-----------------------|--------------|
| 2                                     | 55.2 ± 0.8    | 0.793 ± 0.034 | 0.807 ± 0.029 | +0.0139 ± 0.0107      | 17 / 0 / 3   |
| 3                                     | 77.0 ± 0.9    | 0.869 ± 0.029 | 0.879 ± 0.025 | +0.0102 ± 0.0085      | 17 / 1 / 2   |
| 4                                     | 97.2 ± 0.6    | 0.911 ± 0.023 | 0.918 ± 0.021 | +0.0071 ± 0.0074      | 14 / 5 / 1   |
| 5                                     | 115.5 ± 0.8   | 0.933 ± 0.022 | 0.939 ± 0.021 | +0.0052 ± 0.0055      | 13 / 6 / 1   |
| 6                                     | 132.3 ± 0.7   | 0.953 ± 0.021 | 0.955 ± 0.021 | +0.0022 ± 0.0047      | 8 / 10 / 2   |
| 7                                     | 148.2 ± 0.8   | 0.968 ± 0.014 | 0.968 ± 0.014 | -0.0004 ± 0.0033      | 1 / 17 / 2   |
| 8                                     | 162.9 ± 0.7   | 0.978 ± 0.019 | 0.978 ± 0.020 | 0.0000 ± 0.0041       | 1 / 18 / 1   |

**Tabla 3 - Distancia coseno frente a euclidiana sobre las mismas coordenadas de Eigenfaces ($n_{\text{ent}} = 5$, 20 divisiones).**
Media ± desviación estándar.
$\Delta = \text{TR}_{\text{coseno}} - \text{TR}_{\text{euclidiana}}$, calculada división
a división. La última columna cuenta divisiones con ventaja de coseno / empate / ventaja
de euclidiana.

| $\tau$ | TR euclidiana | TR coseno     | $\Delta$         | Divisiones |
|--------|---------------|---------------|------------------|------------|
| 0.90   | 0.935 ± 0.022 | 0.939 ± 0.019 | +0.0040 ± 0.0138 | 11 / 5 / 4 |
| 0.95   | 0.933 ± 0.022 | 0.939 ± 0.021 | +0.0055 ± 0.0134 | 12 / 1 / 7 |
| 0.99   | 0.937 ± 0.022 | 0.941 ± 0.019 | +0.0035 ± 0.0125 | 12 / 1 / 7 |

**Tabla 4 - Operaciones aproximadas para reconocer una imagen de prueba ($d = 10304$, $\tau = 0.95$).**
El cociente es píxeles entre Eigenfaces.

| $n_{\text{ent}}$ | $N$ | $k$   | Eigenfaces ($\times 10^6$) | Píxeles ($\times 10^6$) | Cociente |
|------------------|-----|-------|----------------------------|-------------------------|----------|
| 2                | 80  | 55.2  | 0.573                      | 0.824                   | 1.44     |
| 3                | 120 | 77.0  | 0.803                      | 1.236                   | 1.54     |
| 4                | 160 | 97.2  | 1.017                      | 1.649                   | 1.62     |
| 5                | 200 | 115.5 | 1.213                      | 2.061                   | 1.70     |
| 6                | 240 | 132.3 | 1.395                      | 2.473                   | 1.77     |
| 7                | 280 | 148.2 | 1.569                      | 2.885                   | 1.84     |
| 8                | 320 | 162.9 | 1.731                      | 3.297                   | 1.91     |

**Lectura.**
- Eigenfaces queda apenas por debajo del 1-NN en píxeles con entrenamientos pequeños y
coincide con él desde 7 imágenes por persona; asimismo, con $k = r$ ambos coinciden por
construcción. La ventaja de Eigenfaces es la compresión (60 a 136 veces menos coordenadas
por imagen con $n_{\text{ent}} = 5$), no la exactitud.
- La tasa de reconocimiento satura con $k \approx 30$ ($\text{VE} = 0.78$), mientras que
$\tau = 0.90$ exige $k \approx 76$.
- El conjunto de prueba se reduce al aumentar el tamaño del entrenamiento (320 imágenes
con 2 por persona, 80 con 8), así que las filas de la Tabla 2 no se evalúan sobre las
mismas imágenes.
- La distancia coseno obtiene una TR media ligeramente mayor que la euclidiana en los
tres valores de $\tau$ (entre 0.35 y 0.55 puntos porcentuales, alrededor de una imagen de
200). La diferencia es menor que su desviación estándar y el signo cambia entre
divisiones, por lo que estos resultados no permiten afirmar que una métrica sea superior.
- El ahorro en operaciones de Eigenfaces es moderado (de 1.44 a 1.91 veces), muy inferior
a la reducción de coordenadas por imagen. La razón es que proyectar la imagen de prueba
cuesta del orden de $dk$ operaciones y domina sobre las $Nk$ de la búsqueda del vecino
más cercano.
- El cociente crece con $N$ porque $k$ aumenta más lentamente que el número de imágenes
de entrenamiento.

**Tiempos.** Dependen del equipo y se interpretan como órdenes de magnitud. En la
ejecución registrada (división principal) el ajuste tomó 0.24 ± 0.22 s y el
reconocimiento por imagen, 0.025 ms con Eigenfaces y 0.045 ms con el 1-NN en píxeles. La
versión de Python y del equipo están en `code/results/entorno.txt`.

**Archivos generados** (`code/results/`):
- Figuras: `mean_and_samples.png`, `eigenfaces.png`, `reconstructions.png`, `single_split_curve.png`, `repeated_curve_n5.png`, `sweep_train_size.png`, `cosine_curve_n5.png`.
- Tablas: `single_split_curve.csv`, `repeated_curve_n5.csv`, `repeated_summary_n5.csv`, `repeated_gap_n5.csv`, `sweep_train_size.csv`, `cosine_curve_n5.csv`, `cosine_summary_n5.csv`.
- Registros de la corrida: `log_pytest.txt`, `log_single_split.txt`, `log_repeated_n5.txt`, `log_sweep.txt`, `log_cosine.txt` y `entorno.txt`.

## Decisiones técnicas
- **SVD económica** de la matriz centrada $\tilde{X}$ ($N \times 10\,304$), con el fin de
ahorrar el coste computacional, pues no es necesario tener toda la matriz de valores
singulares construida ni tener toda la matriz $V^T$ construida (solo son fundamentales
las primeras $r$ columnas).
- **1-NN euclídeo** sobre las coordenadas proyectadas; los empates los resuelve
`np.argmin` tomando el primer índice.
- **Cálculo vectorizado de distancias** mediante
$\|\mathbf{a} - \mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2\mathbf{a}^T\mathbf{b}$,
recortando pequeños negativos por redondeo numérico a `0.0`.
- **Conversión a `float64`** antes de centrar para evitar desbordamiento aritmético de
`uint8`.
- **Elección de $k$ sin usar las imágenes de prueba:** se usa la varianza explicada
acumulada del entrenamiento. El máximo de la curva se informa solo como cota optimista.
- **Diferencia pareada:** ambos métodos se evalúan en la misma división y se resta dentro
de cada una, lo que elimina la dificultad común de la división. Un empate se define como
igual número de aciertos (con una tolerancia de $10^{-12}$ para el ruido de coma
flotante).
- **Pruebas que unen teoría y código:** 44 pruebas verifican, entre otras cosas, la
ortonormalidad de $V$, el error de aproximación, que $\text{VE}(k)$ coincide con el error
de reconstrucción, el contraste con `scikit-learn` y con Pillow (lector PGM), y la
equivalencia con el 1-NN en píxeles cuando $k = r$.

## Limitaciones actuales
- El actual sistema aún no rechaza los rostros desconocidos.
- El actual sistema depende de condiciones controladas (rostros recortados y alineados), no existe detección facial previa.
- El actual sistema no detecta rostros en tiempo real.
- El actual sistema no se compara con redes neuronales.

## Referencias
- M. Turk y A. Pentland, «Eigenfaces for recognition», *Journal of Cognitive Neuroscience*, vol. 3, n.º 1, pp. 71–86, 1991.
- F. S. Samaria y A. C. Harter, «Parameterisation of a stochastic model for human face identification», *Proc. IEEE Workshop on Applications of Computer Vision*, pp. 138–142, 1994.