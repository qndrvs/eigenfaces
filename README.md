# Eigenfaces - Reconocimiento Facial

Desarrollo de un sistema de reconocimiento facial basado en Eigenfaces, implementado en Python.
Proyecto realizado para ACECOM - Área de IA (UNI, Perú).

## Estado

| Entrega | Estado |
|---------|--------|
| E1      | ✅     |
| E2      | ✅     |
- **E1:** paper con abstract, introduction, theorical framework y methodology (`paper/`).
- **E2:** código base y resultados preliminares (`code/`).

## Estructura

``` bash
eigenfaces/
├── code/
│   ├── eigenfaces/
│   │   ├── data.py               # en base a una división particular carga la base de datos
│   │   ├── model.py              # clase Eigenfaces: centrado, SVD económica, proyección, reconstrucción y 1-NN
│   │   └── evaluation.py         # curva de reconocimiento contra k, tiempos y repeticiones
│   ├── experiments/
│   │   ├── common.py             # rutas compartidas, parser base y exportación a CSV
│   │   ├── run_single_split.py   # experimento de una única división particular 5/5 (entrenamiento/prueba) y curva TR(k) vs. VE(k)
│   │   └── show_faces.py         # generación de rostro promedio, primeras eigenfaces y reconstrucciones
│   ├── results/                  # CSV y figuras generadas
│   └── tests/                    # pruebas unitarias
├── paper/
│   ├── images/
│   │   └── ...
│   ├── sections/
│   │   ├── introducion.tex
│   │   ├── methodology.tex
│   │   └── theorical_framework.tex
│   ├── main.tex
│   └── references.bib
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

## Instalación
``` bash
cd code
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
```

## Datos
La base AT&T Database of Faces no se versiona. Descárgala de su fuente original (AT&T Laboratories Cambridge, https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html) y descomprímela en `code/data/att_faces/` (carpetas `s1` a `s40`, con `1.pgm` a `10.pgm`; 40 personas, cada una con 10 imágenes de 92 x 112 píxeles en 256 niveles de gris).

Créditos: imágenes de AT&T Laboratories Cambridge. Referencia: F. S. Samaria y A. C. Harter, «Parameterisation of a stochastic model for human face identification», 1994.

Las figuras `code/results/mean_and_samples.png` y `code/results/reconstructions.png`
incluyen imágenes de la AT&T Database of Faces (AT&T Laboratories Cambridge).

## Ejecución
```bash
cd code/
source .venv/bin/activate
python -m pytest -v                          # suite de pruebas unitarias
python -m experiments.run_single_split       # evaluación preliminar: partición 5/5 y curva TR(k)
python -m experiments.show_faces             # rostro promedio, eigenfaces y reconstrucciones
```
## Resultados preliminares (E2)
**Configuración.** División particular de semilla fija `seed = 0`: $n_{\text{ent}} = 5$ imágenes por persona ($N = 200$ de entrenamiento y $200$ de prueba); selección de $k$ únicamente mediante varianza explicada acumulada sobre el entrenamiento con $\tau \in \{0.90, 0.95, 0.99\}$.

**Tabla 1 - Tasa de reconocimiento en partición 5/5 (`seed = 0`).**

| Método                    | k      | Tasa de reconocimiento (TR) |
|---------------------------|--------|-----------------------------|
| Azar ($1/40$)             | -      |  2.50 %                     |
| 1-NN (vecino más cercano) | 10 304 | 92.50 %                     |
| Eigenfaces, $\tau = 0.90$ | 76     | 92.50 %                     |
| Eigenfaces, $\tau = 0.95$ | 115    | 92.00 %                     |
| Eigenfaces, $\tau = 0.99$ | 173    | 92.50 %                     |

**Figuras generadas** (`code/results/`):
- `mean_and_samples.png`: rostro promedio $\bar{\mathbf{x}}$ y muestra de 10 sujetos distintos.
- `eigenfaces.png`: primeras 8 *eigenfaces* ($\mathbf{v}_1$ a $\mathbf{v}_8$) con su varianza explicada acumulada.
- `reconstructions.png`: reconstrucción progresiva de un rostro de prueba para $k \in \{1, 5, 10, 25, 50, 100, 199\}$.
- `single_split_curve.png`: curva de reconocimiento $\text{TR}(k)$ frente a la línea base en píxeles y varianza explicada acumulada $\text{VE}(k)$.

**Tiempos medidos.**
- Entrenamiento del modelo (`fit`): `1.827 s`.
- Predicción media por imagen en lote de 200 ($k = 115$, $\tau = 0.95$): `0.114 ms`.

**Extra.**
- La cifra principal es $\text{TR}(\tau)$, con $k$ elegido solo con el entrenamiento. El máximo puntual de la curva ($\text{TR} = 93.50\%$ en $k = 61$) se muestra solo como referencia informativa, ya que elegir $k$ en base a la curva es solo tomar una cota optimista.
- En $k = r = 199$, Eigenfaces coincide **por construcción** con el vecino más cercano en píxeles.

## Decisiones técnicas
- **SVD económica** de la matriz centrada $\tilde{X}$ ($N \times 10\,304$), con el fin de ahorrar el coste computacional, pues no es necesario tener toda la matriz de valores singulares construida ni tener toda la matriz $V^T$ construida (solo son fundamentales las primeras $r$ columnas).
- **1-NN euclídeo** sobre las coordenadas proyectadas; los empates los resuelve `np.argmin` tomando el primer índice.
- **Cálculo vectorizado de distancias** mediante $\|\mathbf{a} - \mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2\mathbf{a}^T\mathbf{b}$, recortando pequeños negativos por redondeo numérico a `0.0`.
- **Conversión a `float64`** antes de centrar para evitar desbordamiento aritmético de `uint8`.

## Limitaciones actuales
- El actual sistema aún no rechaza los rostros desconocidos.
- El actual sistema depende de condiciones controladas (rostros recortados y alineados), no existe detección facial previa.

## Referencias
- M. Turk y A. Pentland, «Eigenfaces for recognition», *Journal of Cognitive Neuroscience*, vol. 3, n.º 1, pp. 71–86, 1991.
- F. S. Samaria y A. C. Harter, «Parameterisation of a stochastic model for human face identification», *Proc. IEEE Workshop on Applications of Computer Vision*, pp. 138–142, 1994.