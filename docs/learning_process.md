# Proceso de aprendizaje

Este documento recoge cómo se construyó el proyecto y qué se aprendió en cada etapa.


## 1. Cronología

- **E1 - Fundamentos:** Se construyó la base teórica desde cero citando solo teoremas y/o
propiedades que requieren de demostraciones de un nivel matemático superior al mío
actual. Luego se revisó la coherencia entre secciones, los índices y el rigor matemático.
- **E2 - Código base:** Se desarrolló el lector de PGM, partición por persona, modelo con
SVD económica, proyección, reconstrucción y 1-NN, métricas y línea base, scripts de una
división y de visualización.
- **EF - Evaluación sólida:** En el código se desarrolló repeticiones con semillas fijas,
barrido del tamaño del entrenamiento, línea base en píxeles, pruebas adicionales,
corrección de un error, ejecución completa con `run_all.sh` y registro del entorno. En
el paper se trató la diferencia pareada entre métodos, comparación con la distancia
coseno, resultados, discusión, conclusiones y trabajo futuro.

## 2. Qué se aprendió

- Centrar la matriz de datos hace que $1^T\tilde{X} = 0$; por tanto, al menos una fila
de la matriz es una combinación lineal de las demás, así que el rango cumple
$r \leq N - 1$.
- La SVD económica de $\tilde{X}$ ($200 \times 10304$) evita construir la matriz de
covarianza ($10304 \times 10304$): se trabaja con unas $2.06 \times 10^6$ entradas en
lugar de $1.06 \times 10^8$ (unas 50 veces menos). No se pierde información, pues las
direcciones que omite corresponden a valores singulares nulos.
- Con todas las componentes en uso, el método Eigenfaces coincide con el método de
1-NN en píxeles por Pitágoras.
- Reconstruir y seleccionar no son lo mismo, esto queda demostrado con la tasa de
reconocimiento, pues esta se satura con $k \approx 30 (VE = 0.78)$; mientras que
$\tau = 0.90$ exige $k \approx 76$.
- Elegir $k$ según los resultados sobre las imágenes de prueba da una cota optimista,
porque la prueba se usa para decidir y deja de medir el desempeño sobre datos no vistos.
- La desviación estándar entre divisiones no es un intervalo de confianza
- El método del coseno para evaluar distancias es aplicar el método de la distancia
euclidiana tras normalizar cada vector a longitud 1.
- Al momento de comparar los métodos es de suma importancia realizar la diferencia
pareada, pues de lo contrario es posible que los intervalos se "solapen" y por tanto los
resultados puedan dar pase a una interpretación equivocada.

## 3. Problemas encontrados y cómo se resolvieron

Los problemas técnicos están en `docs/implementation.md` (sección "Problemas encontrados
y soluciones"); en esta sección se tratarán los problemas que me ayudaron a interiorizar
de mejor manera el proyecto.
- **Un error de orden de evaluación.** `eigenfaces()` accedía a `components_` antes de
validar $k$, de modo que un modelo sin ajustar daba `AttributeError` en lugar de
`RuntimeError`. Lo detectó una prueba escrita desde la teoría y se corrigió (commit
`fix: validate fit state...`).
- **Comparar bien dos métodos.** Mirar la $media \pm desviación$ de cada método por
separado
hacía que las barras se solaparan por completo ($0.939 \pm 0.021$ frente a
$0.933 \pm 0.022$). La solución fue restar dentro de cada división obteniendo así la
diferencia pareada, donde su media es $+0.0052$, y su desviación, $0.0055$.
- **Imprecisión de las operaciones con decimales.** Un empate podía contarse como
victoria por una diferencia del orden de 10⁻¹⁷, se resolvió con una tolerancia de
hasta 10⁻¹², si la diferencia es menor a ello entonces se considerará como empate, además
se incorporó una prueba que incluye un empate con ese caso en particular.
- **Una prueba que no detectaba errores**. La primera versión de la prueba de la
diferencia pareada usaba un caso simétrico (una victoria de cada método y un empate), de
modo que daba el mismo resultado aunque se intercambiaran los contadores o se quitara la
tolerancia de los empates. Se rediseñó con datos asimétricos y un empate haciendo uso de
esta tolerancia de diferencia, y se comprobó que falla al introducir errores a propósito
(signo, conteos, desviación y tolerancia).

## 4. Qué se haría distinto

Al momento de escribir código, si bien había un plan preliminar basado en el paper
realizado, no se había determinado al 100% el orden de la implementación computacional,
lo que conllevó a ciertos retrasos al momento de determinar con qué empezar; en un
futuro, me gustaría plantear un plan mucho más específico antes de escribir código.
Asimismo, en un futuro me gustaría implementar también el método de las Fisherfaces
el cual aprovecha mucho mejor el hecho de saber a quién representa cada imagen de
entrenamiento.

## 5. Recursos utilizados

- M. Turk y A. Pentland, «Eigenfaces for recognition», *Journal of Cognitive Neuroscience*, 1991: el método.
- F. S. Samaria y A. C. Harter, «Parameterisation of a stochastic model for human face identification», 1994: la base AT&T.
- P. N. Belhumeur, J. P. Hespanha y D. J. Kriegman, «Eigenfaces vs. Fisherfaces», 1997: límites de PCA para discriminar.
- C. Eckart y G. Young, «The approximation of one matrix by another of lower rank», *Psychometrika*, 1936: aproximación de rango k.
- R. A. Horn y C. R. Johnson, *Matrix Analysis*, 2013: teorema espectral y SVD.
- NumPy (cálculo), Matplotlib (figuras), pytest (pruebas), scikit-learn y Pillow (solo para pruebas). Las versiones de cada tecnología están en `requirements.txt`.
- La guía de postulantes de ACECOM (área de IA) para los entregables y los criterios de evaluación.