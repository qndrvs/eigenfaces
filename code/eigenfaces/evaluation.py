"""Evaluación: tasa de reconocimiento contra k, líneas base, tiempos y repeticiones."""
import time
import numpy as np

from .data import stratified_split
from .model import Eigenfaces, pairwise_sq_dists

DEFAULT_TAUS: tuple[float, ...] = (0.90, 0.95, 0.99)


def chance_accuracy(n_persons: int) -> float:
    """
    Tasa de reconocimiento de adivinar al azar entre 'n_persons' personas.

    Parameters
    ----------
    n_persons : int
        Número de personas diferenciables.
    
    Returns
    -------
    float
        El porcentaje de aciertos estándar al adivinar.
    """
    return 1.0 / n_persons


def accuracy_vs_k(train_coords: np.ndarray, train_labels: np.ndarray, test_coords: np.ndarray, test_labels: np.ndarray) -> np.ndarray:
    """
    Tasa de reconocimiento para k = 1, ..., r acumulada en una sola pasada.
    
    Parameters
    ----------
    train_coords : np.ndarray
        Matriz en la cual cada fila representa una imagen de entrenamiento y la columna i representa la coordenada de la eigenface i de cada imagen de entrenamiento.
    train_labels : np.ndarray
        Vector en el cual la coordenada i representa la imagen i de train_coords (fila i).
    test_coords : np.ndarray
        Matriz en la cual cada fila representa una imagen de prueba y la columna i representa la coordenada de la eigenface i de cada imagen de prueba.
    test_labels : np.ndarray
        Vector en el cual la coordenada i representa la imagen i de test_coords (fila i).
    
    Returns
    -------
    acc : np.ndarray
        Vector con el porcentaje de aciertos con cada número de eigenfaces.
        Coordenada i: porcentaje de aciertos con i+1 eigenfaces.
    """
    n_test, r = test_coords.shape
    d: np.ndarray = np.zeros((n_test, train_coords.shape[0]))
    acc: np.ndarray = np.empty(r)
    for i in range(r):
        diff: np.ndarray = test_coords[:, i][:, None] - train_coords[:, i][None, :]
        d += diff * diff
        pred: np.ndarray = train_labels[np.argmin(d, axis = 1)]
        acc[i] = np.mean(pred == test_labels)
    return acc

def pixel_nn_accuracy(X_train: np.ndarray, labels_train: np.ndarray, X_test: np.ndarray, labels_test: np.ndarray) -> float:
    """
    Clasifica por vecino más cercano directamente en el espacio de píxeles.
    Calcula la distancia euclídea al cuadrado entre las imágenes vectorizadas completas de prueba y entrenamiento sin reducción de dimensionalidad.

    Parameters
    ----------
    X_train : np.ndarray
        Matriz de imágenes de entrenamiento vectorizadas, la fila i representa a la imagen i y la columna j representa el píxel j de cada imagen.
    labels_train : np.ndarray
        Vector en el cual la coordenada i representa a la imagen i de X_train (fila i).
    X_test : np.ndarray
        Matriz de imágenes de prueba vectorizadas, la fila i representa a la imagen i y la columna j representa el píxel j de cada imagen.
    labels_test : np.ndarray
        Vector en el cual la coordenada i representa a la imagen i de X_test (fila i).

    Returns
    -------
    float
        Tasa de reconocimiento (entre 0.0 y 1.0) usando todos los píxeles crudos.
    """
    d2: np.ndarray = pairwise_sq_dists(X_test, X_train)
    return float(np.mean(labels_train[np.argmin(d2, axis = 1)] == labels_test))


def choose_k_by_variance(vector: np.ndarray, tau: float) -> int:
    """
    Selecciona el menor número de eigenfaces 'k' tal que VE(k) >= tau.
    Utiliza únicamente la varianza explicada acumulada calculada sobre el conjunto de entrenamiento para evitar fuga de información.

    Parameters
    ----------
    vector : np.ndarray
        Vector con la varianza explicada acumulada 'VE(k)' para k = 1, ..., r.
    tau : float
        Umbral objetivo de varianza explicada.

    Returns
    -------
    int
        Menor entero k que cumple 'vector[k - 1] >= tau' o 'len(vector)' si ningún valor alcanza el umbral.
    """
    ok: np.ndarray = vector >= tau
    return int(np.argmax(ok)) + 1 if ok.any() else len(vector)

def evaluate_split(X: np.ndarray, labels: np.ndarray, n_train: int, seed: int, taus: tuple[float, ...] = DEFAULT_TAUS) -> dict:
    """
    Ejecuta una evaluación completa sobre una división particular de imágenes de entrenamiento y pruebas.

    Parameters
    ----------
    X : np.ndarray
        Matriz de imágenes vectorizadas (matriz de datos).
    labels : np.ndarray
        Vector con las etiquetas de identidad de cada imagen.
    n_train : int
        Número de imágenes por persona destinadas al conjunto de entrenamiento.
    seed : int
        Semilla entera para garantizar reproducibilidad en la división aleatoria.
    taus : tuple[float, ...], optional
        Umbrales de varianza explicada acumulada a evaluar, por defecto: '(0.90, 0.95, 0.99)'.

    Returns
    -------
    dict
        Diccionario con las métricas de la división particular:
        'n_train', 'seed', 'n_test', 'curve', 've', 'chance', 'pixel_tr', 'pixel_time', 'k_tau', 'tr_tau', 'fit_time', 'predict_k' y 'predict_time'
    """
    # 0. Definición de divisón particular
    rng: np.random.Generator = np.random.default_rng(seed)
    tr, te = stratified_split(labels, n_train, rng)
    X_tr, y_tr, X_te, y_te = X[tr], labels[tr], X[te], labels[te]

    # 1. Entrenamiento
    t0: float = time.perf_counter()
    model: Eigenfaces = Eigenfaces().fit(X_tr, y_tr)
    fit_time: float = time.perf_counter() - t0

    # 2. Recolección de datos de acierto
    curve: np.ndarray = accuracy_vs_k(model.train_coords_, y_tr, model.transform(X_te), y_te)
    ve: np.ndarray = model.explained_variance_ratio_
    k_tau: dict[float, int] = {tau: choose_k_by_variance(ve, tau) for tau in taus}
    tr_tau: dict[float, float] = {tau: float(curve[k - 1]) for tau, k in k_tau.items()}

    # 3. "Calentamiento"
    predict_k: int = k_tau[taus[len(taus) // 2]]
    model.predict(X_te[:2], predict_k)
    pixel_nn_accuracy(X_tr, y_tr, X_te[:2], y_te[:2])

    # 4. Método de Eigenfaces
    t0 = time.perf_counter()
    model.predict(X_te, predict_k)
    predict_time: float = (time.perf_counter() - t0) / len(te)

    # 5. Método de comparación píxel a píxel
    t0 = time.perf_counter()
    pixel_tr: float = pixel_nn_accuracy(X_tr, y_tr, X_te, y_te)
    pixel_time: float = (time.perf_counter() - t0) / len(te)

    return {
        "n_train": n_train,
        "seed": seed,
        "n_test": len(te),
        "curve": curve,
        "ve": ve,
        "chance": chance_accuracy(len(np.unique(labels))),
        "pixel_tr": pixel_tr,
        "pixel_time": pixel_time,
        "k_tau": k_tau,
        "tr_tau": tr_tau,
        "fit_time": fit_time,
        "predict_k": predict_k,
        "predict_time": predict_time
    }


def repeated_evaluation(X: np.ndarray, labels: np.ndarray, n_train: int, repeats: int, base_seed: int = 0, taus: tuple[float, ...] = DEFAULT_TAUS) -> list[dict]:
    """
    Ejecuta 'evaluate_split' múltiples veces con semillas consecutivas.

    Parameters
    ----------
    X : np.ndarray
        Matriz de imágenes vectorizadas (matriz de datos).
    labels : np.ndarray
        Vector con las etiquetas de identidad de cada imagen.
    n_train : int
        Número de imágenes por persona destinadas al conjunto de entrenamiento.
    repeats : int
        Cantidad de repeticiones independientes a ejecutar.
    base_seed : int, optional
        Semilla inicial, la repetición i utiliza 'base_seed + i'; por defecto: i = 0.
    taus : tuple[float, ...], optional
        Umbrales de varianza explicada acumulada a evaluar.

    Returns
    -------
    list[dict]
        Lista de 'repeats' elementos donde cada elemento es el diccionario retornado por 'evaluate_split'.
    """
    return [evaluate_split(X, labels, n_train, base_seed + rep, taus) for rep in range(repeats)]


def summarize(results: list[dict]) -> dict:
    """
    Resume una lista de evaluaciones repetidas mediante media y desviación estándar.

    Parameters
    ----------
    results : list[dict]
        Lista no vacía de diccionarios generados por 'repeated_evaluation'.

    Returns
    -------
    dict
        Diccionario con los datos estadísticos:
        'curve_mean', 'curve_std', 've_mean', 'pixel_tr', 'chance', 'k_tau', 'tr_tau', 'gap_tau', 'wins_tau', 'fit_time', 'predict_time' y 'pixel_time'.
        Expresados como tuplas '(media, std)' a excepción de: 'curve_mean', 'curve_std', 've_mean', 'chance' y 'wins_tau'.
        Especificaciones:
        - 'gap_tau[t]': diferencia pareada por división particular ('pixel_tr - tr_tau[t]'), es positiva si el 1-NN en píxeles supera a Eigenfaces.
        - 'wins_tau[t]': es la tupla '(1-NN en píxeles mejor, iguales, Eigenfaces mejor)'
    """
    taus: list[float] = list(results[0]["k_tau"])
    curves: np.ndarray = np.stack([r["curve"] for r in results])
    ves: np.ndarray = np.stack([r["ve"] for r in results])

    def ms(values: list[float]) -> tuple[float, float]:
        v = np.asarray(values, dtype = float)
        return float(v.mean()), (float(v.std(ddof = 1)) if len(v) > 1 else 0.0)

    def gaps(t: float) -> np.ndarray:
        return np.array([r["pixel_tr"] - r["tr_tau"][t] for r in results])

    def wins(t: float) -> tuple[int, int, int]:
        d: np.ndarray = gaps(t)
        return int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())   # Se aplica una "tolerancia" de 10^-12 antes de favorecer a algún método.

    return {
        "curve_mean": curves.mean(axis = 0),
        "curve_std": curves.std(axis = 0, ddof = 1) if len(results) > 1 else np.zeros(curves.shape[1]),
        "ve_mean": ves.mean(axis = 0),
        "pixel_tr": ms([r["pixel_tr"] for r in results]),
        "chance": results[0]["chance"],
        "k_tau": {t: ms([r["k_tau"][t] for r in results]) for t in taus},
        "tr_tau": {t: ms([r["tr_tau"][t] for r in results]) for t in taus},
        "gap_tau": {t: ms(list(gaps(t))) for t in taus},
        "wins_tau": {t: wins(t) for t in taus},
        "fit_time": ms([r["fit_time"] for r in results]),
        "predict_time": ms([r["predict_time"] for r in results]),
        "pixel_time": ms([r["pixel_time"] for r in results])
    }


def accuracy_vs_k_cosine(train_coords: np.ndarray, train_labels: np.ndarray, test_coords: np.ndarray, test_labels: np.ndarray) -> np.ndarray:
    """
    Tasa de reconocimiento para k = 1, ..., r con la distancia coseno, acumulada en una sola pasada.
    La similitud coseno entre dos vectores es <u, v> / (||u|| ||v||); el vecino más cercano es el de mayor similitud.
    Para cada k, el producto escalar y las normas solo usan las primeras k coordenadas.

    Parameters
    ----------
    train_coords : np.ndarray
        Matriz en la cual cada fila representa una imagen de entrenamiento y la columna i representa la coordenada de la eigenface i.
    train_labels : np.ndarray
        Vector en el cual la coordenada i representa la imagen i de train_coords (fila i).
    test_coords : np.ndarray
        Matriz en la cual cada fila representa una imagen de prueba y la columna i representa la coordenada de la eigenface i.
    test_labels : np.ndarray
        Vector en el cual la coordenada i representa la imagen i de test_coords (fila i).

    Returns
    -------
    acc : np.ndarray
        Vector con la tasa de reconocimiento con cada número de eigenfaces.
        Coordenada i: tasa de reconocimiento con i+1 eigenfaces.
    """
    n_test, r = test_coords.shape
    dot: np.ndarray = np.zeros((n_test, train_coords.shape[0]))
    sq_test: np.ndarray = np.zeros(n_test)
    sq_train: np.ndarray = np.zeros(train_coords.shape[0])
    acc: np.ndarray = np.empty(r)
    for i in range(r):
        a: np.ndarray = test_coords[:, i]
        b: np.ndarray = train_coords[:, i]
        dot += a[:, None] * b[None, :]
        sq_test += a * a
        sq_train += b * b
        sim: np.ndarray = dot / (np.sqrt(sq_test)[:, None] * np.sqrt(sq_train)[None, :] + 1e-300)
        pred: np.ndarray = train_labels[np.argmax(sim, axis = 1)]
        acc[i] = np.mean(pred == test_labels)
    return acc


def paired_gap(a: np.ndarray, b: np.ndarray) -> tuple[float, float, tuple[int, int, int]]:
    """
    Diferencia pareada a - b entre dos métodos evaluados en las mismas divisiones.

    Parameters
    ----------
    a : np.ndarray
        Tasa de reconocimiento del primer método en cada división.
    b : np.ndarray
        Tasa de reconocimiento del segundo método en las mismas divisiones (mismo orden).

    Returns
    -------
    tuple[float, float, tuple[int, int, int]]
        Media y desviación estándar muestral (ddof = 1) de a - b, y el número de divisiones en que gana a, empatan
        (diferencia menor que 1e-12 en valor absoluto) y gana b.
    """
    d: np.ndarray = np.asarray(a, dtype = float) - np.asarray(b, dtype = float)
    std: float = float(np.std(d, ddof = 1)) if len(d) > 1 else 0.0
    wins: tuple[int, int, int] = (int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum()))
    return float(np.mean(d)), std, wins