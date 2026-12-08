"""Modelo Eigenfaces: centrado, SVD delgada, proyección y clasificación."""
import numpy as np


def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Calcula las distancias euclídeas al cuadrado entre cada fila de A y cada fila de B.
    Emplea la expansión algebraica: ||a - b||^2 = ||a||^2 + ||b||^2 - 2(a)(b)

    Parameters
    ----------
    A : np.ndarray
        Matriz de forma '(n_A, d)' con los primeros vectores fila.
    B : np.ndarray
        Matriz de forma '(n_B, d)' con los segundos vectores fila.

    Returns
    -------
    np.ndarray
        Matriz de forma '(n_A, n_B)' donde la entrada '(i, j)' contiene '||A[i] - B[j]||^2 >= 0'.

    Raises
    ------
    ValueError
        'A' y 'B' no tienen dimensiones compatibles para el producto matricial.
    """
    d2: np.ndarray = (A * A).sum(axis = 1)[:, None] + (B * B).sum(axis = 1)[None, :] - 2.0 * (A @ B.T)#
    return np.maximum(d2, 0.0)


class Eigenfaces:
    """
    Modelo de reconocimiento facial mediante Eigenfaces.

    Implementa el centrado de datos, la descomposición en valores singulares
    delgada (SVD), la proyección al subespacio de dimensión 'k', la reconstrucción
    de imágenes y la clasificación por vecino más cercano (1-NN).

    Attributes
    ----------
    mean_ : np.ndarray
        Rostro promedio del conjunto de entrenamiento, forma '(mn, )'.
    n_components_ : int
        Rango efectivo 'r = min(N - 1, mn)' de componentes principales extraídas.
    singular_values_ : np.ndarray
        Valores singulares ordenados 'sigma_1 >= ... >= sigma_r', forma '(r, )'.
    components_ : np.ndarray
        Vectores propios (eigenfaces 'v_i') almacenados como filas, forma '(r, mn)'.
    left_vectors_ : np.ndarray
        Vectores singulares izquierdos 'u_i', forma '(N, r)'.
    explained_variance_ratio_ : np.ndarray
        Varianza explicada acumulada 'VE(k)' para 'k = 1..r', forma '(r, )'.
    train_coords_ : np.ndarray
        Coordenadas de las imágenes de entrenamiento proyectadas, forma '(N, r)'.
    train_labels_ : np.ndarray | None
        Etiquetas de identidad de las imágenes de entrenamiento, forma '(N, )' o 'None' si no se proporcionaron etiquetas al llamar a 'fit'.

    Raises
    ------
    ValueError
        Al llamar a 'fit' si 'X' no es una matriz, tiene menos de 2 imágenes o carece de varianza.
        Al pasar un 'k' fuera del rango '[1, n_components_]'.
    RuntimeError
        Se llama a 'eigenfaces', 'transform', 'reconstruct' o 'predict' antes de entrenar con 'fit'.
        Se llama a 'predict' sin haber pasado 'labels'.
    """

    def fit(self, X: np.ndarray, labels: np.ndarray | None = None) -> "Eigenfaces":
        X: np.ndarray = np.asarray(X, dtype=np.float64)
        if X.ndim != 2: raise ValueError("X debe ser una matriz (n_imágenes, n_píxeles)")

        n, p = X.shape
        if n < 2: raise ValueError("Se necesitan al menos 2 imágenes.")

        # 1. Rostro promedio y centrado de datos
        self.mean_ = X.mean(axis = 0)
        X_tilde = X - self.mean_

        # 2. SVD económica, recorte al rango efectivo r = min(N - 1, mn)
        U, S, Vt = np.linalg.svd(X_tilde, full_matrices=False)
        r: int = min(n - 1, p)
        self.n_components_ = r
        self.singular_values_ = S[:r]
        self.components_ = Vt[:r]
        self.left_vectors_ = U[:, :r]

        # 3. Varianza explicada acumulada VE(k)
        energy: np.ndarray = self.singular_values_ ** 2
        total: float = energy.sum()
        if total == 0.0: raise ValueError("Los datos no tienen variación, todas las imágenes son iguales.")
        self.explained_variance_ratio_: np.ndarray = np.cumsum(energy) / total

        # 4. Coordenadas de entrenamiento y etiquetas
        self.train_coords_ = X_tilde @ self.components_.T
        self.train_labels_ = None if labels is None else np.asarray(labels)

        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"): raise RuntimeError("Primero hay que realizar fit().")

    def _check_k(self, k: int | None) -> int:
        self._check_fitted()
        if k is None: return self.n_components_
        if not 1 <= k <= self.n_components_: raise ValueError(f"'k' debe estar entre 1 y {self.n_components_}: {k}")
        return k

    def eigenfaces(self, k: int | None = None) -> np.ndarray:
        # Las primeras k eigenfaces como filas, forma (k, mn).
        k_val = self._check_k(k)
        return self.components_[:k_val]

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        # Coordenadas y = V_k^T (x - media) de cada fila de X, forma (n, k).
        k: int = self._check_k(k)
        X: np.ndarray = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return (X - self.mean_) @ self.components_[:k].T

    def reconstruct(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        # Reconstrucción con k eigenfaces: media + P_k (x - media).
        k: int = self._check_k(k)
        return self.mean_ + self.transform(X, k) @ self.components_[:k]

    def predict(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        # Identidad de cada fila de X: la del rostro de entrenamiento más cercano.
        k: int = self._check_k(k)
        if self.train_labels_ is None: raise RuntimeError("Para predecir hay que llamar a fit(X, labels).")
        coords: np.ndarray = self.transform(X, k)
        d2: np.ndarray = pairwise_sq_dists(coords, self.train_coords_[:, :k])
        return self.train_labels_[np.argmin(d2, axis = 1)]