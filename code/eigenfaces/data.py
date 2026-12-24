"""Carga de la base AT&T Database of Faces (imágenes PGM) como vectores."""
from pathlib import Path

import numpy as np

_WHITESPACE = b" \t\r\n\x0b\x0c"


def _next_token(data: bytes, pos: int = 0) -> tuple[bytes, int]:
    """
    Devuelve el siguiente campo del encabezado y la posición justo después de él.

    Parameters
    ----------
    data : bytes
        Data a analizar.
    pos : int
        Posición inicial.

    Raises
    ------
    ValueError
        Si en caso se alcanza el final de 'data' sin haber encontrado data útil.

    Returns
    -------
    data[start:pos] : bytes
        Data útil encontrada.
    pos : int
        indice posterior al token.
    """
    n: int = len(data)

    # SALTAR ESPACIOS Y COMENTARIOS
    while pos < n:
        if data[pos] in _WHITESPACE: pos += 1
        elif data[pos] == ord("#"):
            while (pos < n) and (data[pos] not in b"\n\r"): pos += 1
        else: break

    # INDEXAR PRIMER CAMPO ÚTIL
    start: int = pos
    while pos < n and data[pos] not in _WHITESPACE: pos += 1
    if start == pos: raise ValueError("Encabezado PGM incompleto")

    return data[start:pos], pos

def read_pgm(path: str | Path) -> np.ndarray:
    """
    Lee un PGM binario de 8 bits y devuelve un arreglo uint8 de forma (alto, ancho).
    
    Parameters
    ----------
    path : str | Path
        Ruta del archivo a analizar.
    
    Raises
    ------
    ValueError
        'magic' es distinto a 'P5', es decir, la imagen no es a escala de grises.
        'maxval' no está 0 y 256 (excluyendo límites).
        La información que queda de 'data' no alcanza para cumplir con el total de píxeles necesarios.

    """
    data: bytes = Path(path).read_bytes()

    magic, pos = _next_token(data)
    if magic != b"P5": raise ValueError(f"No es un PGM binario P5 (escala de grises): {path}")

    width_b, pos = _next_token(data, pos)
    height_b, pos = _next_token(data, pos)
    maxval_b, pos = _next_token(data, pos)

    width, height, maxval = int(width_b), int(height_b), int(maxval_b)

    if not 0 < maxval < 256: raise ValueError(f"Solo se admiten PGM de 8 bits (maxval = {maxval}): {path}")

    pos += 1
    if len(data) - pos < width * height: raise ValueError(f"Datos de píxeles incompletos: {path}")

    pixels: np.ndarray = np.frombuffer(data, dtype = np.uint8, count = width * height, offset = pos)
    return pixels.reshape(height, width).copy()

def load_dataset(root: str | Path, n_people: int = 40, n_per_person: int = 10) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """
    Carga la base como matriz de datos X (una imagen vectorizada por fila).

    Parameters
    ----------
    root : str | Path
        Directorio de las imágenes a vectorizar.
        Estructura esperada dentro de 'root': root/s1/1.pgm ... root/s{n_people}/{n_per_person}.pgm
    n_people : int
        Número de personas.
    n_per_person : int
        Número de fotos por persona.

    Raises
    ------
    FileNotFoundError
        'root' no existe como una carpeta.
        Al momento de buscar entre las imágenes de la carpeta, no encuentra una imagen.
    ValueError
        Tamaños de imágenes distintos.

    Returns
    -------
    X : np.ndarray
        Matriz de datos, cada fila es la concatenación de las filas cada imagen.
    np.array(labels, dtype = np.int64) : np.ndarray
        Vector de identificadores, cada elemento es el identificador de cada persona, [0, 1, 2, ..., n_people - 1].
    shape : tuple[int, int]
        Dimensiones de la representación matricial de cada imagen.
    """
    root: Path = Path(root)
    if not root.is_dir(): raise FileNotFoundError(f"No existe la carpeta de datos: {root}")

    images, labels = [], []
    shape = None
    for person in range(n_people):
        for k in range(n_per_person):
            path: Path = root / f"s{person + 1}" / f"{k + 1}.pgm"
            if not path.is_file(): raise FileNotFoundError(f"Falta la imagen: {path}")

            img = read_pgm(path)
            if shape is None: shape = img.shape           # En la primera iteración marcamos un tamaño estándar.

            elif img.shape != shape: raise ValueError(f"Tamaño distinto al resto ({img.shape} vs {shape}): {path}")
            images.append(img.reshape(-1))                # Proceso de vectorización de cada imagen, vec(A).
            labels.append(person)

    # float64 ANTES de cualquier resta, con uint8: 5 - 10 = 251.
    X: np.ndarray = np.stack(images).astype(np.float64)   # Matriz de datos
    return X, np.array(labels, dtype = np.int64), shape

def stratified_split(labels: np.ndarray, n_train: int, rng: np.random.Generator,) -> tuple[np.ndarray, np.ndarray]:
    """
    Divide los índices de 'labels' en entrenamiento y prueba de forma estratificada.

    De cada persona elige al azar 'n_train' imágenes para entrenamiento
    y deja el resto para prueba (sección III.B del paper).

    Parameters
    ----------
    labels : np.ndarray
        Vector con la identidad de cada imagen.
    n_train : int
        Número de imágenes por persona destinadas a entrenamiento.
    rng : np.random.Generator
        Generador pseudoaleatorio para reproducibilidad.

    Raises
    ------
    ValueError
        `labels` no es un vector.
        `n_train` no está estrictamente entre 1 y el número de muestras disponibles para alguna persona.

    Returns
    -------
    train_idx : np.ndarray
        Índices de fila seleccionados para entrenamiento.
    test_idx : np.ndarray
        Índices de fila seleccionados para prueba.
    """
    if labels.ndim != 1: raise ValueError("'labels' debe ser un vector unidimensional.")

    train_idx, test_idx = [], []

    for person in np.unique(labels):
        idx = np.where(labels == person)[0]
        if not 0 < n_train < len(idx):  raise ValueError(f"'n_train' inválido para {len(idx)} imágenes de la persona {person}: {n_train}")
        
        perm = rng.permutation(idx)
        train_idx.append(perm[:n_train])
        test_idx.append(perm[n_train:])

    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(test_idx))