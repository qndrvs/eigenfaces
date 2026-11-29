"""Pruebas de la carga de datos: lector PGM, load_dataset y partición."""
from pathlib import Path

import numpy as np
import pytest

from eigenfaces.data import load_dataset, read_pgm, stratified_split

REAL_DATA = Path(__file__).resolve().parents[1] / "data" / "att_faces"


def test_read_pgm_values_and_shape(tmp_path, write_pgm):
    arr = (np.arange(12, dtype=np.uint8).reshape(3, 4)) * 20
    write_pgm(tmp_path / "a.pgm", arr)
    out = read_pgm(tmp_path / "a.pgm")
    assert out.shape == (3, 4)  # (alto, ancho)
    assert out.dtype == np.uint8
    assert np.array_equal(out, arr)


def test_read_pgm_header_with_comment(tmp_path, write_pgm):
    arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    write_pgm(tmp_path / "a.pgm", arr, comment="creado por una prueba")
    assert np.array_equal(read_pgm(tmp_path / "a.pgm"), arr)


def test_read_pgm_pixels_that_look_like_whitespace(tmp_path, write_pgm):
    # Valores 10 (salto de línea), 32 (espacio), 13, 35 ('#') y 9 (tabulador) son píxeles.
    arr = np.array([[10, 32, 13], [35, 9, 255]], dtype=np.uint8)
    write_pgm(tmp_path / "a.pgm", arr)
    assert np.array_equal(read_pgm(tmp_path / "a.pgm"), arr)


def test_read_pgm_matches_pillow(tiny_dataset_dir):
    # Verificación independiente: Pillow lee el mismo PGM con otro código.
    Image = pytest.importorskip("PIL.Image")
    paths = sorted(tiny_dataset_dir.glob("s*/*.pgm"))
    assert len(paths) == 30
    for path in paths:
        with Image.open(path) as im:
            assert im.mode == "L"
            assert np.array_equal(np.asarray(im), read_pgm(path))


def test_read_pgm_matches_pillow_whitespace_pixels(tmp_path, write_pgm):
    Image = pytest.importorskip("PIL.Image")
    arr = np.array([[10, 32, 13], [35, 9, 255]], dtype=np.uint8)
    write_pgm(tmp_path / "a.pgm", arr)
    with Image.open(tmp_path / "a.pgm") as im:
        assert np.array_equal(np.asarray(im), read_pgm(tmp_path / "a.pgm"))


def test_read_pgm_rejects_wrong_magic(tmp_path):
    (tmp_path / "a.pgm").write_bytes(b"P2\n2 2\n255\n" + bytes(4))
    with pytest.raises(ValueError, match="P5"):
        read_pgm(tmp_path / "a.pgm")


def test_read_pgm_rejects_truncated_pixels(tmp_path):
    (tmp_path / "a.pgm").write_bytes(b"P5\n4 4\n255\n" + bytes(5))
    with pytest.raises(ValueError, match="incompletos"):
        read_pgm(tmp_path / "a.pgm")


def test_read_pgm_rejects_16_bit(tmp_path):
    (tmp_path / "a.pgm").write_bytes(b"P5\n2 2\n65535\n" + bytes(8))
    with pytest.raises(ValueError, match="8 bits"):
        read_pgm(tmp_path / "a.pgm")


def test_read_pgm_rejects_incomplete_header(tmp_path):
    (tmp_path / "a.pgm").write_bytes(b"P5\n4")
    with pytest.raises(ValueError, match="incompleto"):
        read_pgm(tmp_path / "a.pgm")


def test_load_dataset_tiny(tiny_dataset_dir):
    X, labels, shape = load_dataset(tiny_dataset_dir, n_people=5, n_per_person=6)
    assert shape == (16, 12)
    assert X.shape == (30, 16 * 12)
    assert X.dtype == np.float64
    assert np.array_equal(np.bincount(labels), np.full(5, 6))
    # La fila 7 es la imagen 2 de la persona 2 (s2/2.pgm), vectorizada por filas.
    expected = read_pgm(tiny_dataset_dir / "s2" / "2.pgm").reshape(-1)
    assert np.array_equal(X[7], expected)
    assert np.array_equal(X[7].reshape(shape), read_pgm(tiny_dataset_dir / "s2" / "2.pgm"))


def test_load_dataset_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "no_existe")


def test_load_dataset_missing_image(tiny_dataset_dir):
    (tiny_dataset_dir / "s3" / "4.pgm").unlink()
    with pytest.raises(FileNotFoundError, match="s3"):
        load_dataset(tiny_dataset_dir, n_people=5, n_per_person=6)


def test_stratified_split_counts_and_disjoint():
    labels = np.repeat(np.arange(5), 6)
    train, test = stratified_split(labels, 4, np.random.default_rng(0))
    assert len(train) == 5 * 4 and len(test) == 5 * 2
    assert set(train).isdisjoint(set(test))
    assert set(train) | set(test) == set(range(30))
    assert np.array_equal(np.bincount(labels[train]), np.full(5, 4))
    assert np.array_equal(np.bincount(labels[test]), np.full(5, 2))
    assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)


def test_stratified_split_is_reproducible():
    labels = np.repeat(np.arange(5), 6)
    a = stratified_split(labels, 3, np.random.default_rng(7))
    b = stratified_split(labels, 3, np.random.default_rng(7))
    c = stratified_split(labels, 3, np.random.default_rng(8))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_stratified_split_rejects_invalid_n_train():
    labels = np.repeat(np.arange(3), 6)
    for bad in (0, 6, 7):
        with pytest.raises(ValueError):
            stratified_split(labels, bad, np.random.default_rng(0))


@pytest.mark.skipif(not REAL_DATA.is_dir(), reason="La base AT&T no está en code/data/att_faces")
def test_real_dataset():
    X, labels, shape = load_dataset(REAL_DATA)
    assert shape == (112, 92)
    assert X.shape == (400, 10304)
    assert X.dtype == np.float64
    assert np.array_equal(np.bincount(labels), np.full(40, 10))
    assert X.min() >= 0 and X.max() <= 255
    assert np.array_equal(X[0].reshape(shape), read_pgm(REAL_DATA / "s1" / "1.pgm"))


@pytest.mark.skipif(not REAL_DATA.is_dir(), reason="La base AT&T no está en code/data/att_faces")
def test_real_dataset_matches_pillow():
    # Las 400 imágenes: nuestro lector frente a Pillow (verificación independiente).
    Image = pytest.importorskip("PIL.Image")
    paths = sorted(REAL_DATA.glob("s*/*.pgm"))
    assert len(paths) == 400
    for path in paths:
        with Image.open(path) as im:
            assert np.array_equal(np.asarray(im), read_pgm(path)), path
