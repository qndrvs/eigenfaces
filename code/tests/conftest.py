"""Fixtures compartidas: un escritor de PGM y una base AT&T diminuta y sintética."""
import numpy as np
import pytest


@pytest.fixture
def write_pgm():
    def _write(path, arr, comment=None):
        arr = np.asarray(arr, dtype=np.uint8)
        h, w = arr.shape
        header = b"P5\n"
        if comment:
            header += b"# " + comment.encode() + b"\n"
        header += f"{w} {h}\n255\n".encode()
        path.write_bytes(header + arr.tobytes())

    return _write


@pytest.fixture
def tiny_dataset_dir(tmp_path, write_pgm):
    """5 personas x 6 imágenes de 12 x 16 píxeles, con la misma estructura que la base real."""
    rng = np.random.default_rng(0)
    h, w = 16, 12
    for person in range(5):
        base = rng.uniform(40, 215, size=(h, w))
        folder = tmp_path / f"s{person + 1}"
        folder.mkdir()
        for k in range(6):
            img = np.clip(base + rng.normal(0, 12, size=(h, w)), 0, 255).astype(np.uint8)
            write_pgm(folder / f"{k + 1}.pgm", img)
    return tmp_path