"""Pruebas del modelo: cada teorema demostrado en el paper se verifica numéricamente."""
import numpy as np
import pytest

from eigenfaces.model import Eigenfaces, pairwise_sq_dists


@pytest.fixture
def fitted():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 40)) @ rng.normal(size=(40, 40))  # N = 12 imágenes, mn = 40
    return X, Eigenfaces().fit(X)


def test_eigenfaces_are_orthonormal(fitted):
    """V^T V = I."""
    _, model = fitted
    V = model.components_
    assert np.allclose(V @ V.T, np.eye(len(V)), atol=1e-10)


def test_X_tilde_V_equals_U_Sigma(fitted):
    """X~ V = U Sigma."""
    X, model = fitted
    Xc = X - model.mean_
    assert np.allclose(Xc @ model.components_.T, model.left_vectors_ * model.singular_values_, atol=1e-9)


def test_rank_is_at_most_N_minus_1(fitted):
    """1^T X~ = 0, por lo que r <= N - 1."""
    X, model = fitted
    Xc = X - model.mean_
    assert np.allclose(Xc.sum(axis=0), 0.0, atol=1e-10)
    S = np.linalg.svd(Xc, compute_uv=False)
    assert S[-1] < 1e-10 * S[0]
    assert model.n_components_ == len(X) - 1


def test_approximation_error_formula(fitted):
    """||X~ - X~_k||_F^2 = suma de sigma_i^2 para i > k."""
    X, model = fitted
    Xc = X - model.mean_
    S = model.singular_values_
    for k in (1, 3, 7, model.n_components_):
        Xk = model.reconstruct(X, k) - model.mean_
        err = np.linalg.norm(Xc - Xk, "fro") ** 2
        assert err == pytest.approx(np.sum(S[k:] ** 2), rel=1e-9, abs=1e-9)


def test_explained_variance_matches_error_ratio(fitted):
    """VE(k) = 1 - ||X~ - X~_k||_F^2 / ||X~||_F^2, creciente y con VE(r) = 1."""
    X, model = fitted
    Xc = X - model.mean_
    ve = model.explained_variance_ratio_
    for k in (1, 4, 8):
        Xk = model.reconstruct(X, k) - model.mean_
        ratio = np.linalg.norm(Xc - Xk, "fro") ** 2 / np.linalg.norm(Xc, "fro") ** 2
        assert ve[k - 1] == pytest.approx(1.0 - ratio, abs=1e-10)
    assert np.all(np.diff(ve) >= 0)
    assert ve[-1] == pytest.approx(1.0, abs=1e-12)


def test_distances_do_not_increase_under_projection(fitted):
    """||y - y'|| <= ||x - x'||."""
    _, model = fitted
    rng = np.random.default_rng(3)
    for _ in range(20):
        x, xp = rng.normal(size=(2, 40))
        full = np.linalg.norm(x - xp)
        for k in (1, 5, model.n_components_):
            d = np.linalg.norm(model.transform(x, k)[0] - model.transform(xp, k)[0])
            assert d <= full + 1e-10


def test_projection_matrix_is_an_orthogonal_projector(fitted):
    """P_k simétrica, idempotente, y z - P_k z ortogonal a las eigenfaces."""
    _, model = fitted
    rng = np.random.default_rng(4)
    for k in (2, 6):
        Vk = model.components_[:k]
        P = Vk.T @ Vk
        assert np.allclose(P, P.T, atol=1e-12)
        assert np.allclose(P @ P, P, atol=1e-10)
        z = rng.normal(size=40)
        assert np.allclose(Vk @ (z - P @ z), 0.0, atol=1e-10)


def test_squared_singular_values_are_eigenvalues_of_XtX(fitted):
    """sigma_i^2 coincide con los eigenvalores de X~^T X~ (aquí mn es pequeño y sí se puede)."""
    X, model = fitted
    Xc = X - model.mean_
    eig = np.sort(np.linalg.eigvalsh(Xc.T @ Xc))[::-1][: model.n_components_]
    assert np.allclose(model.singular_values_**2, eig, rtol=1e-8, atol=1e-8)


def test_transform_reconstruct_roundtrip(fitted):
    """Con todas las componentes, las imágenes de entrenamiento se reconstruyen exactas."""
    X, model = fitted
    assert np.allclose(model.reconstruct(X), X, atol=1e-9)
    assert np.allclose(model.transform(X), model.train_coords_, atol=1e-10)


def test_predict_on_separated_clusters():
    rng = np.random.default_rng(5)
    centers = rng.normal(scale=10.0, size=(4, 30))
    X = np.vstack([c + rng.normal(scale=0.5, size=(5, 30)) for c in centers])
    y = np.repeat(np.arange(4), 5)
    train = np.array([i for i in range(20) if i % 5 < 3])
    test = np.array([i for i in range(20) if i % 5 >= 3])
    model = Eigenfaces().fit(X[train], y[train])
    assert np.array_equal(model.predict(X[test], 3), y[test])


def test_errors():
    model = Eigenfaces()
    with pytest.raises(RuntimeError):
        model.transform(np.zeros((1, 4)))
    with pytest.raises(ValueError):
        model.fit(np.zeros(5))
    with pytest.raises(ValueError):
        model.fit(np.ones((4, 3)))           # sin variación
    rng = np.random.default_rng(0)
    m = Eigenfaces().fit(rng.normal(size=(6, 10)))
    with pytest.raises(ValueError):
        m.transform(np.zeros((1, 10)), k=0)
    with pytest.raises(ValueError):
        m.transform(np.zeros((1, 10)), k=6)  # r = N - 1 = 5
    with pytest.raises(RuntimeError):
        m.predict(np.zeros((1, 10)), 2)      # sin etiquetas


def test_pairwise_sq_dists_matches_direct():
    rng = np.random.default_rng(6)
    A, B = rng.normal(size=(5, 8)), rng.normal(size=(7, 8))
    direct = np.array([[np.sum((a - b) ** 2) for b in B] for a in A])
    assert np.allclose(pairwise_sq_dists(A, B), direct)