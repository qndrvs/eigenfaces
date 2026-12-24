"""Pruebas de la evaluación: curva, elección de k, líneas base y repeticiones."""
import numpy as np
import pytest

from eigenfaces.data import load_dataset
from eigenfaces.evaluation import (accuracy_vs_k, chance_accuracy, choose_k_by_variance, evaluate_split, pixel_nn_accuracy, repeated_evaluation, summarize, accuracy_vs_k_cosine, paired_gap)
from eigenfaces.model import Eigenfaces

def test_accuracy_vs_k_matches_brute_force():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(20, 6))
    ytr = np.repeat(np.arange(5), 4)
    test = rng.normal(size=(15, 6))
    yte = rng.integers(0, 5, size=15)
    acc = accuracy_vs_k(train, ytr, test, yte)
    assert acc.shape == (6,)
    for k in range(1, 7):
        pred = np.array([ytr[np.argmin(np.linalg.norm(train[:, :k] - t[:k], axis=1))] for t in test])
        assert acc[k - 1] == pytest.approx(np.mean(pred == yte))


def test_pixel_nn_accuracy_matches_brute_force():
    rng = np.random.default_rng(1)
    Xtr, ytr = rng.normal(size=(12, 9)), np.repeat(np.arange(4), 3)
    Xte, yte = rng.normal(size=(8, 9)), rng.integers(0, 4, size=8)
    pred = np.array([ytr[np.argmin(np.linalg.norm(Xtr - x, axis=1))] for x in Xte])
    assert pixel_nn_accuracy(Xtr, ytr, Xte, yte) == pytest.approx(np.mean(pred == yte))


def test_chance_and_choose_k():
    assert chance_accuracy(40) == pytest.approx(0.025)
    ve = np.array([0.5, 0.8, 0.9, 0.96, 1.0])
    assert choose_k_by_variance(ve, 0.90) == 3
    assert choose_k_by_variance(ve, 0.95) == 4
    assert choose_k_by_variance(ve, 0.99) == 5
    assert choose_k_by_variance(ve, 1.5) == 5  # ningún k alcanza: se usan todos


def test_evaluate_split_on_tiny_dataset(tiny_dataset_dir):
    X, labels, _ = load_dataset(tiny_dataset_dir, n_people=5, n_per_person=6)
    res = evaluate_split(X, labels, n_train=3, seed=0)
    assert res["n_test"] == 15
    assert res["curve"].shape == (14,)                           # r = N - 1 = 14
    assert res["ve"][-1] == pytest.approx(1.0)
    assert res["chance"] == pytest.approx(0.2)
    assert res["k_tau"][0.90] <= res["k_tau"][0.95] <= res["k_tau"][0.99]
    for tau, k in res["k_tau"].items():                          # TR(tau) es el valor de la curva en el k de ese umbral
        assert res["ve"][k - 1] >= tau and (k == 1 or res["ve"][k - 2] < tau)
        assert res["tr_tau"][tau] == res["curve"][k - 1]
    assert res["predict_k"] == res["k_tau"][0.95]
    assert res["curve"].max() >= 0.9 and res["pixel_tr"] >= 0.9  # imágenes sintéticas muy separables
    assert res["fit_time"] > 0 and res["predict_time"] > 0
    again = evaluate_split(X, labels, n_train=3, seed=0)
    assert np.array_equal(res["curve"], again["curve"])          # reproducible con la misma semilla


def test_repeated_evaluation_and_summary(tiny_dataset_dir):
    X, labels, _ = load_dataset(tiny_dataset_dir, n_people=5, n_per_person=6)
    results = repeated_evaluation(X, labels, n_train=3, repeats=4)
    assert [r["seed"] for r in results] == [0, 1, 2, 3]
    s = summarize(results)
    assert s["curve_mean"].shape == (14,) and s["curve_std"].shape == (14,)
    assert np.all(s["curve_std"] >= 0)
    assert 0.0 <= s["pixel_tr"][0] <= 1.0
    assert set(s["k_tau"]) == {0.90, 0.95, 0.99} and set(s["tr_tau"]) == {0.90, 0.95, 0.99}


def test_full_k_equals_pixel_nearest_neighbour():
    """A k = r las eigenfaces no pueden superar a los píxeles (Pitágoras).

    Los rostros de entrenamiento centrados están en el subespacio de las eigenfaces, así que
    ||x - x_i||^2 = ||P(x - mu) - (x_i - mu)||^2 + ||(I - P)(x - mu)||^2 y el último término no
    depende de i: el vecino más cercano es el mismo con o sin proyección.
    """
    rng = np.random.default_rng(7)
    X = 100.0 + 20.0 * rng.normal(size=(60, 200))                # 60 "imágenes" de 200 píxeles, sin estructura
    y = np.repeat(np.arange(12), 5)
    train = np.array([i for i in range(60) if i % 5 < 3])
    test = np.array([i for i in range(60) if i % 5 >= 3])
    model = Eigenfaces().fit(X[train], y[train])
    brute = np.array([y[train][np.argmin(np.linalg.norm(X[train] - x, axis=1))] for x in X[test]])
    assert np.array_equal(model.predict(X[test]), brute)         # mismas predicciones, no solo igual tasa
    curve = accuracy_vs_k(model.train_coords_, y[train], model.transform(X[test]), y[test])
    assert curve[-1] == pytest.approx(pixel_nn_accuracy(X[train], y[train], X[test], y[test]))


def test_summarize_uses_sample_std_ddof_1():
    base = {"n_train": 1, "seed": 0, "n_test": 1, "chance": 0.5, "ve": np.array([0.5, 1.0]),
            "k_tau": {0.9: 2, 0.95: 2, 0.99: 2}, "fit_time": 1.0, "predict_time": 1.0,
            "pixel_time": 1.0, "predict_k": 2}
    values = [0.2, 0.4, 0.9]
    results = [dict(base, curve=np.array([v, v]), pixel_tr=v, tr_tau={0.9: v, 0.95: v, 0.99: v})
               for v in values]
    s = summarize(results)
    assert s["pixel_tr"][1] == pytest.approx(np.std(values, ddof=1))
    assert s["tr_tau"][0.95][1] == pytest.approx(np.std(values, ddof=1))
    assert s["curve_std"][0] == pytest.approx(np.std(values, ddof=1))

def test_evaluate_split_tau_bookkeeping_on_noisy_data():
    """Con datos ruidosos la curva varía y los k de cada umbral son distintos: la prueba discrimina."""
    rng = np.random.default_rng(6)
    y = np.repeat(np.arange(8), 10)                  # 8 personas x 10 imágenes de 120 píxeles
    X = rng.normal(size=(8, 120))[y] + rng.normal(size=(80, 120)) * np.linspace(2.5, 0.3, 120)
    res = evaluate_split(X, y, n_train=5, seed=0)
    curve, ve, k_tau = res["curve"], res["ve"], res["k_tau"]

    # Condiciones que hacen sensible la prueba (si cambian los datos, se avisa aquí).
    assert k_tau[0.90] < k_tau[0.95] < k_tau[0.99]
    assert curve.min() < curve.max() and any(curve[k - 1] != curve[k - 2] for k in k_tau.values())

    for tau, k in k_tau.items():
        assert ve[k - 1] >= tau and ve[k - 2] < tau  # k es el menor con VE(k) >= tau
        assert res["tr_tau"][tau] == curve[k - 1]    # y TR(tau) es la curva exactamente en ese k
    assert res["predict_k"] == k_tau[0.95]           # el tiempo de predicción usa el umbral intermedio

def test_summarize_paired_gap_between_pixels_and_eigenfaces():
    """gap = píxeles - Eigenfaces por división: signo, std muestral (ddof=1) y recuento de divisiones."""
    base = {"n_train": 1, "seed": 0, "n_test": 1, "chance": 0.5, "ve": np.array([0.5, 1.0]),
            "k_tau": {0.9: 2, 0.95: 2, 0.99: 2}, "fit_time": 1.0, "predict_time": 1.0,
            "pixel_time": 1.0, "predict_k": 2, "curve": np.array([0.5, 0.5])}
    pixel = [0.9, 0.8, 0.7, 0.6]
    eigen = [0.8, 0.8, 0.9, 0.5]                     # diferencias: +0.1, 0.0, -0.2, +0.1
    results = [dict(base, pixel_tr=p, tr_tau={0.9: e, 0.95: e, 0.99: e}) for p, e in zip(pixel, eigen)]
    s = summarize(results)
    gap = np.array(pixel) - np.array(eigen)
    assert s["gap_tau"][0.95][0] == pytest.approx(gap.mean())
    assert s["gap_tau"][0.95][1] == pytest.approx(gap.std(ddof=1))
    assert s["wins_tau"][0.95] == (2, 1, 1)          # píxeles mejor, igual, Eigenfaces mejor

def test_accuracy_vs_k_cosine_matches_brute_force():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(20, 6))
    ytr = np.repeat(np.arange(5), 4)
    test = rng.normal(size=(15, 6))
    yte = rng.integers(0, 5, size=15)
    acc = accuracy_vs_k_cosine(train, ytr, test, yte)
    assert acc.shape == (6,)
    for k in range(1, 7):
        def cosine(u, v):
            return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
        pred = np.array([ytr[np.argmax([cosine(t[:k], x[:k]) for x in train])] for t in test])
        assert acc[k - 1] == pytest.approx(np.mean(pred == yte))


def test_cosine_with_all_components_equals_cosine_on_centered_pixels(tiny_dataset_dir):
    """Con k = r el vecino más cercano por coseno coincide con el de los píxeles centrados (Pitágoras)."""
    from eigenfaces.data import stratified_split
    from eigenfaces.model import Eigenfaces
    X, labels, _ = load_dataset(tiny_dataset_dir, n_people=5, n_per_person=6)
    tr, te = stratified_split(labels, 3, np.random.default_rng(0))
    model = Eigenfaces().fit(X[tr], labels[tr])
    acc = accuracy_vs_k_cosine(model.train_coords_, labels[tr], model.transform(X[te]), labels[te])
    xtr, xte = X[tr] - model.mean_, X[te] - model.mean_
    sim = (xte @ xtr.T) / (np.linalg.norm(xte, axis=1)[:, None] * np.linalg.norm(xtr, axis=1)[None, :])
    assert acc[-1] == pytest.approx(np.mean(labels[tr][np.argmax(sim, axis=1)] == labels[te]))


def test_paired_gap_sign_std_and_counts():
    a = np.array([0.9, 0.8, 0.7, 0.6, 0.1 + 0.2])
    b = np.array([0.8, 0.8, 0.9, 0.5, 0.3])      # a - b: +0.1, 0, -0.2, +0.1 y un empate con ruido de coma flotante
    mean, std, wins = paired_gap(a, b)
    assert mean == pytest.approx(np.mean(a - b))
    assert std == pytest.approx(np.std(a - b, ddof=1))
    assert wins == (2, 2, 1)                     # gana a, empatan, gana b