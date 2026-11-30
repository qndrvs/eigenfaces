"""Figuras: rostro promedio, primeras eigenfaces y reconstrucciones con distintos k.

Uso (desde code/):  python -m experiments.show_faces
"""
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces.data import load_dataset, stratified_split
from eigenfaces.model import Eigenfaces
from experiments.common import RESULTS_DIR, base_parser


def main() -> None:
    # DEFINICIÓN DE ARGUMENTOS
    parser = base_parser("Rostro promedio, eigenfaces y reconstrucciones")
    parser.add_argument("--n-train", type = int, default = 5)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()

    # PROCESO Y ENTRENAMIENTO
    X, labels, shape = load_dataset(args.data)
    train, test = stratified_split(labels, args.n_train, np.random.default_rng(args.seed))
    model = Eigenfaces().fit(X[train], labels[train])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # REALIZACIÓN DE GRÁFICOS
    # a. Rostro promedio y rosotros diferenciables
    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(3, 5)
    ax_mean = fig.add_subplot(gs[0, 2])
    ax_mean.imshow(model.mean_.reshape(shape), cmap="gray", vmin=0, vmax=255)
    ax_mean.set_title("Rostro promedio", fontsize=10, fontweight="bold")
    ax_mean.axis("off")
    sample_indices = range(0, 100, 10)
    for idx, img_i in enumerate(sample_indices):
        row = 1 + idx // 5
        col = idx % 5
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(X[img_i].reshape(shape), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Persona {labels[img_i] + 1}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mean_and_samples.png", dpi=200)
    plt.close(fig)

    # b. Primeras k eigenfaces
    fig, axes = plt.subplots(2, 4, figsize = (8, 5.2))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(model.components_[i].reshape(shape), cmap = "gray")
        ax.set_title(f"v{i + 1}  (VE={model.explained_variance_ratio_[i]:.1%})", fontsize = 8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eigenfaces.png", dpi = 200)
    plt.close(fig)

    # c. Imagen de prueba construída con k eigfendaces
    ks = sorted({k for k in (1, 5, 10, 25, 50, 100, model.n_components_) if k <= model.n_components_})
    x = X[test[0]]
    fig, axes = plt.subplots(1, len(ks) + 1, figsize = (1.6 * (len(ks) + 1), 2.4))
    axes[0].imshow(x.reshape(shape), cmap = "gray", vmin = 0, vmax = 255)
    axes[0].set_title("Original", fontsize = 8)
    for ax, k in zip(axes[1:], ks):
        rec = model.reconstruct(x, k)[0]
        ax.imshow(rec.reshape(shape), cmap = "gray", vmin = 0, vmax = 255)
        ax.set_title(f"k = {k}", fontsize = 8)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "reconstructions.png", dpi=200)
    plt.close(fig)

    # REPORTE EN CONSOLA
    print(f"Figuras guardadas en {RESULTS_DIR}")

if __name__ == "__main__":
    main()