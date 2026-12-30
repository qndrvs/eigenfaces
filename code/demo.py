"""Demostración: reconoce una foto de prueba con Eigenfaces.

Uso (desde code/):  python demo.py --persona a --foto b
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces.data import load_dataset, stratified_split
from eigenfaces.evaluation import choose_k_by_variance
from eigenfaces.model import Eigenfaces, pairwise_sq_dists

CODE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo de reconocimiento facial.")
    parser.add_argument("--persona", type=int, required=True, help="1 a 40 (carpeta s1..s40)")
    parser.add_argument("--foto", type=int, required=True, help="1 a 10")
    args = parser.parse_args()
    if not (1 <= args.persona <= 40 and 1 <= args.foto <= 10): parser.error("--persona va de 1 a 40 y --foto de 1 a 10")

    X, labels, shape = load_dataset(CODE / "data" / "att_faces")
    train, test = stratified_split(labels, 5, np.random.default_rng(0))

    row = (args.persona - 1) * 10 + (args.foto - 1)
    if row not in test:
        fotos = [int(i % 10) + 1 for i in test if labels[i] == args.persona - 1]
        parser.error(f"La foto solicitada es de entrenamiento. Fotos de prueba de la persona {args.persona}: {fotos}")

    model = Eigenfaces().fit(X[train], labels[train])
    k = choose_k_by_variance(model.explained_variance_ratio_, 0.95)

    d2 = pairwise_sq_dists(model.transform(X[row], k), model.train_coords_[:, :k])
    near = train[np.argmin(d2)]
    pred = int(labels[near]) + 1
    ok = pred == args.persona
    color = "#16a34a" if ok else "#dc2626"

    fig, axes = plt.subplots(1, 2, figsize = (8, 5.6), dpi = 160)
    panels = [(row, f"Foto consultada\npersona {args.persona}, foto {args.foto}"), (near, f"Cara más cercana\npersona {pred}, foto {int(near % 10) + 1}")]
    for ax, (i, title) in zip(axes, panels):
        ax.imshow(X[i].reshape(shape), cmap = "gray", vmin = 0, vmax = 255)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Predicción: persona {pred} ({'acierto' if ok else 'fallo'}), k = {k}", color = color, fontsize = 16)
    fig.text(0.01, 0.01, "Imágenes: AT&T Laboratories Cambridge", fontsize = 8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))

    out = CODE / f"demo_p{args.persona}_f{args.foto}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Predicción: persona {pred} ({'acierto' if ok else 'fallo'}). Imagen: {out.name}")

    if shutil.which("explorer.exe"): subprocess.run(["explorer.exe", out.name], cwd = CODE, check = False)


if __name__ == "__main__":
    main()