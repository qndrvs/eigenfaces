"""Distancia coseno frente a euclídea en las coordenadas de Eigenfaces, con divisiones repetidas.

Uso (desde code/):  python -m experiments.run_cosine --n-train 5 --repeats 20
"""
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces.data import load_dataset, stratified_split
from eigenfaces.evaluation import DEFAULT_TAUS, accuracy_vs_k, accuracy_vs_k_cosine, choose_k_by_variance, paired_gap
from eigenfaces.model import Eigenfaces
from experiments.common import RESULTS_DIR, base_parser, save_csv


def main() -> None:
    # DEFINICIÓN DE ARGUMENTOS
    parser = base_parser("Distancia coseno frente a euclídea (divisiones repetidas)")
    parser.add_argument("--n-train", type = int, default = 5)
    parser.add_argument("--repeats", type = int, default = 20)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()

    # ENTRENAMIENTO Y PROCESOS
    X, labels, _ = load_dataset(args.data)
    euc, cos, ks = [], [], []
    for rep in range(args.repeats):
        tr, te = stratified_split(labels, args.n_train, np.random.default_rng(args.seed + rep))
        model = Eigenfaces().fit(X[tr], labels[tr])
        test_coords = model.transform(X[te])
        euc.append(accuracy_vs_k(model.train_coords_, labels[tr], test_coords, labels[te]))
        cos.append(accuracy_vs_k_cosine(model.train_coords_, labels[tr], test_coords, labels[te]))
        ks.append({tau: choose_k_by_variance(model.explained_variance_ratio_, tau) for tau in DEFAULT_TAUS})
    euc, cos = np.stack(euc), np.stack(cos)
    n = args.n_train
    kk = np.arange(1, euc.shape[1] + 1)

    # CREACIÓN DE ARCHIVOS .csv
    save_csv(RESULTS_DIR / f"cosine_curve_n{n}.csv", ["k", "euclidean_mean", "euclidean_std", "cosine_mean", "cosine_std"], zip(kk, euc.mean(axis = 0), euc.std(axis = 0, ddof = 1), cos.mean(axis = 0), cos.std(axis = 0, ddof = 1)))
    rows = []
    for tau in DEFAULT_TAUS:
        e = np.array([euc[i][ks[i][tau] - 1] for i in range(args.repeats)])
        c = np.array([cos[i][ks[i][tau] - 1] for i in range(args.repeats)])
        g_m, g_s, w = paired_gap(c, e)
        rows.append((tau, e.mean(), e.std(ddof = 1), c.mean(), c.std(ddof = 1), g_m, g_s, *w))
    save_csv(RESULTS_DIR / f"cosine_summary_n{n}.csv", ["tau", "euclidean_mean", "euclidean_std", "cosine_mean", "cosine_std", "gap_mean", "gap_std", "cosine_better", "equal", "euclidean_better"], rows)

    # FIGURA (gráfico)
    fig, ax = plt.subplots(figsize = (7, 4.2))
    for curve, label in ((euc, "Distancia euclídea"), (cos, "Distancia coseno")):
        m, sd = curve.mean(axis = 0), curve.std(axis = 0, ddof = 1)
        ax.plot(kk, m, label = label)
        ax.fill_between(kk, m - sd, m + sd, alpha = 0.2)
    ax.set_xlabel("k (número de eigenfaces)")
    ax.set_ylabel("Tasa de reconocimiento")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize = 8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"cosine_curve_n{n}.png", dpi = 200)
    plt.close(fig)
    print(f"Guardado: {RESULTS_DIR / f'cosine_curve_n{n}.png'}")

    # REPORTE EN CONSOLA
    semillas = ", ".join(str(args.seed + i) for i in range(args.repeats))
    print("\n==================== DISTANCIA COSENO FRENTE A EUCLÍDEA ====================")
    print(
        f"Eigenfaces con k elegido por varianza explicada (media ± desviación estándar).\n"
        f"DATOS DE EJECUCIÓN:\n"
        f"- Total de divisiones: {args.repeats}\n"
        f"- División aleatoria : {n} imágenes de entrenamiento y {10 - n} imágenes de prueba (por persona)\n"
        f"- Semillas           : {semillas}\n"
        f"- Resultados         :"
    )
    for r in rows:
        print(f"    * tau = {r[0]:.2f}: euclídea {r[1]:.3f} ± {r[2]:.3f} y coseno {r[3]:.3f} ± {r[4]:.3f}")
    print(
        f"\nDIFERENCIA PAREADA (coseno - euclídea):\n"
        f"Se refiere a la diferencia entre las medias de la tasa de reconocimiento de los métodos en mención.\n"
        f"Los datos presentados son en relación al conjunto de las diferencias pareadas para cada división en particular.\n"
        f"- Formato de Salida   :\n"
        f"    * tau = <valor>: media ± desviación estándar (coseno es mejor, son iguales, euclídea es mejor)\n"
        f"- Repeticiones totales: {args.repeats}\n"
        f"- Resultados:"
    )
    for r in rows:
        print(f"    * tau = {r[0]:.2f}: {r[5]:+.4f} ± {r[6]:.4f} ({r[7]}, {r[8]}, {r[9]})")

if __name__ == "__main__":
    main()