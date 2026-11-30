"""Primer experimento: una división 5/5 y la curva de reconocimiento contra k.

Uso (desde code/):  python -m experiments.run_single_split
"""
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces.data import load_dataset
from eigenfaces.evaluation import evaluate_split
from experiments.common import RESULTS_DIR, base_parser, save_csv


def main() -> None:
    # DEFINICIÓN DE ARGUMENTOS
    parser = base_parser("Una división aleatoria para las fotos de entrenamiento y prueba, con su respectiva curva TR contra k")
    parser.add_argument("--n-train", type = int, default = 5)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()

    # ENTRENAMIENTO Y PROCESOS
    X, labels, _ = load_dataset(args.data)
    res = evaluate_split(X, labels, args.n_train, args.seed)
    curve, ve = res["curve"], res["ve"]
    ks = np.arange(1, len(curve) + 1)

    save_csv(RESULTS_DIR / "single_split_curve.csv", ["k", "recognition_rate", "variance_explained"], zip(ks, curve, ve))

    # REALIZACIÓN DE LOS GRÁFICOS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (10, 3.8))
    ax1.plot(ks, curve, label = "Eigenfaces")
    ax1.axhline(res["pixel_tr"], color = "tab:orange", ls = "--", label = "Vecino más cercano en píxeles")
    ax1.axhline(res["chance"], color = "gray", ls = ":", label = "Azar")
    ax1.set_xlabel("k (número de eigenfaces)")
    ax1.set_ylabel("Tasa de reconocimiento")
    ax1.set_ylim(0, 1.02)
    ax1.legend(fontsize = 8)
    ax2.plot(ks, ve)
    for tau, k in res["k_tau"].items():
        ax2.axvline(k, color = "gray", ls = ":", lw = 0.8)
        ax2.annotate(f"τ = {tau}: k={k}", (k, tau), fontsize=7, xytext=(4, -12), textcoords = "offset points")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Varianza explicada VE(k)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "single_split_curve.png", dpi=200)
    plt.close(fig)

    # REPORTE EN CONSOLA
    print("\n==================== EJECUCIÓN EXITOSA ====================")
    print(
        f"DATOS DE EJECUCIÓN:\n"
        f"- División aleatoria: {args.n_train} de entrenamiento y {10 - args.n_train} de prueba (por persona)\n"
        f"- Semilla           : {args.seed}\n"
        f"- Datos usados      : N = {args.n_train * 40} imágenes de entrenamiento, {res['n_test']} de prueba.\n"
    )
    print(
        f"PROBABILIDADES SEGÚN MÉTODO USADO:\n"
        f"- Aleatorio                           : {res['chance']:.3f} ({(res['chance'] * 100):5.2f}%)\n"
        f"- Vecino más cercano en píxeles (1-NN): {res['pixel_tr']:.3f} ({(res['pixel_tr'] * 100):5.2f}%)\n"
        f"- Eigenfaces                          :"
    )
    for tau in res["k_tau"]: print(f"   * tau = {tau:.2f}: k = {res['k_tau'][tau]:3d}   =>   TR = {res['tr_tau'][tau]:.3f} ({(res['tr_tau'][tau] * 100):5.2f}%)")
    print(
        f"\nTIEMPOS MEDIDOS:\n"
        f"- Entrenamiento   : {res['fit_time']:.3f} s\n"
        f"- Media por imagen: {res['predict_time'] * 1e3:.3f} ms (k = {res['predict_k']}, total de imágenes: {res['n_test']})\n"
        f"- Método de 1-NN  : {res['pixel_time'] * 1e3:.3f} ms"
    )
    print(
        f"\nEXTRA:\n"
        f"- TR máxima de la curva: {curve.max():.3f} (k = {int(curve.argmax()) + 1})\n"
        f"Este k se eligió en base a la curva; por tanto, es una cota optimista."
        )

if __name__ == "__main__":
    main()