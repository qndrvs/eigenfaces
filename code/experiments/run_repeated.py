"""Repeticiones: media y desviación de la curva, k por varianza explicada, líneas base y tiempos.

Uso (desde code/):  python -m experiments.run_repeated --n-train 5 --repeats 20
"""
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces.data import load_dataset
from eigenfaces.evaluation import DEFAULT_TAUS, repeated_evaluation, summarize
from experiments.common import RESULTS_DIR, base_parser, save_csv


def main() -> None:
    # DEFINICIÓN DE ARGUMENTOS
    parser = base_parser("Divisiones aleatorias repetidas")
    parser.add_argument("--n-train", type = int, default = 5)
    parser.add_argument("--repeats", type = int, default = 20)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()

    # ENTRENAMIENTO Y PROCESOS
    X, labels, _ = load_dataset(args.data)
    results = repeated_evaluation(X, labels, args.n_train, args.repeats, args.seed, DEFAULT_TAUS)
    s = summarize(results)
    n = args.n_train
    ks = np.arange(1, len(s["curve_mean"]) + 1)

    # CREACIÓN DE ARCHIVOS .csv
    save_csv(RESULTS_DIR / f"repeated_curve_n{n}.csv", ["k", "rate_mean", "rate_std", "ve_mean"], zip(ks, s["curve_mean"], s["curve_std"], s["ve_mean"]))

    rows = [("chance", s["chance"], 0.0), ("pixel_nn_rate", *s["pixel_tr"])]
    for tau in DEFAULT_TAUS: rows += [(f"k_at_tau_{tau}", *s["k_tau"][tau]), (f"rate_at_tau_{tau}", *s["tr_tau"][tau])]
    rows += [("fit_time_s", *s["fit_time"]), ("predict_time_per_image_s", *s["predict_time"]), ("pixel_time_per_image_s", *s["pixel_time"])]
    save_csv(RESULTS_DIR / f"repeated_summary_n{n}.csv", ["metric", "mean", "std"], rows)
    save_csv(
        RESULTS_DIR / f"repeated_gap_n{n}.csv",
        ["tau", "gap_mean", "gap_std", "pixel_better", "equal", "eigenfaces_better"],
        [(tau, *s["gap_tau"][tau], *s["wins_tau"][tau]) for tau in DEFAULT_TAUS]
    )

    # REALIZACIÓN DE GRÁFICOS
    fig, ax = plt.subplots(figsize = (6.5, 4))
    ax.plot(ks, s["curve_mean"], label = f"Eigenfaces (media de {args.repeats} divisiones)")
    ax.fill_between(ks, s["curve_mean"] - s["curve_std"], s["curve_mean"] + s["curve_std"], alpha = 0.25)
    ax.axhline(s["pixel_tr"][0], color = "tab:orange", ls = "--", label = "Vecino más cercano en píxeles")
    ax.axhline(s["chance"], color = "gray", ls = ":", label = "Azar")
    for tau in DEFAULT_TAUS: ax.axvline(s["k_tau"][tau][0], color = "gray", ls = ":", lw = 0.8)
    ax.set_xlabel("k (número de eigenfaces)")
    ax.set_ylabel("Tasa de reconocimiento")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize = 8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"repeated_curve_n{n}.png", dpi = 200)
    plt.close(fig)

    # REPORTE EN CONSOLA
    semillas = ", ".join(str(args.seed + i) for i in range(args.repeats))
    print("\n==================== EJECUCIÓN EXITOSA ====================")
    print(
        f"DATOS DE EJECUCIÓN:\n"
        f"- Total de divisiones: {args.repeats}\n"
        f"- División aleatoria : {n} imágenes de entrenamiento y {10 - n} imágenes de prueba (por persona)\n"
        f"- Semillas           : {semillas}\n"
    )

    print(
        f"\nPROBABILIDADES SEGÚN MÉTODO USADO: (media ± desviación estándar)\n"
        f"- Aleatorio                           : {s['chance']:.3f}\n"
        f"- Vecino más cercano en píxeles (1-NN): {s['pixel_tr'][0]:.3f} ± {s['pixel_tr'][1]:.3f}\n"
        f"- Eigenfaces                          :"
    )
    for tau in DEFAULT_TAUS:
        k_m, k_s = s["k_tau"][tau]
        t_m, t_s = s["tr_tau"][tau]
        print(f"    * tau = {tau:.2f}: k = {k_m:5.1f} ± {k_s:.1f}   =>   TR = {t_m:.3f} ± {t_s:.3f}")
    print(
        f"\nDIFERENCIA PAREADA ('1-NN en píxeles' - 'Eigenfaces'):\n"
        f"Se refiere a la diferencia entre las medias de la tasa de reconocimiento de los métodos en mención.\n"
        f"Los datos presentados son en relación al conjunto de las diferencias pareadas para cada división en particular.\n"
        f"- Formato de Salida   :\n"
        f"    * tau = <valor>: media ± desviación estándar (1-NN en píxeles es mejor, son iguales, Eigenfaces es mejor)\n"
        f"- Repeticiones totales: {args.repeats}\n"
        f"- Resultados:"
    )
    for tau in DEFAULT_TAUS:
        g_m, g_s = s["gap_tau"][tau]
        w_p, w_e, w_k = s["wins_tau"][tau]
        print(f"    * tau = {tau:.2f}: {g_m:+.4f} ± {g_s:.4f} ({w_p}, {w_e}, {w_k})")
    print(
        f"\nTIEMPOS MEDIDOS:\n"
        f"- Entrenamiento   : {s['fit_time'][0]:.3f} ± {s['fit_time'][1]:.3f} s\n"
        f"- Media por imagen: {s['predict_time'][0] * 1e3:.3f} ms\n"
        f"- Método de 1-NN  : {s['pixel_time'][0] * 1e3:.3f} ms"
    )


if __name__ == "__main__":
    main()