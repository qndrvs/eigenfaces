"""Barrido del tamaño del entrenamiento: operación con cantidades diferentes de datos

Uso (desde code/):  python -m experiments.run_sweep --repeats 20
"""
import matplotlib.pyplot as plt

from eigenfaces.data import load_dataset
from eigenfaces.evaluation import DEFAULT_TAUS, chance_accuracy, repeated_evaluation, summarize
from experiments.common import RESULTS_DIR, base_parser, save_csv


def main() -> None:
    """Ejecuta un barrido sobre distintos tamaños de entrenamiento por persona."""
    # DEFINICIÓN DE ARGUMENTOS
    parser = base_parser("TR contra el número de imágenes de entrenamiento por persona")
    parser.add_argument("--repeats", type = int, default = 20)
    parser.add_argument("--n-train-list", type = int, nargs = "+", default = [2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--tau", type = float, default = 0.95, choices = DEFAULT_TAUS)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()

    # ENTRENAMIENTO, PROCESOS Y REPORTE EN CONSOLA
    X, labels, _ = load_dataset(args.data)
    rows: list[tuple] = []

    print("\n==================== BARRIDO DE TAMAÑO DE ENTRENAMIENTO ====================")
    print(
        f"DATOS DE EJECUCIÓN:\n"
        f"- Puntos : {", ".join(str(i) for i in args.n_train_list)}\n"
        f"- Semilla: {args.seed}\n"
        f"- Umbral : tau = {args.tau:.2f}\n"
    )

    print("EJECUCIONES:")
    i: int = 1
    for n in args.n_train_list:
        s = summarize(repeated_evaluation(X, labels, n, args.repeats, args.seed, DEFAULT_TAUS))
        k_m, k_s = s["k_tau"][args.tau]
        t_m, t_s = s["tr_tau"][args.tau]
        p_m, p_s = s["pixel_tr"]
        g_m, g_s = s["gap_tau"][args.tau]
        w_p, w_e, w_k = s["wins_tau"][args.tau]
        rows.append((n, k_m, t_m, t_s, p_m, p_s, s["fit_time"][0], g_m, g_s, w_p, w_e, w_k))
        print(
            f"EJECUCIÓN {i}:\n"
            f"Configuración: {n} imágenes de entrenamiento por persona ({n * 40:3d} fotos totales)\n"
            f"Entrenamiento: {s['fit_time'][0]:.2f} s\n"
            f"Tasas de reconocimiento:\n"
            f"- Eigenfaces        : {t_m:.3f} ± {t_s:.3f} (k = {k_m:5.1f} ± {k_s:4.1f})\n"
            f"- Método 1-NN       : {p_m:.3f} ± {p_s:.3f}\n"
            f"- Diferencia pareada: {g_m:+.4f} ± {g_s:.4f} ({w_p}, {w_e}, {w_k})\n"
        )
        i += 1

    # CREACIÓN DE ARCHIVO .csv
    save_csv(
        RESULTS_DIR / "sweep_train_size.csv",
        [
            "n_train",
            f"k_at_tau_{args.tau}",
            "eigenfaces_rate_mean",
            "eigenfaces_rate_std",
            "pixel_rate_mean",
            "pixel_rate_std",
            "fit_time_s",
            "gap_mean",
            "gap_std",
            "pixel_better",
            "equal",
            "eigenfaces_better"
        ],
        rows
    )

    # REALIZACIÓN DE GRÁFICOS
    ns = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize = (6, 4))
    ax.errorbar(ns, [r[2] for r in rows], yerr=[r[3] for r in rows], marker = "o", capsize=3, label = f"Eigenfaces (τ = {args.tau})")
    ax.errorbar(ns, [r[4] for r in rows], yerr=[r[5] for r in rows], marker = "s", capsize=3, ls="--", color = "tab:orange", label = "Vecino más cercano en píxeles")
    ax.axhline(chance_accuracy(len(set(labels))), color = "gray", ls=":", label = "Azar")
    ax.set_xlabel("Imágenes de entrenamiento por persona")
    ax.set_ylabel("Tasa de reconocimiento")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sweep_train_size.png", dpi = 200)
    plt.close(fig)

    print(f"\nTabla guardada en: {RESULTS_DIR / 'sweep_train_size.csv'}")
    print(f"Gráfico guardado en: {RESULTS_DIR / 'sweep_train_size.png'}")


if __name__ == "__main__":
    main()