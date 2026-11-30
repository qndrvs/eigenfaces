"""Utilidades compartidas por los scripts de experimentos."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

CODE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = CODE_DIR / "results"
DEFAULT_DATA = CODE_DIR / "data" / "att_faces"


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description = description)
    parser.add_argument("--data", type = Path, default = DEFAULT_DATA, help = "carpeta con s1, ..., s40, por defecto: code/data/att_faces")
    return parser

def save_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, "w", newline = "", encoding = "utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Guardado: {path}")