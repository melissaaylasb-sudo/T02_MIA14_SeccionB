"""Ejecuta y guarda los cuadernos parciales desde un kernel limpio."""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "07": ROOT / "notebooks/07_Analisis_Exploratorio_Parcial.ipynb",
    "08": ROOT / "notebooks/08_Ingenieria_Caracteristicas_Arboles.ipynb",
    "09": ROOT / "notebooks/09_Arboles_Baseline_Importancia_Tuning.ipynb",
    "10": ROOT / "notebooks/10_Avance_Optimizacion_Reproducibilidad.ipynb",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebooks", nargs="*", choices=NOTEBOOKS.keys())
    selected = parser.parse_args().notebooks or list(NOTEBOOKS)
    for key in selected:
        path = NOTEBOOKS[key]
        print(f"Ejecutando {path.name}", flush=True)
        book = nbformat.read(path, as_version=4)
        NotebookClient(book, timeout=1200, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
        nbformat.validate(book)
        nbformat.write(book, path)
        print(f"Verificado {path.name}", flush=True)


if __name__ == "__main__":
    main()
