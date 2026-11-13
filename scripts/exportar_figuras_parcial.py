"""Extrae las figuras ya renderizadas de los notebooks ejecutados."""
from __future__ import annotations

import base64
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "reports/parcial_arboles/figures"
FILES = {
    "07": ("01_carga_y_familias.png", "02_volumen_y_carga.png"),
    "09": ("03_mae_baselines.png", "04_importancia_variables.png", "05_efecto_tuning.png"),
    "10": ("06_ablacion_momentos.png", "07_observado_predicho.png"),
}


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for key, names in FILES.items():
        book = nbformat.read(next((ROOT / "notebooks").glob(f"{key}_*.ipynb")), as_version=4)
        images = [output.data["image/png"]
                  for cell in book.cells if cell.cell_type == "code"
                  for output in cell.outputs if "image/png" in output.get("data", {})]
        if len(images) != len(names):
            raise ValueError(f"Se esperaban {len(names)} figuras en el cuaderno {key}.")
        for name, encoded in zip(names, images):
            path = DEST / name
            path.write_bytes(base64.b64decode(encoded))
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
