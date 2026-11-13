"""Audita cobertura externa, métricas y salidas ejecutadas del parcial."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.parcial_arboles import (MODELS, REPRESENTATIONS, load_baselines, load_study,
                                 metrics, select_baseline, summarize_predictions)


def main() -> None:
    frame, X, _, splits, groups, _ = load_study(ROOT)
    output = ROOT / "reports/parcial_arboles"
    summary, predictions, chosen = load_baselines(ROOT)
    assert chosen == select_baseline(summary)
    recomputed = summarize_predictions(predictions)
    keys = ["protocolo", "modelo", "representacion"]
    merged = summary.merge(recomputed, on=keys, suffixes=("_guardado", "_recalculado"),
                           validate="one_to_one")
    for metric in ("MAE_N", "RMSE_N", "R2"):
        assert np.allclose(merged[f"{metric}_guardado"], merged[f"{metric}_recalculado"])

    for protocol, folds in splits.items():
        expected_pairs = {(name, rep) for name in MODELS for rep in REPRESENTATIONS}
        expected_pairs |= {("Mediana_train", "referencia"),
                           ("Media_por_nivel_train", "referencia")}
        actual_pairs = set(zip(summary[summary.protocolo == protocol].modelo,
                               summary[summary.protocolo == protocol].representacion))
        assert actual_pairs == expected_pairs
        for fold, (train, test) in enumerate(folds, 1):
            assert not set(X.index[train]) & set(X.index[test])
            assert not set(groups[protocol].iloc[train]) & set(groups[protocol].iloc[test])
            part = predictions[(predictions.protocolo == protocol) &
                               (predictions.fold == fold)]
            for _, pair in part.groupby(["modelo", "representacion"]):
                assert set(pair.caso) == set(X.index[test])

    tuned = pd.read_csv(output / "predicciones_tuneado.csv")
    tuned_summary = pd.read_csv(output / "metricas_tuneado.csv")
    searches = pd.read_csv(output / "busquedas_por_fold.csv")
    candidates = pd.read_csv(output / "candidatos_busqueda.csv")
    for protocol, folds in splits.items():
        part = tuned[tuned.protocolo == protocol]
        assert set(part.caso) == set(X.index)
        score = metrics(part.observado_N, part.predicho_N)
        recorded = tuned_summary[tuned_summary.protocolo == protocol].iloc[0]
        assert np.isclose(score["MAE_N"], recorded.MAE_N)
        assert len(searches[searches.protocolo == protocol]) == len(folds)
        for fold, (train, test) in enumerate(folds, 1):
            search = searches[(searches.protocolo == protocol) & (searches.fold == fold)].iloc[0]
            assert set(map(int, search.casos_train.split(";"))) == set(X.index[train])
            assert set(map(int, search.casos_test.split(";"))) == set(X.index[test])
            assert len(candidates[(candidates.protocolo == protocol) &
                                  (candidates.fold == fold)]) == 4

    importance = pd.read_csv(output / "importancia_repeticiones.csv")
    assert len(importance) == 2 * (len(X.columns) + 3) * 100
    assert importance.delta_MAE_N.notna().all()
    assert (importance[importance.variable_grupo == "Pivot_radius"].delta_MAE_N == 0).all()
    tuning = json.loads((output / "tuning.json").read_text(encoding="utf-8"))
    assert tuning["modelo"] == chosen

    dashboard = pd.read_csv(output / "tabla_corridas.csv")
    ablation = pd.read_csv(output / "ablacion_momentos.csv")
    gaps = pd.read_csv(output / "brecha_train_validacion.csv")
    omitted = pd.read_csv(output / "sensibilidad_omision.csv")
    registry = json.loads((output / "registro_avance.json").read_text(encoding="utf-8"))
    assert len(dashboard) == len(summary) + len(tuned_summary)
    assert len(ablation) == 2 * len(MODELS)
    assert np.allclose(ablation.B - ablation.A, ablation.delta_B_menos_A_N)
    assert len(gaps) == sum(map(len, splits.values()))
    assert gaps[["MAE_train_N", "MAE_validacion_N"]].ge(0).all().all()
    assert len(omitted) == 2 * len(X)
    source_hash = sha256((ROOT / "src/parcial_arboles.py").read_bytes()).hexdigest()
    assert registry["sha256"]["codigo_experimento"] == source_hash
    model_path = ROOT / registry["modelo_candidato_local"]
    assert model_path.is_file()
    assert registry["sha256"]["modelo_candidato_local"] == sha256(model_path.read_bytes()).hexdigest()

    for code, min_images in (("07", 2), ("08", 0), ("09", 3), ("10", 2)):
        path = next((ROOT / "notebooks").glob(f"{code}_*.ipynb"))
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        outputs = [item for cell in book.cells if cell.cell_type == "code" for item in cell.outputs]
        assert not any(item.output_type == "error" for item in outputs)
        assert sum("image/png" in item.get("data", {}) for item in outputs) >= min_images
        assert all(cell.execution_count is not None for cell in book.cells if cell.cell_type == "code")
        if code == "10":
            required = ("7.6", "7.7", "8.1", "8.3", "8.4", "8.5", "9.1", "9.2")
            text = "\n".join(cell.source for cell in book.cells)
            assert all(section in text for section in required)
            assert "clase" not in text.lower()

    print("Verificación parcial correcta: grupos, métricas, búsqueda, registro e imágenes.")


if __name__ == "__main__":
    main()
