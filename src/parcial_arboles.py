"""Experimento reproducible de árboles para la entrega parcial.

La comparación A/B y la elección de algoritmo son exploratorias: las mismas
observaciones ya se utilizaron en el EDA. El tuneo sí mantiene cada búsqueda
de hiperparámetros dentro del entrenamiento de su partición externa.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .ajuste_modelos import ROOT, inner_splits, load_frozen_data, load_outer_splits
from .feature_engineering import GeometryContract, GeometryRepresentation, nominal_groups
from .transformaciones_eda import GEOMETRY


SEED = 42
MODELS = ("XGBoost", "RandomForest", "ExtraTrees", "GradientBoosting")
REPRESENTATIONS = ("A", "B")
TARGET = "First_Failure_Load_N"
REPORT = ROOT / "reports" / "parcial_arboles"
LABELS = {
    "n_cells_Y": "Número de celdas en Y", "Fiber_height": "Altura de fibra",
    "Fiber_base": "Ancho de fibra", "Fiber_total_length": "Longitud total de fibras",
    "Fiber_total_volume": "Volumen total de fibras", "Pivot_height": "Altura de pivote",
    "Pivot_radius": "Radio de pivote", "Pivot_total_number": "Número total de pivotes",
    "Pivot_total_volume": "Volumen total de pivotes",
    "Sample_total_volume": "Volumen declarado del espécimen",
}
PARAMETERS = {
    "XGBoost": {"n_estimators": 80, "learning_rate": 0.05, "max_depth": 2,
                "min_child_weight": 1, "objective": "reg:squarederror", "tree_method": "hist",
                "random_state": SEED, "n_jobs": 1, "verbosity": 0},
    "RandomForest": {"n_estimators": 80, "max_depth": None, "min_samples_leaf": 1,
                     "random_state": SEED, "n_jobs": 1},
    "ExtraTrees": {"n_estimators": 80, "max_depth": None, "min_samples_leaf": 1,
                   "random_state": SEED, "n_jobs": 1},
    "GradientBoosting": {"n_estimators": 80, "learning_rate": 0.1, "max_depth": 2,
                         "loss": "huber", "random_state": SEED},
}
GRIDS = {
    "XGBoost": {"model__max_depth": [1, 2], "model__min_child_weight": [1, 3]},
    "RandomForest": {"model__max_depth": [None, 3], "model__min_samples_leaf": [1, 2]},
    "ExtraTrees": {"model__max_depth": [None, 3], "model__min_samples_leaf": [1, 2]},
    "GradientBoosting": {"model__max_depth": [1, 2], "model__learning_rate": [0.03, 0.1]},
}
GROUPS = {
    "arquitectura": ("n_cells_Y", "Fiber_total_length", "Pivot_total_number"),
    "volumenes": ("Fiber_total_volume", "Pivot_total_volume", "Sample_total_volume"),
}
GROUPS["arquitectura_y_volumenes"] = GROUPS["arquitectura"] + GROUPS["volumenes"]


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paths(root: Path) -> dict[str, Path]:
    return {
        "datos": root / "data/processed/preliminary/model_table.csv",
        "particiones": root / "reports/feature_engineering/particiones.json",
    }


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_study(root: Path = ROOT):
    """Carga el snapshot y las reservas históricas con sus hashes validados."""
    frame = load_frozen_data(root)
    splits, groups, records = load_outer_splits(frame, root)
    X = frame.set_index("Case_n")[GEOMETRY]
    y = frame[TARGET].to_numpy(dtype=float)
    return frame, X, y, splits, groups, records


def estimator(name: str):
    classes = {"XGBoost": XGBRegressor, "RandomForest": RandomForestRegressor,
               "ExtraTrees": ExtraTreesRegressor, "GradientBoosting": GradientBoostingRegressor}
    if name not in classes:
        raise ValueError(f"Modelo desconocido: {name}")
    return classes[name](**PARAMETERS[name])


def pipeline(name: str, representation: str = "A") -> Pipeline:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Representación desconocida: {representation}")
    return Pipeline([
        ("contract", GeometryContract()),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
        ("features", GeometryRepresentation(representation)),
        ("variance", VarianceThreshold(threshold=0.0)),
        ("model", estimator(name)),
    ])


def metrics(observed, predicted) -> dict:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {"n": len(observed), "MAE_N": float(mean_absolute_error(observed, predicted)),
            "RMSE_N": float(np.sqrt(mean_squared_error(observed, predicted))),
            "R2": float(r2_score(observed, predicted)) if len(observed) > 1 else np.nan}


def _prediction_rows(frame, test, prediction, protocol, fold, model, representation):
    return [{"protocolo": protocol, "fold": fold, "caso": int(frame.iloc[pos].Case_n),
             "familia_Y": int(frame.iloc[pos].n_cells_Y), "modelo": model,
             "representacion": representation, "observado_N": float(frame.iloc[pos][TARGET]),
             "predicho_N": float(value)} for pos, value in zip(test, prediction)]


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (protocol, model, representation), part in predictions.groupby(
            ["protocolo", "modelo", "representacion"], sort=False):
        if part.caso.nunique() != len(part) or len(part) != predictions.caso.nunique():
            raise ValueError("La validación externa debe predecir cada caso una sola vez.")
        rows.append({"protocolo": protocol, "modelo": model, "representacion": representation,
                     **metrics(part.observado_N, part.predicho_N)})
    return pd.DataFrame(rows).sort_values(["protocolo", "MAE_N", "modelo", "representacion"])


def select_baseline(summary: pd.DataFrame) -> dict:
    eligible = summary[(summary.protocolo == "configuracion") & summary.modelo.isin(MODELS)]
    best = eligible.sort_values(["MAE_N", "modelo", "representacion"]).iloc[0]
    return {"modelo": str(best.modelo), "representacion": str(best.representacion),
            "MAE_configuracion_N": float(best.MAE_N),
            "criterio": "Menor MAE OOF por configuración entre cuatro árboles y A/B; selección exploratoria"}


def run_baselines(root: Path = ROOT, output: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    root = Path(root).resolve()
    output = Path(output).resolve() if output is not None else root / "reports/parcial_arboles"
    output.mkdir(parents=True, exist_ok=True)
    frame, X, y, splits, _, _ = load_study(root)
    rows = []
    for protocol, folds in splits.items():
        for fold, (train, test) in enumerate(folds, 1):
            x_train, x_test = X.iloc[train], X.iloc[test]
            for name in MODELS:
                for representation in REPRESENTATIONS:
                    fitted = pipeline(name, representation).fit(x_train, y[train])
                    rows.extend(_prediction_rows(frame, test, fitted.predict(x_test),
                                                 protocol, fold, name, representation))
            median = DummyRegressor(strategy="median").fit(x_train, y[train])
            rows.extend(_prediction_rows(frame, test, median.predict(x_test),
                                         protocol, fold, "Mediana_train", "referencia"))
            level_means = pd.DataFrame({"nivel": x_train.n_cells_Y.to_numpy(),
                                        "respuesta": y[train]}).groupby("nivel").respuesta.mean()
            level_prediction = x_test.n_cells_Y.map(level_means).fillna(float(np.mean(y[train])))
            rows.extend(_prediction_rows(frame, test, level_prediction.to_numpy(),
                                         protocol, fold, "Media_por_nivel_train", "referencia"))
    predictions = pd.DataFrame(rows).sort_values(
        ["protocolo", "modelo", "representacion", "caso"]).reset_index(drop=True)
    summary = summarize_predictions(predictions)
    chosen = select_baseline(summary)
    predictions.to_csv(output / "predicciones_baseline.csv", index=False)
    summary.to_csv(output / "metricas_baseline.csv", index=False)
    _save_json(output / "baseline.json", {
        "version": 1, "seed": SEED, "modelos": list(MODELS), "representaciones": list(REPRESENTATIONS),
        "parametros_fijos": PARAMETERS, "seleccion_exploratoria": chosen,
        "hashes": {key: _hash(path) for key, path in _paths(root).items()},
        "n_folds": {key: len(value) for key, value in splits.items()},
    })
    return summary, predictions, chosen


def load_baselines(root: Path = ROOT, output: Path | None = None):
    root = Path(root).resolve()
    output = Path(output).resolve() if output is not None else root / "reports/parcial_arboles"
    manifest = json.loads((output / "baseline.json").read_text(encoding="utf-8"))
    if manifest["hashes"] != {key: _hash(path) for key, path in _paths(root).items()}:
        raise ValueError("Los resultados baseline no corresponden al snapshot actual.")
    summary = pd.read_csv(output / "metricas_baseline.csv")
    predictions = pd.read_csv(output / "predicciones_baseline.csv")
    if select_baseline(summary) != manifest["seleccion_exploratoria"]:
        raise ValueError("La selección registrada no coincide con las métricas.")
    return summary, predictions, manifest["seleccion_exploratoria"]


def _crossfit_predict(X, fitted, folds) -> np.ndarray:
    predicted = np.full(len(X), np.nan)
    for (_, test), model in zip(folds, fitted):
        predicted[test] = model.predict(X.iloc[test])
    if not np.isfinite(predicted).all():
        raise ValueError("Predicciones OOF incompletas.")
    return predicted


def run_importance(root: Path = ROOT, output: Path | None = None, repeats: int = 100):
    """Permutación cruzada OOF: mismos donantes para todas las variables.

    Los donantes se eligen entre los X del snapshot completo; solo se altera X
    de los receptores reservados y se predice con su estimador externo. El
    procedimiento mide sensibilidad marginal, no causalidad ni PFI intrafold.
    """
    if repeats < 2:
        raise ValueError("Se requieren al menos dos repeticiones.")
    root = Path(root).resolve()
    output = Path(output).resolve() if output is not None else root / "reports/parcial_arboles"
    output.mkdir(parents=True, exist_ok=True)
    _, baseline, chosen = load_baselines(root, output)
    frame, X, y, splits, _, _ = load_study(root)
    definitions = [("variable", column, LABELS[column], (column,)) for column in GEOMETRY]
    definitions += [("grupo", name, {"arquitectura": "Arquitectura",
                                  "volumenes": "Volúmenes declarados",
                                  "arquitectura_y_volumenes": "Arquitectura y volúmenes"}[name], columns)
                    for name, columns in GROUPS.items()]
    rows = []
    for protocol, folds in splits.items():
        fitted = [pipeline(chosen["modelo"], chosen["representacion"]).fit(X.iloc[train], y[train])
                  for train, _ in folds]
        original = _crossfit_predict(X, fitted, folds)
        base = baseline[(baseline.protocolo == protocol) & (baseline.modelo == chosen["modelo"])
                        & (baseline.representacion == chosen["representacion"])].sort_values("caso")
        if not np.array_equal(base.caso.to_numpy(dtype=int), X.index.to_numpy(dtype=int)) or not np.allclose(
                base.predicho_N.to_numpy(dtype=float), original, rtol=1e-9, atol=1e-8):
            raise ValueError("El modelo reajustado no reproduce las predicciones baseline.")
        base_mae = metrics(y, original)["MAE_N"]
        rng = np.random.default_rng(SEED + (0 if protocol == "configuracion" else 1000))
        donors = np.stack([rng.permutation(len(X)) for _ in range(repeats)])
        for kind, key, label, columns in definitions:
            altered = np.full((repeats, len(X)), np.nan)
            for (_, test), model in zip(folds, fitted):
                receivers = np.tile(test, repeats)
                batch = X.iloc[receivers].reset_index(drop=True).copy()
                donor_rows = donors[:, test].reshape(-1)
                batch.loc[:, list(columns)] = X.iloc[donor_rows][list(columns)].to_numpy()
                altered[:, test] = np.asarray(model.predict(batch)).reshape(repeats, len(test))
            if not np.isfinite(altered).all():
                raise ValueError("Predicciones permutadas incompletas.")
            delta = np.mean(np.abs(y[None, :] - altered), axis=1) - base_mae
            rows.extend({"protocolo": protocol, "tipo": kind, "variable_grupo": key,
                         "etiqueta": label, "repeticion": i + 1, "MAE_original_N": base_mae,
                         "delta_MAE_N": float(value)} for i, value in enumerate(delta))
    repetitions = pd.DataFrame(rows)
    summary = repetitions.groupby(["protocolo", "tipo", "variable_grupo", "etiqueta"],
                                  sort=False).agg(
        delta_MAE_media_N=("delta_MAE_N", "mean"),
        delta_MAE_DE_N=("delta_MAE_N", "std"),
        p05_N=("delta_MAE_N", lambda x: float(np.quantile(x, 0.05))),
        p95_N=("delta_MAE_N", lambda x: float(np.quantile(x, 0.95))),
        fraccion_positiva=("delta_MAE_N", lambda x: float(np.mean(x > 0))),
        n_repeticiones=("delta_MAE_N", "size"),
    ).reset_index()
    repetitions.to_csv(output / "importancia_repeticiones.csv", index=False)
    summary.to_csv(output / "importancia_resumen.csv", index=False)
    _save_json(output / "importancia.json", {
        "version": 1, "seed": SEED, "repeticiones": repeats, "modelo": chosen,
        "metodo": "permutacion marginal cruzada OOF; donantes X globales, receptor con modelo externo",
        "grupos": GROUPS, "nota": "percentiles Monte Carlo, no intervalos poblacionales",
        "baseline_sha256": _hash(output / "baseline.json"),
    })
    return summary, repetitions


def _search_on_train(frame, X, y, train, protocol, chosen):
    folds = inner_splits(frame, train, protocol)
    search = GridSearchCV(
        pipeline(chosen["modelo"], chosen["representacion"]),
        GRIDS[chosen["modelo"]], scoring="neg_mean_absolute_error", cv=folds,
        n_jobs=1, refit=True, error_score="raise", return_train_score=False,
    )
    search.fit(X.iloc[train], y[train])
    if not np.isfinite(search.best_score_):
        raise ValueError("La búsqueda interna no produjo MAE finito.")
    return search


def run_tuning(root: Path = ROOT, output: Path | None = None):
    """Búsqueda interna en cada train externo para la pareja elegida en baseline."""
    root = Path(root).resolve()
    output = Path(output).resolve() if output is not None else root / "reports/parcial_arboles"
    output.mkdir(parents=True, exist_ok=True)
    baseline_summary, baseline_predictions, chosen = load_baselines(root, output)
    frame, X, y, splits, _, _ = load_study(root)
    rows, searches, candidates = [], [], []
    for protocol, folds in splits.items():
        for fold, (train, test) in enumerate(folds, 1):
            start = perf_counter()
            search = _search_on_train(frame, X, y, train, protocol, chosen)
            elapsed = perf_counter() - start
            rows.extend(_prediction_rows(frame, test, search.predict(X.iloc[test]), protocol,
                                         fold, chosen["modelo"], chosen["representacion"]))
            searches.append({"protocolo": protocol, "fold": fold,
                             "casos_train": ";".join(map(str, X.index[train])),
                             "casos_test": ";".join(map(str, X.index[test])),
                             "MAE_interno_N": float(-search.best_score_),
                             "mejores_parametros": json.dumps(search.best_params_, sort_keys=True),
                             "n_folds_internos": int(search.n_splits_),
                             "segundos": elapsed})
            for index, params in enumerate(search.cv_results_["params"]):
                candidates.append({"protocolo": protocol, "fold": fold,
                                   "parametros": json.dumps(params, sort_keys=True),
                                   "MAE_interno_N": float(-search.cv_results_["mean_test_score"][index]),
                                   "rango": int(search.cv_results_["rank_test_score"][index])})
    predictions = pd.DataFrame(rows).sort_values(["protocolo", "caso"]).reset_index(drop=True)
    summary = summarize_predictions(predictions)
    comparison = summary.rename(columns={"MAE_N": "MAE_tuneado_N", "RMSE_N": "RMSE_tuneado_N",
                                         "R2": "R2_tuneado"}).merge(
        baseline_summary[(baseline_summary.modelo == chosen["modelo"])
                         & (baseline_summary.representacion == chosen["representacion"])][
            ["protocolo", "MAE_N", "RMSE_N", "R2"]].rename(columns={
                "MAE_N": "MAE_base_N", "RMSE_N": "RMSE_base_N", "R2": "R2_base"}),
        on="protocolo", validate="one_to_one")
    comparison["delta_MAE_tuneado_menos_base_N"] = comparison.MAE_tuneado_N - comparison.MAE_base_N
    if not (predictions.groupby("protocolo").caso.nunique() == len(X)).all():
        raise ValueError("Predicciones tuneadas incompletas.")
    predictions.to_csv(output / "predicciones_tuneado.csv", index=False)
    summary.to_csv(output / "metricas_tuneado.csv", index=False)
    comparison.to_csv(output / "comparacion_tuning.csv", index=False)
    pd.DataFrame(searches).to_csv(output / "busquedas_por_fold.csv", index=False)
    pd.DataFrame(candidates).to_csv(output / "candidatos_busqueda.csv", index=False)
    # El ajuste sobre todos los casos da una configuración candidata para un uso posterior.
    # Su MAE interno no se presenta como nueva evaluación externa.
    groups = nominal_groups(frame, ["n_cells_Y", "Fiber_height", "Pivot_height"])
    final = GridSearchCV(pipeline(chosen["modelo"], chosen["representacion"]),
                         GRIDS[chosen["modelo"]], scoring="neg_mean_absolute_error",
                         cv=GroupKFold(n_splits=5).split(X, y, groups), n_jobs=1,
                         refit=True, error_score="raise")
    final.fit(X, y)
    _save_json(output / "tuning.json", {
        "version": 1, "modelo": chosen, "grid": GRIDS[chosen["modelo"]],
        "seleccion_final_candidata": final.best_params_,
        "MAE_interno_final_N_no_externo": float(-final.best_score_),
        "frecuencia_parametros_externos": dict(Counter(row["mejores_parametros"] for row in searches)),
        "baseline_sha256": _hash(output / "baseline.json"),
        "advertencia": "La pareja modelo/representación se eligió con las métricas OOF de esta misma campaña; comparación exploratoria.",
    })
    return comparison, predictions, pd.DataFrame(searches), pd.DataFrame(candidates)
