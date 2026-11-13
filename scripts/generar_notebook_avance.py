"""Construye el cuaderno de evidencia y conclusiones del avance parcial."""
from __future__ import annotations

from generar_notebooks_parcial import SETUP, code, md, save


def main() -> None:
    cells = [
        md(r'''
# Optimización, reproducibilidad y evidencia del avance

**Objeto del estudio.** Estimar la carga experimental de primera falla, en newtons, a partir de geometría disponible antes del ensayo. Este cuaderno continúa el [análisis exploratorio](07_Analisis_Exploratorio_Parcial.ipynb), la [ingeniería de características](08_Ingenieria_Caracteristicas_Arboles.ipynb) y la [comparación de árboles](09_Arboles_Baseline_Importancia_Tuning.ipynb). Lee sus artefactos ejecutados y calcula verificaciones adicionales. Las conclusiones se limitan a la campaña disponible.
'''),
        code(SETUP),
        code(r'''
import json
from hashlib import sha256
from pathlib import Path
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import ParameterGrid

from src.parcial_arboles import (GRIDS, MODELS, PARAMETERS, SEED, load_baselines,
                                 load_study, pipeline)

OUT = ROOT / "reports/parcial_arboles"
frame, X, y, splits, _, _ = load_study(ROOT)
base, pred_base, chosen = load_baselines(ROOT)
tuned = pd.read_csv(OUT / "metricas_tuneado.csv")
pred_tuned = pd.read_csv(OUT / "predicciones_tuneado.csv")
searches = pd.read_csv(OUT / "busquedas_por_fold.csv")
candidates = pd.read_csv(OUT / "candidatos_busqueda.csv")
importance = pd.read_csv(OUT / "importancia_resumen.csv")
comparison = pd.read_csv(OUT / "comparacion_tuning.csv")

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

assert len(frame) == 26
assert set(base.modelo) == set(MODELS) | {"Mediana_train", "Media_por_nivel_train"}
display(Markdown(f"**Candidato bajo el criterio principal:** {chosen['modelo']} · "
                 f"representación {chosen['representacion']}. La elección procede del MAE "
                 "fuera de entrenamiento de esta misma campaña."))
'''),
        md("## 7.6 Optimización y presupuesto de búsqueda"),
        md(r'''
La búsqueda se restringió al candidato árbol elegido en la comparación base. Se minimizaron los errores absolutos medios de validación interna. Cada partición externa mantuvo su grupo reservado fuera de la búsqueda y reajustó el mejor candidato únicamente con su entrenamiento. El presupuesto ejecutado fue fijo y pequeño; no se usó parada temprana.
'''),
        code(r'''
model_name = chosen["modelo"]
grid = GRIDS[model_name]
n_candidates = len(ParameterGrid(grid))
budget = []
for protocol in ("configuracion", "familia"):
    part = searches[searches.protocolo == protocol]
    outer = len(part)
    inner = int(part.n_folds_internos.iloc[0])
    budget.append({"ámbito": protocol, "folds externos": outer,
                   "candidatos por fold": n_candidates, "folds internos": inner,
                   "fits de CV": outer * inner * n_candidates,
                   "reajustes externos": outer,
                   "tiempo registrado [s]": part.segundos.sum()})
budget.append({"ámbito": "configuración final candidata", "folds externos": 1,
               "candidatos por fold": n_candidates, "folds internos": 5,
               "fits de CV": 5 * n_candidates, "reajustes externos": 1,
               "tiempo registrado [s]": np.nan})
budget = pd.DataFrame(budget)
display(pd.DataFrame([{"hiperparámetro": key.removeprefix("model__"), "valores": str(value)}
                      for key, value in grid.items()]))
display(budget.round(2))
display(Markdown(f"La rejilla contiene **{n_candidates} combinaciones**. "
                 f"Se presupuestaron **{int(budget['fits de CV'].sum())} fits de CV** "
                 f"y **{int(budget['reajustes externos'].sum())} reajustes**, incluida la "
                 "configuración candidata final. El tiempo medido suma búsqueda y reajuste "
                 "por fold externo; el ajuste final sobre toda la tabla no tiene tiempo registrado. "
                 "Se usó un proceso por búsqueda y un hilo por XGBoost."))
assert candidates.groupby(["protocolo", "fold"]).size().eq(n_candidates).all()
'''),
        code(r'''
choices = (searches.groupby(["protocolo", "mejores_parametros"]).size()
           .rename("folds que eligieron la configuración").reset_index())
display(choices)
'''),
        md("## 7.7 Reproducibilidad y registro de experimentos"),
        md(r'''
El registro identifica el snapshot de datos, las particiones, el código, la semilla, los parámetros y el entorno. Los CSV conservan predicciones por caso, métricas y candidatos por fold. El modelo reajustado sobre toda la tabla es un **artefacto candidato**, sin una nueva evaluación externa. El comando `python scripts/ejecutar_notebooks_parcial.py` repite la secuencia completa y guarda los notebooks ejecutados.
'''),
        code(r'''
from datetime import datetime, timezone
from getpass import getuser
from importlib.metadata import version
import platform
import subprocess
import joblib

def metric_rows(table, stage, elapsed=None):
    result = table[["protocolo", "modelo", "representacion", "n", "MAE_N",
                    "RMSE_N", "R2"]].copy()
    result.insert(0, "etapa", stage)
    result["tiempo_busqueda_s"] = result.protocolo.map(elapsed or {})
    return result

elapsed = searches.groupby("protocolo").segundos.sum().to_dict()
dashboard = pd.concat([metric_rows(base, "base"), metric_rows(tuned, "tuneado", elapsed)],
                      ignore_index=True)
dashboard.insert(0, "exp_id", [f"{row.etapa}_{row.modelo}_{row.representacion}_{row.protocolo}"
                               for row in dashboard.itertuples()])
dashboard.to_csv(OUT / "tabla_corridas.csv", index=False)
display(dashboard.sort_values(["protocolo", "MAE_N"])[
    ["exp_id", "MAE_N", "RMSE_N", "R2", "tiempo_busqueda_s"]].round(3))
display(Markdown("El tiempo de los modelos base no se registró en la ejecución original; "
                 "la celda correspondiente queda vacía, sin estimarlo retrospectivamente."))
'''),
        code(r'''
# Reajuste candidato sobre toda la tabla. No se presenta su error de entrenamiento
# como desempeño fuera de muestra. El archivo local se regenera con este notebook.
model_dir = OUT / "modelos"
model_dir.mkdir(exist_ok=True)
model_path = model_dir / f"{chosen['modelo']}_{chosen['representacion']}_base_candidato.joblib"
candidate_model = pipeline(chosen["modelo"], chosen["representacion"]).fit(X, y)
joblib.dump(candidate_model, model_path)

base_manifest = json.loads((OUT / "baseline.json").read_text(encoding="utf-8"))
assert base_manifest["hashes"]["datos"] == digest(ROOT / "data/processed/preliminary/model_table.csv")
assert base_manifest["hashes"]["particiones"] == digest(
    ROOT / "reports/feature_engineering/particiones.json")
run_record = {
    "tipo": "revision_del_avance",
    "registrado_utc": datetime.now(timezone.utc).isoformat(),
    "responsable_del_proyecto": "Melissa Dessire Aylas Barranca",
    "usuario_que_ejecuto": getuser(),
    "commit_de_partida": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "comando_reproduccion": "python scripts/ejecutar_notebooks_parcial.py",
    "semilla": SEED,
    "metrica_principal": "MAE_N OOF por configuracion",
    "seleccion_exploratoria": chosen,
    "parametros_base": PARAMETERS,
    "rejilla_tuneo": grid,
    "protocolos": {name: len(value) for name, value in splits.items()},
    "versiones": {"python": platform.python_version(),
                  **{name: version(name) for name in
                     ("numpy", "pandas", "scikit-learn", "xgboost", "joblib")}},
    "sha256": {
        "datos": digest(ROOT / "data/processed/preliminary/model_table.csv"),
        "particiones": digest(ROOT / "reports/feature_engineering/particiones.json"),
        "codigo_experimento": digest(ROOT / "src/parcial_arboles.py"),
        "predicciones_base": digest(OUT / "predicciones_baseline.csv"),
        "predicciones_tuneado": digest(OUT / "predicciones_tuneado.csv"),
        "tabla_corridas": digest(OUT / "tabla_corridas.csv"),
        "modelo_candidato_local": digest(model_path),
    },
    "modelo_candidato_local": str(model_path.relative_to(ROOT)).replace("\\", "/"),
    "nota": "El artefacto joblib se regenera localmente y no es una validacion externa.",
}
(OUT / "registro_avance.json").write_text(
    json.dumps(run_record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
display(pd.DataFrame([{"campo": "fecha de registro UTC", "valor": run_record["registrado_utc"]},
                      {"campo": "commit de partida", "valor": run_record["commit_de_partida"]},
                      {"campo": "SHA-256 de datos", "valor": run_record["sha256"]["datos"]},
                      {"campo": "SHA-256 de código", "valor": run_record["sha256"]["codigo_experimento"]},
                      {"campo": "modelo candidato local", "valor": run_record["modelo_candidato_local"]}]))
'''),
        md("# 8. Resultados parciales y evidencia"),
        md("## 8.1 Estado de implementación del pipeline"),
        code(r'''
status = pd.DataFrame([
    {"componente": "Ingesta y tabla de modelado", "estado": "Ejecutado",
     "evidencia": "data/processed/preliminary/model_table.csv y reporte de calidad"},
    {"componente": "Contrato geométrico y A/B", "estado": "Ejecutado",
     "evidencia": "notebook 08 y src/parcial_arboles.py"},
    {"componente": "Cuatro árboles base, dos protocolos", "estado": "Ejecutado",
     "evidencia": "metricas_baseline.csv y predicciones_baseline.csv"},
    {"componente": "Permutación de variables y bloques", "estado": "Ejecutado",
     "evidencia": "importancia_resumen.csv; 100 repeticiones por definición"},
    {"componente": "Búsqueda interna del candidato", "estado": "Ejecutado",
     "evidencia": "busquedas_por_fold.csv y candidatos_busqueda.csv"},
    {"componente": "Registro y artefacto candidato", "estado": "Ejecutado localmente",
     "evidencia": "registro_avance.json, tabla_corridas.csv y modelo joblib regenerable"},
    {"componente": "Ensayos externos y monitoreo", "estado": "Pendiente",
     "evidencia": "No hay campaña independiente ni despliegue"},
])
display(status)
'''),
        md("## 8.3 Ablaciones y análisis de sensibilidad"),
        md(r'''
La comparación A/B cambia un solo **bloque de representación**: B añade dos momentos geométricos de la sección de fibra. El algoritmo, sus parámetros fijos, las semillas, los casos y los grupos reservados se mantienen. El contraste permite atribuir el cambio de error al bloque añadido bajo este protocolo; no separa la contribución de cada momento ni demuestra un mecanismo físico.
'''),
        code(r'''
paired = base[base.modelo.isin(MODELS)].pivot(
    index=["protocolo", "modelo"], columns="representacion", values="MAE_N").reset_index()
paired["delta_B_menos_A_N"] = paired.B - paired.A
paired.to_csv(OUT / "ablacion_momentos.csv", index=False)
display(paired.round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for ax, protocol in zip(axes, ("configuracion", "familia")):
    part = paired[paired.protocolo == protocol].sort_values("delta_B_menos_A_N")
    ax.barh(part.modelo, part.delta_B_menos_A_N,
            color=["#4477aa" if value < 0 else "#cc6677"
                   for value in part.delta_B_menos_A_N])
    ax.axvline(0, color="#333333", linewidth=.8)
    ax.set(xlabel="MAE(B) - MAE(A) [N]", title=protocol.capitalize())
show_figure(fig)
'''),
        code(r'''
blocks = importance[importance.tipo == "grupo"][
    ["protocolo", "etiqueta", "delta_MAE_media_N", "p05_N", "p95_N",
     "fraccion_positiva", "n_repeticiones"]]
display(blocks.round(3))
display(Markdown("La permutación de bloques mide sensibilidad predictiva del candidato base. "
                 "Los percentiles describen la variación entre permutaciones, no un intervalo de "
                 "confianza poblacional. Una importancia negativa se conserva y no se interpreta "
                 "como evidencia de protección física."))
'''),
        md("## 8.4 Sobreajuste, errores y robustez"),
        md(r'''
Para examinar el sobreajuste se ajusta de nuevo el candidato **base** en cada entrenamiento externo y se comparan los errores de entrenamiento y de su reserva. Esta brecha es descriptiva: los folds por configuración suelen tener uno o dos casos de evaluación, mientras que la prueba por familias contiene solo tres reservas. La búsqueda de hiperparámetros no se reutiliza aquí.
'''),
        code(r'''
gap_rows = []
for protocol, folds in splits.items():
    for fold, (train, test) in enumerate(folds, 1):
        fitted = pipeline(chosen["modelo"], chosen["representacion"]).fit(X.iloc[train], y[train])
        train_mae = mean_absolute_error(y[train], fitted.predict(X.iloc[train]))
        test_mae = mean_absolute_error(y[test], fitted.predict(X.iloc[test]))
        gap_rows.append({"protocolo": protocol, "fold": fold, "n_train": len(train),
                         "n_validacion": len(test), "MAE_train_N": train_mae,
                         "MAE_validacion_N": test_mae,
                         "brecha_validacion_menos_train_N": test_mae - train_mae})
gaps = pd.DataFrame(gap_rows)
gaps.to_csv(OUT / "brecha_train_validacion.csv", index=False)
gap_summary = gaps.groupby("protocolo").agg(
    folds=("fold", "size"), MAE_train_media_N=("MAE_train_N", "mean"),
    MAE_validacion_media_fold_N=("MAE_validacion_N", "mean"),
    MAE_validacion_DE_fold_N=("MAE_validacion_N", "std"),
    brecha_media_N=("brecha_validacion_menos_train_N", "mean"))
display(gap_summary.round(3))
display(Markdown("La media de errores por fold no pondera por cantidad de casos y puede diferir "
                 "del MAE OOF agregado. Una brecha positiva señala ajuste más favorable en "
                 "entrenamiento; por sí sola no cuantifica desempeño futuro."))
'''),
        code(r'''
selected_predictions = pred_base[
    (pred_base.modelo == chosen["modelo"]) &
    (pred_base.representacion == chosen["representacion"])].copy()
selected_predictions["error_absoluto_N"] = (
    selected_predictions.observado_N - selected_predictions.predicho_N).abs()
family_error = selected_predictions.groupby(["protocolo", "familia_Y"]).agg(
    n=("caso", "size"), MAE_N=("error_absoluto_N", "mean"),
    error_maximo_N=("error_absoluto_N", "max")).reset_index()
display(family_error.round(3))
display(selected_predictions[selected_predictions.protocolo == "configuracion"]
        .nlargest(5, "error_absoluto_N")[["caso", "familia_Y", "observado_N",
                                           "predicho_N", "error_absoluto_N"]].round(3))

loo_rows = []
for protocol, part in selected_predictions.groupby("protocolo"):
    total_error = part.error_absoluto_N.sum()
    for row in part.itertuples():
        loo_rows.append({"protocolo": protocol, "caso_omitido": int(row.caso),
                         "MAE_sin_caso_N": (total_error - row.error_absoluto_N) / (len(part) - 1)})
loo = pd.DataFrame(loo_rows)
loo.to_csv(OUT / "sensibilidad_omision.csv", index=False)
display(loo.groupby("protocolo").MAE_sin_caso_N.agg(["min", "max"]).round(3))
display(Markdown("La omisión anterior recalcula **solo el agregado de errores**; no vuelve a "
                 "entrenar modelos. Muestra la sensibilidad del resumen a un caso individual."))
'''),
        code(r'''
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), constrained_layout=True)
for ax, protocol in zip(axes, ("configuracion", "familia")):
    part = selected_predictions[selected_predictions.protocolo == protocol]
    for level, group in part.groupby("familia_Y"):
        ax.scatter(group.observado_N, group.predicho_N, s=43, alpha=.82,
                   label=f"Y={int(level)}")
    ax.plot([40, 220], [40, 220], color="#555555", linestyle="--", linewidth=.8)
    ax.set(xlabel="Observado [N]", ylabel="Predicho [N]", title=protocol.capitalize(),
           xlim=(40, 220), ylim=(35, 225))
axes[1].legend(title="Familia", loc="upper left")
show_figure(fig)
'''),
        md("## 8.5 Interpretación y amenazas a la validez"),
        code(r'''
threats = pd.DataFrame([
    {"evidencia": "Tres familias Y; reserva completa por familia con R² bajo cero",
     "lectura permitida": "La transferencia observada es débil",
     "amenaza": "Poco soporte para arquitecturas nuevas"},
    {"evidencia": "La media por nivel supera al mejor árbol en la reserva principal",
     "lectura permitida": "Los árboles no dominan a todas las referencias",
     "amenaza": "Elegir solo entre árboles exageraría la ventaja"},
    {"evidencia": "La arquitectura domina la permutación conjunta",
     "lectura permitida": "El predictor depende de ese bloque en esta campaña",
     "amenaza": "Redundancia, confusión y donantes fuera del soporte"},
    {"evidencia": "A/B y el algoritmo se escogieron tras explorar esta misma tabla",
     "lectura permitida": "Los rankings son exploratorios",
     "amenaza": "Sesgo de selección al reutilizar datos OOF"},
    {"evidencia": "Volúmenes y otras geometrías declaradas requieren conciliación",
     "lectura permitida": "No corregir sin fuente experimental",
     "amenaza": "Diferencias de definición o transcripción"},
])
display(threats)
'''),
        md(r'''
La importancia por permutación describe la respuesta **del modelo** ante perturbaciones de X. No establece causalidad ni una ley de fractura. Al permutar variables correlacionadas por separado pueden formarse geometrías no observadas. El experimento no dispone de una campaña independiente para estimar el error prospectivo ni para validar decisiones estructurales.
'''),
        md("# 9. Conclusiones del avance y próximos pasos"),
        md("## 9.1 Conclusiones sustentadas por evidencia"),
        code(r'''
def row(table, protocol, model, rep):
    return table[(table.protocolo == protocol) & (table.modelo == model) &
                 (table.representacion == rep)].iloc[0]

xgb_config = row(base, "configuracion", chosen["modelo"], chosen["representacion"])
level_ref = row(base, "configuracion", "Media_por_nivel_train", "referencia")
family_tree = base[(base.protocolo == "familia") & base.modelo.isin(MODELS)].nsmallest(1, "MAE_N").iloc[0]
tuned_config = tuned[tuned.protocolo == "configuracion"].iloc[0]
tuned_family = tuned[tuned.protocolo == "familia"].iloc[0]

conclusions = pd.DataFrame([
    {"se puede concluir hoy": "El pipeline se ejecuta con el snapshot y los grupos históricos; "
     "predicciones, métricas, rejillas y hashes quedaron registrados.",
     "permanece indeterminado": "Su desempeño en una campaña experimental independiente."},
    {"se puede concluir hoy": f"{chosen['modelo']} {chosen['representacion']} logra "
     f"{xgb_config.MAE_N:.2f} N y es el mejor árbol por configuración; la referencia "
     f"por nivel logra {level_ref.MAE_N:.2f} N.",
     "permanece indeterminado": "Si un árbol superará esa referencia con nuevas configuraciones."},
    {"se puede concluir hoy": f"El tuneo cambia el MAE principal de {xgb_config.MAE_N:.2f} "
     f"a {tuned_config.MAE_N:.2f} N; en familias, {tuned_family.MAE_N:.2f} N "
     f"y R²={tuned_family.R2:.2f}.",
     "permanece indeterminado": "Si el ajuste beneficia de forma estable a otras familias."},
    {"se puede concluir hoy": f"En la reserva de familias, {family_tree.modelo} "
     f"{family_tree.representacion} es el árbol base con menor MAE "
     f"({family_tree.MAE_N:.2f} N).",
     "permanece indeterminado": "Su capacidad de extrapolar a arquitecturas no ensayadas."},
    {"se puede concluir hoy": "Añadir los dos momentos cambia el error, pero el signo depende "
     "del modelo y del protocolo; la arquitectura domina la sensibilidad del candidato.",
     "permanece indeterminado": "La contribución mecánica individual de cada descriptor."},
])
display(conclusions)
'''),
        md("## 9.2 Riesgos y plan de mitigación"),
        code(r'''
plan = pd.DataFrame([
    {"prioridad": "Alta", "riesgo": "Generalización a familias nuevas",
     "acción verificable": "Congelar el protocolo y evaluar una campaña nueva con familias ausentes.",
     "evidencia esperada": "MAE, RMSE y R² prospectivos por familia; comparación con media por nivel."},
    {"prioridad": "Alta", "riesgo": "Selección sobre la misma muestra",
     "acción verificable": "Fijar algoritmo, A/B y rejilla antes de recibir nuevos ensayos.",
     "evidencia esperada": "Registro fechado y resultados de un conjunto independiente."},
    {"prioridad": "Alta", "riesgo": "Geometrías y volúmenes declarados discordantes",
     "acción verificable": "Conciliar casos con fichas originales y registrar cualquier corrección.",
     "evidencia esperada": "Bitácora de cambios y nuevo hash del snapshot."},
    {"prioridad": "Media", "riesgo": "Brecha entrenamiento-validación y errores extremos",
     "acción verificable": "Probar límites de profundidad y tamaño mínimo de hoja solo en CV interna; "
     "aumentar soporte experimental.",
     "evidencia esperada": "Brecha por fold y errores por familia en nueva evaluación."},
    {"prioridad": "Media", "riesgo": "Permutación marginal fuera del soporte",
     "acción verificable": "Complementar con perturbación por bloque y ablación reajustada "
     "bajo el mismo protocolo.",
     "evidencia esperada": "Cambio de MAE con signo y dispersión, sin interpretación causal."},
    {"prioridad": "Media", "riesgo": "Costo y artefactos incompletos",
     "acción verificable": "Registrar tiempo de base, inferencia y ajuste final; conservar "
     "modelo candidato en almacén versionado permitido.",
     "evidencia esperada": "Tabla de corridas con tiempos completos y hashes de artefactos."},
])
display(plan)
'''),
        md(r'''
**Siguiente paso.** Preparar el texto de resultados con las tablas verificadas, fijar decisiones de modelado antes de nuevos ensayos y solicitar la conciliación de geometrías. El modelo candidato guardado localmente sirve para repetir predicciones, pero sus métricas válidas son las obtenidas con las reservas externas descritas; no se presenta como sistema listo para uso estructural.
'''),
    ]
    save("10_Avance_Optimizacion_Reproducibilidad.ipynb", cells)


if __name__ == "__main__":
    main()
