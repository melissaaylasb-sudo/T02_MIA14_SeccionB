"""Construye los tres cuadernos de la rama parcial con celdas reproducibles."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


SETUP = r'''
from pathlib import Path
import sys

ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents)
            if (path / "pyproject.toml").exists()
            and (path / "data/processed/preliminary/model_table.csv").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from IPython import get_ipython
get_ipython().run_line_magic("matplotlib", "inline")
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
pd.set_option("display.max_columns", 30)

def show_figure(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=140)
    display(Image(data=buffer.getvalue()))
    plt.close(fig)
'''


def save(name: str, cells: list):
    book = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.validate(book)
    nbf.write(book, DEST / name)


def eda():
    cells = [
        md(r'''
# 07 · Análisis exploratorio para el parcial

**Pregunta:** ¿qué información de geometría previa al ensayo se relaciona con la carga experimental de primera falla? Este resumen reúne lo necesario para decidir la representación y la validación de los árboles. La unidad de la respuesta es el newton (N). El análisis es descriptivo y no identifica efectos causales.

La tabla modelable se fija en [`model_table.csv`](../data/processed/preliminary/model_table.csv). El [reporte de calidad](../data/processed/preliminary/data_quality_report.json) documenta la exclusión del registro sin carga observada. El [EDA integral](02_EDA.ipynb) y el [análisis de relaciones](../reports/eda_relaciones/hallazgos.json) contienen los detalles adicionales.
'''),
        code(SETUP),
        md("## 1. Cohorte, roles y calidad"),
        code(r'''
import json
from src.parcial_arboles import load_study
from src.transformaciones_eda import GEOMETRY

frame, X, y, splits, groups, _ = load_study(ROOT)
quality = json.loads((ROOT / "data/processed/preliminary/data_quality_report.json").read_text(encoding="utf-8"))
display(pd.DataFrame([
    {"etapa": "fuente curada", "registros": quality["before"]["rows"],
     "respuesta ausente": quality["before"]["missing_by_column"]["First_Failure_Load_N"]},
    {"etapa": "tabla para modelado", "registros": len(frame),
     "respuesta ausente": frame.First_Failure_Load_N.isna().sum()},
]))
assert list(X.columns) == GEOMETRY
assert "First_Failure_Load_N" not in X and "Case_n" not in X
print("Reservas externas:", {name: len(value) for name, value in splits.items()})
'''),
        md("## 2. Análisis univariado y estadístico"),
        code(r'''
units = {"n_cells_Y": "conteo", "Fiber_height": "mm", "Fiber_base": "mm",
         "Fiber_total_length": "mm", "Fiber_total_volume": "mm³",
         "Pivot_height": "mm", "Pivot_radius": "mm", "Pivot_total_number": "conteo",
         "Pivot_total_volume": "mm³", "Sample_total_volume": "mm³",
         "First_Failure_Load_N": "N"}
observed = frame[[*GEOMETRY, "First_Failure_Load_N"]]
profile = pd.DataFrame([
    {"variable": column, "unidad": units[column], "n": int(observed[column].count()),
     "distintos": int(observed[column].nunique()),
     "mediana": observed[column].median(),
     "Q1": observed[column].quantile(.25), "Q3": observed[column].quantile(.75),
     "mínimo": observed[column].min(), "máximo": observed[column].max()}
    for column in observed.columns
])
display(profile.round(3))
target_row = profile.set_index("variable").loc["First_Failure_Load_N"]
display(Markdown(f"La carga de primera falla va de **{target_row['mínimo']:.2f} a {target_row['máximo']:.2f} N**; "
                 f"su mediana es **{target_row['mediana']:.2f} N**. "
                 "El radio de pivote es constante y el filtro de varianza lo retirará en cada entrenamiento."))
'''),
        code(r'''
family = frame.groupby("n_cells_Y").First_Failure_Load_N.agg(
    n="size", media_N="mean", mediana_N="median", DE_N="std", minimo_N="min", maximo_N="max")
display(family.round(3))
grand_mean = frame.First_Failure_Load_N.mean()
between = sum(row.n * (row.media_N - grand_mean) ** 2 for row in family.itertuples())
total = float(((frame.First_Failure_Load_N - grand_mean) ** 2).sum())
share = between / total

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
ax[0].hist(y, bins=8, color="#4477aa", edgecolor="white")
ax[0].set(xlabel="Carga de primera falla [N]", ylabel="Frecuencia",
          title="Distribución de la respuesta")
levels = sorted(frame.n_cells_Y.unique())
ax[1].boxplot([frame.loc[frame.n_cells_Y == level, "First_Failure_Load_N"] for level in levels],
              tick_labels=[str(int(level)) for level in levels], patch_artist=True,
              boxprops={"facecolor": "#a9c9dd"}, medianprops={"color": "#233b53"})
ax[1].set(xlabel="Celdas en Y", ylabel="Carga de primera falla [N]",
          title="Distribución por arquitectura")
show_figure(fig)
display(Markdown(f"El **{share:.2%}** de la suma de cuadrados de la respuesta se ubica entre las tres familias Y. "
                 "Es una descomposición descriptiva del diseño, no precisión predictiva."))
'''),
        md("## 3. Relaciones bivariadas: la familia importa"),
        code(r'''
from scipy.stats import spearmanr

rows = [{"ámbito": "global", "n": len(frame),
         "rho_volumen_CAD_vs_carga": spearmanr(frame.Sample_total_volume, y).statistic}]
for level, part in frame.groupby("n_cells_Y"):
    rows.append({"ámbito": f"Y={int(level)}", "n": len(part),
                 "rho_volumen_CAD_vs_carga": spearmanr(
                     part.Sample_total_volume, part.First_Failure_Load_N).statistic})
association = pd.DataFrame(rows)
display(association.round(3))

fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
palette = {4: "#4477aa", 5: "#cc6677", 6: "#228833"}
for level, part in frame.groupby("n_cells_Y"):
    ax.scatter(part.Sample_total_volume, part.First_Failure_Load_N,
               s=50, alpha=.85, color=palette[int(level)], label=f"Y={int(level)}")
ax.set(xlabel="Volumen CAD declarado [mm³]", ylabel="Primera falla [N]",
       title="La asociación agregada mezcla arquitecturas")
ax.legend(title="Familia")
show_figure(fig)
display(Markdown("La correlación global y las correlaciones dentro de cada familia describen ámbitos distintos. "
                 "No se atribuye al volumen un efecto independiente sobre la falla."))
'''),
        md("## 4. Redundancia geométrica y decisión para modelado"),
        code(r'''
volume_sum = X.Fiber_total_volume + X.Pivot_total_volume
mapping = frame.groupby("n_cells_Y")[["Fiber_total_length", "Pivot_total_number"]].nunique()
display(pd.DataFrame({"suma_mínima_mm3": [volume_sum.min()],
                      "suma_máxima_mm3": [volume_sum.max()],
                      "rango_mm3": [volume_sum.max() - volume_sum.min()]}).round(8))
display(mapping.rename(columns={"Fiber_total_length": "longitudes_distintas",
                                "Pivot_total_number": "conteos_pivotes_distintos"}))
display(Markdown("Los dos volúmenes declarados son complementarios; longitud total, número de pivotes "
                 "y número de celdas en Y codifican el mismo eje de arquitectura. "
                 "La importancia individual de estas columnas puede repartirse entre ellas. "
                 "En el cuaderno 09 se permutan también como bloques."))
'''),
        md(r'''
## Lectura para el siguiente cuaderno

El soporte de nuevas familias es estrecho: solo se observan tres niveles de Y. Se conservarán las reservas por configuración y por familia ya definidas. Las respuestas posteriores al ensayo, incluidos carga final, desplazamientos y energía, quedan fuera de los predictores. La interpretación estadística completa y las revisiones de calidad permanecen en los informes originales; aquí se muestran los hallazgos que afectan las decisiones de ingeniería de características y validación.
'''),
    ]
    save("07_Analisis_Exploratorio_Parcial.ipynb", cells)


def engineering():
    cells = [
        md(r'''
# 08 · Ingeniería de características para árboles

El contraste propuesto se concentra en **A**, geometría original, y **B**, A más dos segundos momentos de sección de fibra. La selección se apoya en el [experimento anterior de ingeniería de características](../docs/experimentos_fe.md): B redujo ligeramente el MAE de Ridge por configuración; la razón adicional C y la retirada D no ofrecieron una mejora consistente. Esa evidencia procede de la misma campaña, por lo que A/B se evalúa de nuevo como comparación exploratoria, sin declarar B superior de antemano.
'''),
        code(SETUP),
        md("## 1. Evidencia previa y alternativas acotadas"),
        code(r'''
from src.parcial_arboles import load_study, pipeline
from src.feature_engineering import MOMENTS
from src.transformaciones_eda import GEOMETRY, geometry_features

historical = pd.read_csv(ROOT / "reports/feature_engineering/tables/comparacion_experimentos.csv")
historical = historical[historical.experimento.isin(["A", "B", "C", "D"])][
    ["protocolo", "experimento", "MAE_N", "RMSE_N", "R2_OOF"]]
display(historical.round(3))
'''),
        md(r'''
| Representación | Construcción | Decisión para esta etapa |
|---|---|---|
| A | Diez entradas originales de geometría previa. | Referencia de todos los árboles. |
| B | A + `b·h³/12` y `h·b³/12` [mm⁴]. | Candidata física; medir su cambio de error con parámetros fijos. |
| C | B + logaritmo de la razón de volúmenes. | Fuera del contraste actual por el resultado anterior. |
| D | C menos tres descriptores originales. | Fuera del contraste actual por el deterioro anterior. |

Los momentos son descriptores de una sección rectangular ideal. No son rigideces `EI` ni mediciones de resistencia. Se preservan las columnas de arquitectura y volúmenes en A/B para no imponer una reducción que ya falló; sus dependencias se tratarán en la interpretación de importancia.
'''),
        md("## 2. Cálculo verificable, sin respuesta ni identificador"),
        code(r'''
frame, X, y, splits, _, _ = load_study(ROOT)
assert list(X.columns) == GEOMETRY
assert "First_Failure_Load_N" not in X and "Case_n" not in X
case = X.iloc[[0]]
constructed = geometry_features(case)[MOMENTS]
manual = pd.DataFrame({
    MOMENTS[0]: case.Fiber_base * case.Fiber_height ** 3 / 12,
    MOMENTS[1]: case.Fiber_height * case.Fiber_base ** 3 / 12,
}, index=case.index)
assert np.allclose(constructed, manual)
display(pd.concat([case[["Fiber_base", "Fiber_height"]], constructed], axis=1).round(5))
'''),
        md("## 3. Transformaciones aprendidas solo en entrenamiento"),
        code(r'''
train, test = splits["configuracion"][0]
fit_a = pipeline("XGBoost", "A").fit(X.iloc[train], y[train])
fit_b = pipeline("XGBoost", "B").fit(X.iloc[train], y[train])
def kept_features(fitted):
    names = fitted.named_steps["features"].get_feature_names_out()
    return list(names[fitted.named_steps["variance"].get_support()])

display(pd.DataFrame([
    {"representación": "A", "entradas tras filtro": len(kept_features(fit_a)),
     "columnas": ", ".join(kept_features(fit_a))},
    {"representación": "B", "entradas tras filtro": len(kept_features(fit_b)),
     "columnas": ", ".join(kept_features(fit_b))},
]))
assert "Pivot_radius" not in kept_features(fit_a)
assert all(name in kept_features(fit_b) for name in MOMENTS)
assert set(X.index[train]).isdisjoint(X.index[test])
print("La imputación y el filtro se ajustaron con los casos del entrenamiento externo;")
print("las fórmulas por fila se aplican luego a la reserva externa sin consultar su respuesta.")
'''),
        md("## 4. Contraste actual A/B con los cuatro árboles"),
        code(r'''
from src.parcial_arboles import MODELS, load_baselines, run_baselines

try:
    current, _, chosen = load_baselines(ROOT)
except FileNotFoundError:
    current, _, chosen = run_baselines(ROOT)
paired = current[current.modelo.isin(MODELS)].pivot(
    index=["protocolo", "modelo"], columns="representacion", values="MAE_N").reset_index()
paired["cambio_B_menos_A_N"] = paired.B - paired.A
display(paired.round(3))
display(Markdown(f"B aporta dos momentos sin cambiar el algoritmo. En la validación principal, "
                 f"el menor MAE entre las parejas observadas corresponde a **{chosen['modelo']} "
                 f"con {chosen['representacion']}**. Un cambio negativo en la última columna "
                 "favorece B; la comparación usa esta misma campaña y sigue siendo exploratoria."))
'''),
        md(r'''
## Contrato para la comparación base

Los árboles reciben los valores numéricos sin estandarización. Se usa el mismo contrato de columnas, imputación por mediana y filtro de varianza para A y B en cada fold. La tabla actual no necesita imputar geometría; el paso se conserva dentro del pipeline para evitar fuga si más adelante faltara una medida. Ninguna selección supervisada de variables antecede a la reserva externa.

El cuaderno 09 decide con MAE fuera de entrenamiento si los momentos añaden utilidad para estos cuatro algoritmos; una ventaja observada aquí seguiría requiriendo ensayos independientes para confirmarse.
'''),
    ]
    save("08_Ingenieria_Caracteristicas_Arboles.ipynb", cells)


def models():
    cells = [
        md(r'''
# 09 · Árboles base, importancia y tuneo

Se estimará la carga de primera falla a partir de geometría previa al ensayo. El orden es: **cuatro modelos base de árboles con parámetros fijos → importancia por permutación del candidato → búsqueda de hiperparámetros dentro de cada entrenamiento externo**. La métrica principal es MAE en newtons. Se reutilizan las reservas históricas por configuración nominal y por familia Y. Los resultados son exploratorios porque el EDA y la decisión A/B ya utilizaron esta campaña.
'''),
        code(SETUP),
        md("## 1. Comparación base con A y B"),
        code(r'''
from src.parcial_arboles import (MODELS, PARAMETERS, GRIDS, run_baselines,
                                 run_importance, run_tuning)

display(pd.DataFrame([{"modelo": name, "parámetros fijos": str(PARAMETERS[name])}
                      for name in MODELS]))
summary, baseline_predictions, chosen = run_baselines(ROOT)
display(summary.round(3))
display(Markdown(f"El candidato de menor MAE por configuración entre los árboles es **{chosen['modelo']} "
                 f"con representación {chosen['representacion']}**: **{chosen['MAE_configuracion_N']:.3f} N**. "
                 "Esta selección se hace sobre la misma campaña y no constituye una prueba independiente."))
'''),
        code(r'''
fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
for axis, protocol in zip(axes, ["configuracion", "familia"]):
    part = summary[(summary.protocolo == protocol) & summary.modelo.isin(MODELS)].copy()
    part["etiqueta"] = part.modelo + " · " + part.representacion
    part = part.sort_values("MAE_N", ascending=False)
    colors = ["#4477aa" if rep == "A" else "#66aa77" for rep in part.representacion]
    axis.barh(part.etiqueta, part.MAE_N, color=colors)
    ref = summary[(summary.protocolo == protocol) & (summary.modelo == "Media_por_nivel_train")].iloc[0]
    axis.axvline(ref.MAE_N, color="#b54a4a", linestyle="--", label="Media por nivel")
    axis.set(xlabel="MAE fuera de entrenamiento [N]", title=protocol.capitalize())
    axis.legend(loc="lower right", fontsize=8)
show_figure(fig)

primary_ref = summary[(summary.protocolo == "configuracion") &
                      (summary.modelo == "Media_por_nivel_train")].iloc[0].MAE_N
display(Markdown(f"La referencia de **media por nivel** obtiene **{primary_ref:.3f} N** en la validación principal. "
                 "La ventaja relativa de cualquier árbol debe evaluarse frente a ella y frente a la reserva de familias."))
'''),
        md(r'''
Las predicciones de cada fold se agregan por caso para MAE, RMSE y R². Los parámetros son fijos en esta sección. La elección del candidato utiliza solo la métrica principal por configuración; el error por familia se informa como comprobación de transferencia y no se oculta si empeora. Las dos referencias simples se aprenden en cada entrenamiento externo.
'''),
        md("## 2. Importancia por permutación del candidato base"),
        code(r'''
importance, importance_repetitions = run_importance(ROOT, repeats=100)
display(importance[(importance.protocolo == "configuracion") &
                   (importance.tipo == "variable")].sort_values(
                       "delta_MAE_media_N", ascending=False).round(3))
display(importance[importance.tipo == "grupo"].sort_values(
    ["protocolo", "delta_MAE_media_N"], ascending=[True, False]).round(3))
'''),
        code(r'''
part = importance[(importance.protocolo == "configuracion") &
                  (importance.tipo == "variable")].sort_values("delta_MAE_media_N")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
for ax, subset, title in [(axes[0], part, "Escala completa"),
                           (axes[1], part[part.variable_grupo != "n_cells_Y"],
                            "Detalle sin celdas en Y")]:
    colors = ["#4477aa" if value > 0 else "#cc6677" for value in subset.delta_MAE_media_N]
    ax.barh(subset.etiqueta, subset.delta_MAE_media_N, color=colors)
    ax.axvline(0, color="#444444", linewidth=.8)
    ax.set(xlabel="Cambio medio en MAE [N]", title=title)
axes[1].set_xlim(-.5, 1.6)
fig.suptitle("Permutación marginal cruzada OOF")
show_figure(fig)
display(Markdown("Un cambio positivo significa que perturbar la columna aumentó el error del modelo evaluado. "
                 "Cero o cambios negativos se conservan tal como se calcularon. Las columnas correlacionadas "
                 "pueden repartirse la señal; la permutación conjunta ofrece una lectura complementaria. "
                 "Los percentiles de repeticiones reflejan variación Monte Carlo, no incertidumbre poblacional."))
'''),
        md(r'''
**Estimando:** para cada repetición se reasignan valores de X entre observaciones de toda la tabla; cada receptor reservado se predice con el modelo ajustado sin su grupo externo. Se usa la misma reasignación para comparar variables y se cambia conjuntamente cada bloque. Este procedimiento marginal puede crear combinaciones geométricas ausentes del experimento; por ello no mide un efecto mecánico aislado ni equivale a permutar dentro de folds de uno o dos casos.
'''),
        md("## 3. Búsqueda interna y evaluación externa del candidato"),
        code(r'''
display(Markdown(f"**Modelo y representación fijados antes de la búsqueda:** "
                 f"{chosen['modelo']} · {chosen['representacion']}. "
                 f"Rejilla: `{GRIDS[chosen['modelo']]}`. "
                 "El criterio interno es MAE medio entre grupos."))
comparison, tuned_predictions, searches, candidates = run_tuning(ROOT)
display(comparison[["protocolo", "MAE_base_N", "MAE_tuneado_N",
                    "delta_MAE_tuneado_menos_base_N", "RMSE_base_N",
                    "RMSE_tuneado_N", "R2_base", "R2_tuneado"]].round(3))
display(searches.groupby(["protocolo", "mejores_parametros"]).size().rename("folds").reset_index())
primary = comparison[comparison.protocolo == "configuracion"].iloc[0]
secondary = comparison[comparison.protocolo == "familia"].iloc[0]
display(Markdown(f"Al reservar configuraciones, el tuneo cambia el MAE en "
                 f"**{primary.delta_MAE_tuneado_menos_base_N:+.3f} N**; "
                 f"al reservar familias, en **{secondary.delta_MAE_tuneado_menos_base_N:+.3f} N**. "
                 "Por el criterio principal, se conserva el modelo base como candidato actual. "
                 "La mejora por familia debe leerse junto con su R² fuera de muestra."))
'''),
        code(r'''
fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
positions = np.arange(len(comparison))
base_bars = ax.bar(positions - .18, comparison.MAE_base_N, width=.36,
                   color="#4477aa", label="Base")
tuned_bars = ax.bar(positions + .18, comparison.MAE_tuneado_N, width=.36,
                    color="#66aa77", label="Tuneado")
ax.bar_label(base_bars, fmt="%.2f", padding=2)
ax.bar_label(tuned_bars, fmt="%.2f", padding=2)
ax.set_xticks(positions, ["Configuraciones", "Familias"])
ax.set(ylabel="MAE fuera de entrenamiento [N]", title="Cambio observado al buscar hiperparámetros")
ax.set_ylim(0, max(comparison.MAE_base_N.max(), comparison.MAE_tuneado_N.max()) * 1.15)
ax.legend()
show_figure(fig)

import json
final_record = json.loads((ROOT / "reports/parcial_arboles/tuning.json").read_text(encoding="utf-8"))
display(Markdown(f"**Configuración candidata al reajustar con toda la tabla:** "
                 f"`{final_record['seleccion_final_candidata']}`. "
                 "Su score interno no se presenta como otra evaluación externa."))
'''),
        md(r'''
## Lectura para la documentación

Las tablas en [`reports/parcial_arboles/`](../reports/parcial_arboles/) conservan predicciones por caso, métricas, cambios de MAE por permutación, candidatos de búsqueda y parámetros elegidos por fold. El tuneo se realiza dentro de cada entrenamiento externo; la pareja algoritmo/representación proviene de la comparación base OOF de esta misma campaña, por lo que su evaluación posterior sigue siendo exploratoria. Solo nuevos ensayos de geometrías y familias no utilizadas en estas decisiones permitirán confirmar generalización.
'''),
    ]
    save("09_Arboles_Baseline_Importancia_Tuning.ipynb", cells)


if __name__ == "__main__":
    eda()
    engineering()
    models()
    print("Cuadernos 07, 08 y 09 escritos en notebooks/")
