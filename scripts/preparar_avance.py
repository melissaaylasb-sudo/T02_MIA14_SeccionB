"""Construye el único notebook nuevo del avance; no altera cuadernos previos."""
from pathlib import Path
import nbformat

RAIZ=Path(__file__).resolve().parents[1]
cuaderno=nbformat.v4.new_notebook()
cuaderno.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
cuaderno.metadata.language_info={"name":"python","version":"3.13.5"}
cuaderno.metadata.avance={"base":"fb81ff8c3c538b5f93a907ccfed45ac580051dc6","protocolo":"config/avance_tesis.json"}


def texto(id, fuente):
    cuaderno.cells.append(nbformat.v4.new_markdown_cell(fuente.strip(),id=id))


def codigo(id, fuente):
    cuaderno.cells.append(nbformat.v4.new_code_cell(fuente.strip(),id=id))


texto("portada", """# Avance de tesis: características y optimización de la carga de primera falla

Se evalúa si modificar la representación geométrica o ampliar la búsqueda de parámetros mejora la predicción frente a referencias ya ejecutadas. La primera falla es la carga del primer evento de falla reportada en la fuente; su selección operacional exacta sigue pendiente de aclaración. El análisis utiliza exclusivamente geometría previa al ensayo.

Los antecedentes se conservan. Este notebook concentra el avance del 27 de noviembre de 2026, desde su referencia reproducida hasta sus resultados y limitaciones.""")
texto("diccionario", """## 1. Datos y definiciones
### 1.1 Diccionario de datos

| Variable en el avance | Significado | Unidad / uso |
|---|---|---|
| `carga_primera_falla_N` | Carga observada de primera falla | N; objetivo, nunca predictor |
| `celdas_y` | Número de celdas en dirección Y | Conteo; arquitectura |
| `altura_fibra`, `ancho_fibra` | Dimensiones de sección de fibra | mm |
| `longitud_fibras` | Longitud total declarada de fibras | mm |
| `volumen_fibras` | Volumen declarado de fibras | mm³ |
| `altura_pivote`, `radio_pivote` | Dimensiones de pivote | mm |
| `numero_pivotes` | Total de pivotes | Conteo |
| `volumen_pivotes` | Volumen declarado de pivotes | mm³ |
| `volumen_probeta` | Volumen global declarado | mm³; no sustituir por suma de componentes |
| `caso` | Identificador de la probeta ensayada | Solo trazabilidad, nunca predictor |

Los nombres originales se traducen al cargar los datos. La fuente conserva sus nombres y valores.""")
codigo("importaciones", """from pathlib import Path
import sys
from functools import partial
from time import perf_counter
import json
import numpy as np
import pandas as pd
import joblib
import warnings
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="IProgress not found.*")
    import optuna
from optuna.samplers import TPESampler
from sklearn.metrics import mean_absolute_error
from src_placeholder import unused
""".replace("from src_placeholder import unused", """raiz = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config/avance_tesis.json").exists())
sys.path.insert(0, str(raiz))
from src.avance_tesis import (
    SALIDA, cargar_estudio, auditar_datos, reproducir_antecedentes,
    MotorAvance, resumir, evaluar_adopcion, guardar_json, construir_modelo, parametros_efectivos,
)
optuna.logging.set_verbosity(optuna.logging.WARNING)"""))
codigo("datos", """configuracion = json.loads((raiz / "config/avance_tesis.json").read_text(encoding="utf8"))
tabla, geometrias, cargas, reservas, grupos = cargar_estudio()
revision_datos = auditar_datos(tabla, geometrias)
SALIDA.mkdir(parents=True, exist_ok=True)
revision_datos.to_csv(SALIDA / "revision_datos.csv", index=False)
semilla_modelo = configuracion["semilla_modelo"]       # 42: continuidad con la entrega anterior
semilla_busqueda = configuracion["semilla_busqueda"]   # 73129: orden y propuestas de TPE
semillas_sensibilidad = configuracion["semillas_sensibilidad"]  # 73129 y 104729
motor = MotorAvance(tabla, geometrias, cargas, reservas, grupos, configuracion)""")
texto("metodo", """### 1.2 Protocolo de evaluación

**Configuración reservada:** apartar conjuntamente una combinación de Y, altura de fibra y altura de pivote. **Nivel Y ausente:** apartar una familia Y completa; el nivel intermedio implica interpolación y los extremos extrapolación. Una probeta es el espécimen físico ensayado.

Se reutilizan las reservas históricas. Dentro de cada entrenamiento se usa GroupKFold por configuración o reserva por nivel Y. La imputación, los filtros y el escalado se aprenden allí. El MAE interno agrupa predicciones y pondera por igual cada observación. El GridSearchCV anterior ponderaba por igual los folds: se calcula también un control de rejilla con el nuevo objetivo.

Al reservar un nivel Y, cada ajuste interno por nivel dispone de un único Y en su entrenamiento: Y se vuelve constante y el filtro lo excluye. Por tanto, ese objetivo interno evalúa una transferencia más restrictiva que el ajuste externo y no puede aprender un efecto entre niveles de Y. Se conserva el protocolo para comparar los procedimientos; esta limitación no se resuelve ampliando el presupuesto de búsqueda.

La campaña ya se utilizó para decisiones anteriores. La evaluación es exploratoria, aunque la selección nueva respeta las reservas. No constituye validación prospectiva independiente.""")
texto("referencias", """## 2. Referencias preliminares reproducidas

Se vuelven a ejecutar los árboles A/B y el tuning de la entrega parcial, escribiendo en una carpeta nueva. Se comprueban las predicciones frente a las guardadas. La media por nivel usa solo el entrenamiento; si Y está ausente utiliza la media global del entrenamiento. La regresión lineal histórica se reproduce con su misma base independiente y particiones.""")
codigo("reproducir", """predicciones_previas, predicciones_tuning_previo = reproducir_antecedentes()
motor.incorporar_previo(predicciones_previas, "Media_por_nivel", "Media_por_nivel_train", "referencia")
motor.incorporar_previo(predicciones_tuning_previo, "XGB_grid_previo", "XGBoost", "A")
for protocolo, particiones in reservas.items():
    for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
        motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue, "Lineal_historica", "Lineal", "A")
lineal_actual = pd.DataFrame(motor.predicciones).query("procedimiento == 'Lineal_historica'")
lineal_previa = pd.read_csv(SALIDA / "referencia_lineal_verificada.csv")
comparacion_lineal = lineal_actual.merge(lineal_previa, on=["protocolo", "pliegue", "caso"], suffixes=("", "_previa"), validate="one_to_one")
assert len(comparacion_lineal) == len(lineal_actual) == len(lineal_previa)
np.testing.assert_allclose(comparacion_lineal.observado_N, comparacion_lineal.observado_N_previa, atol=1e-10)
np.testing.assert_allclose(comparacion_lineal.predicho_N, comparacion_lineal.predicho_N_previa, rtol=1e-10, atol=1e-7)""")
texto("variantes", """## 3. Ingeniería de características
### 3.1 Variantes y fundamento

| Variante | Intervención respecto de A | Hipótesis a evaluar |
|---|---|---|
| A | Geometría original | Referencia |
| B_h3 | Añadir bh³/12 | Describir un segundo momento de sección |
| B_b3 | Añadir hb³/12 | Describir el segundo momento respecto del otro eje |
| B | Añadir ambos momentos | Antecedente; evaluar si combinarlos aporta información útil al estimador |
| S | Añadir área bh y aspecto h/b | Separar tamaño y forma de la sección |

Son transformaciones deterministas de datos existentes, no información experimental nueva. Los momentos tienen unidad mm⁴; área, mm²; aspecto, adimensional. No equivalen a rigidez EI ni demuestran un mecanismo de falla. Se reutilizan las fórmulas del EDA.

### 3.2 Ablación con parámetros fijos

El algoritmo y sus parámetros se mantienen. Cada comparación cambia solo las características.""")
codigo("ablacion", """for protocolo, particiones in reservas.items():
    for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
        for variante in configuracion["variantes"]:
            procedimiento = "XGB_A_inicial" if variante == "A" else "XGB_" + variante + "_fijo"
            motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                                 procedimiento, "XGBoost", variante, semilla=semilla_modelo)
motor.guardar()""")
texto("tuning", """## 4. Optimización de XGBoost
### 4.1 Espacio de búsqueda y semillas

XGBoost suma árboles que corrigen errores del conjunto anterior. Se amplía su búsqueda mediante **Optuna TPESampler**, que utiliza resultados internos previos para proponer parámetros. Se ejecutan 50 ensayos por estudio, secuencialmente, con `seed=73129`, sin pruning ni parada temprana. El primer ensayo evalúa la configuración inicial; esta también actúa como control de selección.

| Parámetro | Rango | Función |
|---|---|---|
| `n_estimators` | 40–240, paso 20 | Número de árboles |
| `learning_rate` | 0,01–0,20, escala logarítmica | Peso de cada actualización |
| `max_depth` | 1–3 | Profundidad máxima |
| `min_child_weight` | 1–6 | Peso mínimo requerido en una hoja |
| `subsample` | 0,70–1 | Fracción de filas por árbol |
| `colsample_bytree` | 0,70–1 | Fracción de variables por árbol |
| `reg_alpha` | 0–10 | Penalización L1 |
| `reg_lambda` | 0,1–30, escala logarítmica | Penalización L2 |

Los rangos favorecen árboles poco profundos y exploran regularización y muestreo sin ampliar el presupuesto según el error externo. El modelo usa `random_state=42` para conservar la referencia; la búsqueda usa 73129. Las particiones no se barajan.

### 4.2 Selección de características y tuning dentro del entrenamiento

Primero se elige A/B_h3/B_b3/B/S por MAE interno del modelo fijo. Después se optimiza solo esa representación y se compara con optimizar A. Si se elige A se reutiliza exactamente su estudio. En empate numérico se prioriza A y el orden declarado. El grupo externo permanece fuera de ambas decisiones.""")
codigo("busqueda-xgb", """from itertools import product
for protocolo, particiones in reservas.items():
    for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
        variante_elegida = motor.seleccionar_variante(entrenamiento, protocolo, pliegue)
        motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                             "XGB_FE_fijo", "XGBoost", variante_elegida, semilla=semilla_modelo)
        parametros_por_variante = {}
        for procedimiento, variante in [("XGB_A_TPE", "A"), ("XGB_FE_TPE", variante_elegida)]:
            lotes = motor.preparar(entrenamiento, protocolo, variante, "XGBoost")
            if variante not in parametros_por_variante:
                estudio = motor.iniciar_estudio(TPESampler(seed=semilla_busqueda), "XGBoost")
                inicio = perf_counter()
                estudio.optimize(partial(motor.objetivo, lotes=lotes, familia="XGBoost"),
                                 n_trials=configuracion["ensayos"], n_jobs=1)
                parametros = motor.registrar_busqueda(estudio, lotes, "XGBoost", variante,
                    protocolo, pliegue, procedimiento, perf_counter()-inicio)
                parametros_por_variante[variante] = parametros
            parametros = parametros_por_variante[variante]
            motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                                 procedimiento, "XGBoost", variante, parametros, semilla_modelo)
        # Control: misma rejilla histórica, pero MAE interno ponderado por observación.
        lotes_a = motor.preparar(entrenamiento, protocolo, "A", "XGBoost")
        rejilla = [{"max_depth":d,"min_child_weight":w} for d,w in product([1,2],[1,3])]
        puntuaciones = [motor.evaluar_interno(lotes_a,"XGBoost",p,semilla_modelo) for p in rejilla]
        parametros_rejilla = rejilla[int(np.argmin(puntuaciones))]
        motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                             "XGB_grid_observacion", "XGBoost", "A", parametros_rejilla, semilla_modelo)
        motor.guardar()""")
texto("decision-alternativas", """## 5. Alternativas condicionadas al resultado de XGBoost

La regla de adopción exige reducir el MAE nominal al menos 1 N frente a la media por nivel y al XGBoost inicial, no empeorar su RMSE y mejorar más de la mitad de grupos frente a ambas referencias. Además, el MAE por nivel no debe empeorar frente al XGBoost inicial. El umbral es operativo, no una tolerancia mecánica validada.

Si ninguna rama XGBoost cumple, se evalúan **Ridge compacto** y **SVR-RBF compacto**, ambos con Y, altura/ancho de fibra, altura de pivote, área y aspecto. Reducir descriptores redundantes es la hipótesis; ambos algoritmos ya tienen antecedentes y no se presentan como nuevos.

Ridge ajusta una relación lineal penalizando la magnitud de sus coeficientes; puede representar una tendencia continua en Y. SVR-RBF combina similitudes geométricas en un espacio no lineal y una banda de tolerancia al error. Ninguno garantiza transferencia a niveles ausentes.

Se compara su especificación fija dentro del entrenamiento y se optimiza únicamente la alternativa elegida allí. Ridge: `alpha` entre 1e-4 y 1000. SVR: `C` entre 1 y 1000, `epsilon` entre 0,1 y 10 N, `gamma` entre 0,001 y 1, en escala logarítmica. Se mantiene el presupuesto de 50 ensayos. El modelo fijo participa como control, incluyendo `gamma='scale'` para SVR.""")
codigo("alternativas", """predicciones = pd.DataFrame(motor.predicciones)
decisiones_xgb = pd.concat([evaluar_adopcion(predicciones, p, configuracion)
                           for p in ["XGB_A_TPE", "XGB_FE_TPE"]], ignore_index=True)
evaluar_alternativas = not decisiones_xgb.adoptar.any()
guardar_json(SALIDA / "activacion_alternativas.json", {"ejecutadas":bool(evaluar_alternativas),
    "motivo":"Ninguna rama XGBoost cumple adopción" if evaluar_alternativas else "XGBoost cumple la regla"})
if evaluar_alternativas:
    for protocolo, particiones in reservas.items():
        for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
            for familia in configuracion["alternativas"]:
                motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                                     familia + "_fijo", familia, "compacta")
            familia = motor.seleccionar_alternativa(entrenamiento, protocolo, pliegue)
            motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                                 "Alternativa_seleccion_fija", familia, "compacta")
            lotes = motor.preparar(entrenamiento, protocolo, "compacta", familia)
            estudio = motor.iniciar_estudio(TPESampler(seed=semilla_busqueda), familia)
            inicio = perf_counter()
            estudio.optimize(partial(motor.objetivo, lotes=lotes, familia=familia),
                             n_trials=configuracion["ensayos"], n_jobs=1)
            parametros = motor.registrar_busqueda(estudio, lotes, familia, "compacta",
                protocolo, pliegue, "Alternativa_TPE", perf_counter()-inicio)
            motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                                 "Alternativa_TPE", familia, "compacta", parametros)
            motor.guardar()""")
texto("sensibilidad", """## 6. Comparación final y estabilidad
### 6.1 Sensibilidad a la semilla del estimador

Se conservan los parámetros y representaciones elegidos y se reajusta XGBoost con semillas 73129 y 104729. Se comparan con 42 sin elegir la más favorable. Esta prueba evalúa aleatoriedad del estimador condicionada a la búsqueda original; no evalúa la variación entre búsquedas TPE. Ridge y SVR son deterministas en estas especificaciones.""")
codigo("semillas", """for procedimiento in ["XGB_A_TPE", "XGB_FE_TPE"]:
    for semilla in semillas_sensibilidad:
        for protocolo, particiones in reservas.items():
            for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
                receta = motor.recetas[procedimiento, protocolo, pliegue]
                motor.evaluar_externo(entrenamiento, prueba, protocolo, pliegue,
                    procedimiento + "_semilla_" + str(semilla), receta["familia"], receta["variante"],
                    receta["parametros"], semilla)
motor.guardar()
predicciones = pd.DataFrame(motor.predicciones)
metricas = resumir(predicciones)
candidatos = ["XGB_A_TPE", "XGB_FE_TPE"] + (["Alternativa_TPE"] if evaluar_alternativas else [])
decisiones = pd.concat([evaluar_adopcion(predicciones, p, configuracion) for p in candidatos], ignore_index=True)
decisiones.to_csv(SALIDA / "decisiones.csv", index=False)
candidato = metricas.loc[metricas.protocolo.eq("configuracion") & metricas.procedimiento.isin(candidatos)].sort_values("MAE_N").iloc[0].procedimiento
guardar_json(SALIDA / "candidato.json", {"procedimiento":candidato,"seleccion":"Menor MAE nominal entre procedimientos nuevos; descriptiva y retrospectiva"})""")
texto("receta-final", """## 7. Receta candidata final

Se repite únicamente el procedimiento elegido sobre la campaña, con selección y búsqueda interna, para obtener una receta candidata. Su error interno no es una nueva evaluación externa. La decisión de recomendar su uso depende de la comparación anterior y de validación futura.""")
codigo("modelo-final", """entrenamiento_completo = np.arange(len(geometrias))
if candidato == "Alternativa_TPE":
    familia_final = motor.seleccionar_alternativa(entrenamiento_completo,"configuracion",0)
    variante_final = "compacta"
else:
    familia_final = "XGBoost"
    variante_final = "A" if candidato == "XGB_A_TPE" else motor.seleccionar_variante(entrenamiento_completo,"configuracion",0)
lotes_finales = motor.preparar(entrenamiento_completo,"configuracion",variante_final,familia_final)
estudio_final = motor.iniciar_estudio(TPESampler(seed=semilla_busqueda),familia_final)
inicio = perf_counter()
estudio_final.optimize(partial(motor.objetivo,lotes=lotes_finales,familia=familia_final),
                       n_trials=configuracion["ensayos"],n_jobs=1)
parametros_finales = motor.registrar_busqueda(estudio_final,lotes_finales,familia_final,variante_final,
    "reajuste_final",0,"Receta_final",perf_counter()-inicio)
modelo_final = construir_modelo(familia_final,variante_final,parametros_finales,semilla_modelo)
modelo_final.fit(geometrias,cargas)
guardar_json(SALIDA / "receta_final.json", {"procedimiento":candidato,"familia":familia_final,
    "variante":variante_final,"parametros_busqueda":parametros_finales,
    "parametros_modelo":modelo_final.named_steps["modelo"].get_params(),
    "parametros_efectivos":parametros_efectivos(modelo_final),
    "semilla_busqueda":semilla_busqueda,"semilla_modelo":semilla_modelo,
    "MAE_interno_N":motor.busquedas[-1]["MAE_interno_N"]})
motor.guardar()
joblib.dump(motor, SALIDA / "motor_local.joblib")
_ = joblib.dump(modelo_final, SALIDA / "modelo_candidato_local.joblib")""")

from presentar_avance import enriquecer
cuaderno = enriquecer(cuaderno)
nbformat.validate(cuaderno)
nbformat.write(cuaderno,RAIZ/"notebooks/11_Avance_Tesis_Mejora_Modelo.ipynb")
print("Notebook del avance preparado")
