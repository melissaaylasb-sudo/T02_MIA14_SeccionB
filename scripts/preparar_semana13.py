"""Construye un único notebook del sprint 13; no toca entregas anteriores."""
from pathlib import Path
import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
celdas = []
def md(s): celdas.append(nbf.v4.new_markdown_cell(s))
def py(s): celdas.append(nbf.v4.new_code_cell(s))

md('''# Semana 13 · Contribución de la geometría y análisis de errores

**Pregunta del sprint:** ¿qué información adicional aporta el bloque de arquitectura y volúmenes, y en qué geometrías se concentra el error al estimar la carga de inicio de fractura?

Se conserva el avance anterior. El experimento principal retira grupos de variables; el segundo simula entradas geométricas faltantes. Los resultados corresponden a la campaña ya explorada y se interpretan como evidencia descriptiva.''')
md('''## 1. Entradas y punto de comparación
### 1.1 Diccionario de datos

| Variable en el código | Significado | Unidad / función |
|---|---|---|
| carga_inicio_fractura_N | Fuerza del primer evento de rotura reportado en la fuente | N; respuesta observada |
| celdas_y | Celdas en la dirección Y | Conteo; arquitectura y agrupación |
| altura_fibra, ancho_fibra | Dimensiones de la sección de fibra | mm; entradas |
| longitud_fibras | Longitud total declarada de fibras | mm; entrada |
| altura_pivote, radio_pivote | Dimensiones de los conectores | mm; entradas; radio constante |
| numero_pivotes | Cantidad de conectores | Conteo; entrada |
| volumen_fibras, volumen_pivotes, volumen_probeta | Volúmenes declarados por la fuente | mm³; entradas |
| caso | Identificador para enlazar geometría, carga y predicción | Metadato; excluido del modelo |

Se reutilizan la curaduría y las particiones anteriores. El objetivo mantiene los valores de la fuente; no se sustituye por carga máxima ni terminal. Las discrepancias entre fuentes siguen pendientes de aclaración.''')
py('''from pathlib import Path
import sys, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
raiz = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'config/semana13.json').exists())
sys.path.insert(0, str(raiz))
from src.semana13_estudio import Estudio13, SeleccionarColumnas
from src.avance_tesis import ContratoEspanol
from src import semana13_vista as vista
get_ipython().run_line_magic('matplotlib', 'inline')
configuracion = json.loads((raiz/'config/semana13.json').read_text(encoding='utf-8'))''')
md('''### 1.2 Resultados que se conservan del sprint anterior

La media por nivel fue el control con menor MAE en la evaluación principal. XGBoost sigue siendo la referencia aprendida retenida: el procedimiento optimizado de semana 12 no cumplió la regla de adopción. La red de dos capas destacó únicamente con nivel Y ausente. La PG parsimoniosa seleccionada en el reajuste final fue una receta candidata; su error interno no reemplaza la evaluación reservada.''')
py('''antecedentes = pd.read_csv(raiz/'reports/semana12/metricas.csv')
etiquetas_anteriores = {
    'Media_por_nivel': 'Media por nivel', 'XGB_A_inicial': 'XGBoost retenido',
    'PG_pareto__A': 'PG con NSGA-II inicial', 'Red_dos_capas__A': 'Red de dos capas inicial',
    'Seleccion_TPE': 'Selección de modelos + TPE'}
resumen_anterior = antecedentes[antecedentes.procedimiento.isin(etiquetas_anteriores)].copy()
resumen_anterior['Modelo anterior'] = resumen_anterior.procedimiento.map(etiquetas_anteriores)
vista.tabla(resumen_anterior[['protocolo','Modelo anterior','MAE_N','RMSE_N']])''')
md('''## 2. Comparación controlada
### 2.1 Modelo, hiperparámetros y semillas

XGBoost combina árboles de regresión sucesivos para corregir errores de predicción. Se conserva su configuración previa. **No se hace una nueva búsqueda Optuna en este sprint:** se quiere aislar el efecto de retirar información. Cada variante vuelve a entrenarse en su partición; no se reutiliza un modelo ajustado con toda la campaña.

La semilla 42 conserva la referencia histórica. Las semillas 73129 y 130363 comprueban sensibilidad del ajuste; 104729 controla las permutaciones y 155921 los faltantes sintéticos. Ninguna se elige por su resultado.''')
py('''semilla_modelos = 42
semillas_control = [73129, 130363]
semilla_permutacion = 104729
semilla_faltantes = 155921
parametros_modelo = {
    'n_estimators': 80, 'learning_rate': 0.05, 'max_depth': 2,
    'min_child_weight': 1, 'objective': 'reg:squarederror', 'tree_method': 'hist',
    'subsample': 1.0, 'colsample_bytree': 1.0, 'reg_alpha': 0.0,
    'reg_lambda': 1.0, 'n_jobs': 1, 'verbosity': 0,
}
assert parametros_modelo == configuracion['parametros']
assert semilla_modelos == configuracion['semilla_principal']
assert semillas_control == configuracion['semillas_sensibilidad']
assert semilla_permutacion == configuracion['semilla_permutacion']
assert semilla_faltantes == configuracion['semilla_faltantes']
estudio = Estudio13(configuracion)''')
md('''### 2.2 Reservas y variantes

**Configuraciones reservadas:** excluir una combinación de Y, altura de fibra y altura de pivote. Es el contraste principal. **Nivel Y ausente:** excluir un nivel completo; el intermedio es interpolación y los extremos son extrapolación respecto de Y. No se mezclan sus errores.

| Variante | Entradas retiradas | Función en el experimento |
|---|---|---|
| Completo | Ninguna | Referencia aprendida retenida |
| Sin arquitectura | Celdas Y, longitud de fibras y número de pivotes | Diagnóstico de información compartida |
| Sin volúmenes | Volúmenes de fibras, pivotes y probeta | Diagnóstico de simplificación |
| Sin ambos bloques | Arquitectura y volúmenes conjuntamente | Contraste principal de H3 |

Las columnas se retiran antes de imputar y filtrar varianza; no se generan derivados que las reintroduzcan. Los grupos de evaluación se mantienen aunque su variable se retire del modelo. La imputación usa medianas de entrenamiento y el radio constante se excluye por varianza nula. No se añaden observaciones ni se alteran cargas.''')
md('''**Paso 1. Definir qué información se retira.** El modelo completo conserva las entradas. Las otras variantes excluyen las columnas indicadas; se mantienen las mismas reservas.''')
py('''bloque_arquitectura = ['celdas_y', 'longitud_fibras', 'numero_pivotes']
bloque_volumenes = ['volumen_fibras', 'volumen_pivotes', 'volumen_probeta']
variables_retiradas = {
    'completo': [],
    'sin_arquitectura': bloque_arquitectura,
    'sin_volumenes': bloque_volumenes,
    'sin_bloque': bloque_arquitectura + bloque_volumenes,
}
geometria = estudio.X
carga_observada = estudio.y
columnas_por_variante = {
    variante: [columna for columna in geometria.columns if columna not in retiradas]
    for variante, retiradas in variables_retiradas.items()
}
assert columnas_por_variante == estudio.columnas''')
md('''**Paso 2. Reentrenar y predecir con cada variante.** `SeleccionarColumnas` conserva únicamente las entradas permitidas, antes de imputar. `fit` recibe solo entrenamiento y `predict` recibe la reserva. El XGBoost, sus hiperparámetros y la semilla aparecen explícitamente. El registro auxiliar únicamente guarda y comprueba los resultados.''')
py('''# Una nueva instancia permite volver a ejecutar esta celda sin duplicar registros.
estudio = Estudio13(configuracion)
with threadpool_limits(limits=1):
    for semilla in [semilla_modelos, *semillas_control]:
        for protocolo, particiones in estudio.reservas.items():
            for pliegue, (entrenamiento, reserva) in enumerate(particiones, start=1):
                assert not set(entrenamiento) & set(reserva)
                grupos = estudio.grupos[protocolo]
                assert not set(grupos.iloc[entrenamiento]) & set(grupos.iloc[reserva])

                for variante, columnas in columnas_por_variante.items():
                    modelo = Pipeline([
                        ('contrato', ContratoEspanol()),
                        ('columnas', SeleccionarColumnas(columnas)),  # Ablación real.
                        ('imputacion', SimpleImputer(strategy='median', keep_empty_features=True)
                         .set_output(transform='pandas')),
                        ('varianza', VarianceThreshold()),
                        ('modelo', XGBRegressor(**parametros_modelo, random_state=semilla)),
                    ])
                    inicio = time.perf_counter()
                    with warnings.catch_warnings(record=True) as avisos:
                        warnings.simplefilter('always')
                        modelo.fit(geometria.iloc[entrenamiento], carga_observada.iloc[entrenamiento])
                    predicciones = modelo.predict(geometria.iloc[reserva])

                    estudio.registrar_ajuste(
                        modelo, predicciones, protocolo, pliegue, variante, semilla,
                        entrenamiento, reserva, time.perf_counter()-inicio, avisos)
estudio.resumir_ajustes()''')
md('''**Paso 3. Comparar las predicciones reservadas.** Se calcula el error sobre los mismos registros y se verifican las referencias contra el sprint anterior. Las tablas y los gráficos siguientes utilizan las predicciones del bucle anterior.''')
py('''estudio.referencias()  # Verifica también las predicciones históricas del modelo completo.
metricas = estudio.tablas['metricas']
vista.tabla(metricas[['protocolo','variante','MAE_N','RMSE_N','R2','sesgo_N']])''')
md('''## 3. Resultado del experimento de ablación
### 3.1 Error respecto del modelo completo

MAE es el promedio del error absoluto en N. RMSE da mayor peso a errores grandes; R² compara con la variabilidad de la carga y puede ser negativo. El sesgo es predicción menos observación. Las métricas agregan predicciones por registro, sin dar igual peso a reservas de distinto soporte.''')
py('''vista.barras(metricas)''')
md('''Cada barra resume predicciones de grupos reservados. Sus etiquetas indican MAE en N; una barra menor representa menos error. Los paneles corresponden a dos exigencias distintas de predicción.''')
py('''vista.interpretar_ablaciones(metricas)''')
md('''### 3.2 Contribución del bloque y contraste de H3

Se comparan dos operaciones: **retirar y reentrenar** mide si las entradas restantes compensan la información perdida; **permutar sin reentrenar** mide la dependencia del modelo completo ya ajustado. Se reasigna conjuntamente el perfil del bloque, conservando sus relaciones internas, con 100 repeticiones.

Los donantes geométricos proceden de la misma campaña, sin usar sus respuestas. El receptor siempre conserva el modelo entrenado sin su grupo. La perturbación global puede crear combinaciones no ensayadas: es sensibilidad descriptiva. El criterio de H3 requiere que ambos aumentos sean ≥ 1 N por configuración; es un umbral propuesto, no una tolerancia mecánica ni significancia estadística.''')
py('''estudio.permutar()
estudio.concluir()
contribucion = estudio.tablas['contribucion']
vista.tabla(contribucion[['protocolo','bloque','delta_ablacion_N','delta_permutacion_N','cumple_umbral']])
vista.contribucion(contribucion)''')
md('''Las barras muestran cambios respecto del modelo completo: positivo indica mayor error. La línea de 1 N es el umbral metodológico. Solo el bloque conjunto por configuración es el contraste principal de H3; los demás resultados son diagnósticos secundarios.''')
py('''vista.interpretar_contribucion(contribucion)''')
md('''### 3.3 Sensibilidad por característica

La importancia se recalcula para el XGBoost de este sprint. No se trasladan los SHAP del procedimiento de selección anterior a este modelo fijo.''')
py('''importancia = vista.importancia(estudio.tablas['permutacion'])''')
md('''Cada etiqueta es el aumento medio de MAE al permutar una característica, manteniendo el modelo ajustado. Valores negativos indican que esa perturbación redujo el error en esta evaluación; no implican que la característica sea físicamente perjudicial.''')
py('''principal_importancia = importancia.sort_values('delta_MAE_N', ascending=False).iloc[0]
vista.interpretar(f"La mayor sensibilidad individual aparece en **{vista.NOMBRES.get(principal_importancia.bloque, principal_importancia.bloque)}**, con **{vista.numero(principal_importancia.delta_MAE_N)} N** de aumento medio. Las dependencias geométricas impiden convertir esta clasificación en un orden causal de diseño. Para priorizar medición se contrasta con la retirada y el reajuste del bloque.")
vista.tabla(estudio.tablas['permutacion'].query("protocolo == 'configuracion' and bloque == 'arquitectura_y_volumenes'")[['modo','delta_MAE_N','p05_N','p95_N']])
vista.interpretar('La permutación dentro del mismo Y conserva el nivel celular. Un efecto menor que el global indica dependencia del contraste entre niveles; si una entrada es constante dentro de Y, esta operación no puede medir su aporte. P05–P95 describe las permutaciones, no un intervalo de confianza poblacional.')''')
md('''## 4. Análisis de errores por grupos
### 4.1 Slicing por características físicas

Se usan cortes definidos antes del cálculo: Y, altura de fibra y altura de pivote. Se muestran valores observados de esas dimensiones, sin buscar umbrales favorables. Los cortes comparten registros y su soporte se conserva en la evidencia técnica; sus promedios no prueban estabilidad poblacional.''')
py('''segmentos = estudio.tablas['segmentos']
vista.mapas_segmentos(segmentos)''')
md('''Cada celda muestra MAE en N para una variante y un grupo físico. La escala de color es común dentro de cada protocolo. Los colores no deben compararse directamente entre las dos filas de protocolos.''')
py('''vista.interpretar_segmentos(segmentos)
vista.tabla(segmentos.query("segmento == 'celdas_y' and variante in ['completo','sin_volumenes']")[['protocolo','variante','valor','MAE_N','RMSE_N','sesgo_N','delta_MAE_N']])''')
md('''### 4.2 Predicciones, residuos y casos de mayor error''')
py('''vista.diagnostico(estudio.pares)''')
md('''Arriba, la diagonal representa coincidencia entre carga observada y predicha. Abajo, residuos negativos indican subestimación y positivos sobreestimación. El color identifica Y; la anotación señala el caso con mayor error absoluto del modelo completo en cada protocolo.''')
py('''vista.interpretar_errores(estudio.pares)
vista.tabla(estudio.tablas['casos_error'].query("variante == 'completo'")[['protocolo','caso','observado_N','predicho_N','error_N','residuo_N']])''')
md('''## 5. Estabilidad del contraste
### 5.1 Sensibilidad a la semilla del estimador

Se conserva el algoritmo, las particiones y los hiperparámetros. La semilla principal sigue siendo 42. Con `subsample = colsample_bytree = 1`, la receta puede producir resultados idénticos: variar la semilla no introduce por sí solo variaciones del experimento físico.''')
py('''metricas_semillas = estudio.tablas['metricas_semillas']
vista.semillas(metricas_semillas)''')
md('''Cada fila mantiene una variante y cada columna cambia únicamente la semilla. Las etiquetas muestran MAE en N. Valores iguales corresponden a ejecuciones independientes con la misma receta; las escalas de color son propias de cada protocolo.''')
py('''rangos_semillas = metricas_semillas.groupby(['protocolo','variante']).MAE_N.agg(['min','max']).reset_index()
rangos_semillas['Variación de MAE [N]'] = rangos_semillas['max']-rangos_semillas['min']
vista.tabla(rangos_semillas.rename(columns={'min':'MAE mínimo [N]','max':'MAE máximo [N]'}))
variacion_maxima = rangos_semillas['Variación de MAE [N]'].max()
vista.interpretar(f'La variación máxima de MAE entre semillas es **{vista.numero(variacion_maxima, 6)} N**. Esto describe reproducibilidad condicionada a la receta y las reservas; no demuestra robustez frente a nuevas muestras o campañas. No se cambia la semilla principal por el resultado.')''')
md('''## 6. Robustez ante entradas faltantes
### 6.1 Experimento opcional ejecutado

Se congela el modelo completo de cada reserva y se simula ausencia MCAR en **altura de fibra, ancho de fibra y altura de pivote**, con probabilidades de 0 %, 5 %, 10 % y 20 % por entrada y 50 repeticiones. Las tasas comparten números aleatorios para obtener máscaras anidadas. Se conserva la carga y se utiliza el imputador aprendido en entrenamiento. No se vuelve a ajustar el modelo ni se utiliza el objetivo para generar ausencias.''')
py('''estudio.robustez()
robustez = estudio.tablas['robustez']
vista.tabla(robustez[['protocolo','tasa','MAE_N','RMSE_N','delta_MAE_N','desviacion_N']])
vista.faltantes(robustez)''')
md('''La curva muestra el MAE medio de las perturbaciones y la banda sus percentiles 5 y 95. La probabilidad de ausencia se aplica solo a las entradas declaradas. La banda describe la simulación; no es un intervalo de confianza sobre el desempeño en otra campaña.''')
py('''vista.interpretar_robustez(robustez)''')
md('''## 7. Resultados y decisión
### 7.1 Comparación con la referencia conservada

Una variante simplificada se propone para sustitución solo si reduce al menos 1 N el MAE principal frente al completo y la media por nivel, no empeora RMSE frente a ambas y no aumenta MAE con nivel Y ausente respecto del completo. La regla se fijó antes del cálculo nuevo. El resultado seguirá necesitando confirmación independiente.''')
py('''vista.tabla(estudio.tablas['decisiones'])''')
md('''### 7.2 Conclusiones exploratorias y aportes a la tesis

Las conclusiones integran la comparación de errores, el contraste del bloque físico y las condiciones de uso. Los valores se calculan a partir de las tablas ejecutadas.''')
py('''vista.interpretar(vista.conclusiones(estudio))
verificacion = estudio.verificar()''')
md('''### 7.3 Acciones físicas y metodológicas

1. Priorizar la documentación y medición coherente del bloque conjunto; contrastar experimentalmente arquitectura y volúmenes para separar su información compartida.
2. Conservar los casos con mayor residuo y solicitar aclaraciones sobre geometría y definición del evento, antes de corregir valores.
3. Mantener separadas la estimación de configuraciones y la de niveles Y no vistos. No seleccionar un escenario favorable como conclusión general.
4. Reservar una campaña futura compatible para confirmación independiente. Las perturbaciones y las reservas históricas no sustituyen nuevos ensayos.

### 7.4 Despliegue mínimo previsto para semana 14

Proponer un módulo de predicción local con entradas geométricas en español y unidades explícitas. Validar positivos, conteos enteros, esquema y valores fuera del dominio documentado; rechazar entradas inválidas. Devolver la carga estimada en N y advertir cuando una geometría queda fuera del alcance estudiado. Congelar modelo y preprocesamiento, probar recarga y registrar versión. La demostración será académica, sin presentarla como certificación de diseño estructural. No hay un servicio desplegado en este sprint.

### 7.5 Evidencia y reproducción

El notebook recalcula el experimento al ejecutar todas sus celdas desde la raíz del repositorio o desde esta carpeta, con Python y las dependencias de [requirements-semana13.txt](../requirements-semana13.txt). La entrega requiere el repositorio completo para acceder a entradas y funciones.

[Catálogo del profesor](../docs/semana13/Catalogo_Experimentos_Sprint4_PI2.docx) · [Protocolo](../docs/semana13/protocolo.md) · [Configuración](../config/semana13.json) · [Evidencia calculada](../reports/semana13) · [Controles](../tests/test_semana13.py) · [Resumen del sprint](README.md)''')

n = nbf.v4.new_notebook(cells=celdas)
n.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
n.metadata.language_info = {'name': 'python'}
salida = RAIZ/'entrega_semana13/13_Contribucion_Geometrica_Errores.ipynb'
salida.parent.mkdir(parents=True, exist_ok=True)
nbf.write(n, salida)
print(salida)
