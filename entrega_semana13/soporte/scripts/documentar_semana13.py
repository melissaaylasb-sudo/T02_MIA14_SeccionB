"""Publica el resumen académico desde métricas ejecutadas, sin inventar mejoras."""
from pathlib import Path
import re
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
r = RAIZ/'reports/semana13'
entrega = RAIZ.parent
documentos = RAIZ/'documentos'
documentos.mkdir(exist_ok=True)
m = pd.read_csv(r/'metricas.csv').set_index(['protocolo', 'variante'])
h = pd.read_csv(r/'contribucion.csv').query('contraste_H3').iloc[0]
b = pd.read_csv(r/'robustez.csv').query('tasa == 0.2').set_index('protocolo')
def numero(x): return f'{float(x):.2f}'.replace('.', ',')

filas = []
for v, etiqueta in [('media_nivel','Media por nivel'), ('mediana','Mediana del entrenamiento'), ('completo','XGBoost anterior reproducido'),
                   ('sin_arquitectura','XGBoost sin arquitectura'), ('sin_volumenes','XGBoost sin volúmenes'),
                   ('sin_bloque','XGBoost sin ambos bloques')]:
    filas.append(f'| {etiqueta} | {numero(m.loc[("configuracion",v)].MAE_N)} | {numero(m.loc[("familia",v)].MAE_N)} |')
dc = m.loc[('configuracion','completo')].MAE_N-m.loc[('configuracion','sin_volumenes')].MAE_N
dy = m.loc[('familia','completo')].MAE_N-m.loc[('familia','sin_volumenes')].MAE_N

def tabla_markdown(datos):
    d = datos.copy()
    for c in d.select_dtypes(include='number'):
        d[c] = d[c].map(numero)
    return d.to_markdown(index=False)

complementarias = pd.read_csv(r/'metricas.csv').query("variante in ['completo','sin_volumenes','media_nivel']")
complementarias = complementarias.replace({'configuracion':'Configuraciones reservadas','familia':'Nivel Y ausente',
                                         'completo':'XGBoost completo','sin_volumenes':'Sin volúmenes','media_nivel':'Media por nivel'})
complementarias = tabla_markdown(complementarias[['protocolo','variante','RMSE_N','R2','sesgo_N']].rename(
    columns={'protocolo':'Evaluación','variante':'Variante','RMSE_N':'RMSE [N]','R2':'R²','sesgo_N':'Sesgo [N]'}))
robustez_tabla = pd.read_csv(r/'robustez.csv').replace({'configuracion':'Configuraciones reservadas','familia':'Nivel Y ausente'})
robustez_tabla['tasa'] = robustez_tabla.tasa.map(lambda v:f'{v:.0%}')
robustez_tabla = tabla_markdown(robustez_tabla[['protocolo','tasa','MAE_N','delta_MAE_N','p05_N','p95_N']].rename(
    columns={'protocolo':'Evaluación','tasa':'Ausencia nominal','MAE_N':'MAE medio [N]',
             'delta_MAE_N':'Cambio [N]','p05_N':'P05 [N]','p95_N':'P95 [N]'}))

texto = f'''# Semana 13 · Informe de experimentos

[**Abrir el notebook ejecutado**](13_Contribucion_Geometrica_Errores.ipynb) · [**Matriz y operacionalización**](Matriz_y_operacionalizacion_tesis.docx)

## 1. Alcance y selección de experimentos

La carga de inicio de fractura es la fuerza del primer evento de rotura registrado en la fuente, en N. Las entradas son geometría previa al ensayo. No se incorpora daño posterior ni se sustituye la respuesta por carga máxima o terminal. Se conservan los valores curados; las discrepancias entre fuentes siguen pendientes de aclaración.

El [catálogo entregado](soporte/docs/semana13/Catalogo_Experimentos_Sprint4_PI2.txt) solicita un experimento relevante, comparación con la configuración estable anterior, interpretación y evidencia en un archivo Markdown. Para ML tabular recomienda ablación por grupos y propone robustez ante faltantes como segundo experimento. Se documentan ambos y los diagnósticos complementarios ejecutados. Ampliar este informe no significa haber realizado nuevos experimentos.

| Prueba | Pregunta | Intervención | Evidencia en el notebook |
|---|---|---|---|
| E1. Ablación, principal | ¿Qué información adicional aporta el bloque conjunto? | Retirar variables y reentrenar con la misma receta | §2.2–3.1 |
| D1. Permutación | ¿De qué información depende el predictor ajustado? | Reasignar geometría sin reajustar | §3.2–3.3 |
| D2. Slicing y residuos | ¿En qué geometrías se concentra el error? | Agrupar errores sin cambiar el modelo | §4 |
| D3. Semillas | ¿Cambia el resultado al cambiar la semilla del estimador? | Repetir con receta y reservas fijas | §5 |
| E2. Robustez, opcional ejecutado | ¿Cómo afecta la ausencia de dimensiones de entrada? | Ocultar entradas con el modelo congelado | §6 |

La campaña ya se había explorado. Las reservas separan entrenamiento y evaluación en cada ajuste, pero no constituyen una campaña independiente ni un test final nunca consultado. La documentación se amplía después de la ejecución; se conserva el [protocolo original](soporte/docs/semana13/protocolo.md), sin presentar esta redacción como una nueva preinscripción.

## 2. Referencia y condiciones comunes

### 2.1 Referencia conservada

XGBoost con geometría original es la referencia aprendida que no fue reemplazada al cierre del sprint anterior. Los candidatos de semana 12 no cumplieron la regla de adopción; sus [métricas](soporte/reports/semana12/metricas.csv) y [predicciones](soporte/reports/semana12/predicciones.csv) permiten comprobar la continuidad.

**La media por nivel conserva menor MAE principal que XGBoost.** Se incluye como control exigente, junto con la mediana del entrenamiento. XGBoost permite estudiar cómo utiliza un predictor multivariable la geometría; elegirlo para la ablación no lo convierte en el mejor predictor de todas las comparaciones. Para un nivel Y ausente, la media por nivel utiliza la media global del entrenamiento.

### 2.2 Protocolos y comparabilidad

1. **Configuraciones reservadas:** excluir una combinación completa de celdas Y, altura de fibra y altura de pivote. Es la evaluación principal.
2. **Nivel Y ausente:** excluir un nivel celular completo. Un nivel intermedio exige interpolar respecto de Y; un extremo exige extrapolar. Es un diagnóstico dentro de la campaña, no validación externa.
3. **Mismas condiciones:** datos, particiones, respuesta, algoritmo, hiperparámetros y métricas compartidos entre variantes. No se recura la fuente para favorecer resultados ni se agregan derivados.
4. **Entrenamiento separado:** retirar columnas antes de imputar. Las medianas y el filtro de varianza se aprenden solo en entrenamiento. El objetivo no se imputa. Los grupos de evaluación se conservan aunque su variable se retire de las entradas.
5. **Métricas:** MAE es la media del error absoluto en N; RMSE penaliza más los errores grandes; R² compara con la variabilidad observada y puede ser negativo; sesgo es predicción menos observación. Se agregan errores por registro, sin dar igual peso a reservas de distinto soporte.

Aprender el preprocesamiento exclusivamente en entrenamiento evita que información reservada intervenga en el ajuste, como explica la [guía de prevención de fuga de scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage). Se comprueba en los [controles de implementación](soporte/tests/test_semana13.py).

## 3. Resultados de E1: ablación

### 3.1 Comparación frente al modelo completo

Retirar solo los volúmenes redujo el MAE **{numero(dc)} N** por configuración y **{numero(dy)} N** con nivel Y ausente. La mejora principal no alcanza el umbral propuesto de 1 N ni supera a la media por nivel. Se conserva la referencia; la versión simplificada queda como candidata para confirmación.

| Procedimiento | MAE: configuraciones reservadas [N] | MAE: nivel Y ausente [N] |
|---|---:|---:|
{chr(10).join(filas)}

![Error de las ablaciones](soporte/reports/semana13/figuras/comparacion_ablaciones.png)

Fuente: [métricas](soporte/reports/semana13/metricas.csv), calculadas desde las [predicciones reservadas](soporte/reports/semana13/predicciones.csv).

Métricas complementarias para la referencia, la simplificación y el control:

{complementarias}

R² negativo con Y ausente muestra que el error cuadrático supera el obtenido al usar como constante la media de las respuestas evaluadas. Es una comparación descriptiva de R², no un predictor disponible sin conocer esas respuestas.

Menor MAE indica menor error. Ambos protocolos se mantienen separados. La columna de nivel Y ausente no debe interpretarse como rendimiento en otra campaña independiente.

### 3.2 Procedimiento e interpretación física

La ablación no presupone que retirar información empeore siempre el resultado. Las entradas restantes pueden recuperarla, o la simplificación puede reducir errores. La comparación mide ese efecto manteniendo el resto del procedimiento, de acuerdo con la regla del catálogo.

| Variante | Información retirada | Función |
|---|---|---|
| Completo | Ninguna | Referencia aprendida |
| Sin arquitectura | Celdas Y, longitud total de fibras y número de pivotes | Diagnóstico de información compartida |
| Sin volúmenes | Volúmenes de fibras, pivotes y probeta | Diagnóstico de simplificación |
| Sin ambos bloques | Arquitectura y volúmenes conjuntamente | Contraste principal de H3 |

El código visible en §2.2 define columnas permitidas, construye el `Pipeline`, llama a `fit` solo con entrenamiento y a `predict` con la reserva. `registrar_ajuste` únicamente audita y guarda el resultado. El [módulo auxiliar](soporte/src/semana13_estudio.py) no sustituye ese bucle visible.

### 3.3 D1: permutación y contraste del bloque

Se retiró el bloque conjunto de arquitectura y volúmenes y se volvió a entrenar el mismo XGBoost con sus hiperparámetros conservados. Las retiradas parciales son diagnósticos secundarios. El bloque comprende celdas Y, longitud de fibras, número de pivotes y volúmenes de fibras, pivotes y probeta. Las columnas se excluyen antes de imputar; no se generan derivados que las reintroduzcan.

1. Retirar el bloque conjunto aumentó el MAE principal **{numero(h.delta_ablacion_N)} N**; permutarlo conjuntamente lo aumentó **{numero(h.delta_permutacion_N)} N**. Ambos superan 1 N: evidencia exploratoria compatible con el criterio de H3.
2. Retirar arquitectura sola no cambió las predicciones por configuración, aunque permutarla sí perjudicó al modelo ajustado. La diferencia muestra información predictiva recuperable desde otras entradas; no permite declarar cada variable indispensable ni causal.
3. La prioridad práctica es medir y documentar coherentemente el bloque y plantear contrastes físicos que separen arquitectura y volúmenes. La importancia individual no sustituye esos contrastes.

![Contraste de contribución](soporte/reports/semana13/figuras/contribucion_bloques.png)

Positivo significa aumento de error. La regla de 1 N es una propuesta metodológica, no una tolerancia mecánica validada. Permutación y ablación responden preguntas distintas.

### 3.4 Interpretación de la permutación y sus límites

Se calcula ΔMAE = MAE perturbado − MAE completo. La ablación permite aprender nuevamente con las entradas restantes; la permutación conserva el modelo completo y altera sus entradas. La [documentación de importancia por permutación](https://scikit-learn.org/stable/modules/permutation_importance.html) explica que la importancia corresponde a un predictor ajustado y que la correlación entre variables complica su interpretación.

Se realizaron 100 repeticiones globales y dentro del mismo Y. Todos los componentes del bloque comparten donante geométrico. Los donantes proceden de la campaña, sin usar sus respuestas; cada receptor mantiene el modelo entrenado sin su grupo. Es una perturbación conjunta implementada en `Estudio13.permutar`, no una validación física de las combinaciones generadas.

Arquitectura sola tuvo una ablación de **0,00 N** por configuración, frente a **46,09 N** al permutarla. El predictor ajustado la utiliza, pero otro ajuste recupera información desde las entradas restantes. No hay contradicción entre las operaciones. Dentro de Y, las variables constantes en ese nivel no pueden mostrar contribución mediante esa perturbación.

Los bloques permutados pueden formar combinaciones no ensayadas con las variables restantes. P05–P95 describe dispersión de las permutaciones, no incertidumbre poblacional. La importancia individual del notebook §3.3 no es un efecto causal y no se reutiliza SHAP de otros modelos.

Evidencia: [resumen de permutaciones](soporte/reports/semana13/permutacion.csv), [repeticiones](soporte/reports/semana13/permutacion_repeticiones.csv), [contribución por bloque](soporte/reports/semana13/contribucion.csv) y [ranking individual](soporte/reports/semana13/figuras/importancia_variables.png).

## 4. D2: análisis de errores y slicing

Se analizaron grupos definidos por nivel Y, altura de fibra y altura de pivote, con MAE, RMSE y sesgo. Al excluir Y = 6, el modelo completo presenta MAE **108,91 N** y subestimación sistemática. Al reservar configuraciones, el mayor MAE por nivel aparece en Y = 4 (**16,30 N**). Los segmentos se usan para localizar fallos; no se eliminan casos ni se buscan cortes favorables.

![Errores por segmentos](soporte/reports/semana13/figuras/errores_segmentos.png)

Cada celda contiene MAE en N. Los cortes físicos pueden compartir registros y están asociados entre sí; no representan efectos aislados de una dimensión.

Los cortes se fijaron antes del cálculo y se usan sus valores físicos observados. Los grupos pueden solaparse entre dimensiones y no representan efectos independientes. Se verifica que su MAE ponderado reconstruya el MAE global. La [tabla completa](soporte/reports/semana13/segmentos.csv) conserva RMSE, sesgo y soporte técnico.

En el [diagnóstico de residuos](soporte/reports/semana13/figuras/diagnostico_errores.png), un residuo negativo significa que se predijo menos carga que la observada. Los [casos de mayor error](soporte/reports/semana13/casos_error.csv) se conservan: un residuo grande no acredita una medición errónea. La acción es comprobar trazabilidad geométrica y definición del evento con los investigadores, antes de corregir datos.

## 5. D3: sensibilidad a las semillas

Se repitió el ajuste de cada variante con 42, 73129 y 130363, conservando las mismas reservas y receta. La variación de MAE entre semillas fue **0,00 N** en las comparaciones. No se selecciona una semilla ganadora.

Con muestreo completo de filas y columnas, esta receta produjo predicciones idénticas. Esto evidencia reproducibilidad condicionada a esta implementación y estas reservas; no demuestra estabilidad frente a otras realizaciones físicas o campañas. La dispersión entre semillas no sirve aquí como incertidumbre de la carga estimada.

Evidencia: [métricas por semilla](soporte/reports/semana13/metricas_semillas.csv), [gráfico](soporte/reports/semana13/figuras/sensibilidad_semillas.png), notebook §2.2 y §5.

## 6. E2: robustez ante faltantes

Con el modelo de cada reserva congelado, se simularon faltantes MCAR en altura/ancho de fibra y altura de pivote. Se usaron probabilidades 0 %, 5 %, 10 % y 20 %, con 50 repeticiones y el imputador aprendido en entrenamiento. Con probabilidad 20 %, el MAE medio fue **{numero(b.loc['configuracion'].MAE_N)} N** por configuración y **{numero(b.loc['familia'].MAE_N)} N** con Y ausente.

El cambio es reducido para esas entradas y este imputador. No demuestra robustez ante pérdida de arquitectura, otras ausencias o ruido físico real. Una disminución accidental bajo perturbación no justifica borrar mediciones.

MCAR significa que la ocultación simulada no depende del valor geométrico ni de la respuesta. Las tasas comparten números uniformes para generar máscaras anidadas; la ausencia realizada puede diferir de su probabilidad nominal. El control de 0 % reproduce el resultado original. No se reajustan los modelos.

{robustez_tabla}

![Robustez ante faltantes](soporte/reports/semana13/figuras/robustez_faltantes.png)

La curva muestra MAE medio y la banda P05–P95 entre perturbaciones. No es un intervalo de confianza sobre otra campaña. Con 20 %, el cambio medio fue **+0,11 N** por configuración y **−0,10 N** con Y ausente. No se simuló ausencia de arquitectura o volúmenes, mecanismos MAR/MNAR ni tolerancias físicas de ruido; esos experimentos no están realizados.

Evidencia: [resumen de robustez](soporte/reports/semana13/robustez.csv), [repeticiones y ausencia realizada](soporte/reports/semana13/faltantes_repeticiones.csv), `Estudio13.robustez` en el [código auxiliar](soporte/src/semana13_estudio.py).

## 7. Receta, semillas y trazabilidad

- Modelo: XGBoost, 80 árboles, profundidad máxima 2, tasa de aprendizaje 0,05, `min_child_weight=1`, `subsample=colsample_bytree=1`, regularización L1=0 y L2=1; objetivo de error cuadrático.
- No hubo una nueva búsqueda Optuna: se aisló el cambio de variables. Los modelos se reentrenaron dentro de cada reserva histórica.
- La sección **2.2** del notebook contiene el código ejecutable principal: bloques retirados, columnas conservadas, creación de XGBoost, `fit` y `predict`. La sección **7.2** desarrolla ocho conclusiones exploratorias y sus implicaciones para la tesis.
- Semillas: 42 principal; 73129 y 130363 para sensibilidad; 104729 para permutación; 155921 para faltantes. Los resultados entre semillas fueron idénticos con esta receta determinista; eso no prueba estabilidad entre campañas.
- La media por nivel sigue siendo el control de menor MAE principal. La PG seleccionada al cierre de semana 12 no había sido adoptada; no se la presenta como ganadora.
- Se reprodujeron las predicciones anteriores del XGBoost y la media por nivel. Se verificaron separación de grupos, imputación solo en entrenamiento, ausencia de entradas retiradas y reconciliación de métricas por segmentos.
- La campaña ya fue explorada: no se afirma confirmación independiente. H2, relativa a cuatro variables seleccionadas internamente, no se volvió a contrastar aquí.

[Catálogo del profesor](soporte/docs/semana13/Catalogo_Experimentos_Sprint4_PI2.docx) · [Protocolo](soporte/docs/semana13/protocolo.md) · [Configuración](soporte/config/semana13.json) · [Código científico](soporte/src/semana13_estudio.py) · [Presentación](soporte/src/semana13_vista.py) · [Tablas y figuras](soporte/reports/semana13) · [Verificación](soporte/reports/semana13/verificacion.json)

Los árboles sucesivos de XGBoost ajustan una función no lineal. La profundidad limita cada árbol; la tasa de aprendizaje regula su contribución; L1/L2 penalizan los pesos, según la [documentación oficial](https://xgboost.readthedocs.io/en/stable/parameter.html). Aquí se conserva la receta previa para aislar el efecto de las entradas. Una búsqueda nueva respondería cuánto puede recuperar una receta readaptada, experimento no realizado en este sprint.

| Uso | Semilla | Aplicación en el código |
|---|---:|---|
| Modelo principal | 42 | `random_state` en §2.2 del notebook |
| Controles del modelo | 73129 y 130363 | Mismo bucle de ajuste y mismas reservas |
| Permutación | 104729 | `np.random.default_rng` en `permutar` |
| Faltantes | 155921 | `np.random.default_rng` en `robustez` |

## 8. Conclusiones para la tesis

1. **Simplificar puede mejorar sin incorporar otro algoritmo.** Retirar volúmenes reduce el MAE frente al XGBoost completo en ambos protocolos, pero el efecto principal es menor que 1 N.
2. **La mejora no justifica una sustitución.** La media por nivel conserva menor MAE principal y ninguna variante cumple la regla completa de adopción. No se declara ganador universal.
3. **La contribución relevante es conjunta.** El contraste exploratorio de H3 orienta a documentar arquitectura y volúmenes y a plantear experimentos que separen su información compartida.
4. **Importancia y necesidad son distintas.** La redundancia permite que un modelo reajustado compense la retirada de un bloque que el predictor original utiliza.
5. **La utilidad depende del escenario.** El mayor error con Y ausente, especialmente en Y = 6, obliga a delimitar el alcance. Un buen promedio por configuración no asegura extrapolación.
6. **La robustez observada tiene condiciones concretas.** El efecto reducido de las ausencias simuladas solo aplica a las dimensiones y al mecanismo estudiados.
7. **Reproducir no equivale a confirmar externamente.** Semillas coincidentes y reservas sin fuga no eliminan la reutilización exploratoria de la campaña. Se necesita una campaña compatible independiente.
8. **La definición y procedencia siguen siendo prioritarias.** Las dudas de geometría y carga terminal no se resuelven entrenando más modelos. Una fase basada en `Ultimate_Load` debe aclarar antes qué mide; H2 de selección interna de cuatro variables no se volvió a contrastar aquí.

## 9. Experimentos no ejecutados y decisiones pendientes

El catálogo es una selección de opciones, no una lista acumulativa. Balanceo de clases y umbrales de clasificación no corresponden a esta regresión. No se atribuyen resultados de nuevos algoritmos, nuevas búsquedas Optuna, curvas de aprendizaje, validación en otra campaña o comparaciones de hardware. Los tiempos registrados son trazabilidad, no un benchmark de eficiencia.

La regla de sustitución requiere reducir al menos 1 N el MAE por configuración frente al completo y la media por nivel, no empeorar RMSE frente a ambos y no aumentar MAE por familia frente al completo. Las [decisiones calculadas](soporte/reports/semana13/decisiones.csv) no proponen sustitución. El umbral es metodológico propuesto; no una tolerancia mecánica validada ni una prueba de significancia.

La acción siguiente es aclarar discrepancias geométricas con los investigadores y contrastar la versión sin volúmenes en evidencia independiente. Para H3, se necesitan variaciones físicamente realizables que distingan arquitectura y volúmenes; no se interpreta el ranking como una instrucción causal de diseño.

## 10. Reproducción y evidencia

Descargar esta carpeta completa, incluido `soporte/`. Con Python 3.13, desde `entrega_semana13`:

```powershell
python -m pip install -r soporte/requirements.txt
python soporte/scripts/ejecutar_semana13.py
python soporte/scripts/documentar_semana13.py
python -m unittest discover -s soporte/tests -t soporte -p test_semana13.py -v
python soporte/scripts/verificar_semana13.py
```

También puede ejecutarse el notebook completo desde Jupyter. Los gráficos, tablas y comentarios numéricos se calculan desde las salidas, sin resultados incrustados como sustituto del cálculo.

Los resultados anteriores permanecen en el [historial previo a la limpieza](https://github.com/melissaaylasb-sudo/T02_MIA14_SeccionB/tree/92308c431f2915eef829a72a26685909eb9bc0f9) y en sus ramas. Solo se conserva aquí el soporte indispensable de semana 13. La documentación numérica se genera desde los resultados ejecutados.

| Comprobación | Evidencia |
|---|---|
| Referencia idéntica a la anterior | [Reproducción](soporte/reports/semana13/reproduccion.csv) |
| Entrenamientos separados y entradas efectivas | [Auditoría](soporte/reports/semana13/auditoria.json) |
| Datos y reservas conservados | [Carga y contratos](soporte/src/semana13_datos.py) |
| Ausencia de fuga y de bloques reintroducidos | [Pruebas](soporte/tests/test_semana13.py) |
| Ejecución completa, métricas y enlaces | [Verificación de entrega](soporte/reports/semana13/verificacion_entrega.json) |

Estas comprobaciones validan la implementación, no la interpretación física de las fuentes ni la generalización a nuevas campañas.

## 11. Plan mínimo de despliegue para semana 14

1. Preparar una función local de predicción con esquema de entradas en español y unidades explícitas.
2. Validar positivos, conteos enteros, campos requeridos y geometrías fuera del dominio; rechazar entradas inválidas y advertir sobre extrapolación.
3. Congelar modelo y preprocesamiento, comprobar su recarga y registrar versión. Conservar los faltantes como una condición declarada, sin rellenarlos con estadísticas externas.
4. Mostrar carga estimada en N y límites de uso en una demostración académica. No presentar predicciones como certificación de resistencia estructural.

El despliegue queda planificado; este sprint entrega los experimentos y su evidencia.
'''
# La plantilla usa rutas desde entrega; el informe vive en soporte/documentos.
def enlace_documento(coincidencia):
    destino = coincidencia.group(1)
    if destino.startswith('soporte/'):
        destino = '../' + destino[len('soporte/'):]
    elif destino.startswith('13_Contribucion_Geometrica_Errores.ipynb'):
        destino = '../../' + destino
    return '](' + destino + ')'
texto = re.sub(r'\]\(([^)]+)\)', enlace_documento, texto)
(documentos/'EXPERIMENTOS.md').write_text(texto, encoding='utf-8', newline='\n')
(entrega/'README.md').write_text("""# Semana 13 · Geometría y análisis de errores

## [Abrir el notebook ejecutado](13_Contribucion_Geometrica_Errores.ipynb)

[Documentación y soporte](soporte/)

El notebook contiene código, tablas, gráficos e interpretaciones. El sustento y la documentación experimental están en el informe; las funciones y entradas, en `soporte/`.
""", encoding='utf-8', newline='\n')
assert (documentos/'Matriz_y_operacionalizacion_tesis.docx').exists()
print('README breve e informe independiente generados desde las métricas ejecutadas.')
