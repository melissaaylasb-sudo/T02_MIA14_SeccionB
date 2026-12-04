# Semana 12: programación genética y redes neuronales

Protocolo fechado el 4 de diciembre de 2026 y fijado antes de ejecutar los modelos sobre la campaña. El desarrollo inicial se comprueba únicamente con datos sintéticos. Se conserva la entrega `2ca4992`; los cambios se publicarán en `codex/semana-12-genetica-redes` del repositorio universitario.

## Pregunta

Evaluar si regresión simbólica evolutiva o redes neuronales reducen el error de predicción de primera falla respecto de la media por nivel y XGBoost inicial. No se presupone una mejora. No se incorporan datos adicionales ni se modifica la fuente. Los problemas definicionales y geométricos abiertos siguen abiertos.

## Candidatos

- **PG parsimoniosa:** árboles de expresiones, selección por torneo y elitismo; minimiza MAE estandarizado más penalización por longitud.
- **PG Pareto:** árboles de expresiones con selección NSGA-II; minimiza por separado MAE y longitud. Del frente de entrenamiento se elige la expresión más corta dentro de una tolerancia relativa al menor MAE. Es una segunda estrategia de programación genética, no un algoritmo genético que solo optimiza parámetros.
- **MLP de una capa oculta:** red densa con activación no lineal y regularización L2.
- **MLP de dos capas ocultas:** segunda arquitectura densa con anchura decreciente. Ambas son variantes de la misma familia MLP; no se anuncian como algoritmos neuronales independientes. L-BFGS ajusta los pesos; Optuna ajusta sus hiperparámetros.

La elección prioriza compatibilidad con geometría tabular, control de complejidad y reproducibilidad; no se afirma que sean los mejores modelos existentes. No se agregan regresiones lineales como nuevos candidatos. XGBoost conserva su semilla histórica 42; los candidatos usan 73129.

## Representaciones y preparación

A conserva la geometría original. La variante compacta usa Y, altura/ancho de fibra, altura de pivote, área y aspecto. Esta comparación modifica conjuntamente selección y representación: no es una ablación de una sola característica. Se reutiliza el código de curaduría y transformación anterior. Imputación, filtro de varianza, escalado de X y estandarización del objetivo se ajustan exclusivamente en cada entrenamiento, también en cada partición interna. Se invierte la escala del objetivo antes de calcular métricas en N.

Los árboles usan operaciones protegidas y entradas adimensionales estandarizadas. Las expresiones son aproximaciones estadísticas; no leyes físicas ni relaciones dimensionalmente verificadas. Se documentan división protegida y saturación numérica. No se calibra una regresión lineal adicional sobre la salida de PG.

## Evaluación y selección

Se reutilizan exactamente las reservas históricas por configuración y nivel Y. La configuración es el protocolo principal. Se evalúan todas las parejas modelo/representación como baseline fijo. Dentro de cada entrenamiento externo se compara su MAE interno, se elige una pareja y solo esa pareja recibe tuning TPE. Las decisiones internas no consultan la reserva externa. La selección puede cambiar entre reservas: se evalúa un procedimiento de selección, no un único algoritmo universal.

Se ejecutan 24 ensayos por estudio; el primer ensayo es el baseline. La selección fija también se mantiene como control. Se registran todos los ensayos y advertencias de convergencia. El presupuesto evolutivo se fija en población 96 y 16 generaciones; no se amplía al observar resultados. Las redes tienen un límite de 1200 iteraciones L-BFGS; alcanzar el límite se reporta como aviso, no como convergencia asegurada. No hay early stopping usando una división aleatoria que mezcle grupos.

La optimización utiliza MAE interno agrupado por observación, recuperado en N. La selección inicial con parámetros fijos puede descartar una arquitectura que hubiera mejorado con tuning: es una limitación del procedimiento predefinido. El ajuste de hiperparámetros no se interpreta como mejora externa garantizada.

La regla descriptiva de adopción mantiene 1 N de mejora frente a media por nivel y XGBoost inicial, RMSE no mayor, mejora en más de la mitad de grupos frente a ambos y MAE por Y no mayor que XGBoost. El umbral no es una tolerancia mecánica validada ni una prueba de significancia. La campaña ya se exploró: todas las comparaciones siguen siendo exploratorias; no se dispone de una evaluación prospectiva independiente.

## Diagnósticos e interpretación

MAE, RMSE, R², sesgo, errores emparejados por grupo y brecha entrenamiento/reserva. Sensibilidad a semillas conservando receta, sin seleccionar la más favorable. Curvas de TPE y de evolución de PG; arquitecturas y expresiones finales, con transformaciones necesarias para interpretarlas. Reajuste final seleccionado solo con validación interna de la campaña, sin confundir su MAE interno con una métrica externa.

Permutación cruzada global y dentro de Y sobre receptores reservados, recalculando características derivadas. Se permutan también bloques dependientes; es sensibilidad descriptiva, no causalidad. SHAP con fondo exclusivamente del entrenamiento de cada receptor, incluyendo las transformaciones y comprobación de aditividad. La importancia no se utiliza para seleccionar variables retrospectivamente con la reserva externa.

La reserva por Y tiene una limitación ya identificada: Y se vuelve constante en los entrenamientos internos por nivel. No se resolverá cambiando el particionado después de observar errores.

## Entrega

Un único notebook nuevo `12_Programacion_Genetica_Redes_Neuronales.ipynb`, con resultados ejecutados, código relevante visible, diccionario en español, secciones y subsecciones, gráficas con etiquetas y explicaciones fuera de los bloques pastel. Las interpretaciones y conclusiones serán texto, no imágenes. No se incluyen en la exposición tablas de tamaño del dataset, versiones o huellas. Las funciones auxiliares, pruebas y evidencias técnicas se mantienen fuera del notebook; los antecedentes permanecen intactos.

## Fuentes primarias

- DEAP, regresión simbólica: https://deap.readthedocs.io/en/stable/examples/gp_symbreg.html
- DEAP, selección NSGA-II y operaciones genéticas: https://deap.readthedocs.io/en/stable/api/tools.html
- Scikit-learn 1.7, MLPRegressor: https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPRegressor.html
- Optuna TPE: https://optuna.readthedocs.io/en/v4.5.0/reference/samplers/generated/optuna.samplers.TPESampler.html

Las fuentes respaldan los métodos; su pertinencia para esta campaña se somete a la comparación, no se da por demostrada.
