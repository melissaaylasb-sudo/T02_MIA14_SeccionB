# Semana 12 · Programación genética y redes neuronales

[Abrir el notebook del avance](notebooks/12_Programacion_Genetica_Redes_Neuronales.ipynb).

[Descargar la matriz de consistencia de la tesis](docs/semana12/Matriz_consistencia_tesis.docx). Reformulación del 4 de diciembre de 2026 con objetivos de resultado y sin anticipar algoritmos. Utiliza «carga de inicio de fractura» para la fuerza del primer evento de rotura registrado. Conserva transferencia, selección interna de cuatro variables y contribución del bloque geométrico; reemplaza la mayoría entre seis modelos por el contraste del método propuesto. Es una revisión del planteamiento, no una validación de esas hipótesis mediante los resultados existentes.

[Descargar la operacionalización de variables](docs/semana12/Operacionalizacion_variables_tesis.docx). Definiciones, escalas, indicadores, fórmulas, condiciones de medición y fuentes, alineados con la matriz de tesis. Distingue las variables del estudio de las entradas geométricas y la respuesta experimental.

Este avance conserva los archivos anteriores y añade un solo notebook con resultados ejecutados, tablas, gráficas e interpretaciones. Las funciones auxiliares están en `src/semana12_*.py` y las evidencias en `reports/semana12/`.

Se evaluaron programación genética parsimoniosa, programación genética con NSGA-II, una red MLP de una capa oculta y otra de dos capas. Cada candidato utiliza geometría original y compacta. Se conservaron las reservas anteriores y se ajustaron las transformaciones únicamente con entrenamiento.

## Resultados

MAE en N; menor es mejor.

| Procedimiento | Configuración reservada | Nivel Y ausente |
|---|---:|---:|
| Media por nivel | 10,13 | 80,59 |
| XGBoost inicial | 11,51 | 58,43 |
| PG Pareto, geometría original | 15,17 | 54,80 |
| Red de dos capas, geometría original | 19,21 | 46,20 |
| Selección interna fija | 19,37 | 63,19 |
| Selección interna seguida de TPE | 14,69 | 81,82 |

1. PG Pareto con geometría original fue el mejor baseline nuevo en la evaluación principal, pero no superó las referencias.
2. La red de dos capas mejoró al reservar un nivel Y: redujo el MAE en 12,23 N frente a XGBoost inicial. Esa ventaja no se reprodujo al reservar configuraciones.
3. TPE mejoró la selección fija en configuración reservada, pero empeoró en nivel Y ausente. El procedimiento optimizado no cumple el criterio predefinido de adopción.
4. El reajuste final seleccionó PG parsimoniosa. Su fórmula y transformaciones se documentan como una receta candidata; no demuestran una ley mecánica ni reemplazan la evaluación reservada.

## Selección y optimización

Dentro de cada entrenamiento externo se eligió la pareja modelo/representación con menor MAE interno. Solo esa pareja recibió búsqueda Optuna TPE, con 24 ensayos incluido el control inicial. La familia puede variar entre reservas. No se eligió un modelo usando las respuestas externas.

Las semillas son **73129** para los estimadores y **104729** para TPE. Se estudió sensibilidad con **130363** y **155921**, sin escoger la semilla más favorable. XGBoost conserva su semilla histórica **42** para mantener la referencia.

El notebook incluye importancia por permutación, SHAP con fondo de entrenamiento, diagnósticos de errores, convergencia y arquitectura. Estas explicaciones describen las predicciones y su sensibilidad; las dependencias geométricas impiden interpretarlas como efectos causales.

## Recalcular y comprobar

Desde la raíz del repositorio, con un entorno Python compatible:

```powershell
python -m pip install -r requirements-semana12.txt
python scripts/ejecutar_semana12.py
python scripts/verificar_semana12.py
python -m unittest discover -s tests -p test_semana12.py -v
```

También puede reiniciarse el kernel y ejecutarse el notebook completo desde Jupyter. Las búsquedas se recalculan; los archivos locales de modelos se generan durante la ejecución y no se distribuyen en Git. `verificar_semana12.py` requiere esa ejecución local para comprobar los estimadores guardados.

La entrega se ejecutó por etapas: cálculo científico, reanudación tras corregir la integración de identificadores y generación de las vistas desde los resultados guardados. Se verificaron métricas recalculadas, reservas disjuntas, selección interna, referencias históricas, aditividad SHAP y conservación del avance anterior. No se afirma una ejecución integral adicional desde cero después de integrar la presentación.

[Protocolo fijado antes del cálculo](docs/protocolo_semana12.md) · [Configuración](config/semana12.json) · [Resultados completos](reports/semana12/metricas.csv) · [Verificación](reports/semana12/verificacion.json).
