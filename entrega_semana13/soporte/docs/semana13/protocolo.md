# Protocolo del sprint de semana 13

Fecha del diseño: 11 de diciembre de 2026. Base: `beb2949`. Se fija este protocolo antes del cálculo nuevo; la campaña y sus resultados anteriores ya fueron explorados. Las nuevas comparaciones son exploratorias, no una confirmación independiente de las hipótesis reformuladas.

## Referencia y pregunta

Se conserva XGBoost con geometría original: es la referencia aprendida no reemplazada al cierre del sprint anterior. La media por nivel sigue siendo el control con menor MAE por configuración. La PG parsimoniosa seleccionada en el reajuste anterior no fue adoptada; su error interno no constituye un resultado externo. La ventaja de la red de dos capas en nivel Y ausente se conserva como antecedente, no como ganadora universal.

Pregunta principal: ¿qué información adicional aporta el bloque de arquitectura y volúmenes, respecto de las demás variables, para priorizar su medición y estudio físico?

## Experimento principal

Comparar XGBoost completo frente a retirar conjuntamente celdas Y, longitud total de fibras, número de pivotes y volúmenes de fibras, pivotes y probeta. Reentrenar en cada reserva histórica con el mismo algoritmo, hiperparámetros y semilla; retirar columnas antes de imputar y filtrar varianza. No generar derivados ni usar variables de agrupación como entradas cuando fueron retiradas. Conservar la agrupación original para evaluar todas las variantes en los mismos casos.

Las retiradas separadas de arquitectura y volúmenes son diagnósticos secundarios de redundancia. No equivalen a probar el efecto causal individual de cada característica. Los bloques pueden contener información compartida.

Se recuperan los datos curados y las particiones históricas verificadas. Medianas de imputación y filtro de varianza se aprenden solo en entrenamiento. El objetivo no se imputa. La referencia de media por nivel usa la media global de entrenamiento si falta ese nivel. Se conserva también la mediana de entrenamiento para contrastar las referencias de la matriz.

Métrica principal: MAE agregado por registro en N. Complementarias: RMSE, R² y sesgo (predicción menos observación). No promediar sin ponderar los MAE de reservas desiguales. H3 requiere ΔMAE de ablación y media de ΔMAE de permutación global conjunta ≥ 1 N, por configuración. Este umbral es metodológico propuesto; no una tolerancia mecánica ni una prueba de significancia.

## Permutación y segmentos

Permutar perfiles conjuntos del bloque sobre la geometría observada, globalmente y dentro del mismo Y. En cada repetición todos los componentes del bloque comparten donante. El receptor siempre se predice con su modelo ajustado sin su grupo reservado. Se reutiliza el conjunto de geometrías como fuente de donantes, sin usar sus respuestas ni reajustar modelos. Es sensibilidad marginal descriptiva; puede generar combinaciones no realizadas y no constituye validación externa. La permutación dentro de Y no puede medir el aporte de variables constantes dentro del nivel. La dispersión entre repeticiones es Monte Carlo, no incertidumbre poblacional.

Segmentos definidos antes del cálculo: nivel Y, altura de fibra y altura de pivote. Mostrar MAE, RMSE y sesgo sin combinar protocolos. Los cortes por dimensiones se expresan en valores físicos observados, no se buscan cortes favorables. Conservar en evidencia técnica el soporte de cada segmento; no inferir estabilidad de un promedio de segmento ni escoger modelos con él. Analizar casos de mayor error de forma descriptiva sin eliminarlos.

## Estabilidad y experimento opcional

Semilla principal histórica 42; controles 73129 y 130363. No elegir la semilla ganadora. Con muestreo de filas y columnas igual a uno, XGBoost puede producir predicciones idénticas: eso comprueba reproducibilidad condicionada, no robustez a nuevas muestras.

Robustez: congelar cada modelo completo de reserva e introducir faltantes sintéticos MCAR en altura/ancho de fibra y altura de pivote, con probabilidades 0 %, 5 %, 10 % y 20 %, sin alterar respuestas ni reservas. Aplicar únicamente el imputador aprendido en entrenamiento. Compartir números aleatorios entre tasas para perturbaciones anidadas, repetir 50 veces y reportar media y dispersión. No simular una tolerancia de medición desconocida ni tratar estos datos como nuevos ensayos reales.

No hay nuevo tuning: en semana 12 la búsqueda cambió a la vez receta y, entre reservas, familia. Este sprint aísla el aporte de entradas en un modelo fijo. Las decisiones y los rangos no se amplían según los resultados nuevos.

## Entrega

Un único notebook nuevo ejecutado en `entrega_semana13`, con diccionario en español, configuración visible, tablas, gráficos con valores y textos interpretativos bajo cada gráfico. Funciones auxiliares en `entrega_semana13/soporte/src/semana13_*.py`; configuración y evidencia separadas. El informe `entrega_semana13/soporte/documentos/EXPERIMENTOS.md` responde al catálogo; el README contiene solo accesos. La matriz y operacionalización se conservan en un Word; el catálogo se enlaza como referencia. El plan de despliegue mínimo se documenta para semana 14, sin declarar un servicio ya validado.

Nota editorial del 11 de diciembre de 2026: las rutas se adaptaron a una carpeta autónoma de entrega; las reglas, particiones y parámetros del diseño no cambiaron.
