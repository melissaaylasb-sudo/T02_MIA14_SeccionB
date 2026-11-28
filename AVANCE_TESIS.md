# Avance de tesis — 27 de noviembre de 2026

Abrir el único notebook de este avance: [11 · Características, optimización y evaluación](notebooks/11_Avance_Tesis_Mejora_Modelo.ipynb).

La rama parte de `parcial` (`fb81ff8`). Los notebooks y resultados anteriores se conservan sin modificaciones. El protocolo se fijó en el commit `261d661`, antes de ejecutar los nuevos experimentos.

## Resultado del avance

Las intervenciones evaluadas no justifican sustituir las referencias. La regresión lineal histórica conserva el menor MAE por configuración de la comparación, 9,664 N; la media por nivel obtiene 10,126 N. La ventaja lineal es pequeña y permanece por debajo del umbral operativo fijado para este avance.

| Procedimiento | MAE por configuración [N] | MAE con nivel Y ausente [N] |
|---|---:|---:|
| Media por nivel | 10,126 | 80,593 |
| Lineal histórica reproducida | 9,664 | 40,915 |
| XGBoost A inicial | 11,514 | 58,431 |
| XGBoost A + Optuna TPE | 12,611 | 54,904 |
| XGBoost con selección interna de características + TPE | 12,831 | 56,251 |
| Selección interna Ridge/SVR compactos + TPE | 19,027 | 69,926 |

Ampliar el tuning de XGBoost reduce el error por nivel Y, pero empeora el protocolo principal por configuración. Las variantes fijas de características tampoco mejoran A por configuración. La alternativa compacta mejora respecto de su propia selección fija, pero queda detrás de las referencias. Estos resultados no son una demostración de que ninguna otra representación o búsqueda pueda funcionar.

En el reajuste final sobre la campaña, Optuna retuvo la configuración inicial de XGBoost: ninguna propuesta redujo su MAE interno. Esto se distingue de los parámetros elegidos dentro de cada reserva durante la evaluación. El notebook muestra la receta efectiva, incluidos los valores predeterminados del estimador.

No se añadieron datos: la búsqueda acotada no permitió verificar una tabla externa compatible. Las discrepancias documentales siguen abiertas. Se priorizan aclaraciones definicionales y conciliación geométrica antes de solicitar nuevas curvas y ensayos.

En la validación interna por nivel, Y se vuelve constante dentro del entrenamiento de cada partición y se excluye por varianza. No se puede aprender allí una relación entre niveles de Y. Esta restricción del diseño ayuda a interpretar la fragilidad de la transferencia y no se elimina aumentando el número de ensayos de Optuna.

## Contenido

- Referencias reproducidas y equivalencia con el benchmark lineal.
- Ablaciones de momentos de sección, área y aspecto; selección exclusivamente interna.
- Optuna TPE con presupuesto predefinido, control de la configuración fija y comparación de ponderaciones del MAE.
- Alternativas compactas activadas por incumplimiento del criterio de adopción.
- Comparaciones emparejadas, errores por grupo, residuos, brecha de ajuste y sensibilidad a semillas.
- Permutación global y dentro de Y, bloques geométricos y SHAP sobre predicciones reservadas.
- Parámetros finales, arquitectura candidata, conclusiones enumeradas y acciones pendientes.

La semilla de búsqueda es **73129**; XGBoost usa **42** para conservar la referencia, con sensibilidad a **73129 y 104729**. No se elige la semilla con menor error. La campaña ya había sido explorada: los resultados son descriptivos y requieren validación prospectiva.

## Ejecución y respaldo

Desde la raíz del repositorio:

```powershell
python -m pip install -r requirements-avance.txt
python scripts/ejecutar_avance.py
python scripts/verificar_avance.py
python -m unittest discover -s tests -p test_avance_tesis.py -v
```

El notebook también puede ejecutarse completo en Jupyter. Las funciones auxiliares están en `src/avance_tesis.py`, `src/avance_diagnosticos.py` y `src/avance_presentacion.py`. Las tablas y figuras nuevas se guardan en `reports/avance_tesis/`; los modelos `joblib` se generan localmente y no se publican. El [alcance previo](docs/alcance_avance_tesis.md) y la [configuración](config/avance_tesis.json) documentan criterios y rangos.

Las explicaciones son texto Markdown con fondo pastel, no imágenes de texto. Las gráficas conservan etiquetas numéricas y sus interpretaciones. El código de búsqueda y evaluación permanece visible.
