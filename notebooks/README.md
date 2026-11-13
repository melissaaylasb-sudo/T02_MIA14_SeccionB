# Cuadernos de la rama `parcial`

La secuencia de esta entrega usa el mismo snapshot y las mismas particiones de la etapa anterior. Ejecutar desde la raíz del repositorio, en este orden:

1. [07 · Análisis univariado, bivariado y estadístico](07_Analisis_Exploratorio_Parcial.ipynb). Resume el soporte experimental, la distribución de la carga, las asociaciones dentro de familia y las redundancias geométricas.
2. [08 · Ingeniería de características](08_Ingenieria_Caracteristicas_Arboles.ipynb). Contrasta la geometría original A y la variante B con dos momentos de sección, de acuerdo con los resultados anteriores. Construye las variables solo a partir de geometría previa al ensayo.
3. [09 · Árboles base, importancia y tuneo](09_Arboles_Baseline_Importancia_Tuning.ipynb). Compara XGBoost, Random Forest, Extra Trees y Gradient Boosting con parámetros fijos; después estima importancia por permutación y busca hiperparámetros para el candidato con menor MAE por configuración.
4. [10 · Optimización, reproducibilidad y evidencia del avance](10_Avance_Optimizacion_Reproducibilidad.ipynb). Registra el presupuesto y las corridas, examina ablaciones, brecha entrenamiento-validación y sensibilidad de errores, y delimita conclusiones y riesgos.

## Reproducir

```powershell
python -m pip install -r requirements-parcial.txt
python -m jupyter notebook notebooks
```

Los cuadernos detectan la raíz del repositorio y pueden abrirse desde `notebooks/` o desde la raíz. Para ejecutarlos y guardar sus salidas desde kernels limpios:

```powershell
python scripts/ejecutar_notebooks_parcial.py
python scripts/exportar_figuras_parcial.py
python scripts/verificar_parcial.py
```

Los cuadernos 09 y 10 escriben tablas y registros en [`reports/parcial_arboles/`](../reports/parcial_arboles/); el segundo comando extrae las figuras listas para documentación. La implementación predictiva está en [`src/parcial_arboles.py`](../src/parcial_arboles.py); los parámetros fijos, las rejillas y las semillas se declaran allí. El modelo candidato `joblib` se regenera localmente y no se versiona. Los cuadernos previos se conservan como antecedentes de otras etapas.

## Protocolo y lectura

- El objetivo es `First_Failure_Load_N` en newtons. Las entradas son las diez mediciones de geometría y arquitectura disponibles antes del ensayo. El radio constante se excluye mediante un filtro ajustado dentro de cada entrenamiento.
- A contiene las diez entradas originales; B añade `I_fibra_bh3_mm4 = b·h³/12` e `I_fibra_hb3_mm4 = h·b³/12`. La evaluación de A/B con árboles es exploratoria. Los resultados anteriores con Ridge favorecieron B levemente por configuración, pero no por familia.
- La validación principal reserva configuraciones nominales (`n_cells_Y`, `Fiber_height`, `Pivot_height`). La secundaria reserva cada familia Y completa. En ambos casos se reutilizan las particiones históricas. Los agregados son predicciones fuera de entrenamiento por caso.
- Los cuatro modelos base usan parámetros fijos, sin búsqueda. La elección de la pareja modelo/representación se hace con el menor MAE por configuración entre los árboles. La referencia de media por nivel de celdas se muestra por separado, incluso si supera al candidato árbol.
- La importancia se define como `MAE con X permutado − MAE original` en predicciones cruzadas fuera de entrenamiento. Se hacen 100 permutaciones marginales con donantes de X de toda la cohorte y el modelo correspondiente a cada receptor reservado. Las dependencias geométricas pueden romperse; por eso se presentan además permutaciones conjuntas de arquitectura y volúmenes. Los percentiles describen la variabilidad de la permutación, no un intervalo poblacional.
- Para el candidato árbol, el tuneo usa `GridSearchCV` solo dentro de cada entrenamiento externo: cinco folds agrupados por configuración, o reserva de una familia del entrenamiento. Se evalúa el resultado en el grupo externo. Al final se registra una configuración candidata ajustada sobre todos los datos mediante CV interna, sin atribuirle una nueva métrica externa.
- La elección del algoritmo y de A/B se basó en esta misma campaña ya explorada. Por ello, la comparación base frente al tuneo y cualquier ranking son descriptivos; hacen falta nuevos ensayos para confirmar transferencia. Ninguna variable conocida después del ensayo entra al predictor.
