"""Publica el resumen académico desde métricas ejecutadas, sin inventar mejoras."""
from pathlib import Path
import shutil
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
r = RAIZ/'reports/semana13'
entrega = RAIZ/'entrega_semana13'
m = pd.read_csv(r/'metricas.csv').set_index(['protocolo', 'variante'])
h = pd.read_csv(r/'contribucion.csv').query('contraste_H3').iloc[0]
b = pd.read_csv(r/'robustez.csv').query('tasa == 0.2').set_index('protocolo')
def numero(x): return f'{float(x):.2f}'.replace('.', ',')

filas = []
for v, etiqueta in [('media_nivel','Media por nivel'), ('completo','XGBoost anterior reproducido'),
                   ('sin_arquitectura','XGBoost sin arquitectura'), ('sin_volumenes','XGBoost sin volúmenes'),
                   ('sin_bloque','XGBoost sin ambos bloques')]:
    filas.append(f'| {etiqueta} | {numero(m.loc[("configuracion",v)].MAE_N)} | {numero(m.loc[("familia",v)].MAE_N)} |')
dc = m.loc[('configuracion','completo')].MAE_N-m.loc[('configuracion','sin_volumenes')].MAE_N
dy = m.loc[('familia','completo')].MAE_N-m.loc[('familia','sin_volumenes')].MAE_N

texto = f'''# Semana 13 · Contribución de la geometría y análisis de errores

[**Abrir el notebook ejecutado**](13_Contribucion_Geometrica_Errores.ipynb) · [**Matriz y operacionalización**](Matriz_y_operacionalizacion_tesis.docx)

## Resultado del sprint

Retirar solo los volúmenes redujo el MAE **{numero(dc)} N** por configuración y **{numero(dy)} N** con nivel Y ausente. La mejora principal no alcanza el umbral propuesto de 1 N ni supera a la media por nivel. Se conserva la referencia; la versión simplificada queda como candidata para confirmación.

| Procedimiento | MAE: configuraciones reservadas [N] | MAE: nivel Y ausente [N] |
|---|---:|---:|
{chr(10).join(filas)}

![Error de las ablaciones](../reports/semana13/figuras/comparacion_ablaciones.png)

Menor MAE indica menor error. Ambos protocolos se mantienen separados. La columna de nivel Y ausente no debe interpretarse como rendimiento en otra campaña independiente.

## Experimento principal: contribución física

Se retiró el bloque conjunto de arquitectura y volúmenes y se volvió a entrenar el mismo XGBoost con sus hiperparámetros conservados. Las retiradas parciales son diagnósticos secundarios. El bloque comprende celdas Y, longitud de fibras, número de pivotes y volúmenes de fibras, pivotes y probeta. Las columnas se excluyen antes de imputar; no se generan derivados que las reintroduzcan.

1. Retirar el bloque conjunto aumentó el MAE principal **{numero(h.delta_ablacion_N)} N**; permutarlo conjuntamente lo aumentó **{numero(h.delta_permutacion_N)} N**. Ambos superan 1 N: evidencia exploratoria compatible con el criterio de H3.
2. Retirar arquitectura sola no cambió las predicciones por configuración, aunque permutarla sí perjudicó al modelo ajustado. La diferencia muestra información predictiva recuperable desde otras entradas; no permite declarar cada variable indispensable ni causal.
3. La prioridad práctica es medir y documentar coherentemente el bloque y plantear contrastes físicos que separen arquitectura y volúmenes. La importancia individual no sustituye esos contrastes.

![Contraste de contribución](../reports/semana13/figuras/contribucion_bloques.png)

Positivo significa aumento de error. La regla de 1 N es una propuesta metodológica, no una tolerancia mecánica validada. Permutación y ablación responden preguntas distintas.

## Análisis de errores y slicing

Se analizaron grupos definidos por nivel Y, altura de fibra y altura de pivote, con MAE, RMSE y sesgo. Al excluir Y = 6, el modelo completo presenta MAE **108,91 N** y subestimación sistemática. Al reservar configuraciones, el mayor MAE por nivel aparece en Y = 4 (**16,30 N**). Los segmentos se usan para localizar fallos; no se eliminan casos ni se buscan cortes favorables.

![Errores por segmentos](../reports/semana13/figuras/errores_segmentos.png)

Cada celda contiene MAE en N. Los cortes físicos pueden compartir registros y están asociados entre sí; no representan efectos aislados de una dimensión.

## Segundo experimento: robustez ante faltantes

Con el modelo de cada reserva congelado, se simularon faltantes MCAR en altura/ancho de fibra y altura de pivote. Se usaron probabilidades 0 %, 5 %, 10 % y 20 %, con 50 repeticiones y el imputador aprendido en entrenamiento. Con probabilidad 20 %, el MAE medio fue **{numero(b.loc['configuracion'].MAE_N)} N** por configuración y **{numero(b.loc['familia'].MAE_N)} N** con Y ausente.

El cambio es reducido para esas entradas y este imputador. No demuestra robustez ante pérdida de arquitectura, otras ausencias o ruido físico real. Una disminución accidental bajo perturbación no justifica borrar mediciones.

## Método y trazabilidad

- Modelo: XGBoost, 80 árboles, profundidad máxima 2, tasa de aprendizaje 0,05, `min_child_weight=1`, `subsample=colsample_bytree=1`, regularización L1=0 y L2=1; objetivo de error cuadrático.
- No hubo una nueva búsqueda Optuna: se aisló el cambio de variables. Los modelos se reentrenaron dentro de cada reserva histórica.
- La sección **2.2** del notebook contiene el código ejecutable principal: bloques retirados, columnas conservadas, creación de XGBoost, `fit` y `predict`. La sección **7.2** desarrolla ocho conclusiones exploratorias y sus implicaciones para la tesis.
- Semillas: 42 principal; 73129 y 130363 para sensibilidad; 104729 para permutación; 155921 para faltantes. Los resultados entre semillas fueron idénticos con esta receta determinista; eso no prueba estabilidad entre campañas.
- La media por nivel sigue siendo el control de menor MAE principal. La PG seleccionada al cierre de semana 12 no había sido adoptada; no se la presenta como ganadora.
- Se reprodujeron las predicciones anteriores del XGBoost y la media por nivel. Se verificaron separación de grupos, imputación solo en entrenamiento, ausencia de entradas retiradas y reconciliación de métricas por segmentos.
- La campaña ya fue explorada: no se afirma confirmación independiente. H2, relativa a cuatro variables seleccionadas internamente, no se volvió a contrastar aquí.

[Catálogo del profesor](../docs/semana13/Catalogo_Experimentos_Sprint4_PI2.docx) · [Protocolo](../docs/semana13/protocolo.md) · [Configuración](../config/semana13.json) · [Código científico](../src/semana13_estudio.py) · [Presentación](../src/semana13_vista.py) · [Tablas y figuras](../reports/semana13) · [Verificación](../reports/semana13/verificacion.json)

## Reproducir

Clonar la rama completa para disponer de datos, particiones y módulos. Desde su raíz:

```powershell
python -m pip install -r requirements-semana13.txt
python scripts/ejecutar_semana13.py
python scripts/documentar_semana13.py
python -m unittest discover -s tests -p test_semana13.py -v
python scripts/verificar_semana13.py
```

También puede ejecutarse el notebook completo desde Jupyter. Los gráficos, tablas y comentarios numéricos se calculan desde las salidas, sin resultados incrustados como sustituto del cálculo.

## Plan mínimo de despliegue para semana 14

1. Preparar una función local de predicción con esquema de entradas en español y unidades explícitas.
2. Validar positivos, conteos enteros, campos requeridos y geometrías fuera del dominio; rechazar entradas inválidas y advertir sobre extrapolación.
3. Congelar modelo y preprocesamiento, comprobar su recarga y registrar versión. Conservar los faltantes como una condición declarada, sin rellenarlos con estadísticas externas.
4. Mostrar carga estimada en N y límites de uso en una demostración académica. No presentar predicciones como certificación de resistencia estructural.

El despliegue queda planificado; este sprint entrega los experimentos y su evidencia.
'''
(entrega/'README.md').write_text(texto, encoding='utf-8')
shutil.copy2(RAIZ/'docs/semana12/Matriz_y_operacionalizacion_tesis.docx', entrega/'Matriz_y_operacionalizacion_tesis.docx')
print('Resumen y matriz preparados en entrega_semana13')
