from pathlib import Path
import nbformat

RAIZ=Path(__file__).resolve().parents[1]
n=nbformat.v4.new_notebook()
n.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
def md(id,t):n.cells.append(nbformat.v4.new_markdown_cell(t.strip(),id=id))
def co(id,t):n.cells.append(nbformat.v4.new_code_cell(t.strip(),id=id))

md('portada','''# Semana 12 · Programación genética y redes neuronales

Se evalúa la carga del primer evento de falla reportado en la fuente mediante geometría previa al ensayo. Se comparan dos estrategias de programación genética y dos arquitecturas neuronales con las referencias anteriores. Los resultados son exploratorios; las ambigüedades experimentales siguen pendientes de aclaración.''')
md('datos','''## 1. Datos y evaluación
### 1.1 Diccionario en español

| Variable | Significado | Unidad y función |
|---|---|---|
| carga_primera_falla_N | Carga del primer evento de falla reportado | N; objetivo |
| celdas_y | Celdas en dirección Y | Arquitectura |
| altura_fibra, ancho_fibra | Dimensiones de la sección de fibra | mm |
| longitud_fibras | Longitud total declarada de fibras | mm |
| volumen_fibras | Volumen declarado de fibras | mm³ |
| altura_pivote, radio_pivote | Dimensiones de pivote | mm |
| numero_pivotes | Pivotes de la estructura | Conteo geométrico |
| volumen_pivotes | Volumen de pivotes | mm³ |
| volumen_probeta | Volumen global declarado | mm³; no sustituir por suma de componentes |
| caso | Identificador de pieza | Trazabilidad; nunca predictor |

### 1.2 Reservas y preparación

**Configuración reservada:** se aparta una combinación de Y, altura de fibra y altura de pivote. Es el criterio principal. **Nivel Y ausente:** se aparta un nivel Y completo; evalúa transferencia a una arquitectura no utilizada para el ajuste. El nivel intermedio corresponde a interpolación; los extremos, a extrapolación.

Se reutilizan las particiones y la curaduría anteriores. Imputación, filtro de varianza, escalado geométrico y estandarización de la carga se ajustan exclusivamente con entrenamiento, también dentro de la validación interna. Las predicciones vuelven a N antes de calcular errores.

En la validación interna por nivel, Y se vuelve constante y el filtro lo excluye. Esa restricción del diseño limita la selección para transferir entre niveles; no se elimina con más tuning.

### 1.3 Variantes de geometría

**A** conserva las variables originales. **Compacta** utiliza Y, altura/ancho de fibra, altura de pivote, área y aspecto de la fibra. Es una intervención conjunta de selección y transformación, no una ablación de una sola variable. No se corrigieron valores ambiguos ni se incorporaron datos externos sin evidencia.''')
co('inicio','''from pathlib import Path
import sys, json, warnings
import numpy as np
import pandas as pd
import joblib
from functools import partial
from threadpoolctl import threadpool_limits
with warnings.catch_warnings():
    warnings.filterwarnings('ignore',message='IProgress not found.*')
    import optuna
from optuna.samplers import TPESampler
raiz = next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'config/semana12.json').exists())
sys.path.insert(0,str(raiz))
from src.semana12_estudio import EstudioSemana12, ModeloPreparado, SALIDA
from src.semana12_modelos import RegresionGenetica, RedNeuronal
from src.avance_tesis import resumir, evaluar_adopcion, guardar_json
get_ipython().run_line_magic('matplotlib','inline')
configuracion = json.loads((raiz/'config/semana12.json').read_text(encoding='utf8'))
semilla_modelos = configuracion['semilla_modelos']       # 73129
semilla_busqueda = configuracion['semilla_busqueda']     # 104729
semillas_sensibilidad = configuracion['semillas_sensibilidad']  # 130363, 155921
limite_hilos = threadpool_limits(limits=1)
optuna.logging.set_verbosity(optuna.logging.WARNING)
motor = EstudioSemana12(configuracion)''')
md('modelos','''## 2. Baselines preliminares
### 2.1 Fundamento de los candidatos

| Candidato | Funcionamiento | Control de complejidad |
|---|---|---|
| PG parsimoniosa | Evoluciona fórmulas mediante cruce y mutación; selección por torneo y elitismo | MAE estandarizado más penalización por longitud |
| PG Pareto | Evoluciona fórmulas con NSGA-II, separando error y longitud | Elige la fórmula más corta dentro de una tolerancia al menor error del frente |
| Red de una capa oculta | Combina entradas con pesos y una activación no lineal | Anchura acotada y regularización L2 |
| Red de dos capas ocultas | Compone dos transformaciones no lineales con anchura decreciente | Anchura acotada y regularización L2 |

Las redes son dos arquitecturas MLP, no familias neuronales diferentes. Se usan porque admiten entradas geométricas tabulares y permiten controlar capacidad. Su ventaja se somete a prueba. L-BFGS ajusta los pesos; TPE selecciona hiperparámetros. No se añaden regresiones lineales como candidatos.

La programación genética produce árboles de expresiones, no solo parámetros. Utiliza suma, resta, producto y división protegidos; la versión ampliada añade cuadrado y raíz del valor absoluto. Las operaciones aritméticas se saturan a ±10⁴; la división devuelve 1 si el divisor tiene magnitud ≤10⁻³. Las entradas y la salida están estandarizadas: la fórmula no representa una ley mecánica dimensionalmente verificada.

### 2.2 Configuración inicial visible

Los presupuestos evolutivos se mantienen fijos. Las redes no usan una reserva aleatoria para parada temprana. Los avisos de convergencia se registran y se informan.''')
co('definiciones','''modelos_iniciales = {
    'PG_parsimoniosa': RegresionGenetica(estrategia='parsimoniosa', poblacion=96,
        generaciones=16, penalizacion=0.002, semilla=semilla_modelos),
    'PG_pareto': RegresionGenetica(estrategia='pareto', poblacion=96,
        generaciones=16, tolerancia=0.05, semilla=semilla_modelos),
    'Red_una_capa': RedNeuronal(capas=1, ancho=8, activacion='tanh', alpha=0.1,
        iteraciones=1200, semilla=semilla_modelos),
    'Red_dos_capas': RedNeuronal(capas=2, ancho=8, activacion='tanh', alpha=0.1,
        iteraciones=1200, semilla=semilla_modelos),
}
assert list(modelos_iniciales) == configuracion['modelos']''')
co('referencias','''motor.referencias()  # Reajusta y verifica XGBoost y media por nivel contra el avance anterior.
motor.guardar()''')
co('baselines','''for protocolo, particiones in motor.reservas.items():
    for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
        for nombre in modelos_iniciales:
            for variante in configuracion['variantes']:
                motor.evaluar(entrenamiento, prueba, protocolo, pliegue,
                    nombre+'__'+variante, nombre, variante, semilla=semilla_modelos)
        motor.guardar()
metricas_baseline = resumir(pd.DataFrame(motor.predicciones))''')
md('tuning','''## 3. Selección y optimización de hiperparámetros
### 3.1 Selección dentro del entrenamiento

Se comparan las parejas modelo/representación mediante validación interna agrupada. Se selecciona la de menor MAE y se optimiza únicamente esa pareja. La familia elegida puede cambiar entre reservas; se evalúa el procedimiento completo de selección. Esta estrategia puede descartar un modelo que habría mejorado con tuning: es una limitación predefinida.

### 3.2 Búsqueda Optuna TPE

TPE usa resultados previos para orientar las siguientes propuestas. Cada estudio ejecuta **24 ensayos**, incluido el baseline, con semilla **104729**. Se conserva el control fijo si ninguna propuesta lo mejora. No se amplía el presupuesto después de observar las reservas externas.

| Familia | Hiperparámetros explorados |
|---|---|
| PG | Profundidad 2–5; nodos máximos 15/31/47; operaciones básicas/ampliadas; cruce 0,4–0,8; mutación 0,1–0,4 |
| PG parsimoniosa | Penalización 0,0001–0,02, escala logarítmica |
| PG Pareto | Tolerancia relativa para elegir del frente 0–0,15 |
| Redes | Anchura 4/8/16; activación tanh/ReLU; regularización L2 0,0001–10, escala logarítmica |

La población y las generaciones de PG, y el límite de iteraciones L-BFGS, no se buscan en Optuna. El presupuesto es acotado y no implica equivalencia de tiempo de cómputo entre familias. No hay pruning ni parada temprana.

### 3.3 Evaluación del procedimiento optimizado

Se compara la selección fija con la selección seguida de tuning sobre las mismas reservas. MAE y RMSE se expresan en N; menor es mejor. R² puede ser negativo, y el sesgo positivo indica sobreestimación.''')
co('busqueda','''for protocolo, particiones in motor.reservas.items():
    for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
        elegido = motor.seleccionar(entrenamiento, protocolo, pliegue)
        nombre, variante = elegido['modelo'], elegido['variante']
        motor.evaluar(entrenamiento, prueba, protocolo, pliegue,
            'Seleccion_fija', nombre, variante, semilla=semilla_modelos)
        lotes = motor.preparar_internos(entrenamiento, protocolo, variante)
        estudio = optuna.create_study(direction='minimize',sampler=TPESampler(seed=semilla_busqueda))
        estudio.enqueue_trial(motor.parametros_iniciales(nombre))
        estudio.optimize(partial(motor.objetivo,lotes=lotes,nombre=nombre),
                         n_trials=configuracion['ensayos_tpe'],n_jobs=1)
        parametros = motor.registrar_busqueda(estudio,elegido,protocolo,pliegue)
        motor.evaluar(entrenamiento, prueba, protocolo, pliegue,
            'Seleccion_TPE', nombre, variante, parametros, semilla_modelos)
        motor.guardar()''')
md('estabilidad','''## 4. Estabilidad y diagnóstico
### 4.1 Sensibilidad a semillas

Se reajusta el procedimiento seleccionado con semillas 130363 y 155921, conservando parámetros, familia y representación. No se elige la semilla más favorable. Esta prueba no mide variación entre búsquedas TPE.

### 4.2 Errores y comparación emparejada

Se revisan predicciones frente a mediciones, residuos, errores por grupo y brecha de entrenamiento frente a reserva. Una mejora agregada puede ocultar deterioros en ciertas geometrías. Las comparaciones usan los mismos casos y particiones.''')
co('sensibilidad','''for semilla in semillas_sensibilidad:
    for protocolo, particiones in motor.reservas.items():
        for pliegue, (entrenamiento, prueba) in enumerate(particiones, start=1):
            receta = motor.recetas['Seleccion_TPE',protocolo,pliegue]
            motor.evaluar(entrenamiento, prueba, protocolo, pliegue,
                'Seleccion_TPE_semilla_'+str(semilla), receta['nombre'], receta['variante'],
                receta['parametros'], semilla)
motor.guardar()
predicciones = pd.DataFrame(motor.predicciones)
metricas = resumir(predicciones)
decisiones = evaluar_adopcion(predicciones,'Seleccion_TPE',configuracion)
decisiones.to_csv(SALIDA/'decisiones.csv',index=False)''')
md('final','''## 5. Candidato final y arquitectura

Se repite la selección interna y la búsqueda sobre la campaña para fijar una receta candidata. El MAE interno de este reajuste no sustituye la evaluación por reservas. Se muestran también las expresiones y arquitecturas de los baselines finales como descripción, no como nuevas pruebas externas.

Las fórmulas de PG utilizan variables estandarizadas z y requieren deshacer la escala del objetivo: carga predicha = media de entrenamiento + desviación de entrenamiento × expresión. La tabla de transformaciones permite recuperar la relación completa.''')
co('reajuste','''entrenamiento_completo = np.arange(len(motor.X))
elegido_final = motor.seleccionar(entrenamiento_completo,'configuracion',0)
nombre_final, variante_final = elegido_final['modelo'], elegido_final['variante']
lotes_finales = motor.preparar_internos(entrenamiento_completo,'configuracion',variante_final)
estudio_final = optuna.create_study(direction='minimize',sampler=TPESampler(seed=semilla_busqueda))
estudio_final.enqueue_trial(motor.parametros_iniciales(nombre_final))
estudio_final.optimize(partial(motor.objetivo,lotes=lotes_finales,nombre=nombre_final),
                      n_trials=configuracion['ensayos_tpe'],n_jobs=1)
parametros_finales = motor.registrar_busqueda(estudio_final,elegido_final,'reajuste_final',0)
modelo_final = ModeloPreparado(nombre_final,variante_final,parametros_finales,semilla_modelos).fit(motor.X,motor.y)
guardar_json(SALIDA/'receta_final.json',modelo_final.informacion())
_ = joblib.dump(modelo_final,SALIDA/'modelo_final_local.joblib')
baselines_finales = {}
for nombre in modelos_iniciales:
    m = ModeloPreparado(nombre,'A',semilla=semilla_modelos).fit(motor.X,motor.y)
    baselines_finales[nombre] = m.informacion()
guardar_json(SALIDA/'baselines_finales.json',baselines_finales)
motor.guardar()''')
md('interpretacion','''## 6. Interpretación de variables
### 6.1 Importancia por permutación

Se perturban entradas de receptores reservados y se usa su modelo entrenado sin ellos. Los donantes son globales o del mismo Y; no se usa el objetivo para construir la perturbación. Las características derivadas se recalculan. Se incluyen bloques geométricos relacionados.

Es un análisis descriptivo de sensibilidad, no una permutación restringida al fold ni una interpretación causal. Las permutaciones pueden generar combinaciones geométricas no realizadas. Los intervalos entre repeticiones no son intervalos poblacionales.

### 6.2 Contribuciones SHAP

Se explica la predicción del receptor reservado con fondo exclusivamente de su entrenamiento. Se usa Kernel SHAP sobre el pipeline completo, manteniendo el significado de las entradas originales. Se comprueba la suma del valor base y las contribuciones. Las dependencias geométricas limitan la lectura causal y la importancia no se reutiliza para seleccionar variables sobre estas reservas.''')
md('conclusiones','''## 7. Resultados y siguientes acciones
### 7.1 Criterio de adopción

La regla predefinida requiere al menos 1 N de reducción de MAE principal frente a media por nivel y XGBoost inicial, RMSE no mayor y mejora en más de la mitad de grupos frente a ambos. El MAE con nivel Y ausente no debe empeorar frente a XGBoost inicial. Es una regla descriptiva, no una tolerancia mecánica validada ni una prueba de significancia.

### 7.2 Límites y acciones pendientes

La campaña ya había sido explorada; no hay confirmación prospectiva independiente. Resolver definiciones de primera falla/carga terminal y discrepancias geométricas precede a solicitar nuevos ensayos. Una mejora interna o una fórmula sencilla no demuestra capacidad de diseño estructural. Congelar el procedimiento antes de evaluar datos futuros.

### 7.3 Fuentes y respaldo

[Protocolo previo](../docs/protocolo_semana12.md), [configuración](../config/semana12.json), [DEAP: programación genética](https://deap.readthedocs.io/en/stable/examples/gp_symbreg.html), [DEAP: NSGA-II](https://deap.readthedocs.io/en/stable/api/tools.html), [MLPRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPRegressor.html) y [Optuna TPE](https://optuna.readthedocs.io/en/v4.5.0/reference/samplers/generated/optuna.samplers.TPESampler.html). Las funciones auxiliares y evidencias permanecen fuera de este notebook.''')

try:
    from presentar_semana12 import enriquecer
except ModuleNotFoundError:
    enriquecer=lambda x:x
n=enriquecer(n)
nbformat.validate(n)
nbformat.write(n,RAIZ/'notebooks/12_Programacion_Genetica_Redes_Neuronales.ipynb')
print('Notebook de semana 12 preparado')
