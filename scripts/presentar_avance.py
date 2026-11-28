"""Inserta tablas, gráficos y explicaciones en el notebook calculado.

También se llama desde preparar_avance.py para reconstruir la versión completa.
"""
from pathlib import Path
import nbformat

def enriquecer(n):
    if any(c.id=="vista-importaciones" for c in n.cells):
        return n
    def md(id,s):return nbformat.v4.new_markdown_cell(s.strip(),id=id)
    def co(id,s):return nbformat.v4.new_code_cell(s.strip(),id=id)
    def guia(id,s):return md("guia-"+id,s)
    def inter(id,s):return co("interpretacion-"+id,s)
    despues={
        "importaciones":[co("vista-importaciones","get_ipython().run_line_magic('matplotlib', 'inline')\nfrom src import avance_presentacion as vista")],
        "metodo":[md("calidad-titulo","### 1.3 Calidad y decisiones sobre los datos"),
                 co("tabla-calidad","vista.tabla(revision_datos)"),
                 md("calidad-interpretacion","""<div style="background-color: #e9f5ec; color: #233c2b; padding: 0.8em 1em; border: 0; border-radius: 0.35em;">

La equivalencia digital permite reproducir el análisis, pero no resuelve las discrepancias documentales. Se conserva la fuente sin imputar el objetivo ni modificar geometrías por conveniencia predictiva. Los estudios externos examinados no aportaron una tabla cuya compatibilidad estuviera verificada; no se añadieron observaciones.

</div>""")],
        "reproducir":[co("tabla-referencias","""referencias_arboles = predicciones_previas.loc[
    predicciones_previas.modelo.isin(["XGBoost","Media_por_nivel_train"]) &
    predicciones_previas.representacion.isin(["A","referencia"])].copy()
referencias_arboles["procedimiento"] = referencias_arboles.modelo.map({"XGBoost":"XGB_A_inicial","Media_por_nivel_train":"Media_por_nivel"})
referencias = pd.concat([pd.DataFrame(motor.predicciones).query("procedimiento in ['Lineal_historica','XGB_grid_previo']"), referencias_arboles],ignore_index=True)
metricas_referencia = resumir(referencias)
vista.tabla(metricas_referencia)
vista.barras_metricas(metricas_referencia,["Media_por_nivel","Lineal_historica","XGB_A_inicial","XGB_grid_previo"],"referencias")"""),
            guia("referencias","Las barras muestran el MAE de predicciones de grupos reservados, en newtons. Cada panel tiene su propia escala. Menor MAE indica menor error medio."),
            inter("referencias","vista.interpretar_comparacion(metricas_referencia,'XGB_grid_previo')\nvista.interpretacion('La regresión lineal histórica también se conserva como referencia. El candidato árbol no se presenta como ganador global; las predicciones reproducidas coinciden con los antecedentes.')")],
        "ablacion":[co("grafica-ablacion","metricas_ablacion = resumir(pd.DataFrame(motor.predicciones))\ncontrastes_ablacion = vista.ablacion(metricas_ablacion)\nvista.tabla(contrastes_ablacion)"),
            guia("ablacion","Cada barra representa MAE de la variante menos MAE de A, manteniendo los parámetros de XGBoost. Valores negativos indican mejora; los momentos se evalúan separados y conjuntamente."),
            inter("ablacion","""resumen_ablacion = []
for protocolo in ['configuracion','familia']:
    parte = contrastes_ablacion.query('protocolo == @protocolo')
    mejor = parte.sort_values('delta_MAE_N').iloc[0]
    resumen_ablacion.append(f"**{vista.PROTO[protocolo]}:** el menor cambio corresponde a {mejor.variante}, Δ MAE = {vista.numero(mejor.delta_MAE_N)} N. " + ('Ninguna variante reduce el MAE de A.' if parte.delta_MAE_N.ge(0).all() else 'La reducción observada describe esta comparación fija; la selección posterior se hace dentro del entrenamiento.'))
vista.interpretacion('\\n\\n'.join(resumen_ablacion))""")],
        "busqueda-xgb":[md("resultados-tpe","### 4.3 Resultado de la búsqueda y del procedimiento completo"),
            co("grafica-busqueda","vista.curva_busqueda(pd.DataFrame(motor.ensayos))"),
            guia("busqueda","Se muestra la mediana del mejor MAE interno acumulado de XGBoost A y el rango entre reservas. La banda describe variación entre entrenamientos; no es un intervalo de confianza. La mejora interna no garantiza mejora externa."),
            inter("busqueda","""busquedas = pd.DataFrame(motor.busquedas)
resumen_busqueda = busquedas.groupby(['protocolo','procedimiento'])[['MAE_control_interno_N','MAE_interno_N']].mean().reset_index()
vista.tabla(resumen_busqueda)
vista.interpretacion('Las búsquedas mantienen el modelo fijo como control. Una reducción de MAE interno solo indica preferencia dentro de ese entrenamiento. La tabla y la comparación externa siguiente permiten comprobar si esa preferencia se traduce en menor error al reservar grupos.')"""),
            co("tabla-seleccion-fe","""seleccion_fe = pd.DataFrame(motor.selecciones).query("tipo == 'caracteristicas'")
frecuencias_fe = seleccion_fe.groupby(['protocolo','opcion']).elegida.mean().mul(100).rename('Selección [%]').reset_index()
vista.tabla(frecuencias_fe)"""),
            co("comparacion-xgb","""metricas_xgb = resumir(pd.DataFrame(motor.predicciones))
procedimientos_xgb = ['Media_por_nivel','XGB_A_inicial','XGB_FE_fijo','XGB_A_TPE','XGB_FE_TPE']
vista.comparacion_tabla(metricas_xgb,procedimientos_xgb)
vista.barras_metricas(metricas_xgb,procedimientos_xgb,'comparacion_xgb')
vista.tabla(metricas_xgb.query("procedimiento in ['XGB_grid_previo','XGB_grid_observacion','XGB_A_TPE']"))"""),
            guia("xgb","Las barras separan geometría original, selección interna de características y tuning. La tabla de control compara la rejilla anterior, la misma rejilla con MAE por observación y TPE. Las diferencias no deben atribuirse todas a un solo cambio."),
            inter("xgb","vista.interpretar_comparacion(metricas_xgb,'XGB_A_TPE')\nvista.interpretar_comparacion(metricas_xgb,'XGB_FE_TPE')")],
        "alternativas":[co("resultado-alternativas","""vista.tabla(decisiones_xgb)
if evaluar_alternativas:
    metricas_alternativas = resumir(pd.DataFrame(motor.predicciones))
    lista_alternativas = ['Media_por_nivel','Ridge_compacto_fijo','SVR_compacto_fijo','Alternativa_seleccion_fija','Alternativa_TPE']
    vista.comparacion_tabla(metricas_alternativas,lista_alternativas)
    vista.barras_metricas(metricas_alternativas,lista_alternativas,'alternativas')
    vista.tabla(pd.DataFrame(motor.selecciones).query("tipo == 'alternativas'").groupby(['protocolo','opcion']).elegida.mean().mul(100).rename('Selección [%]').reset_index())
else:
    vista.interpretacion('No se activó la búsqueda alternativa porque XGBoost cumplió la regla predefinida.')"""),
            guia("alternativas","Los modelos compactos fijos sirven como diagnóstico. El procedimiento «alternativa interna» elige la familia sin observar el grupo externo; por eso puede usar una familia distinta en cada reserva. No equivale a elegir retrospectivamente el mejor de los modelos fijos."),
            inter("alternativas","if evaluar_alternativas:\n    vista.interpretar_comparacion(metricas_alternativas,'Alternativa_TPE')")],
        "semillas":[co("tabla-final","""procedimientos_finales = ['Media_por_nivel','Lineal_historica','XGB_A_inicial'] + candidatos
vista.comparacion_tabla(metricas,procedimientos_finales)
vista.tabla(decisiones)
vista.barras_metricas(metricas,procedimientos_finales,'comparacion_final')"""),
            guia("final","Se comparan referencias y procedimientos nuevos sobre las mismas reservas. La mejora porcentual se calcula respecto del MAE de la media por nivel. La tabla de adopción aplica la regla fijada antes de ejecutar."),
            inter("final","vista.interpretar_comparacion(metricas,candidato)"),
            co("grafica-semillas","sensibilidad_semillas = vista.semillas(metricas)\nvista.tabla(sensibilidad_semillas)"),
            guia("semillas","Cada punto mantiene los parámetros y la representación del estudio original y cambia solo la semilla del estimador. Las líneas unen escenarios de sensibilidad, no una tendencia continua."),
            inter("semillas","""rangos_semillas = sensibilidad_semillas.groupby(['protocolo','procedimiento']).MAE_N.agg(['min','max']).reset_index()
vista.tabla(rangos_semillas)
vista.interpretacion('El rango muestra cuánto cambia el error por la aleatoriedad del estimador con la receta ya elegida. Se mantiene la semilla 42 como resultado principal; no se reemplaza por la que obtiene menor error. La sensibilidad de la propia búsqueda TPE sigue sin cuantificarse.')"""),
            md("diagnosticos-titulo","### 6.2 Diagnóstico de errores y estabilidad por grupos"),
            co("calculo-diagnosticos","""from src.avance_diagnosticos import contrastes, importancia_cruzada, explicar_shap
errores_grupos, sensibilidad_omision = contrastes(predicciones,candidato)
vista.observado_residuos(predicciones,candidato)"""),
            guia("diagnosticos","En observado frente a predicho, la diagonal indica coincidencia. En residuos, valores positivos indican sobreestimación y negativos subestimación. El color distingue niveles Y. Las etiquetas muestran MAE y sesgo, respectivamente."),
            inter("diagnosticos","""resumen_errores = []
for protocolo in ['configuracion','familia']:
    parte = predicciones.query('procedimiento == @candidato and protocolo == @protocolo').copy()
    parte['residuo'] = parte.predicho_N-parte.observado_N
    extremo = parte.loc[parte.residuo.abs().idxmax()]
    resumen_errores.append(f"**{vista.PROTO[protocolo]}:** sesgo medio {vista.numero(parte.residuo.mean())} N; mayor error absoluto {vista.numero(abs(extremo.residuo))} N, con carga observada {vista.numero(extremo.observado_N)} N y predicha {vista.numero(extremo.predicho_N)} N. El promedio no resume por sí solo este error extremo.")
vista.interpretacion('\\n\\n'.join(resumen_errores))"""),
            co("grafica-grupos","vista.grupos_errores(errores_grupos)\nvista.tabla(sensibilidad_omision)"),
            guia("grupos","Cada barra corresponde a una reserva externa. Δ MAE negativo favorece al candidato frente a la media por nivel. El análisis de omisión excluye errores del resumen sin reentrenar ni eliminar probetas del estudio."),
            inter("grupos","""comentarios = []
for protocolo in ['configuracion','familia']:
    parte = errores_grupos.query("protocolo == @protocolo and referencia == 'Media_por_nivel'")
    porcentaje = 100*parte.delta_MAE_N.lt(-1e-10).mean()
    comentarios.append(f"**{vista.PROTO[protocolo]}:** el candidato reduce el MAE frente a la referencia en {vista.numero(porcentaje,1)} % de los grupos; los cambios van de {vista.numero(parte.delta_MAE_N.min())} a {vista.numero(parte.delta_MAE_N.max())} N. Una ventaja agregada no implica mejora en todas las geometrías.")
vista.interpretacion('\\n\\n'.join(comentarios))"""),
            co("grafica-brecha","tabla_brecha = vista.brecha(pd.DataFrame(motor.ajustes),predicciones,candidato)\nvista.tabla(tabla_brecha)"),
            guia("brecha","Se comparan errores de entrenamiento y de reserva, ponderando cada entrenamiento por la cantidad de receptores de su reserva. Así, la barra de validación coincide con el MAE global externo. La brecha es descriptiva."),
            inter("brecha","""texto_brecha = []
for _,fila in tabla_brecha.query('procedimiento == @candidato').iterrows():
    texto_brecha.append(f"**{vista.PROTO[fila.protocolo]}:** el MAE de entrenamiento es {vista.numero(fila.MAE_train_N)} N y el de reserva {vista.numero(fila.MAE_validacion_N)} N; la brecha es {vista.numero(fila.brecha_N)} N.")
vista.interpretacion('\\n\\n'.join(texto_brecha)+' Una brecha mayor muestra que el error de ajuste no representa el error al transferir a grupos reservados.')""")],
        "modelo-final":[co("tabla-receta","""receta_final = json.loads((SALIDA/'receta_final.json').read_text(encoding='utf8'))
parametros_relevantes = ['n_estimators','learning_rate','max_depth','min_child_weight','subsample','colsample_bytree','reg_alpha','reg_lambda','random_state','alpha','solver','C','epsilon','gamma','kernel']
vista.tabla(pd.DataFrame([{'Parámetro':k,'Valor':f'{v:.6g}' if isinstance(v,float) else str(v)} for k,v in receta_final['parametros_efectivos'].items() if k in parametros_relevantes]))
decision_receta = 'La búsqueda final retuvo la configuración inicial: ninguna propuesta obtuvo menor MAE interno.' if not receta_final['parametros_busqueda'] else 'La búsqueda final seleccionó una configuración distinta de la inicial.'
vista.interpretacion(f"La búsqueda para el reajuste final eligió **{familia_final}**, representación **{variante_final}**, con MAE interno {vista.numero(receta_final['MAE_interno_N'])} N. {decision_receta} Ese valor no sustituye las métricas de las reservas externas.")"""),
            md("arquitectura-final","### 7.1 Arquitectura del candidato"),
            co("arquitectura-texto","""vista.arquitectura(modelo_final,familia_final)
vista.interpretacion('Geometría previa al ensayo → validación e imputación aprendida en train → representación geométrica → filtro de varianza → escalado si corresponde → regresor → carga predicha en N. El objeto reajustado usa la campaña; las métricas reportadas proceden de modelos entrenados sin cada reserva.')"""),
            md("interpretabilidad","""## 8. Interpretación del candidato
### 8.1 Importancia por permutación

Se altera X del receptor reservado y se predice con su modelo externo, sin reajuste. Se utilizan donantes de la campaña completa o restringidos al mismo Y, con semilla 73129 y 40 repeticiones. El análisis es descriptivo: no es una permutación limitada al fold. Se incluyen bloques conjuntos de arquitectura y volúmenes. Al variar una entrada, sus características derivadas se recalculan.

Las permutaciones individuales pueden romper dependencias geométricas; restringir Y no elimina todas ellas. Los percentiles describen la repetición Monte Carlo, no incertidumbre poblacional."""),
            co("calculo-importancia","importancia = importancia_cruzada(motor,candidato)\nvista.importancia(importancia)\nvista.tabla(importancia.query(\"protocolo == 'configuracion' and modo == 'marginal'\"))"),
            guia("importancia","Un incremento positivo del MAE indica sensibilidad del modelo a esa perturbación. El contraste global frente a dentro de Y separa parcialmente la información entre niveles de la información dentro de cada nivel. Los bloques se interpretan conjuntamente."),
            inter("importancia","""orden = importancia.query("protocolo == 'configuracion' and modo == 'marginal'").sort_values('importancia_N',ascending=False)
primera = orden.iloc[0]
vista.interpretacion(f"La mayor sensibilidad nominal corresponde a **{vista.ETIQUETAS.get(primera.variable,primera.variable)}**, con incremento medio de MAE de **{vista.numero(primera.importancia_N)} N**. Una importancia pequeña o negativa no demuestra ausencia de efecto físico. Dentro de Y, la permutación de Y no altera valores y su efecto es nulo por construcción.")"""),
            md("shap-titulo","""### 8.2 Contribuciones SHAP en predicciones reservadas

Cada explicación usa el modelo de su reserva y exclusivamente su entrenamiento como fondo. Se comprueba que el valor base más las contribuciones reproduce la predicción. TreeExplainer se usa para XGBoost, LinearExplainer para Ridge y KernelExplainer con coaliciones completas del espacio compacto para SVR. La importancia global es la media del valor absoluto de las contribuciones, expresadas en N."""),
            co("calculo-shap","shap_reservado, shap_resumen = explicar_shap(motor,candidato)\nvista.shap_global(shap_resumen)\nvista.tabla(shap_resumen)"),
            guia("shap","Las barras muestran magnitud media de contribución a la predicción, no reducción del error. Son distintas de la importancia por permutación. Cada reserva tiene su propio fondo y, si hay selección interna, puede tener un modelo distinto."),
            inter("shap","""frases_shap = []
for protocolo in ['configuracion','familia']:
    primera = shap_resumen.query('protocolo == @protocolo').sort_values('SHAP_absoluto_N',ascending=False).iloc[0]
    frases_shap.append(f"**{vista.PROTO[protocolo]}:** la mayor contribución absoluta media corresponde a {vista.ETIQUETAS.get(primera.variable,primera.variable)}, con {vista.numero(primera.SHAP_absoluto_N)} N. Este ranking describe las predicciones del procedimiento y no identifica causalidad.")
vista.interpretacion('\\n\\n'.join(frases_shap))"""),
            md("conclusiones","## 9. Resultados, decisiones y siguientes acciones"),
            co("conclusiones-resultados","vista.conclusiones(metricas,decisiones,candidato,receta_final)"),
            md("acciones","""### 9.1 Aclaraciones prioritarias

Solicitar la definición operacional del primer evento de falla, conciliación de geometrías MATLAB/CAD/apéndice y explicación de ciclos ausentes y carga terminal. Registrar la respuesta exacta antes de corregir valores. Confirmar también condiciones de uso de los archivos compartidos.

### 9.2 Ampliación experimental

Solicitar después curvas completas y réplicas identificadas por lote, masas medidas y niveles Y adicionales con geometría controlada. DIC puede ampliar el estudio mecánico, pero no sustituye resolver las definiciones. Congelar el procedimiento antes de evaluar nuevos ensayos.

### 9.3 Fuentes y trazabilidad

El [protocolo del avance](../docs/alcance_avance_tesis.md) registra los criterios, la búsqueda acotada de datos y las referencias técnicas. [Optuna TPE](https://optuna.readthedocs.io/en/v4.5.0/reference/samplers/generated/optuna.samplers.TPESampler.html), [parámetros de XGBoost](https://xgboost.readthedocs.io/en/release_3.0.0/parameter.html), [Ridge](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html) y [SVR](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVR.html) documentan los estimadores utilizados. Las tablas de respaldo se conservan en `reports/avance_tesis/`.

El notebook conserva el código de selección, semillas, búsquedas y evaluación. Las funciones de cálculo y presentación están en `src/avance_tesis.py`, `src/avance_diagnosticos.py` y `src/avance_presentacion.py`.""")]
    }
    salida=[]
    for celda in n.cells:
        salida.append(celda)
        salida.extend(despues.get(celda.id,[]))
    n.cells=salida
    return n


if __name__=="__main__":
    raiz=Path(__file__).resolve().parents[1]
    archivo=raiz/"notebooks/11_Avance_Tesis_Mejora_Modelo.ipynb"
    n=enriquecer(nbformat.read(archivo,4))
    nbformat.validate(n)
    nbformat.write(n,archivo)
