import nbformat


def enriquecer(n):
    if any(c.id=='vista-importaciones' for c in n.cells):return n
    def md(id,t):return nbformat.v4.new_markdown_cell(t.strip(),id=id)
    def co(id,t):return nbformat.v4.new_code_cell(t.strip(),id=id)
    despues={
        'inicio':[co('vista-importaciones',"from src import semana12_vista as vista\nget_ipython().run_line_magic('matplotlib','inline')")],
        'referencias':[co('tabla-referencias',"referencias = resumir(pd.DataFrame(motor.predicciones)).query(\"procedimiento in ['Media_por_nivel','XGB_A_inicial']\")\nvista.tabla(referencias)"),
            md('guia-referencias','La media por nivel utiliza exclusivamente entrenamiento; si el nivel evaluado está ausente, recurre a la media global de ese entrenamiento. Ambas referencias se recalcularon y verificaron contra las predicciones anteriores.')],
        'baselines':[md('resultados-baseline','### 2.3 Resultados de los baselines'),
            co('tabla-baselines',"vista.tabla(metricas_baseline)\nlista_baselines = ['Media_por_nivel','XGB_A_inicial']+[m+'__'+v for m in configuracion['modelos'] for v in configuracion['variantes']]\nvista.barras(metricas_baseline,lista_baselines,'baseline_mae')\nvista.barras(metricas_baseline,lista_baselines,'baseline_rmse','RMSE_N')"),
            md('guia-baselines','Cada barra representa error de predicciones reservadas. MAE mide error absoluto medio y RMSE penaliza más los errores grandes. Los paneles tienen escalas independientes; se comparan sus valores numéricos. Original y compacta son representaciones distintas de la misma fuente.'),
            co('interpretacion-baselines','''frases = []
for protocolo in ['configuracion','familia']:
    parte = metricas_baseline.query('protocolo == @protocolo').copy()
    nuevos = parte[parte.procedimiento.str.contains('__')]
    mejor = nuevos.sort_values('MAE_N').iloc[0]
    base = parte.set_index('procedimiento').loc['XGB_A_inicial','MAE_N']
    frases.append(f"**{vista.PROTO[protocolo]}:** el menor MAE entre baselines nuevos corresponde a **{vista.etiqueta(mejor.procedimiento)}**, con **{vista.numero(mejor.MAE_N)} N**. El cambio frente a XGBoost es {vista.numero(mejor.MAE_N-base)} N. Este ranking descriptivo no se utiliza para decidir los modelos dentro de las reservas.")
vista.interpretar('\\n\\n'.join(frases))'''),
            co('evolucion-genetica',"vista.evolucion(pd.DataFrame(motor.historia_pg))"),
            md('guia-evolucion','Las curvas resumen la evolución del menor error de entrenamiento en la escala estandarizada del objetivo, para las PG con geometría original. No son errores de validación. Cada punto es la mediana entre reservas externas.'),
            co('interpretacion-evolucion','''historia = pd.DataFrame(motor.historia_pg)
resumen_evolucion = historia[historia.procedimiento.isin(['PG_parsimoniosa__A','PG_pareto__A'])].groupby(['protocolo','procedimiento','generacion']).MAE_train_escalado.median().reset_index()
extremos = resumen_evolucion[resumen_evolucion.generacion.isin([0,configuracion['generaciones_pg']])]
vista.tabla(extremos)
vista.interpretar('La evolución modifica expresiones para reducir su error de entrenamiento y controlar complejidad. Una curva descendente solo muestra progreso de ese objetivo; su utilidad se decide con los errores reservados de la tabla anterior.')''')],
        'busqueda':[co('curva-optuna',"vista.busqueda(pd.DataFrame(motor.ensayos))"),
            md('guia-optuna','Se muestra el mejor MAE interno acumulado. La línea es la mediana entre reservas; la banda es su rango, no un intervalo de confianza. En cada reserva pueden haberse seleccionado modelos distintos.'),
            co('interpretacion-optuna','''busquedas_externas = pd.DataFrame(motor.busquedas).query("protocolo in ['configuracion','familia']")
vista.tabla(busquedas_externas.groupby('protocolo')[['MAE_control_N','MAE_elegido_N']].mean().reset_index())
vista.interpretar('TPE elige utilizando el error interno. La presencia del baseline como control impide seleccionar una propuesta peor según ese mismo criterio interno; no garantiza una mejora en la reserva externa.')'''),
            co('seleccion-modelos','''selecciones_externas = pd.DataFrame(motor.selecciones).query('pliegue > 0')
frecuencia_seleccion = selecciones_externas.groupby(['protocolo','modelo','variante']).elegido.mean().mul(100).rename('Selección [%]').reset_index()
vista.tabla(frecuencia_seleccion)
metricas_optim = resumir(pd.DataFrame(motor.predicciones))
lista_optim = ['Media_por_nivel','XGB_A_inicial','Seleccion_fija','Seleccion_TPE']
vista.tabla(metricas_optim[metricas_optim.procedimiento.isin(lista_optim)])
vista.barras(metricas_optim,lista_optim,'comparacion_tuning')'''),
            md('guia-tuning','Selección fija elige una pareja modelo/geometría dentro del entrenamiento. Selección + TPE añade optimización a esa pareja. La tabla de frecuencias muestra qué opciones utilizó el procedimiento; no implica un único ganador en todas las reservas.'),
            co('interpretacion-tuning',"vista.interpretar_metricas(metricas_optim)\nfor protocolo in ['configuracion','familia']:\n    t = metricas_optim.query('protocolo == @protocolo').set_index('procedimiento')\n    delta = t.loc['Seleccion_TPE','MAE_N']-t.loc['Seleccion_fija','MAE_N']\n    vista.interpretar(f'**{vista.PROTO[protocolo]}:** el tuning cambia el MAE de la selección fija en **{vista.numero(delta)} N**; negativo indica mejora.')")],
        'sensibilidad':[co('grafica-semillas',"vista.semillas(metricas,configuracion)\nvista.tabla(metricas[metricas.procedimiento.str.startswith('Seleccion_TPE')])"),
            md('guia-semillas','Se modifica solo la semilla del estimador. La familia, representación y parámetros permanecen como fueron seleccionados en la búsqueda original. Las líneas unen escenarios, no una tendencia continua.'),
            co('interpretacion-semillas','''rangos = metricas[metricas.procedimiento.str.startswith('Seleccion_TPE')].groupby('protocolo').MAE_N.agg(['min','max']).reset_index()
vista.tabla(rangos)
vista.interpretar('El resultado principal conserva la semilla 73129. Los extremos muestran sensibilidad del estimador condicionada a las recetas seleccionadas; no se elige el menor error para sustituir el resultado principal.')'''),
            co('graficas-errores',"from src.semana12_diagnosticos import comparaciones, importancia, explicar_shap\nerrores_grupos = comparaciones(predicciones)\nvista.errores(predicciones)"),
            md('guia-errores','La diagonal indica coincidencia entre predicción y medición. Los residuos son predicción menos medición: positivos significan sobreestimación y negativos subestimación. El color identifica Y.'),
            co('interpretacion-errores','''frases = []
for protocolo in ['configuracion','familia']:
    parte = predicciones.query("procedimiento == 'Seleccion_TPE' and protocolo == @protocolo").copy()
    parte['residuo'] = parte.predicho_N-parte.observado_N
    extremo = parte.loc[parte.residuo.abs().idxmax()]
    frases.append(f"**{vista.PROTO[protocolo]}:** sesgo medio {vista.numero(parte.residuo.mean())} N. El mayor error absoluto es {vista.numero(abs(extremo.residuo))} N, con carga observada {vista.numero(extremo.observado_N)} N y predicha {vista.numero(extremo.predicho_N)} N. El promedio no representa por sí solo este error extremo.")
vista.interpretar('\\n\\n'.join(frases))'''),
            co('grafica-grupos',"vista.grupos(errores_grupos)\nvista.tabla(decisiones)"),
            md('guia-grupos','Cada barra representa el cambio de MAE del procedimiento optimizado respecto de XGBoost inicial en una reserva. Negativo favorece al procedimiento nuevo; positivo indica deterioro.'),
            co('interpretacion-grupos','''for protocolo in ['configuracion','familia']:
    g = errores_grupos.query("protocolo == @protocolo and referencia == 'XGB_A_inicial'")
    porcentaje = g.delta_MAE_N.lt(-1e-10).mean()*100
    vista.interpretar(f"**{vista.PROTO[protocolo]}:** mejora frente a XGBoost en {vista.numero(porcentaje,1)} % de los grupos. Los cambios van de {vista.numero(g.delta_MAE_N.min())} a {vista.numero(g.delta_MAE_N.max())} N; el beneficio no se presume uniforme.")'''),
            co('grafica-brecha',"tabla_brecha = vista.brecha(motor)\nvista.tabla(tabla_brecha)"),
            md('guia-brecha','Los errores de cada entrenamiento se ponderan según su reserva para compararlos con el MAE externo agregado. Las reservas no intervienen en el ajuste de pesos ni parámetros.'),
            co('interpretacion-brecha','''for _,r in tabla_brecha.query("procedimiento == 'Seleccion_TPE'").iterrows():
    vista.interpretar(f"**{vista.PROTO[r.protocolo]}:** MAE de entrenamiento {vista.numero(r['Entrenamiento [N]'])} N y de reserva {vista.numero(r['Reserva [N]'])} N. La brecha es {vista.numero(r['Brecha [N]'])} N; el error durante el ajuste no resume la transferencia a grupos apartados.")
convergencia = pd.DataFrame([{'modelo':m.nombre,'aviso':any('failed to converge' in a for a in m.regresor_.avisos_)} for m in motor.modelos.values()])
avisos_resumen = convergencia.groupby('modelo').aviso.mean().mul(100).rename('Ajustes externos con aviso de convergencia [%]').reset_index()
vista.tabla(avisos_resumen)
modelos_con_aviso_interno = sorted({a['modelo'] for a in motor.avisos if a['etapa']=='interno' and 'failed to converge' in a['mensaje']})
detalle_avisos = ('Se registraron avisos internos de convergencia en: '+', '.join(vista.etiqueta(m) for m in modelos_con_aviso_interno)+'. Esto limita la comparación de esas opciones bajo el presupuesto fijado.') if modelos_con_aviso_interno else 'No se registraron avisos internos de convergencia.'
vista.interpretar('Los avisos de convergencia se distinguen de las advertencias de compatibilidad de bibliotecas. Llegar al límite de iteraciones no demuestra convergencia; la tabla corresponde a los ajustes que producen predicciones externas. '+detalle_avisos)''')],
        'reajuste':[co('arquitecturas',"receta_final = json.loads((SALIDA/'receta_final.json').read_text(encoding='utf8'))\nvista.arquitecturas(baselines_finales,receta_final)"),
            md('guia-arquitecturas','Los esquemas muestran las arquitecturas de los baselines neuronales reajustados. Cada nodo representa una entrada, unidad oculta o salida; las conexiones son pesos entrenables. Las expresiones de PG describen sus baselines reajustados y no añaden una evaluación externa.'),
            co('interpretacion-receta','''b = pd.DataFrame(motor.busquedas).query("protocolo == 'reajuste_final'").iloc[0]
vista.interpretar(f"La selección final eligió **{vista.etiqueta(nombre_final)}**, geometría **{variante_final}**. El MAE interno pasó de {vista.numero(b.MAE_control_N)} a {vista.numero(b.MAE_elegido_N)} N. Este resultado corresponde al reajuste; la evaluación del procedimiento sigue siendo la de los grupos reservados.")''')],
        'interpretacion':[co('calculo-importancia',"importancia_variables = importancia(motor)\nvista.importancia(importancia_variables)\nvista.tabla(importancia_variables.query(\"modo == 'global'\"))"),
            md('guia-importancia','Un incremento positivo de MAE indica que la perturbación perjudicó las predicciones. Global mezcla valores entre niveles; dentro de Y mantiene ese nivel. Permutar un valor constante dentro de Y produce efecto nulo por construcción.'),
            co('interpretacion-importancia','''for protocolo in ['configuracion','familia']:
    mayor = importancia_variables.query("protocolo == @protocolo and modo == 'global'").sort_values('importancia_N',ascending=False).iloc[0]
    vista.interpretar(f"**{vista.PROTO[protocolo]}:** la mayor sensibilidad global corresponde a **{vista.ETIQUETAS.get(mayor.variable,mayor.variable)}**, con aumento medio de MAE de {vista.numero(mayor.importancia_N)} N. Es una perturbación del modelo; no identifica un efecto causal ni demuestra ausencia de efecto físico cuando la importancia es pequeña.")'''),
            co('calculo-shap',"shap_reservado, shap_resumen = explicar_shap(motor)\nvista.shap_global(shap_resumen)\nvista.tabla(shap_resumen)"),
            md('guia-shap','Las barras muestran contribución absoluta media a la predicción, en N. No son reducciones del error. Cada receptor se explica con su modelo y fondo de entrenamiento; el procedimiento puede usar familias distintas entre reservas.'),
            co('interpretacion-shap','''for protocolo in ['configuracion','familia']:
    mayor = shap_resumen.query('protocolo == @protocolo').sort_values('SHAP_absoluto_N',ascending=False).iloc[0]
    vista.interpretar(f"**{vista.PROTO[protocolo]}:** la mayor contribución absoluta media corresponde a **{vista.ETIQUETAS.get(mayor.variable,mayor.variable)}**, con {vista.numero(mayor.SHAP_absoluto_N)} N. Describe las predicciones del procedimiento y no una ley causal de falla.")''')],
        'conclusiones':[co('resultados-finales',"vista.conclusiones(metricas,decisiones,receta_final,pd.DataFrame(motor.selecciones))")]
    }
    # Colocar cada resultado bajo su subsección, conservando las celdas de cálculo.
    despues['errores-metodo']=despues['sensibilidad'][3:]
    despues['sensibilidad']=despues['sensibilidad'][:3]
    despues['shap-metodo']=despues['interpretacion'][3:]
    despues['interpretacion']=despues['interpretacion'][:3]
    orden=[];errores_md=None
    for c in n.cells:
        if c.id=='estabilidad':
            a,b=c.source.split('### 4.2',1)
            c.source=a.strip();errores_md=md('errores-metodo','### 4.2'+b)
        if c.id=='interpretacion':
            a,b=c.source.split('### 6.2',1)
            c.source=a.strip();orden.extend([c,md('shap-metodo','### 6.2'+b)]);continue
        if c.id=='conclusiones':
            a,b=c.source.split('### 7.2',1)
            c.source=a.strip();orden.extend([c,md('limites','### 7.2'+b)]);continue
        orden.append(c)
        if c.id=='sensibilidad':orden.append(errores_md)
    salida=[]
    for c in orden:
        salida.append(c);salida.extend(despues.get(c.id,[]))
    n.cells=salida
    return n
