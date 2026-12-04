"""Tablas Markdown, figuras y textos derivados de resultados calculados."""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown,display
from .semana12_estudio import SALIDA
from .avance_tesis import ETIQUETAS

NOMBRES={'Media_por_nivel':'Media por nivel','XGB_A_inicial':'XGBoost inicial',
    'PG_parsimoniosa':'PG parsimoniosa','PG_pareto':'PG Pareto',
    'Red_una_capa':'Red de una capa','Red_dos_capas':'Red de dos capas',
    'Seleccion_fija':'Selección interna fija','Seleccion_TPE':'Selección interna + TPE'}
PROTO={'configuracion':'Configuración reservada','familia':'Nivel Y ausente'}
COLORES=['#657b83','#3c7f9e','#548b67','#bc8556','#876a9c','#5c8d88','#8f8c49','#b17585','#5e6c98','#888888']
ETIQUETAS={**ETIQUETAS,'arquitectura':'Arquitectura (bloque)','volumenes':'Volúmenes (bloque)',
           'arquitectura_y_volumenes':'Arquitectura y volúmenes'}
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
    'axes.spines.right':False,'figure.dpi':110,'savefig.dpi':140})


def numero(x,d=3):return f'{x:.{d}f}'.replace('.',',')
def etiqueta(x):
    if not isinstance(x,str):return x
    if '__' in x:
        m,v=x.split('__');return NOMBRES.get(m,m)+' · '+('original' if v=='A' else 'compacta')
    return NOMBRES.get(x,x)


def tabla(datos):
    d=datos.copy().drop(columns=['n'],errors='ignore')
    for c in d:
        if c in ['procedimiento','modelo','candidato','referencia']:d[c]=d[c].map(etiqueta)
        if c=='protocolo':d[c]=d[c].replace(PROTO)
        if c=='variable':d[c]=d[c].replace(ETIQUETAS)
        if pd.api.types.is_bool_dtype(d[c]):d[c]=d[c].map({True:'Sí',False:'No'})
        elif pd.api.types.is_float_dtype(d[c]):d[c]=d[c].map(lambda v:numero(v) if pd.notna(v) else '—')
    d=d.rename(columns={'protocolo':'Evaluación','procedimiento':'Procedimiento','modelo':'Modelo','variante':'Geometría',
        'MAE_N':'MAE [N]','RMSE_N':'RMSE [N]','sesgo_N':'Sesgo [N]','variable':'Variable',
        'MAE_interno_N':'MAE interno [N]','MAE_control_N':'MAE interno inicial [N]',
        'MAE_elegido_N':'MAE interno seleccionado [N]','delta_MAE_N':'Cambio de MAE [N]',
        'delta_RMSE_N':'Cambio de RMSE [N]','adoptar':'Adoptar','candidato':'Candidato','referencia':'Referencia',
        'grupos_mejora_pct':'Grupos con mejora [%]','cumple_nominal':'Cumple criterio principal',
        'delta_MAE_familia_vs_XGB_N':'Cambio de MAE con Y ausente vs XGBoost [N]',
        'importancia_N':'Aumento de MAE [N]','SHAP_absoluto_N':'SHAP absoluto medio [N]'})
    display(Markdown(d.to_markdown(index=False)))


def interpretar(t):
    display(Markdown('<div style="background-color: #e9f5ec; color: #233c2b; padding: 0.8em 1em; border: 0; border-radius: 0.35em;">\n\n'+t+'\n\n</div>'))


def guardar(fig,nombre):
    carpeta=SALIDA/'figures';carpeta.mkdir(exist_ok=True)
    fig.savefig(carpeta/(nombre+'.png'),bbox_inches='tight')
    plt.show();plt.close(fig)


def barras(metricas,procedimientos,nombre,metrica='MAE_N'):
    fig,ejes=plt.subplots(1,2,figsize=(13,max(4,len(procedimientos)*.55)))
    for ax,p in zip(ejes,PROTO):
        q=metricas[metricas.protocolo.eq(p)].set_index('procedimiento').loc[procedimientos]
        b=ax.barh(np.arange(len(q)),q[metrica],color=[COLORES[i%len(COLORES)] for i in range(len(q))],height=.65)
        ax.bar_label(b,labels=[numero(v,2) for v in q[metrica]],padding=4,fontsize=8)
        ax.set(yticks=np.arange(len(q)),yticklabels=[etiqueta(i) for i in q.index],
            title=PROTO[p],xlabel=metrica.replace('_N',' [N]'),xlim=(0,max(q[metrica].max()*1.27,.1)))
        ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2);guardar(fig,nombre)


def interpretar_metricas(metricas,procedimiento='Seleccion_TPE'):
    t=metricas.set_index(['protocolo','procedimiento']);frases=[]
    for p in PROTO:
        actual=t.loc[(p,procedimiento),'MAE_N'];xgb=t.loc[(p,'XGB_A_inicial'),'MAE_N'];media=t.loc[(p,'Media_por_nivel'),'MAE_N']
        frases.append(f'**{PROTO[p]}:** {etiqueta(procedimiento)} obtiene MAE **{numero(actual)} N**, frente a {numero(xgb)} N de XGBoost y {numero(media)} N de la media por nivel. El cambio frente a XGBoost es **{numero(actual-xgb)} N**; un cambio negativo indica reducción del error.')
    interpretar('\n\n'.join(frases))


def evolucion(historia):
    fig,ejes=plt.subplots(1,2,figsize=(11,4))
    for ax,p in zip(ejes,PROTO):
        for i,m in enumerate(['PG_parsimoniosa__A','PG_pareto__A']):
            q=historia.query('protocolo == @p and procedimiento == @m').groupby('generacion').MAE_train_escalado.median()
            ax.plot(q.index,q.values,label=etiqueta(m),color=COLORES[i+2])
            ax.annotate(numero(q.iloc[-1]),(q.index[-1],q.iloc[-1]),xytext=(-3,9 if i==0 else -15),textcoords='offset points',ha='right',fontsize=8)
        ax.set(title=PROTO[p],xlabel='Generación',ylabel='Menor MAE de entrenamiento\n(mediana, escala estandarizada)')
        ax.legend(fontsize=8);ax.margins(y=.25)
    fig.tight_layout();guardar(fig,'evolucion_genetica')


def busqueda(ensayos):
    d=ensayos[ensayos.protocolo.isin(PROTO)].sort_values(['protocolo','pliegue','ensayo']).copy()
    d['mejor']=d.groupby(['protocolo','pliegue']).MAE_interno_N.cummin()
    fig,ejes=plt.subplots(1,2,figsize=(11,4))
    for ax,p in zip(ejes,PROTO):
        q=d[d.protocolo.eq(p)].groupby('ensayo').mejor.agg(['median','min','max'])
        ax.fill_between(q.index,q['min'],q['max'],color=COLORES[1],alpha=.12,label='Rango entre reservas')
        ax.plot(q.index,q['median'],color=COLORES[1],label='Mediana entre reservas')
        for j in [q.index[0],q.index[-1]]:
            ax.annotate(numero(q.loc[j,'median'],2),(j,q.loc[j,'median']),xytext=(3 if j==q.index[0] else -3,8),textcoords='offset points',ha='left' if j==q.index[0] else 'right')
        ax.set(title=PROTO[p],xlabel='Ensayo de Optuna',ylabel='Mejor MAE interno acumulado [N]')
        ax.legend(fontsize=8);ax.margins(y=.25)
    fig.tight_layout();guardar(fig,'busqueda_tpe')


def errores(predicciones):
    seleccionado=predicciones[predicciones.procedimiento.eq('Seleccion_TPE')]
    for tipo in ['observado','residuos']:
        fig,ejes=plt.subplots(1,2,figsize=(11,4.4))
        for ax,p in zip(ejes,PROTO):
            q=seleccionado[seleccionado.protocolo.eq(p)]
            for i,(nivel,g) in enumerate(q.groupby('nivel_y')):
                v=g.predicho_N if tipo=='observado' else g.predicho_N-g.observado_N
                ax.scatter(g.observado_N,v,color=COLORES[i+1],label=f'Y = {nivel:g}',edgecolor='white',s=43)
            if tipo=='observado':
                bajo=min(q.observado_N.min(),q.predicho_N.min())-10;alto=max(q.observado_N.max(),q.predicho_N.max())+10
                ax.plot([bajo,alto],[bajo,alto],'--',color='#777');ax.set(ylabel='Carga predicha [N]',xlim=(bajo,alto),ylim=(bajo,alto))
                texto='MAE '+numero(abs(q.predicho_N-q.observado_N).mean())+' N'
            else:
                ax.axhline(0,ls='--',color='#777');ax.set_ylabel('Predicha − observada [N]')
                texto='Sesgo '+numero((q.predicho_N-q.observado_N).mean())+' N'
            ax.text(.03,.95,texto,transform=ax.transAxes,va='top',bbox={'facecolor':'white','alpha':.75,'edgecolor':'none'})
            ax.set(title=PROTO[p],xlabel='Carga observada [N]');ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.12)
        fig.tight_layout();guardar(fig,tipo)


def grupos(tabla_grupos):
    fig,ejes=plt.subplots(2,1,figsize=(12,7))
    for ax,p in zip(ejes,PROTO):
        q=tabla_grupos.query("protocolo == @p and referencia == 'XGB_A_inicial'").sort_values('pliegue')
        nombres=[f'G{int(v)}' for v in q.pliegue] if p=='configuracion' else [f'Y={v:g}' for v in q.nivel_y]
        b=ax.bar(nombres,q.delta_MAE_N,color=[COLORES[2] if v<0 else COLORES[3] for v in q.delta_MAE_N])
        ax.bar_label(b,labels=[numero(v,2) for v in q.delta_MAE_N],rotation=90 if p=='configuracion' else 0,padding=3,fontsize=8)
        ax.axhline(0,color='#555',lw=.8);ax.set(title=PROTO[p],ylabel='Cambio de MAE frente a XGBoost [N]');ax.margins(y=.3)
    fig.tight_layout();guardar(fig,'errores_grupos')


def brecha(motor):
    a=pd.DataFrame(motor.ajustes);p=pd.DataFrame(motor.predicciones)
    pesos=p.groupby(['procedimiento','protocolo','pliegue']).size().rename('peso').reset_index()
    d=a[a.procedimiento.isin(['Seleccion_fija','Seleccion_TPE'])].merge(pesos,validate='one_to_one')
    filas=[]
    for (protocolo,metodo),g in d.groupby(['protocolo','procedimiento']):
        tr=np.average(g.MAE_train_N,weights=g.peso);te=np.average(g.MAE_reserva_N,weights=g.peso)
        filas.append({'protocolo':protocolo,'procedimiento':metodo,'Entrenamiento [N]':tr,'Reserva [N]':te,'Brecha [N]':te-tr})
    t=pd.DataFrame(filas);fig,ejes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,p in zip(ejes,PROTO):
        q=t[t.protocolo.eq(p)];x=np.arange(len(q))
        for i,c in enumerate(['Entrenamiento [N]','Reserva [N]']):
            b=ax.bar(x+(i-.5)*.36,q[c],width=.34,color=COLORES[i],label=c)
            ax.bar_label(b,labels=[numero(v,2) for v in q[c]],fontsize=8,padding=3)
        ax.set(xticks=x,xticklabels=q.procedimiento.map(etiqueta),title=PROTO[p],ylabel='MAE [N]');ax.margins(y=.3);ax.legend(fontsize=8)
    fig.tight_layout();guardar(fig,'brecha');return t


def semillas(metricas,configuracion):
    claves=['Seleccion_TPE']+['Seleccion_TPE_semilla_'+str(s) for s in configuracion['semillas_sensibilidad']]
    semillas=[configuracion['semilla_modelos'],*configuracion['semillas_sensibilidad']]
    fig,ejes=plt.subplots(1,2,figsize=(10,4))
    for ax,p in zip(ejes,PROTO):
        q=metricas[metricas.protocolo.eq(p)].set_index('procedimiento').loc[claves]
        ax.plot([str(s) for s in semillas],q.MAE_N,'o-',color=COLORES[1])
        for s,v in zip(semillas,q.MAE_N):ax.annotate(numero(v,2),(str(s),v),xytext=(0,9),textcoords='offset points',ha='center')
        ax.set(title=PROTO[p],xlabel='Semilla del estimador',ylabel='MAE [N]');ax.margins(y=.4)
    fig.tight_layout();guardar(fig,'sensibilidad_semillas')


def importancia(resumen):
    fig,ejes=plt.subplots(1,2,figsize=(14,7))
    for ax,p in zip(ejes,PROTO):
        q=resumen[resumen.protocolo.eq(p)];orden=q[q.modo.eq('global')].sort_values('importancia_N').variable
        for j,modo in enumerate(['global','dentro_Y']):
            g=q[q.modo.eq(modo)].set_index('variable').loc[orden]
            b=ax.barh(np.arange(len(g))+(j-.5)*.36,g.importancia_N,height=.33,color=COLORES[j+1],label='Global' if j==0 else 'Dentro de Y')
            ax.bar_label(b,labels=[numero(v,2) for v in g.importancia_N],padding=3,fontsize=7)
        ax.set(yticks=np.arange(len(orden)),yticklabels=[ETIQUETAS.get(v,v) for v in orden],title=PROTO[p],xlabel='Aumento de MAE al permutar [N]')
        ax.margins(x=.3);ax.legend(fontsize=8)
    fig.tight_layout();guardar(fig,'importancia')


def shap_global(resumen):
    fig,ejes=plt.subplots(1,2,figsize=(12,5))
    orden=resumen.groupby('variable').SHAP_absoluto_N.mean().sort_values().index
    for ax,p in zip(ejes,PROTO):
        q=resumen[resumen.protocolo.eq(p)].set_index('variable').loc[orden]
        b=ax.barh([ETIQUETAS.get(v,v) for v in orden],q.SHAP_absoluto_N,color=COLORES[2])
        ax.bar_label(b,labels=[numero(v,2) for v in q.SHAP_absoluto_N],padding=4,fontsize=8)
        ax.set(title=PROTO[p],xlabel='Contribución absoluta media a la predicción [N]',xlim=(0,max(q.SHAP_absoluto_N.max()*1.3,.1)))
    fig.tight_layout();guardar(fig,'shap_global')


def arquitecturas(baselines,receta):
    fig,ejes=plt.subplots(1,2,figsize=(12,4))
    for ax,nombre in zip(ejes,['Red_una_capa','Red_dos_capas']):
        capas=baselines[nombre]['capas']
        posiciones=[np.linspace(-.8,.8,n) if n>1 else np.array([0.]) for n in capas]
        for j in range(len(capas)-1):
            for y in posiciones[j]:
                for z in posiciones[j+1]:ax.plot([j,j+1],[y,z],color='#cfdbdf',lw=.4,zorder=0)
        for j,ys in enumerate(posiciones):
            ax.scatter([j]*len(ys),ys,s=55,color=COLORES[1] if j==0 else COLORES[2],zorder=2)
            ax.text(j,-1.05,('Entradas' if j==0 else 'Carga' if j==len(capas)-1 else 'Oculta')+f'\n{capas[j]}',ha='center')
        ax.set_title(NOMBRES[nombre]+' · baseline');ax.set_ylim(-1.3,1.1);ax.axis('off')
    fig.tight_layout();guardar(fig,'arquitecturas_redes')
    for nombre in ['PG_parsimoniosa','PG_pareto']:
        r=baselines[nombre];exp=re.sub(r'ARG(\d+)',lambda m:'z'+str(int(m[1])+1),r['expresion'])
        display(Markdown(f"**{NOMBRES[nombre]} · expresión baseline reajustada**\n\n`{exp}`\n\nSalida en N = {numero(r['media_y_N'])} + {numero(r['escala_y_N'])} × expresión. Longitud: {r['nodos']} nodos. Es una descripción del reajuste, no una nueva métrica externa."))
    tabla(pd.DataFrame({'Símbolo':['z'+str(i+1) for i in range(len(baselines['PG_pareto']['variables']))],
        'Variable':[ETIQUETAS.get(v,v) for v in baselines['PG_pareto']['variables']],
        'Media':baselines['PG_pareto']['medias_X'],'Escala':baselines['PG_pareto']['escalas_X']}))
    display(Markdown('Para las fórmulas anteriores, cada z = (variable − media) / escala. La división y saturación siguen las definiciones de la sección 2.'))
    inactivos={'tolerancia'} if receta['modelo']=='PG_parsimoniosa' else {'penalizacion','torneo'} if receta['modelo']=='PG_pareto' else set()
    filas=[{'Parámetro':k,'Valor':f'{v:.6g}' if isinstance(v,float) else str(v)} for k,v in receta['parametros'].items() if k not in inactivos]
    tabla(pd.DataFrame(filas))
    descripcion=(' → '.join(map(str,receta['capas'])) if 'capas' in receta else re.sub(r'ARG(\d+)',lambda m:'z'+str(int(m[1])+1),receta['expresion']))
    interpretar(f"El reajuste final seleccionó **{etiqueta(receta['modelo'])}**, geometría **{receta['variante']}**. Su estructura es `{descripcion}`. La familia de este reajuste puede diferir de las elegidas en las reservas externas.")
    if 'expresion' in receta:
        display(Markdown(f"**Expresión del candidato final:** carga predicha [N] = {numero(receta['media_y_N'])} + {numero(receta['escala_y_N'])} × `{descripcion}`. El árbol resultante tiene {receta['nodos']} nodos y profundidad {receta['profundidad']}; la cota máxima buscada aparece en la tabla de parámetros."))
        tabla(pd.DataFrame({'Símbolo':['z'+str(i+1) for i in range(len(receta['variables']))],
            'Variable del candidato':[ETIQUETAS.get(v,v) for v in receta['variables']],
            'Media':receta['medias_X'],'Escala':receta['escalas_X']}))
        display(Markdown('Los valores mostrados están redondeados. La receta guardada en `reports/semana12/receta_final.json` conserva la precisión utilizada por el modelo; cada z = (variable − media) / escala.'))


def conclusiones(metricas,decisiones,receta,selecciones):
    q=metricas.query("protocolo == 'configuracion' and procedimiento.str.contains('__')",engine='python').sort_values('MAE_N')
    mejor=q.iloc[0];t=metricas.set_index(['protocolo','procedimiento'])
    ma=t.loc[('configuracion','Seleccion_TPE'),'MAE_N'];xg=t.loc[('configuracion','XGB_A_inicial'),'MAE_N'];media=t.loc[('configuracion','Media_por_nivel'),'MAE_N']
    adoptar=decisiones.adoptar.all()
    interpretar('\n'.join([
        f"1. El baseline nuevo con menor MAE principal fue **{etiqueta(mejor.procedimiento)}**, con **{numero(mejor.MAE_N)} N**. Es una comparación descriptiva sobre reservas ya examinadas.",
        f"2. El procedimiento de selección y tuning obtuvo **{numero(ma)} N**, frente a **{numero(xg)} N** de XGBoost y **{numero(media)} N** de la media por nivel.",
        f"3. El procedimiento **{'cumple' if adoptar else 'no cumple'}** el criterio predefinido de adopción. {'La mejora requiere confirmación prospectiva.' if adoptar else 'Estos resultados no justifican sustituir las referencias con ese procedimiento.'}",
        f"4. El reajuste final eligió **{etiqueta(receta['modelo'])}** con representación **{receta['variante']}**. Sus parámetros y estructura quedan documentados; su error interno no es una evaluación externa nueva.",
        '5. Los resultados de todas las arquitecturas, variantes y semillas se conservaron. No se eligió retrospectivamente la semilla más favorable ni se amplió el presupuesto para forzar mejoras.',
        '6. Las expresiones genéticas, SHAP y la permutación explican aproximaciones del modelo; no demuestran una ley física ni causalidad. Las aclaraciones experimentales y una validación futura siguen pendientes.'
    ]))
