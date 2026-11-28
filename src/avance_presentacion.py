"""Tablas Markdown y gráficas del único notebook de avance."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from .avance_tesis import SALIDA, ETIQUETAS, resumir

COLORES=["#74818a","#3978a3","#b16b44","#3f8c75","#80649c","#b99b41"]
PROTO={"configuracion":"Configuración reservada", "familia":"Nivel Y ausente"}
NOMBRES={"Media_por_nivel":"Media por nivel", "Lineal_historica":"Lineal histórica",
 "XGB_A_inicial":"XGBoost A inicial", "XGB_grid_previo":"XGBoost rejilla previa",
 "XGB_grid_observacion":"XGBoost rejilla por observación", "XGB_A_TPE":"XGBoost A + TPE",
 "XGB_FE_fijo":"XGBoost FE seleccionada", "XGB_FE_TPE":"XGBoost FE + TPE",
 "Alternativa_TPE":"Alternativa interna + TPE", "Alternativa_seleccion_fija":"Alternativa interna fija",
 "Ridge_compacto_fijo":"Ridge compacto fijo", "SVR_compacto_fijo":"SVR compacto fijo"}
ETIQUETAS.update({"bloque_arquitectura":"Arquitectura (bloque)","bloque_volumenes":"Volúmenes (bloque)",
                  "bloque_arquitectura_volumenes":"Arquitectura y volúmenes"})
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,
    "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":120,"savefig.dpi":150})


def numero(v,decimales=3):
    return f"{v:.{decimales}f}".replace(".",",")


def tabla(datos, columnas=None):
    d=datos.copy()
    if columnas is not None: d=d[columnas]
    d=d.drop(columns=["n"],errors="ignore")
    for c in d:
        if c=="protocolo":d[c]=d[c].replace(PROTO)
        if c in ["procedimiento","candidato","referencia"]:d[c]=d[c].replace(NOMBRES)
        if c=="variable":d[c]=d[c].replace(ETIQUETAS)
        if pd.api.types.is_float_dtype(d[c]): d[c]=d[c].map(lambda v:numero(v) if pd.notna(v) else "—")
        if pd.api.types.is_bool_dtype(d[c]):d[c]=d[c].map({True:"Sí",False:"No"})
    nombres={"protocolo":"Validación","procedimiento":"Procedimiento","MAE_N":"MAE [N]","RMSE_N":"RMSE [N]",
        "sesgo_N":"Sesgo [N]","delta_MAE_N":"Δ MAE [N]","delta_RMSE_N":"Δ RMSE [N]",
        "variable":"Variable","importancia_N":"Δ MAE por permutación [N]","SHAP_absoluto_N":"SHAP absoluto medio [N]",
        "candidato":"Candidato nuevo","referencia":"Referencia","grupos_mejora_pct":"Grupos con menor MAE [%]",
        "cumple_nominal":"Cumple criterio principal","delta_MAE_familia_vs_XGB_N":"Δ MAE Y ausente vs XGB inicial [N]",
        "adoptar":"Adoptar","MAE_control_interno_N":"MAE interno fijo [N]","MAE_interno_N":"MAE interno elegido [N]",
        "opcion":"Opción","variante":"Variante","MAE_A_N":"MAE de A [N]","MAE_variante_N":"MAE de variante [N]",
        "MAE_train_N":"MAE entrenamiento [N]","MAE_validacion_N":"MAE de reserva [N]","brecha_N":"Brecha [N]"}
    d=d.rename(columns=nombres)
    display(Markdown(d.to_markdown(index=False)))


def interpretacion(texto):
    display(Markdown('<div style="background-color: #e9f5ec; color: #233c2b; padding: 0.8em 1em; border: 0; border-radius: 0.35em;">\n\n'+texto+'\n\n</div>'))


def guardar(figura,nombre):
    carpeta=SALIDA/"figures";carpeta.mkdir(exist_ok=True)
    figura.savefig(carpeta/(nombre+".png"),bbox_inches="tight")
    plt.show()
    plt.close(figura)


def barras_metricas(metricas,procedimientos,nombre="comparacion",metrica="MAE_N"):
    figura,ejes=plt.subplots(1,2,figsize=(12,4.6))
    for eje,protocolo in zip(ejes,PROTO):
        d=metricas[metricas.protocolo.eq(protocolo)].set_index("procedimiento").reindex(procedimientos)
        barras=eje.barh(np.arange(len(d)),d[metrica],color=[COLORES[i%len(COLORES)] for i in range(len(d))],height=.6)
        eje.bar_label(barras,labels=[numero(v) for v in d[metrica]],padding=4,fontsize=9)
        eje.set(yticks=np.arange(len(d)),yticklabels=[NOMBRES.get(p,p) for p in procedimientos],
                xlabel=metrica.replace("_N"," [N]"),title=PROTO[protocolo],xlim=(0,d[metrica].max()*1.25))
        eje.invert_yaxis();eje.grid(axis="x",alpha=.15);eje.set_axisbelow(True)
    figura.tight_layout(w_pad=2)
    guardar(figura,nombre)


def ablacion(metricas):
    filas=[]
    for protocolo in PROTO:
        t=metricas[metricas.protocolo.eq(protocolo)].set_index("procedimiento")
        for v in ["B_h3","B_b3","B","S"]:
            p="XGB_"+v+"_fijo"
            filas.append({"protocolo":protocolo,"variante":v,"MAE_A_N":t.loc["XGB_A_inicial","MAE_N"],
                "MAE_variante_N":t.loc[p,"MAE_N"],"delta_MAE_N":t.loc[p,"MAE_N"]-t.loc["XGB_A_inicial","MAE_N"]})
    d=pd.DataFrame(filas)
    figura,ejes=plt.subplots(1,2,figsize=(10,3.8))
    for eje,p in zip(ejes,PROTO):
        q=d[d.protocolo.eq(p)]
        b=eje.barh(q.variante,q.delta_MAE_N,color=[COLORES[3] if x<0 else COLORES[2] for x in q.delta_MAE_N])
        eje.bar_label(b,labels=[numero(v) for v in q.delta_MAE_N],padding=4)
        eje.axvline(0,color="#555",lw=.8);eje.set(title=PROTO[p],xlabel="MAE variante − MAE A [N]")
        eje.margins(x=.35)
    figura.tight_layout();guardar(figura,"ablaciones")
    return d


def curva_busqueda(ensayos):
    d=ensayos[ensayos.procedimiento.eq("XGB_A_TPE")].sort_values(["protocolo","pliegue","ensayo"]).copy()
    d["mejor"]=d.groupby(["protocolo","pliegue"]).MAE_interno_N.cummin()
    figura,ejes=plt.subplots(1,2,figsize=(10,3.7))
    for eje,p in zip(ejes,PROTO):
        q=d[d.protocolo.eq(p)].groupby("ensayo").mejor.agg(["median","min","max"])
        eje.fill_between(q.index,q["min"],q["max"],color=COLORES[1],alpha=.12,label="Rango entre reservas")
        eje.plot(q.index,q["median"],color=COLORES[1],label="Mediana entre reservas")
        for i in [q.index[0],q.index[-1]]:
            primero=i==q.index[0]
            eje.annotate(numero(q.loc[i,"median"]), (i,q.loc[i,"median"]),
                         xytext=(3 if primero else -3,8),textcoords="offset points",
                         ha="left" if primero else "right")
        eje.set(title=PROTO[p],xlabel="Ensayo de Optuna",ylabel="Mejor MAE interno acumulado [N]")
        eje.margins(y=.25);eje.legend(fontsize=8)
    figura.tight_layout();guardar(figura,"busqueda_tpe")


def observado_residuos(predicciones,candidato):
    niveles=sorted(predicciones.nivel_y.unique())
    colores=dict(zip(niveles,[COLORES[1],COLORES[3],COLORES[2]]))
    for tipo in ["observado","residuos"]:
        figura,ejes=plt.subplots(1,2,figsize=(10,4.2))
        for eje,p in zip(ejes,PROTO):
            q=predicciones[predicciones.procedimiento.eq(candidato)&predicciones.protocolo.eq(p)]
            for nivel,parte in q.groupby("nivel_y"):
                vertical=parte.predicho_N if tipo=="observado" else parte.predicho_N-parte.observado_N
                eje.scatter(parte.observado_N,vertical,color=colores[nivel],s=45,
                            edgecolor="white",label=f"Y = {nivel:g}")
            if tipo=="observado":
                minimo=min(q.observado_N.min(),q.predicho_N.min())-10;maximo=max(q.observado_N.max(),q.predicho_N.max())+10
                eje.plot([minimo,maximo],[minimo,maximo],"--",c="#777")
                eje.set(xlabel="Carga observada [N]",ylabel="Carga predicha [N]",xlim=(minimo,maximo),ylim=(minimo,maximo))
                eje.text(.04,.94,"MAE "+numero(abs(q.predicho_N-q.observado_N).mean())+" N",transform=eje.transAxes,va="top")
            else:
                residuos=q.predicho_N-q.observado_N
                eje.axhline(0,ls="--",c="#777")
                eje.set(xlabel="Carga observada [N]",ylabel="Predicha − observada [N]")
                eje.text(.04,.94,"Sesgo "+numero(residuos.mean())+" N",transform=eje.transAxes,va="top")
            eje.set_title(PROTO[p]);eje.grid(alpha=.15)
            eje.legend(fontsize=8,loc="lower right" if tipo=="observado" else "lower left")
        figura.tight_layout();guardar(figura,tipo)


def grupos_errores(grupos):
    figura,ejes=plt.subplots(2,1,figsize=(11,6.4),gridspec_kw={"height_ratios":[1.3,1]})
    for eje,p in zip(ejes,PROTO):
        q=grupos[grupos.protocolo.eq(p)&grupos.referencia.eq("Media_por_nivel")].sort_values("pliegue")
        etiquetas=[f"G{int(f)}" if p=="configuracion" else f"Y={int(y)}" for f,y in zip(q.pliegue,q.nivel_y)]
        b=eje.bar(etiquetas,q.delta_MAE_N,color=[COLORES[3] if v<0 else COLORES[2] for v in q.delta_MAE_N])
        eje.bar_label(b,labels=[numero(v,2) for v in q.delta_MAE_N],rotation=90 if p=="configuracion" else 0,padding=3,fontsize=8)
        eje.axhline(0,c="#555",lw=.8);eje.set(title=PROTO[p],ylabel="Δ MAE frente a media por nivel [N]")
        eje.margins(y=.35)
    figura.tight_layout(h_pad=2);guardar(figura,"errores_grupos")


def brecha(ajustes,predicciones,candidato):
    pesos=predicciones.groupby(["procedimiento","protocolo","pliegue"]).size().rename("peso").reset_index()
    d=ajustes[ajustes.procedimiento.isin(["XGB_A_inicial",candidato])].merge(pesos,validate="one_to_one")
    filas=[]
    for (p,m),g in d.groupby(["protocolo","procedimiento"]):
        tr=np.average(g.MAE_train_N,weights=g.peso);va=np.average(g.MAE_validacion_N,weights=g.peso)
        filas.append({"protocolo":p,"procedimiento":m,"MAE_train_N":tr,"MAE_validacion_N":va,"brecha_N":va-tr})
    tabla_brecha=pd.DataFrame(filas)
    figura,ejes=plt.subplots(1,2,figsize=(10,4))
    for eje,p in zip(ejes,PROTO):
        q=tabla_brecha[tabla_brecha.protocolo.eq(p)]
        posiciones=np.arange(len(q))
        for desplazamiento,col,color,label in [(-.18,"MAE_train_N",COLORES[0],"Entrenamiento"),(.18,"MAE_validacion_N",COLORES[1],"Reserva")]:
            b=eje.bar(posiciones+desplazamiento,q[col],width=.35,color=color,label=label)
            eje.bar_label(b,labels=[numero(v,2) for v in q[col]],fontsize=8,padding=3)
        eje.set(xticks=posiciones,xticklabels=q.procedimiento.replace(NOMBRES),title=PROTO[p],ylabel="MAE [N]")
        eje.margins(y=.25);eje.legend(fontsize=8)
    figura.tight_layout();guardar(figura,"brecha");return tabla_brecha


def semillas(metricas):
    filas=[]
    for p in PROTO:
        t=metricas[metricas.protocolo.eq(p)].set_index("procedimiento")
        for metodo in ["XGB_A_TPE","XGB_FE_TPE"]:
            for s in [42,73129,104729]:
                clave=metodo if s==42 else metodo+"_semilla_"+str(s)
                filas.append({"protocolo":p,"procedimiento":metodo,"semilla":str(s),"MAE_N":t.loc[clave,"MAE_N"]})
    d=pd.DataFrame(filas)
    figura,ejes=plt.subplots(1,2,figsize=(10,3.8))
    for eje,p in zip(ejes,PROTO):
        for i,(m,q) in enumerate(d[d.protocolo.eq(p)].groupby("procedimiento")):
            eje.plot(q.semilla,q.MAE_N,"o-",label=NOMBRES[m],color=COLORES[i+1])
            for x,y in zip(q.semilla,q.MAE_N):
                maximo=d[d.protocolo.eq(p)&d.semilla.eq(x)].MAE_N.max()
                eje.annotate(numero(y,2),(x,y),xytext=(0,10 if y==maximo else -16),
                             textcoords="offset points",ha="center",fontsize=8)
        eje.set(title=PROTO[p],xlabel="Semilla del estimador",ylabel="MAE [N]");eje.margins(y=.35);eje.legend(fontsize=8)
    figura.tight_layout();guardar(figura,"sensibilidad_semillas");return d


def importancia(tabla_importancia):
    q=tabla_importancia[tabla_importancia.protocolo.eq("configuracion")]
    orden=q[q.modo.eq("marginal")].sort_values("importancia_N").variable
    figura,eje=plt.subplots(figsize=(10,6))
    for i,modo in enumerate(["marginal","dentro_Y"]):
        d=q[q.modo.eq(modo)].set_index("variable").loc[orden]
        eje.barh(np.arange(len(d))+(i-.5)*.35,d.importancia_N,height=.32,color=COLORES[i+1],label="Global" if i==0 else "Dentro de Y")
        for j,v in enumerate(d.importancia_N):
            eje.text(v,j+(i-.5)*.35,numero(v,2),va="center",ha="left" if v>=0 else "right",fontsize=7)
    eje.set(yticks=np.arange(len(orden)),yticklabels=[ETIQUETAS.get(v,v) for v in orden],xlabel="Incremento del MAE al permutar [N]")
    eje.margins(x=.2);eje.legend();figura.tight_layout();guardar(figura,"importancia")


def shap_global(resumen):
    figura,ejes=plt.subplots(1,2,figsize=(11,4.8))
    orden=resumen.groupby("variable").SHAP_absoluto_N.mean().sort_values().index
    for eje,p in zip(ejes,PROTO):
        d=resumen[resumen.protocolo.eq(p)].set_index("variable").reindex(orden).fillna(0)
        b=eje.barh([ETIQUETAS.get(v,v) for v in orden],d.SHAP_absoluto_N,color=COLORES[3])
        eje.bar_label(b,labels=[numero(v,2) for v in d.SHAP_absoluto_N],padding=4,fontsize=8)
        eje.set(title=PROTO[p],xlabel="Media |SHAP| en receptores reservados [N]",xlim=(0,max(d.SHAP_absoluto_N.max()*1.3,.1)))
    figura.tight_layout();guardar(figura,"shap_global")


def comparacion_tabla(metricas,procedimientos):
    d=metricas[metricas.procedimiento.isin(procedimientos)].copy()
    base=metricas[metricas.procedimiento.eq("Media_por_nivel")].set_index("protocolo").MAE_N
    inicial=metricas[metricas.procedimiento.eq("XGB_A_inicial")].set_index("protocolo").MAE_N
    d["Δ MAE vs media [N]"]=d.MAE_N-d.protocolo.map(base)
    d["Mejora vs media [%]"]=100*(d.protocolo.map(base)-d.MAE_N)/d.protocolo.map(base)
    d["Δ MAE vs XGB inicial [N]"]=d.MAE_N-d.protocolo.map(inicial)
    tabla(d)


def interpretar_comparacion(metricas,candidato):
    t=metricas.set_index(["protocolo","procedimiento"])
    frases=[]
    for p in PROTO:
        mae=t.loc[(p,candidato),"MAE_N"];base=t.loc[(p,"Media_por_nivel"),"MAE_N"]
        inicial=t.loc[(p,"XGB_A_inicial"),"MAE_N"]
        frases.append(f"**{PROTO[p]}:** {NOMBRES.get(candidato,candidato)} obtiene MAE de {numero(mae)} N, frente a {numero(base)} N de la media por nivel y {numero(inicial)} N de XGBoost inicial. El cambio frente a XGBoost inicial es {numero(mae-inicial)} N.")
    interpretacion("\n\n".join(frases))


def conclusiones(metricas,decisiones,candidato,receta):
    t=metricas[~metricas.procedimiento.str.contains("semilla")].copy()
    mejor=t[t.protocolo.eq("configuracion")].sort_values("MAE_N").iloc[0]
    cumple=decisiones.loc[decisiones.candidato.eq(candidato),"adoptar"].all()
    seleccion_final = ("La búsqueda final retuvo la configuración inicial; ninguna propuesta redujo su MAE interno."
                       if not receta["parametros_busqueda"] else "La búsqueda final eligió los parámetros mostrados en la sección 7.")
    interpretacion("\n".join([
        f"1. El menor MAE nominal de la comparación descriptiva corresponde a **{NOMBRES.get(mejor.procedimiento,mejor.procedimiento)}**, con **{numero(mejor.MAE_N)} N**. El mejor procedimiento nuevo para examen es **{NOMBRES.get(candidato,candidato)}**; ambos conceptos se distinguen.",
        f"2. El candidato nuevo **{'cumple' if cumple else 'no cumple'}** la regla de adopción predefinida frente a las referencias. {'Su confirmación requiere nuevos ensayos.' if cumple else 'No se recomienda sustituir las referencias operativas con base en este avance.'}",
        f"3. La receta final es **{receta['familia']}**, representación **{receta['variante']}**. {seleccion_final} Se ajusta para evaluación futura; no genera una métrica externa nueva.",
        "4. La búsqueda utiliza semilla **73129**; XGBoost usa **42**, con sensibilidad adicional **73129 y 104729**. Se conserva el resultado de todas las semillas, sin seleccionar la mejor. Ridge y SVR son deterministas aquí.",
        "5. No se incorporaron datos adicionales ni se corrigieron geometrías ambiguas sin evidencia. Las aclaraciones definicionales preceden a solicitar nuevas curvas, réplicas y niveles Y.",
        "6. Las métricas son exploratorias sobre una campaña ya examinada. SHAP y permutación describen el modelo y no establecen causalidad, una ley de fractura ni aptitud para diseño estructural."
    ]))


def arquitectura(modelo,familia):
    pasos=[nombre for nombre,_ in modelo.steps]
    tabla(pd.DataFrame({"Orden":range(1,len(pasos)+1),"Etapa":pasos}))
    if familia=="XGBoost":
        display(Markdown("El regresor combina una predicción base con contribuciones sucesivas de árboles. Cada árbol divide el espacio geométrico; la tasa de aprendizaje regula su contribución. La receta de profundidad, rondas y penalizaciones aparece en la tabla anterior."))
    elif familia=="Ridge_compacto":
        display(Markdown(r"El regresor usa $\widehat F=\beta_0+\sum_j\beta_j z_j$, con entradas estandarizadas $z_j$. La estimación penaliza $\alpha\sum_j\beta_j^2$. Los coeficientes siguientes están convertidos a las unidades de cada característica."))
        nombres=modelo.named_steps["caracteristicas"].get_feature_names_out()[modelo.named_steps["varianza"].get_support()]
        escala=modelo.named_steps["escala"]
        coef=modelo.named_steps["modelo"].coef_/escala.scale_
        intercepto=float(modelo.named_steps["modelo"].intercept_-np.dot(coef,escala.mean_))
        tabla(pd.DataFrame({"Característica":["Intercepto"]+[ETIQUETAS.get(v,v) for v in nombres],
                            "Coeficiente":[intercepto]+list(coef)}))
    else:
        display(Markdown(r"SVR-RBF usa $\widehat F(z)=b+\sum_i a_i\exp(-\gamma\|z-z_i\|^2)$ sobre entradas estandarizadas. $C$ controla la penalización, $\epsilon$ la banda de tolerancia y $\gamma$ el alcance de la similitud. No representa una ley mecánica de fractura."))
