"""Diagnósticos y explicaciones del avance sin usar el test para ajustar modelos."""
import json
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits
from .avance_tesis import SALIDA, NOMBRES, guardar_json, resumir


def contrastes(predicciones, candidato):
    claves=["protocolo","pliegue","caso"]
    principal=predicciones.loc[predicciones.procedimiento.eq(candidato)].copy()
    tablas=[]
    for referencia in ["Media_por_nivel","XGB_A_inicial","Lineal_historica"]:
        previo=predicciones.loc[predicciones.procedimiento.eq(referencia)]
        q=principal.merge(previo[claves+["observado_N","predicho_N"]],on=claves,suffixes=("","_ref"),validate="one_to_one")
        assert len(q)==len(principal)==len(previo)
        np.testing.assert_allclose(q.observado_N,q.observado_N_ref)
        q["error_N"]=abs(q.predicho_N-q.observado_N)
        q["error_ref_N"]=abs(q.predicho_N_ref-q.observado_N)
        q["delta_error_N"]=q.error_N-q.error_ref_N
        q["referencia"]=referencia
        tablas.append(q)
    pareadas=pd.concat(tablas,ignore_index=True)
    grupos=pareadas.groupby(["protocolo","pliegue","referencia"],sort=False).agg(
        MAE_candidato_N=("error_N","mean"),MAE_referencia_N=("error_ref_N","mean"),delta_MAE_N=("delta_error_N","mean"),nivel_y=("nivel_y","first")).reset_index()
    sensibilidad=[]
    for (protocolo,referencia),q in pareadas.groupby(["protocolo","referencia"],sort=False):
        omitir=[q.loc[q.pliegue.ne(f),"delta_error_N"].mean() for f in q.pliegue.unique()]
        sin_peor=q.drop(index=q.error_N.idxmax())
        sensibilidad.append({"protocolo":protocolo,"referencia":referencia,"delta_MAE_N":q.delta_error_N.mean(),
            "delta_omitir_grupo_min_N":min(omitir),"delta_omitir_grupo_max_N":max(omitir),
            "MAE_sin_mayor_error_N":sin_peor.error_N.mean(),"delta_sin_mayor_error_N":sin_peor.delta_error_N.mean()})
    pareadas.to_csv(SALIDA/"comparacion_pareada.csv",index=False)
    grupos.to_csv(SALIDA/"errores_grupos.csv",index=False)
    pd.DataFrame(sensibilidad).to_csv(SALIDA/"sensibilidad_omision.csv",index=False)
    return grupos,pd.DataFrame(sensibilidad)


def importancia_cruzada(motor,candidato,repeticiones=40):
    """Sensibilidad OOF: donantes globales o restringidos a Y, sin reajuste."""
    x=motor.X
    bloques={k:[k] for k in x}
    bloques["bloque_arquitectura"]=["celdas_y","longitud_fibras","numero_pivotes"]
    bloques["bloque_volumenes"]=["volumen_fibras","volumen_pivotes","volumen_probeta"]
    bloques["bloque_arquitectura_volumenes"]=bloques["bloque_arquitectura"]+bloques["bloque_volumenes"]
    filas=[]
    inicio=perf_counter()
    for protocolo,particiones in motor.reservas.items():
        base=pd.DataFrame(motor.predicciones).query("procedimiento == @candidato and protocolo == @protocolo").set_index("caso").loc[x.index]
        original=mean_absolute_error(base.observado_N,base.predicho_N)
        for modo in ["marginal","dentro_Y"]:
            aleatorio=np.random.default_rng(motor.config["semilla_permutacion"])
            donantes=[]
            for _ in range(repeticiones):
                d=np.arange(len(x))
                if modo=="marginal":
                    d=aleatorio.permutation(d)
                else:
                    for nivel in sorted(x.celdas_y.unique()):
                        posiciones=np.flatnonzero(x.celdas_y.eq(nivel))
                        d[posiciones]=aleatorio.permutation(posiciones)
                donantes.append(d)
            donantes=np.array(donantes)
            for bloque,columnas in bloques.items():
                pred=np.full((repeticiones,len(x)),np.nan)
                for pliegue,(_,prueba) in enumerate(particiones,1):
                    receptor=np.tile(prueba,repeticiones)
                    alterada=x.iloc[receptor].copy()
                    alterada.loc[:,columnas]=x.iloc[donantes[:,prueba].reshape(-1)][columnas].to_numpy()
                    with threadpool_limits(limits=1):
                        valores=motor.modelos[candidato,protocolo,pliegue].predict(alterada)
                    pred[:,prueba]=np.asarray(valores).reshape(repeticiones,len(prueba))
                assert np.isfinite(pred).all()
                diferencias=np.mean(abs(pred-motor.y.to_numpy()),axis=1)-original
                filas.extend({"protocolo":protocolo,"modo":modo,"variable":bloque,"repeticion":i+1,
                              "delta_MAE_N":float(v)} for i,v in enumerate(diferencias))
    rep=pd.DataFrame(filas)
    resumen=rep.groupby(["protocolo","modo","variable"],sort=False).agg(
        importancia_N=("delta_MAE_N","mean"),p05_N=("delta_MAE_N",lambda x:x.quantile(.05)),
        p95_N=("delta_MAE_N",lambda x:x.quantile(.95))).reset_index()
    rep.to_csv(SALIDA/"permutacion_repeticiones.csv",index=False)
    resumen.to_csv(SALIDA/"importancia.csv",index=False)
    guardar_json(SALIDA/"metodo_importancia.json",{"procedimiento":candidato,"semilla":motor.config["semilla_permutacion"],
        "repeticiones":repeticiones,"donantes":"X global o dentro de Y; modelo entrenado sin el receptor externo",
        "limite":"Sensibilidad descriptiva; no PFI dentro del fold ni causalidad. Percentiles Monte Carlo, no intervalos poblacionales.",
        "tiempo_s":perf_counter()-inicio})
    return resumen


def explicar_shap(motor,candidato):
    """Explica solo receptores reservados, con fondo de su propio train externo."""
    import shap
    filas,comprobaciones=[],[]
    for protocolo,particiones in motor.reservas.items():
        for pliegue,(train,test) in enumerate(particiones,1):
            modelo=motor.modelos[candidato,protocolo,pliegue]
            familia=motor.recetas[candidato,protocolo,pliegue]["familia"]
            fondo=modelo[:-1].transform(motor.X.iloc[train])
            casos=modelo[:-1].transform(motor.X.iloc[test])
            nombres=modelo.named_steps["caracteristicas"].get_feature_names_out()[modelo.named_steps["varianza"].get_support()]
            regresor=modelo.named_steps["modelo"]
            with threadpool_limits(limits=1):
                if familia=="XGBoost":
                    explicador=shap.TreeExplainer(regresor,data=fondo,feature_perturbation="interventional")
                    valores=explicador.shap_values(casos,check_additivity=True)
                elif familia=="Ridge_compacto":
                    explicador=shap.LinearExplainer(regresor,fondo)
                    valores=explicador.shap_values(casos)
                elif familia=="SVR_compacto":
                    # Se enumeran todas las coaliciones del espacio compacto; sin selección L1.
                    explicador=shap.KernelExplainer(regresor.predict,fondo)
                    valores=explicador.shap_values(casos,nsamples=2**len(nombres),l1_reg=0,silent=True)
                else:
                    raise ValueError(f"SHAP no especificado para {familia}")
            base=float(np.asarray(explicador.expected_value).reshape(-1)[0])
            pred=regresor.predict(casos)
            np.testing.assert_allclose(base+np.sum(valores,axis=1),pred,rtol=1e-5,atol=1e-3)
            comprobaciones.append({"protocolo":protocolo,"pliegue":pliegue,"familia":familia,
                "fondo_train":motor.X.index[train].tolist(),"receptores":motor.X.index[test].tolist(),
                "error_aditividad_max_N":float(np.max(abs(base+np.sum(valores,axis=1)-pred)))})
            for j,pos in enumerate(test):
                for k,nombre in enumerate(nombres):
                    filas.append({"protocolo":protocolo,"pliegue":pliegue,"caso":int(motor.X.index[pos]),
                        "familia":familia,"variable":nombre,"valor_transformado":float(casos[j,k]),
                        "SHAP_N":float(valores[j,k]),"base_N":base})
    tabla=pd.DataFrame(filas)
    tabla.to_csv(SALIDA/"shap_reservado.csv",index=False)
    guardar_json(SALIDA/"auditoria_shap.json",comprobaciones)
    # Completar con cero solo las variables realmente excluidas por el filtro de varianza del fold.
    rejilla=pd.MultiIndex.from_product([motor.reservas.keys(),motor.X.index,sorted(tabla.variable.unique())],names=["protocolo","caso","variable"])
    largo=tabla.set_index(["protocolo","caso","variable"])[["SHAP_N"]].reindex(rejilla).fillna(0).reset_index()
    largo["SHAP_absoluto_N"]=largo.SHAP_N.abs()
    resumen=largo.groupby(["protocolo","variable"]).SHAP_absoluto_N.mean().reset_index()
    resumen.to_csv(SALIDA/"shap_resumen.csv",index=False)
    return tabla,resumen
