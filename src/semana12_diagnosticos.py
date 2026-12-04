"""Interpretación descriptiva sobre predicciones reservadas de semana 12."""
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from .semana12_estudio import SALIDA
from .avance_tesis import guardar_json


def comparaciones(predicciones,procedimiento='Seleccion_TPE'):
    claves=['protocolo','pliegue','caso']
    elegido=predicciones[predicciones.procedimiento.eq(procedimiento)].copy()
    filas=[]
    for referencia in ['Media_por_nivel','XGB_A_inicial','Seleccion_fija']:
        b=predicciones[predicciones.procedimiento.eq(referencia)]
        q=elegido.merge(b[claves+['observado_N','predicho_N']],on=claves,suffixes=('','_base'),validate='one_to_one')
        assert len(q)==len(elegido)==len(b)
        np.testing.assert_allclose(q.observado_N,q.observado_N_base)
        q['error_N']=abs(q.predicho_N-q.observado_N)
        q['error_base_N']=abs(q.predicho_N_base-q.observado_N)
        q['delta_error_N']=q.error_N-q.error_base_N
        q['referencia']=referencia
        filas.append(q)
    pares=pd.concat(filas,ignore_index=True)
    grupos=pares.groupby(['protocolo','pliegue','referencia']).agg(MAE_N=('error_N','mean'),
        delta_MAE_N=('delta_error_N','mean'),nivel_y=('nivel_y','first')).reset_index()
    pares.to_csv(SALIDA/'comparaciones_pareadas.csv',index=False)
    grupos.to_csv(SALIDA/'errores_grupos.csv',index=False)
    return grupos


def importancia(motor,procedimiento='Seleccion_TPE',repeticiones=40):
    x=motor.X;filas=[]
    bloques={k:[k] for k in x}
    bloques['arquitectura']=['celdas_y','longitud_fibras','numero_pivotes']
    bloques['volumenes']=['volumen_fibras','volumen_pivotes','volumen_probeta']
    bloques['arquitectura_y_volumenes']=bloques['arquitectura']+bloques['volumenes']
    pred=pd.DataFrame(motor.predicciones)
    for protocolo,particiones in motor.reservas.items():
        base=pred.query('procedimiento == @procedimiento and protocolo == @protocolo').set_index('caso').loc[x.index]
        error=mean_absolute_error(base.observado_N,base.predicho_N)
        for modo in ['global','dentro_Y']:
            rng=np.random.default_rng(motor.config['semilla_explicaciones']);donantes=[]
            for _ in range(repeticiones):
                d=np.arange(len(x))
                if modo=='global':d=rng.permutation(d)
                else:
                    for nivel in sorted(x.celdas_y.unique()):
                        posiciones=np.flatnonzero(x.celdas_y.eq(nivel));d[posiciones]=rng.permutation(posiciones)
                donantes.append(d)
            donantes=np.array(donantes)
            for bloque,columnas in bloques.items():
                valores=np.full((repeticiones,len(x)),np.nan)
                for pliegue,(_,te) in enumerate(particiones,1):
                    receptor=np.tile(te,repeticiones);alterada=x.iloc[receptor].copy()
                    alterada.loc[:,columnas]=x.iloc[donantes[:,te].reshape(-1)][columnas].to_numpy()
                    p=motor.modelos[procedimiento,protocolo,pliegue].predict(alterada)
                    valores[:,te]=np.asarray(p).reshape(repeticiones,len(te))
                assert np.isfinite(valores).all()
                cambios=np.mean(abs(valores-motor.y.to_numpy()),axis=1)-error
                filas.extend({'protocolo':protocolo,'modo':modo,'variable':bloque,'repeticion':i+1,'delta_MAE_N':v}
                             for i,v in enumerate(cambios))
    rep=pd.DataFrame(filas)
    resumen=rep.groupby(['protocolo','modo','variable']).agg(importancia_N=('delta_MAE_N','mean'),
        p05_N=('delta_MAE_N',lambda s:s.quantile(.05)),p95_N=('delta_MAE_N',lambda s:s.quantile(.95))).reset_index()
    rep.to_csv(SALIDA/'permutacion_repeticiones.csv',index=False)
    resumen.to_csv(SALIDA/'importancia.csv',index=False)
    return resumen


def explicar_shap(motor,procedimiento='Seleccion_TPE'):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='IProgress not found.*')
        import shap
    filas=[];auditoria=[];avisos=[];columnas=motor.X.columns.tolist()
    estado=np.random.get_state();np.random.seed(motor.config['semilla_explicaciones'])
    try:
        for protocolo,particiones in motor.reservas.items():
            for pliegue,(tr,te) in enumerate(particiones,1):
                modelo=motor.modelos[procedimiento,protocolo,pliegue]
                def predecir(a):return modelo.predict(pd.DataFrame(a,columns=columnas))
                fondo=motor.X.iloc[tr].to_numpy();casos=motor.X.iloc[te].to_numpy()
                with warnings.catch_warnings(record=True) as registro:
                    explicador=shap.KernelExplainer(predecir,fondo)
                    contribuciones=explicador.shap_values(casos,nsamples=2**len(columnas),l1_reg=0,silent=True)
                avisos.extend(str(a.message) for a in registro)
                base=float(np.asarray(explicador.expected_value).reshape(-1)[0])
                pred=predecir(casos)
                diferencia=np.max(abs(base+np.sum(contribuciones,axis=1)-pred))
                np.testing.assert_allclose(base+np.sum(contribuciones,axis=1),pred,rtol=1e-6,atol=1e-5)
                auditoria.append({'protocolo':protocolo,'pliegue':pliegue,'modelo':modelo.nombre,
                    'fondo_train':motor.X.index[tr].tolist(),'receptores':motor.X.index[te].tolist(),
                    'error_aditividad_N':float(diferencia)})
                for j,posicion in enumerate(te):
                    for k,nombre in enumerate(columnas):
                        filas.append({'protocolo':protocolo,'pliegue':pliegue,'caso':int(motor.X.index[posicion]),
                            'modelo':modelo.nombre,'variable':nombre,'valor':casos[j,k],'SHAP_N':contribuciones[j,k],'base_N':base})
    finally:np.random.set_state(estado)
    tabla=pd.DataFrame(filas)
    resumen=tabla.assign(absoluto=tabla.SHAP_N.abs()).groupby(['protocolo','variable']).absoluto.mean().rename('SHAP_absoluto_N').reset_index()
    tabla.to_csv(SALIDA/'shap_reservado.csv',index=False);resumen.to_csv(SALIDA/'shap_resumen.csv',index=False)
    guardar_json(SALIDA/'auditoria_shap.json',auditoria);guardar_json(SALIDA/'avisos_shap.json',sorted(set(avisos)))
    return tabla,resumen
