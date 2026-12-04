"""Comprueba reservas, búsquedas, métricas, explicaciones y conservación del avance previo."""
from pathlib import Path
import ast
import json
import subprocess
import sys
import hashlib
import importlib.metadata
import nbformat
import numpy as np
import pandas as pd
import joblib

RAIZ=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RAIZ))
from src.semana12_estudio import SALIDA,ModeloPreparado
from src.avance_tesis import metricas,guardar_json

c=json.loads((RAIZ/'config/semana12.json').read_text(encoding='utf8'))
motor=joblib.load(SALIDA/'estudio_local.joblib')
p=pd.read_csv(SALIDA/'predicciones.csv')
m=pd.read_csv(SALIDA/'metricas.csv').set_index(['protocolo','procedimiento'])
esperados={'Media_por_nivel','XGB_A_inicial','Seleccion_fija','Seleccion_TPE'}
esperados|={modelo+'__'+v for modelo in c['modelos'] for v in c['variantes']}
esperados|={'Seleccion_TPE_semilla_'+str(s) for s in c['semillas_sensibilidad']}
for protocolo in motor.reservas:
    assert set(p.loc[p.protocolo.eq(protocolo),'procedimiento'])==esperados
for (protocolo,procedimiento),g in p.groupby(['protocolo','procedimiento']):
    assert set(g.caso)==set(motor.X.index) and not g.caso.duplicated().any()
    np.testing.assert_allclose(g.observado_N,motor.y.loc[g.caso])
    for k,v in metricas(g.observado_N,g.predicho_N).items():
        np.testing.assert_allclose(m.loc[(protocolo,procedimiento),k],v,rtol=1e-10,atol=1e-9)
    for pliegue,(_,te) in enumerate(motor.reservas[protocolo],1):
        assert set(g.loc[g.pliegue.eq(pliegue),'caso'])==set(motor.X.index[te])

ensayos=pd.read_csv(SALIDA/'ensayos.csv');busquedas=pd.read_csv(SALIDA/'busquedas.csv')
selecciones=pd.read_csv(SALIDA/'selecciones.csv')
for _,b in busquedas.iterrows():
    e=ensayos.query('protocolo == @b.protocolo and pliegue == @b.pliegue')
    assert len(e)==c['ensayos_tpe'] and e.ensayo.nunique()==c['ensayos_tpe']
    assert e.estado.eq('COMPLETE').all() and np.isfinite(e.MAE_interno_N).all()
    assert e.modelo.eq(b.modelo).all() and e.variante.eq(b.variante).all()
    np.testing.assert_allclose(e.iloc[0].MAE_interno_N,b.MAE_control_N,rtol=1e-9,atol=1e-8)
    np.testing.assert_allclose(b.MAE_elegido_N,min(b.MAE_control_N,e.MAE_interno_N.min()),atol=1e-8)
    if b.ensayo_elegido>0:
        elegido=e[e.ensayo.eq(b.ensayo_elegido)].iloc[0]
        assert json.loads(elegido.parametros)==json.loads(b.parametros)
        np.testing.assert_allclose(elegido.MAE_interno_N,b.MAE_elegido_N,atol=1e-8)
    else:
        assert json.loads(b.parametros)==motor.parametros_iniciales(b.modelo)
    protocolo='configuracion' if b.protocolo=='reajuste_final' else b.protocolo
    s=selecciones.query('protocolo == @protocolo and pliegue == @b.pliegue')
    assert len(s)==len(c['modelos'])*len(c['variantes']) and s.elegido.sum()==1
    ganador=s[s.elegido].iloc[0]
    assert ganador.modelo==b.modelo and ganador.variante==b.variante
    np.testing.assert_allclose(ganador.MAE_interno_N,s.MAE_interno_N.min(),atol=1e-10)

auditoria=json.loads((SALIDA/'auditoria_particiones.json').read_text(encoding='utf8'))
for f in auditoria:
    tr,va,ext=map(set,[f['train'],f['validacion'],f['externo_train']])
    assert not tr&va and tr|va==ext
    assert ext in [set(motor.X.index[a]) for a,_ in motor.reservas[f['protocolo']]]+[set(motor.X.index)]
    grupos=pd.Series(motor.grupos[f['protocolo']].to_numpy(),index=motor.X.index)
    assert not set(grupos.loc[list(tr)])&set(grupos.loc[list(va)])
    np.testing.assert_allclose(f['media_y_N'],motor.y.loc[f['train']].mean(),atol=1e-10)
    np.testing.assert_allclose(f['escala_y_N'],motor.y.loc[f['train']].std(ddof=0),atol=1e-10)

previo=pd.read_csv(RAIZ/'reports/avance_tesis/predicciones.csv')
claves=['procedimiento','protocolo','pliegue','caso']
for nombre in ['Media_por_nivel','XGB_A_inicial']:
    a=p[p.procedimiento.eq(nombre)].set_index(claves).sort_index()
    b=previo[previo.procedimiento.eq(nombre)].set_index(claves).sort_index()
    pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-8,rtol=1e-9)

for (procedimiento,protocolo,pliegue),modelo in motor.modelos.items():
    if modelo.nombre.startswith('PG'):
        assert modelo.regresor_.nodos_<=modelo.regresor_.nodos_maximos
        assert modelo.regresor_.altura_<=modelo.regresor_.profundidad
        assert modelo.regresor_.poblacion==c['poblacion_pg'] and modelo.regresor_.generaciones==c['generaciones_pg']
    else:
        assert modelo.regresor_.iteraciones==c['iteraciones_red']
        assert len(modelo.regresor_.modelo_.hidden_layer_sizes)==(1 if modelo.nombre=='Red_una_capa' else 2)

for f in json.loads((SALIDA/'auditoria_shap.json').read_text(encoding='utf8')):
    tr,te=motor.reservas[f['protocolo']][f['pliegue']-1]
    assert set(f['fondo_train'])==set(motor.X.index[tr])
    assert set(f['receptores'])==set(motor.X.index[te])
    assert not set(f['fondo_train'])&set(f['receptores'])
    assert f['error_aditividad_N']<1e-4

archivo=RAIZ/'notebooks/12_Programacion_Genetica_Redes_Neuronales.ipynb'
n=nbformat.read(archivo,4);nbformat.validate(n)
for celda in n.cells:
    if celda.cell_type=='code':
        ast.parse(celda.source)
        assert celda.execution_count is not None
    for o in celda.get('outputs',[]):assert o.output_type!='error'
    if celda.id.startswith('interpretacion-'):
        assert any('text/markdown' in o.get('data',{}) for o in celda.outputs)
figuras=sum('image/png' in o.get('data',{}) for celda in n.cells for o in celda.get('outputs',[]))
assert figuras>=12
base=c['base']
anteriores=set(subprocess.check_output(['git','ls-tree','-r','--name-only',base],cwd=RAIZ,text=True).splitlines())
cambiados=set(subprocess.check_output(['git','diff',base,'--name-only'],cwd=RAIZ,text=True).splitlines())
assert not anteriores&cambiados
nuevos=[r.name for r in (RAIZ/'notebooks').glob('*.ipynb') if r.relative_to(RAIZ).as_posix() not in anteriores]
assert nuevos==['12_Programacion_Genetica_Redes_Neuronales.ipynb']
archivos=[RAIZ/'config/semana12.json',RAIZ/'src/semana12_modelos.py',RAIZ/'src/semana12_estudio.py',
          RAIZ/'src/semana12_diagnosticos.py',SALIDA/'predicciones.csv']
guardar_json(SALIDA/'verificacion.json',{'estado':'verificado','reservas_sin_solapamiento':True,
    'normalizacion_objetivo_solo_train':True,'presupuesto_completo':True,'seleccion_solo_interna':True,
    'metricas_recalculadas':True,'referencias_reproducidas':True,'shap_aditivo':True,
    'antecedentes_intactos':True,'un_notebook_nuevo':True,'figuras':figuras,
    'versiones':{v:importlib.metadata.version(v) for v in ['numpy','pandas','scikit-learn','deap','optuna','shap','nbclient']},
    'huellas':{a.relative_to(RAIZ).as_posix():hashlib.sha256(a.read_bytes()).hexdigest() for a in archivos}})
print('Verificación completa: métricas, selección, reservas, explicaciones, notebook y antecedentes.')
