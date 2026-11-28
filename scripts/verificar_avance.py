"""Verifica resultados, aislamiento y conservación de los antecedentes."""
from pathlib import Path
import json
import subprocess
import sys
import importlib.metadata
import nbformat
import numpy as np
import pandas as pd

RAIZ=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RAIZ))
from src.avance_tesis import SALIDA,cargar_estudio,metricas,huella,guardar_json

tabla,x,y,reservas,grupos=cargar_estudio()
p=pd.read_csv(SALIDA/"predicciones.csv")
m=pd.read_csv(SALIDA/"metricas.csv").set_index(["protocolo","procedimiento"])
for (protocolo,procedimiento),g in p.groupby(["protocolo","procedimiento"]):
    assert set(g.caso)==set(x.index) and not g.caso.duplicated().any()
    np.testing.assert_allclose(g.observado_N,y.loc[g.caso])
    for clave,valor in metricas(g.observado_N,g.predicho_N).items():
        np.testing.assert_allclose(m.loc[(protocolo,procedimiento),clave],valor,atol=1e-10)
    for numero,(_,test) in enumerate(reservas[protocolo],1):
        assert set(g.loc[g.pliegue.eq(numero),"caso"])==set(x.index[test])

ensayos=pd.read_csv(SALIDA/"ensayos.csv")
busquedas=pd.read_csv(SALIDA/"busquedas.csv")
for _,b in busquedas.iterrows():
    e=ensayos[(ensayos.procedimiento==b.procedimiento)&(ensayos.protocolo==b.protocolo)&(ensayos.pliegue==b.pliegue)]
    assert len(e)==50 and e.ensayo.nunique()==50 and e.estado.eq("COMPLETE").all()
    assert e.semilla_busqueda.eq(73129).all()
    np.testing.assert_allclose(b.MAE_interno_N,min(b.MAE_control_interno_N,e.MAE_interno_N.min()),atol=1e-10)
    if b.ensayo_elegido==0:
        assert json.loads(b.parametros)=={}
    else:
        seleccionado=e[e.ensayo.eq(b.ensayo_elegido)].iloc[0]
        assert json.loads(seleccionado.parametros)==json.loads(b.parametros)

auditoria=json.loads((SALIDA/"auditoria_particiones.json").read_text(encoding="utf8"))
for r in auditoria:
    a,b,e=map(set,[r["train"],r["validacion"],r["entrenamiento_externo"]])
    assert not a&b and a|b==e and e<=set(x.index)
    g=pd.Series(grupos[r["protocolo"]].to_numpy(),index=x.index)
    assert not set(g.loc[list(a)])&set(g.loc[list(b)])
    permitidos=[set(x.index[train]) for train,_ in reservas[r["protocolo"]]]+[set(x.index)]
    assert e in permitidos

for nombre in ["baseline","tuneado"]:
    antiguo=pd.read_csv(RAIZ/f"reports/parcial_arboles/predicciones_{nombre}.csv")
    nuevo=pd.read_csv(SALIDA/f"reproduccion/predicciones_{nombre}.csv")
    claves=["protocolo","fold","caso","modelo","representacion"]
    pd.testing.assert_frame_equal(antiguo.set_index(claves).sort_index(),nuevo.set_index(claves).sort_index(),rtol=1e-9,atol=1e-8)

shap_auditoria=json.loads((SALIDA/"auditoria_shap.json").read_text(encoding="utf8"))
for r in shap_auditoria:
    assert not set(r["fondo_train"])&set(r["receptores"])
    a,b=reservas[r["protocolo"]][r["pliegue"]-1]
    assert set(r["fondo_train"])==set(x.index[a]) and set(r["receptores"])==set(x.index[b])
    assert r["error_aditividad_max_N"]<0.003

cuaderno=nbformat.read(RAIZ/"notebooks/11_Avance_Tesis_Mejora_Modelo.ipynb",4)
nbformat.validate(cuaderno)
errores=[o for c in cuaderno.cells for o in c.get("outputs",[]) if o.output_type=="error"]
assert not errores
assert all(c.execution_count is not None for c in cuaderno.cells if c.cell_type=="code")
figuras=sum("image/png" in o.get("data",{}) for c in cuaderno.cells for o in c.get("outputs",[]))
assert figuras>=12
texto="\n".join(c.source for c in cuaderno.cells)
assert "TPESampler(seed=semilla_busqueda)" in texto and "estudio.optimize" in texto
assert "semillas_sensibilidad" in texto
for c in cuaderno.cells:
    if c.id.startswith("interpretacion-"):
        assert any("text/markdown" in o.get("data",{}) for o in c.get("outputs",[]))
base="fb81ff8c3c538b5f93a907ccfed45ac580051dc6"
previos=set(subprocess.check_output(["git","ls-tree","-r","--name-only",base],cwd=RAIZ).decode().splitlines())
cambiados=set(subprocess.check_output(["git","diff",base,"--name-only"],cwd=RAIZ).decode().splitlines())
assert not previos&cambiados, "Se modificó un antecedente"
notebooks=[r for r in (RAIZ/"notebooks").glob("*.ipynb") if r.relative_to(RAIZ).as_posix() not in previos]
assert [r.name for r in notebooks]==["11_Avance_Tesis_Mejora_Modelo.ipynb"]
archivos=[RAIZ/"config/avance_tesis.json",RAIZ/"src/avance_tesis.py",RAIZ/"src/avance_diagnosticos.py",
          RAIZ/"src/avance_presentacion.py",RAIZ/"data/processed/preliminary/model_table.csv",SALIDA/"predicciones.csv"]
guardar_json(SALIDA/"verificacion.json",{"estado":"verificado","antecedentes_intactos":True,
    "notebook_unico_del_avance":True,"presupuesto_completo":True,"particiones_sin_solapamiento":True,
    "metricas_recalculadas":True,"shap_aditivo":True,"figuras":figuras,
    "versiones":{p:importlib.metadata.version(p) for p in ["numpy","pandas","scikit-learn","xgboost","optuna","shap","nbclient"]},
    "huellas":{r.relative_to(RAIZ).as_posix():huella(r) for r in archivos}})
print("Verificación completa: métricas, búsquedas, particiones, explicaciones y antecedentes.")
