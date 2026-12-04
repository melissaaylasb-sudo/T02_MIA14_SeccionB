"""Añade y ejecuta las vistas a partir de una ejecución completa ya guardada.

No modifica resultados científicos ni repite búsquedas. Permite reconstruir solo
presentación y diagnósticos; la ejecución integral sigue disponible en ejecutar_semana12.py.
"""
from pathlib import Path
from copy import deepcopy
import json
import sys
import nbformat
from nbclient import NotebookClient

RAIZ=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RAIZ/'scripts'))
from presentar_semana12 import enriquecer

ruta=RAIZ/'notebooks/12_Programacion_Genetica_Redes_Neuronales.ipynb'
original=nbformat.read(ruta,4)
assert all(c.execution_count is not None for c in original.cells if c.cell_type=='code'), 'La ejecución principal no ha terminado'
enriquecido=enriquecer(deepcopy(original))
ids_originales={c.id for c in original.cells}
vistas=[deepcopy(c) for c in enriquecido.cells if c.cell_type=='code' and c.id not in ids_originales]
assert vistas,'Las vistas ya están incluidas; use la ejecución integral o un cuaderno base nuevo.'
inicial=nbformat.v4.new_code_cell('''
from pathlib import Path
import sys,json,joblib,pandas as pd,numpy as np
from threadpoolctl import threadpool_limits
raiz=Path.cwd();sys.path.insert(0,str(raiz))
from src.semana12_estudio import SALIDA
from src.avance_tesis import resumir
limite_hilos=threadpool_limits(1)
configuracion=json.loads((raiz/'config/semana12.json').read_text(encoding='utf8'))
motor=joblib.load(SALIDA/'estudio_local.joblib')
predicciones=pd.DataFrame(motor.predicciones)
metricas=resumir(predicciones)
metricas_baseline=metricas[metricas.procedimiento.str.contains('__')|metricas.procedimiento.isin(['Media_por_nivel','XGB_A_inicial'])].copy()
decisiones=pd.read_csv(SALIDA/'decisiones.csv')
receta_final=json.loads((SALIDA/'receta_final.json').read_text(encoding='utf8'))
baselines_finales=json.loads((SALIDA/'baselines_finales.json').read_text(encoding='utf8'))
nombre_final=receta_final['modelo'];variante_final=receta_final['variante']
''',id='cargar-resultados')
temporal=nbformat.v4.new_notebook(cells=[inicial]+vistas)
temporal.metadata.kernelspec=original.metadata.kernelspec
def avisar(cell,cell_index,**kwargs):print('Calculando vista:',cell.id,flush=True)
cliente=NotebookClient(temporal,timeout=1800,resources={'metadata':{'path':str(RAIZ)}},on_cell_start=avisar)
try:cliente.execute()
finally:
    # Resumen de ejecución, sin duplicar el notebook ni sus imágenes.
    evidencia=RAIZ/'reports/semana12/ejecucion_vistas.json'
    registro=[{'celda':c.id,'ejecutada':c.execution_count is not None,
               'figuras':sum('image/png' in o.get('data',{}) for o in c.get('outputs',[])),
               'errores':[{'nombre':o.ename,'mensaje':o.evalue} for o in c.get('outputs',[]) if o.output_type=='error']}
              for c in temporal.cells]
    evidencia.write_text(json.dumps(registro,ensure_ascii=False,indent=2),encoding='utf8')
por_id={c.id:c for c in temporal.cells}
for c in enriquecido.cells:
    if c.id in por_id:
        c.outputs=por_id[c.id].outputs;c.execution_count=por_id[c.id].execution_count
nbformat.validate(enriquecido)
nbformat.write(enriquecido,ruta)
print('Notebook integrado con cálculos, tablas, figuras e interpretaciones.',flush=True)
