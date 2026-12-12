"""Verifica el artefacto ejecutado y contrasta sus métricas sin repetir entrenamientos."""
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import json
import platform
import re
import subprocess
import sys
import nbformat
import numpy as np
import pandas as pd
raiz = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(raiz))
from src.semana13_datos import metricas
r = raiz/'reports/semana13'
entrega = raiz.parent
pred = pd.read_csv(r/'predicciones.csv')
resumen = pd.read_csv(r/'metricas.csv').set_index(['protocolo','variante'])
for clave, g in pred.query('semilla == 42').groupby(['protocolo','variante']):
    for campo, valor in metricas(g.observado_N,g.predicho_N).items():
        np.testing.assert_allclose(valor,resumen.loc[clave,campo],rtol=1e-10,atol=1e-10)
auditoria = json.loads((r/'auditoria.json').read_text(encoding='utf-8'))
assert all(not set(a['entrenamiento']) & set(a['reserva']) for a in auditoria)
archivo = entrega/'13_Contribucion_Geometrica_Errores.ipynb'
n = nbformat.read(archivo, as_version=4)
nbformat.validate(n)
codigos = [c for c in n.cells if c.cell_type=='code']
assert [c.execution_count for c in codigos] == list(range(1,len(codigos)+1))
assert not any(o.output_type=='error' for c in codigos for o in c.outputs)
assert sum('image/png' in o.get('data',{}) for c in codigos for o in c.outputs)==7
inicio = next(i for i,c in enumerate(n.cells) if c.cell_type=='markdown' and c.source.startswith('### 2.2'))
fin = next(i for i,c in enumerate(n.cells) if c.cell_type=='markdown' and c.source.startswith('## 3.'))
ablacion_visible = '\n'.join(c.source for c in n.cells[inicio:fin] if c.cell_type=='code')
assert all(t in ablacion_visible for t in ['variables_retiradas', 'columnas_por_variante',
    'SeleccionarColumnas(columnas)', 'XGBRegressor(**parametros_modelo, random_state=semilla)',
    'modelo.fit(', 'modelo.predict(', 'estudio.registrar_ajuste('])
assert 'estudio.entrenar(' not in ablacion_visible
inicio_c = next(i for i,c in enumerate(n.cells) if c.cell_type=='markdown' and c.source.startswith('### 7.2'))
conclusiones = '\n'.join(o.get('data',{}).get('text/markdown','')
    for o in n.cells[inicio_c+1].get('outputs',[]))
assert len(re.findall(r'^\d+\. \*\*', conclusiones, re.M)) >= 5
assert len(list(entrega.glob('*.ipynb')))==1
assert {p.name for p in entrega.iterdir() if not p.name.startswith('.')} == {
    '13_Contribucion_Geometrica_Errores.ipynb','README.md',
    'Matriz_y_operacionalizacion_tesis.docx','EXPERIMENTOS.md','soporte'}
assert len((entrega/'README.md').read_text(encoding='utf-8').splitlines()) <= 10
base = '92308c431f2915eef829a72a26685909eb9bc0f9'
repo = entrega.parent
# Comparaciones históricas cuando el clon conserva el commit anterior.
base_disponible = subprocess.run(['git','cat-file','-e',base+'^{commit}'],cwd=repo,
                                capture_output=True).returncode == 0
if base_disponible:
    from io import BytesIO
    anterior = subprocess.check_output(['git','show',base+':entrega_semana13/Matriz_y_operacionalizacion_tesis.docx'],cwd=repo)
    assert (entrega/'Matriz_y_operacionalizacion_tesis.docx').read_bytes() == anterior
    for ruta in sorted(r.glob('*.csv')):
        antes = pd.read_csv(BytesIO(subprocess.check_output(['git','show',base+':reports/semana13/'+ruta.name],cwd=repo)))
        ahora = pd.read_csv(ruta)
        if ruta.name == 'ajustes.csv':
            antes, ahora = antes.drop(columns='tiempo_s'), ahora.drop(columns='tiempo_s')
        pd.testing.assert_frame_equal(antes,ahora,check_exact=False,rtol=1e-12,atol=1e-12)

# Validar enlaces relativos a los artefactos, sin depender del renderizador de GitHub.
for origen, texto in [(entrega/'README.md',(entrega/'README.md').read_text(encoding='utf-8')),
                      (entrega/'EXPERIMENTOS.md',(entrega/'EXPERIMENTOS.md').read_text(encoding='utf-8')),
                      (archivo,'\n'.join(c.source for c in n.cells if c.cell_type=='markdown'))]:
    for destino in re.findall(r'\]\(([^)]+)\)',texto):
        if not destino.startswith(('https:', 'http:', '#')):
            assert (origen.parent/destino.split('#',1)[0]).exists(),destino

entradas = ['data/processed/preliminary/model_table.csv','reports/feature_engineering/particiones.json',
            'config/semana13.json','src/semana13_estudio.py','src/semana13_vista.py','src/semana13_datos.py']
registro = {'fecha_sprint':'2026-12-11','base':base,'notebook_ejecutado_integralmente':True,
    'metricas_recalculadas_desde_predicciones':True,'enlaces_relativos_validos':True,
    'antecedentes_conservados_en_historial':True,
    'resultados_cotejados_con_revision_previa':base_disponible,'python':platform.python_version(),
    'paquetes':{k:version(k) for k in ['numpy','pandas','scikit-learn','xgboost','matplotlib','nbformat','nbclient']},
    'huellas':{p:sha256((raiz/p).read_bytes()).hexdigest() for p in entradas}}
(r/'verificacion_entrega.json').write_text(json.dumps(registro,ensure_ascii=False,indent=2),encoding='utf-8')
print('Verificado: notebook ejecutado, métricas, documentación, enlaces y conservación de resultados.')
