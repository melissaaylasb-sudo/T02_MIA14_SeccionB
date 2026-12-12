"""Ejecuta de principio a fin el único notebook de semana 13."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

raiz = Path(__file__).resolve().parents[1]
ruta = raiz.parent/'13_Contribucion_Geometrica_Errores.ipynb'
n = nbformat.read(ruta, as_version=4)
os.environ['MPLBACKEND'] = 'Agg'

def informar(cell, cell_index, **kwargs):
    if cell.cell_type == 'code': print(f'Ejecutando celda {cell_index+1}', flush=True)

cliente = NotebookClient(n, timeout=1800, resources={'metadata': {'path': str(raiz)}},
                         on_cell_start=informar)
try:
    cliente.execute()
finally:
    with ruta.open('w', encoding='utf-8', newline='\n') as archivo:
        nbformat.write(n, archivo)
assert all(c.get('execution_count') is not None for c in n.cells if c.cell_type == 'code')
assert not any(o.output_type == 'error' for c in n.cells if c.cell_type == 'code' for o in c.outputs)
print('Notebook ejecutado integralmente sin errores', flush=True)
