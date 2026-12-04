from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

raiz=Path(__file__).resolve().parents[1]
ruta=raiz/'notebooks/12_Programacion_Genetica_Redes_Neuronales.ipynb'
n=nbformat.read(ruta,4)
os.environ['MPLBACKEND']='Agg'
def anunciar(cell,cell_index,**kwargs):
    if cell.cell_type=='code':print('Ejecutando:',cell.id,flush=True)
cliente=NotebookClient(n,timeout=7200,resources={'metadata':{'path':str(raiz)}},on_cell_start=anunciar)
try:cliente.execute()
finally:nbformat.write(n,ruta)
print('Notebook ejecutado',flush=True)
