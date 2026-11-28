"""Ejecuta el notebook del avance desde un kernel limpio y guarda sus salidas."""
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

raiz=Path(__file__).resolve().parents[1]
archivo=raiz/"notebooks/11_Avance_Tesis_Mejora_Modelo.ipynb"
cuaderno=nbformat.read(archivo,4)
def inicio(cell, cell_index, **kwargs):
    if cell.cell_type=="code":
        print("Ejecutando: "+cell.id,flush=True)
cliente=NotebookClient(cuaderno,kernel_name="python3",timeout=3600,allow_errors=False,record_timing=False,on_cell_start=inicio)
cliente.km=cliente.create_kernel_manager()
cliente.km.kernel_spec.argv=[sys.executable,"-B","-m","ipykernel_launcher","-f","{connection_file}"]
try:
    cliente.execute(cwd=str(raiz),env={**os.environ,"MPLBACKEND":"Agg","PYTHONDONTWRITEBYTECODE":"1"})
finally:
    nbformat.write(cuaderno,archivo)
print("Notebook ejecutado",flush=True)
