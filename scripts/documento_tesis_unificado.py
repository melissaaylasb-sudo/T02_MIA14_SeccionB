"""Reúne la matriz y la operacionalización en un único Word editable."""
from pathlib import Path
from copy import deepcopy
import runpy
from docx import Document
from docx.oxml.ns import qn

RAIZ=Path(__file__).resolve().parents[1]
for nombre in ['documento_matriz_tesis.py','documento_operacionalizacion_tesis.py']:
    runpy.run_path(str(RAIZ/'scripts'/nombre),run_name='__main__')
carpeta=RAIZ/'docs/semana12'
matriz=Document(carpeta/'Matriz_consistencia_tesis.docx')
operacionalizacion=Document(carpeta/'Operacionalizacion_variables_tesis.docx')
assert len(matriz.tables)==1 and len(operacionalizacion.tables)==3
assert len(operacionalizacion.tables[-1].columns)==4
matriz.styles['Title'].paragraph_format.keep_with_next=True
operacionalizacion.paragraphs[0].paragraph_format.page_break_before=True
for elemento in operacionalizacion.element.body:
    if elemento.tag==qn('w:sectPr'):
        continue
    assert not elemento.xpath('.//w:drawing | .//w:hyperlink | .//w:sectPr')
    matriz.element.body.insert(len(matriz.element.body)-1,deepcopy(elemento))
matriz.core_properties.title='Matriz de consistencia y operacionalización de variables de la tesis'
salida=carpeta/'Matriz_y_operacionalizacion_tesis.docx'
matriz.save(salida)
print(salida)
