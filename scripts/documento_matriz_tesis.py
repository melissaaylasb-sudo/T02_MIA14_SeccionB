"""Genera la matriz de consistencia de la tesis, conservando sus cuatro contrastes."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ/'docs/semana12/Matriz_consistencia_tesis.docx'
MATRIZ = [['General. ¿Puede estimarse la carga de primera falla con menor error que las referencias al reservar configuraciones geométricas?', 'OG. Evaluar si la estimación de la carga de primera falla mediante geometría previa al ensayo alcanza menor MAE que ambas referencias al reservar configuraciones.', 'HG. Al menos un modelo completo obtiene menor MAE que la mediana y la media por nivel de celdas al reservar configuraciones.', 'VI: método de estimación (modelos / referencias).\nVD: error predictivo.', 'MAE de modelo y referencias [N]; diferencia y reducción relativa del MAE [%]; MSE [N²], RMSE [N] y R².'], ['Específico 1. ¿Mantiene un mismo modelo su ventaja frente a ambas referencias al reservar configuraciones y familias de celdas?', 'OE1. Evaluar si un mismo modelo completo conserva su ventaja frente a ambas referencias en ambos protocolos, para delimitar el alcance de su capacidad predictiva.', 'H1. Un mismo modelo completo obtiene menor MAE que ambas referencias en ambos protocolos; cumple las cuatro comparaciones.', 'VI: método de estimación.\nVD: error predictivo en cada protocolo.', 'MAE y reducción relativa frente a cada referencia, por protocolo; errores por familia; MSE, RMSE y R². Cumplimiento conjunto para el mismo modelo.'], ['Específico 2. ¿Puede un mismo modelo conservar su MAE con cuatro variables seleccionadas dentro del entrenamiento?', 'OE2. Evaluar si la selección interna de cuatro variables mantiene o reduce el MAE del conjunto completo, en al menos un mismo modelo bajo ambos protocolos.', 'H2. En al menos un mismo modelo, el MAE con cuatro variables seleccionadas internamente es menor o igual que con todas, tanto por configuración como por familia.', 'VI: conjunto geométrico (completo / cuatro seleccionadas).\nVD: error predictivo.', 'MAE reducido − MAE completo [N] por modelo y protocolo; MSE, RMSE, R² y frecuencia de selección de variables. Condición: diferencia ≤ 0 en ambos protocolos.'], ['Específico 3. ¿Depende la predicción del bloque conjunto de arquitectura y volúmenes en la mayoría de los modelos completos?', 'OE3. Evaluar la dependencia predictiva del bloque de arquitectura y volúmenes en la mayoría de modelos mediante permutación y ablación, bajo reserva de configuraciones.', 'H3. Al menos cuatro de seis modelos presentan simultáneamente ΔMAE por permutación > 0 y ΔMAE por ablación > 0 al reservar configuraciones.', 'VI: condición del bloque (intacto / permutado / retirado).\nVD: error predictivo.', 'MAE permutado − MAE original [N] y dispersión; MAE sin bloque − MAE completo [N] tras reajustar; número de modelos que cumplen ambas condiciones.']]

d = Document()
d.core_properties.title = 'Matriz de consistencia de la tesis'
d.core_properties.author = 'Melissa Dessire Aylas Barranca'
s=d.sections[0];s.orientation=WD_ORIENT.LANDSCAPE
s.page_width=Inches(11);s.page_height=Inches(8.5)
s.top_margin=s.bottom_margin=Inches(.8)
s.left_margin=s.right_margin=Inches(.65)
for nombre in ['Normal','Title']:
 estilo=d.styles[nombre];estilo.font.name='Times New Roman';estilo.font.size=Pt(11)
 estilo.font.color.rgb=RGBColor(0,0,0)
 estilo.paragraph_format.space_after=Pt(5);estilo.paragraph_format.line_spacing=1
 rf=estilo.element.get_or_add_rPr().find(qn('w:rFonts'))
 for a in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
  rf.attrib.pop(qn('w:'+a),None)
d.styles['Title'].font.size=Pt(16)
for borde in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):borde.set(qn('w:val'),'nil')
d.add_paragraph('Matriz de consistencia de la tesis','Title')
d.add_paragraph('Estimación e interpretación de la carga de primera falla en estructuras pantográficas')
d.add_paragraph('Entradas del modelo: geometría previa al ensayo. Objetivo supervisado: carga de primera falla [N]. Las VI y VD de la matriz identifican el factor comparado y su respuesta de evaluación, respectivamente.')
ancho=[1.9,2.3,2.0,1.5,2.0]
t=d.add_table(rows=1,cols=5);t.autofit=False
for col,w in zip(t.columns,ancho):col.width=Inches(w)
for c,x in zip(t.rows[0].cells,['Formulación del problema','Objetivos','Hipótesis','Variables','Indicadores']):c.text=x
for fila in MATRIZ:
 for c,x in zip(t.add_row().cells,fila):c.text=x
for i,fila in enumerate(t.rows):
 pr=fila._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
 if i==0:pr.append(OxmlElement('w:tblHeader'))
 for c,w in zip(fila.cells,ancho):
  c.width=Inches(w);pr=c._tc.get_or_add_tcPr()
  sombra=OxmlElement('w:shd');sombra.set(qn('w:fill'),'E4EAF0' if i==0 else ('F7F9FA' if i%2 else 'FFFFFF'));pr.append(sombra)
  bordes=OxmlElement('w:tcBorders');margen=OxmlElement('w:tcMar')
  for lado in ['top','left','bottom','right']:
   b=OxmlElement('w:'+lado);b.set(qn('w:val'),'single');b.set(qn('w:sz'),'4');b.set(qn('w:color'),'D9D9D9');bordes.append(b)
   m=OxmlElement('w:'+lado);m.set(qn('w:w'),'65');m.set(qn('w:type'),'dxa');margen.append(m)
  pr.append(bordes);pr.append(margen)
  for p in c.paragraphs:
   p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1
   p.paragraph_format.keep_with_next=(i==0)
   for run in p.runs:run.font.name='Times New Roman';run.font.size=Pt(10.5);run.bold=(i==0)
notas = [
'Referencias: mediana del entrenamiento y media por nivel de celdas; si el nivel está ausente, esta última utiliza la media global del entrenamiento.',
'Bloque: celdas Y, longitud total de fibras, número de pivotes y volúmenes de fibras, pivotes y probeta. H3 conserva el panel de seis modelos fijado en el protocolo de tesis.',
'Revisión exploratoria del 4 de diciembre de 2026. Los criterios describen cambios de error; no prueban significancia, equivalencia poblacional ni causalidad. Los avances posteriores no resuelven por sí solos las hipótesis de tesis.'
]
for texto in notas:
 p=d.add_paragraph(texto);p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(2)
 for run in p.runs:run.font.size=Pt(9.5)
SALIDA.parent.mkdir(parents=True,exist_ok=True)
d.save(SALIDA)
print(SALIDA)
