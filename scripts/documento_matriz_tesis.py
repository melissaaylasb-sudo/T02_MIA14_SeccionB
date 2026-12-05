"""Genera la matriz de tesis con objetivos de resultado, sin anticipar algoritmos."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ/'docs/semana12/Matriz_consistencia_tesis.docx'
MATRIZ = [['General. ¿Puede reducirse en al menos 1 N el MAE al estimar la carga de inicio de fractura, frente a '
  'ambas referencias y reservando configuraciones geométricas?',
  'OG. Reducir en al menos 1 N el MAE de estimación de la carga de inicio de fractura mediante '
  'geometría previa al ensayo, frente a ambas referencias bajo reserva de configuraciones.',
  'HG. El método propuesto obtiene un MAE al menos 1 N menor que la mediana del entrenamiento y la '
  'media por nivel de celdas, al reservar configuraciones.',
  'VI: método de estimación (propuesto / referencias).\nVD: error predictivo.',
  'MAE [N]; Δ = MAE propuesto − MAE referencia. Umbral: Δ ≤ −1 N frente a cada referencia. Reducción '
  'relativa [%]; MSE, RMSE y R².'],
 ['Específico 1. ¿Se mantiene una reducción del MAE de al menos 1 N frente a ambas referencias al '
  'reservar configuraciones y familias de celdas?',
  'OE1. Mantener una reducción del MAE de al menos 1 N frente a ambas referencias, con el mismo método, '
  'al reservar configuraciones y familias de celdas.',
  'H1. El mismo método obtiene un MAE al menos 1 N menor que ambas referencias en cada protocolo; '
  'cumple las cuatro comparaciones.',
  'VI: método de estimación.\nVD: error predictivo en cada protocolo.',
  'ΔMAE ≤ −1 N frente a cada referencia y en ambos protocolos. Reducción relativa [%]; errores por '
  'familia; MSE, RMSE y R².'],
 ['Específico 2. ¿Puede conservarse el desempeño predictivo utilizando cuatro variables geométricas '
  'seleccionadas dentro del entrenamiento?',
  'OE2. Conservar el desempeño predictivo con cuatro variables geométricas seleccionadas internamente, '
  'sin incrementar el MAE respecto del conjunto completo bajo ambos protocolos.',
  'H2. Con cuatro variables seleccionadas dentro del entrenamiento, el incremento del MAE respecto del '
  'conjunto completo es ≤ 0 N, en ambos protocolos y con el mismo método.',
  'VI: conjunto geométrico (completo / cuatro seleccionadas).\nVD: error predictivo.',
  'MAE reducido − MAE completo [N]; MSE, RMSE, R² y frecuencia de selección de variables. Condición: '
  'diferencia ≤ 0 en ambos protocolos, con el mismo método.'],
 ['Específico 3. ¿Qué aporte predictivo adicional ofrece el bloque de arquitectura y volúmenes respecto '
  'de las demás variables, para priorizar su medición y estudio físico?',
  'OE3. Priorizar la medición y el estudio físico de las características de arquitectura y volúmenes, '
  'como bloque, según su aporte predictivo adicional a la estimación de la carga de inicio de fractura.',
  'H3. El bloque aporta información adicional: su permutación conjunta y su retirada con reajuste '
  'aumentan el MAE en al menos 1 N cada una, al reservar configuraciones.',
  'VI: condición del bloque (intacto / permutado / retirado).\nVD: error predictivo.',
  'ΔMAE por permutación y por ablación [N]. Prioridad del bloque si ambas diferencias ≥ 1 N. Dispersión '
  'de la permutación; sin atribución causal ni jerarquía individual.']]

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
d.styles['Title'].font.size=Pt(12)
d.styles['Title'].font.italic=True
d.styles['Title'].paragraph_format.space_after=Pt(12)
for borde in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):borde.set(qn('w:val'),'nil')
d.add_paragraph('Matriz de consistencia de la tesis','Title')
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
  bordes=OxmlElement('w:tcBorders');margen=OxmlElement('w:tcMar')
  for lado in ['top','left','bottom','right']:
   visible=(i==0 and lado in ('top','bottom')) or (i==len(t.rows)-1 and lado=='bottom')
   b=OxmlElement('w:'+lado);b.set(qn('w:val'),'single' if visible else 'nil');b.set(qn('w:sz'),'6');b.set(qn('w:color'),'000000');bordes.append(b)
   m=OxmlElement('w:'+lado);m.set(qn('w:w'),'80');m.set(qn('w:type'),'dxa');margen.append(m)
  pr.append(bordes);pr.append(margen)
  for p in c.paragraphs:
   p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1
   p.paragraph_format.keep_with_next=(i==0)
   p.alignment=WD_ALIGN_PARAGRAPH.CENTER if i==0 else WD_ALIGN_PARAGRAPH.LEFT
   for run in p.runs:run.font.name='Times New Roman';run.font.size=Pt(11);run.bold=(i==0)
SALIDA.parent.mkdir(parents=True,exist_ok=True)
d.save(SALIDA)
print(SALIDA)
