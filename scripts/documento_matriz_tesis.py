"""Genera la matriz de tesis con objetivos de resultado, sin anticipar algoritmos."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ/'docs/semana12/Matriz_consistencia_tesis.docx'
MATRIZ = [['General. ¿Puede reducirse el error de estimación de la carga de inicio de fractura de estructuras pantográficas respecto de las referencias, al reservar configuraciones geométricas?', 'OG. Reducir el error de estimación de la carga de inicio de fractura de estructuras pantográficas mediante un método predictivo basado en geometría previa al ensayo, respecto de ambas referencias bajo reserva de configuraciones.', 'HG. El método predictivo propuesto obtiene menor MAE que la mediana y la media por nivel de celdas al reservar configuraciones geométricas.', 'VI: método de estimación (propuesto / referencias).\nVD: error predictivo.', 'MAE del método y referencias [N]; diferencia y reducción relativa del MAE [%]; MSE [N²], RMSE [N] y R².'], ['Específico 1. ¿Se conserva la ventaja predictiva del mismo método frente a ambas referencias al reservar configuraciones y familias de celdas?', 'OE1. Mantener un MAE inferior al de ambas referencias con el mismo método predictivo al reservar configuraciones geométricas y familias de celdas.', 'H1. El mismo método predictivo propuesto obtiene menor MAE que ambas referencias en ambos protocolos; cumple las cuatro comparaciones.', 'VI: método de estimación.\nVD: error predictivo en cada protocolo.', 'MAE y reducción relativa frente a cada referencia, por protocolo; errores por familia; MSE, RMSE y R². Cumplimiento conjunto para el mismo método.'], ['Específico 2. ¿Puede conservarse el desempeño predictivo utilizando cuatro variables geométricas seleccionadas dentro del entrenamiento?', 'OE2. Conservar el desempeño predictivo con cuatro variables geométricas seleccionadas internamente, sin incrementar el MAE respecto del conjunto completo bajo ambos protocolos.', 'H2. El método propuesto con cuatro variables seleccionadas internamente obtiene un MAE menor o igual que con el conjunto completo, tanto por configuración como por familia.', 'VI: conjunto geométrico (completo / cuatro seleccionadas).\nVD: error predictivo.', 'MAE reducido − MAE completo [N]; MSE, RMSE, R² y frecuencia de selección de variables. Condición: diferencia ≤ 0 en ambos protocolos, con el mismo método.'], ['Específico 3. ¿Contribuye el bloque de arquitectura y volúmenes a reducir el error de estimación de la carga de inicio de fractura?', 'OE3. Establecer la contribución predictiva del bloque de arquitectura y volúmenes a la estimación de la carga de inicio de fractura, bajo reserva de configuraciones.', 'H3. La permutación y la retirada del bloque de arquitectura y volúmenes incrementan el MAE del método propuesto al reservar configuraciones.', 'VI: condición del bloque (intacto / permutado / retirado).\nVD: error predictivo.', 'MAE permutado − MAE original [N] y dispersión; MAE sin bloque − MAE completo [N] tras reajustar. Condición conjunta: ambas diferencias > 0.']]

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
d.add_paragraph('Estimación e interpretación de la carga de inicio de fractura en estructuras pantográficas')
d.add_paragraph('Carga de inicio de fractura: fuerza del primer evento de rotura registrado [N]. Entradas: geometría previa al ensayo. VI: factor comparado; VD: respuesta de evaluación. El alcance permanece en la campaña estudiada.')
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
'Referencias: mediana del entrenamiento y media por nivel de celdas; para un nivel ausente, esta última utiliza la media global del entrenamiento. MAE es el indicador principal.',
'Bloque: celdas Y, longitud total de fibras, número de pivotes y volúmenes de fibras, pivotes y probeta. El algoritmo y su ajuste se definirán en el desarrollo metodológico; no se anticipan en los objetivos.',
'Reformulación del 4 de diciembre de 2026: expresa resultados buscados, no logros demostrados. Sustituye el criterio de mayoría entre modelos por el contraste del método propuesto; no constituye una validación retrospectiva ni una prueba causal.'
]
for texto in notas:
 p=d.add_paragraph(texto);p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(2)
 for run in p.runs:run.font.size=Pt(9.5)
SALIDA.parent.mkdir(parents=True,exist_ok=True)
d.save(SALIDA)
print(SALIDA)
