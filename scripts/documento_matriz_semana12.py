"""Genera únicamente la matriz de consistencia de semana 12."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ/'docs/semana12/Matriz_consistencia_semana12.docx'
MATRIZ = [('General. ¿Mejora PG/MLP + TPE el MAE frente a XGB al reservar configuraciones?', 'OG. Determinar la diferencia de MAE entre PG/MLP + TPE y XGB al predecir la carga de primera falla mediante geometría previa al ensayo, bajo reserva de configuraciones.', 'HG. PG/MLP + TPE obtiene menor MAE que XGB bajo reserva de configuraciones.', 'VI: procedimiento predictivo.\nVD: error absoluto de predicción.\nIndicador: ΔMAE = MAE(PG/MLP + TPE) − MAE(XGB).'), ('Específico 1. ¿Algún candidato inicial mejora a XGB con la misma geometría original?', 'OE1. Comparar el MAE de los candidatos genéticos y neuronales iniciales con XGB, utilizando geometría original bajo reserva de configuraciones.', 'HE1. Al menos un candidato inicial obtiene menor MAE que XGB con geometría original bajo reserva de configuraciones.', 'VI: modelo inicial.\nVD: error absoluto.\nIndicador: ΔMAE por candidato frente a XGB; informar todos los contrastes.'), ('Específico 2. ¿Qué cambio produce la representación compacta frente a la original?', 'OE2. Estimar el cambio de MAE al sustituir la geometría original por la representación compacta en cada candidato inicial, bajo reserva de configuraciones.', 'HE2. La representación compacta reduce el MAE respecto de la original en al menos un candidato inicial bajo reserva de configuraciones.', 'VI: representación geométrica.\nVD: error absoluto.\nIndicador: ΔMAE(compacta − original), por candidato; modelo fijo dentro de cada par.'), ('Específico 3. ¿Qué aporta TPE a la selección interna con parámetros iniciales?', 'OE3. Estimar el cambio de MAE al aplicar TPE a la pareja seleccionada internamente, respecto de conservar sus parámetros iniciales, bajo reserva de configuraciones.', 'HE3. La selección seguida de TPE obtiene menor MAE que la selección con parámetros iniciales bajo reserva de configuraciones.', 'VI: régimen de ajuste.\nVD: error absoluto.\nIndicador: ΔMAE(TPE − selección fija). Mantener la pareja seleccionada en cada reserva.'), ('Específico 4. ¿Mejora el procedimiento cuando el nivel Y evaluado no estuvo en entrenamiento?', 'OE4. Comparar el MAE de PG/MLP + TPE con XGB al reservar un nivel Y completo, para delimitar el alcance de la transferencia entre arquitecturas.', 'HE4. PG/MLP + TPE obtiene menor MAE que XGB al reservar un nivel Y completo.', 'VI: procedimiento predictivo.\nVD: error absoluto.\nIndicador: ΔMAE frente a XGB en nivel Y ausente; contraste secundario.')]

d = Document()
d.core_properties.title = 'Matriz de consistencia'
d.core_properties.author = 'Melissa Dessire Aylas Barranca'
s=d.sections[0];s.orientation=WD_ORIENT.LANDSCAPE
s.page_width=Inches(11);s.page_height=Inches(8.5)
s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1)
for nombre in ['Normal','Title']:
 estilo=d.styles[nombre];estilo.font.name='Times New Roman';estilo.font.size=Pt(11)
 estilo.font.color.rgb=RGBColor(0,0,0)
 estilo.paragraph_format.space_after=Pt(5);estilo.paragraph_format.line_spacing=1
 rf=estilo.element.get_or_add_rPr().find(qn('w:rFonts'))
 for a in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
  rf.attrib.pop(qn('w:'+a),None)
d.styles['Title'].font.size=Pt(16)
for borde in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):borde.set(qn('w:val'),'nil')
d.add_paragraph('Matriz de consistencia','Title')
d.add_paragraph('Predicción de la carga de primera falla en estructuras pantográficas')
d.add_paragraph('PG/MLP + TPE: selección interna de programación genética o redes neuronales y representación, seguida de Optuna TPE. XGB: XGBoost inicial. MAE: error absoluto medio [N]. VI: variable independiente; VD: variable dependiente.')
ancho=[1.8,2.3,1.95,1.25,1.7]
t=d.add_table(rows=1,cols=5);t.autofit=False
for col,w in zip(t.columns,ancho):col.width=Inches(w)
for c,x in zip(t.rows[0].cells,['Formulación del problema','Objetivos','Hipótesis','Variables','Indicadores']):c.text=x
for fila in MATRIZ:
 problema,objetivo,hipotesis,variables_indicador=fila
 variables,indicador=variables_indicador.split('\nIndicador: ',1)
 problema=problema.replace('General.','Problema general.',1).replace('Específico ','Problema específico ',1)
 indicador='MAE [N]. '+indicador
 for c,x in zip(t.add_row().cells,[problema,objetivo,hipotesis,variables,indicador]):c.text=x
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
p=d.add_paragraph('Nota. Revisión exploratoria del 4 de diciembre de 2026, formulada con resultados ya conocidos; no constituye un prerregistro. ΔMAE negativo indica menor error observado, no significancia estadística.')
p.paragraph_format.space_before=Pt(5)
for run in p.runs:run.font.size=Pt(10)
SALIDA.parent.mkdir(parents=True,exist_ok=True)
d.save(SALIDA)
print(SALIDA)
