"""Operacionalización alineada con la matriz de tesis, sin fijar algoritmos."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

RAIZ=Path(__file__).resolve().parents[1]
SALIDA=RAIZ/'docs/semana12/Operacionalizacion_variables_tesis.docx'
d=Document()
d.core_properties.title='Operacionalización de variables de la tesis'
d.core_properties.author='Melissa Dessire Aylas Barranca'
s=d.sections[0];s.orientation=WD_ORIENT.LANDSCAPE
s.page_width=Inches(11);s.page_height=Inches(8.5)
s.top_margin=s.bottom_margin=Inches(.8)
s.left_margin=s.right_margin=Inches(.65)
for nombre in ['Normal','Title']:
 e=d.styles[nombre];e.font.name='Times New Roman';e.font.size=Pt(11);e.font.color.rgb=RGBColor(0,0,0)
 e.paragraph_format.space_after=Pt(5);e.paragraph_format.line_spacing=1
 rf=e.element.get_or_add_rPr().find(qn('w:rFonts'))
 for a in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:rf.attrib.pop(qn('w:'+a),None)
d.styles['Title'].font.size=Pt(12);d.styles['Title'].font.italic=True
d.styles['Title'].paragraph_format.space_after=Pt(12)
d.styles['Title'].paragraph_format.keep_with_next=True
for b in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):b.set(qn('w:val'),'nil')

def tabla(titulo,encabezados,filas,anchos,nueva=False):
 p=d.add_paragraph(titulo,'Title');p.paragraph_format.page_break_before=nueva
 t=d.add_table(rows=1,cols=len(encabezados));t.autofit=False
 for c,w in zip(t.columns,anchos):c.width=Inches(w)
 for c,x in zip(t.rows[0].cells,encabezados):c.text=x
 for fila in filas:
  for c,x in zip(t.add_row().cells,fila):c.text=x
 for i,fila in enumerate(t.rows):
  pr=fila._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
  if i==0:pr.append(OxmlElement('w:tblHeader'))
  for c,w in zip(fila.cells,anchos):
   c.width=Inches(w);pr=c._tc.get_or_add_tcPr();bordes=OxmlElement('w:tcBorders');margen=OxmlElement('w:tcMar')
   for lado in ['top','left','bottom','right']:
    visible=(i==0 and lado in ['top','bottom']) or (i==len(t.rows)-1 and lado=='bottom')
    b=OxmlElement('w:'+lado);b.set(qn('w:val'),'single' if visible else 'nil');b.set(qn('w:sz'),'6');b.set(qn('w:color'),'000000');bordes.append(b)
    m=OxmlElement('w:'+lado);m.set(qn('w:w'),'80');m.set(qn('w:type'),'dxa');margen.append(m)
   pr.append(bordes);pr.append(margen)
   for p in c.paragraphs:
    p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1
    p.paragraph_format.keep_with_next=(i==0)
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER if i==0 else WD_ALIGN_PARAGRAPH.LEFT
    for r in p.runs:r.font.name='Times New Roman';r.font.size=Pt(11);r.bold=(i==0)

tabla('Operacionalización de variables de la tesis',
 ['Variable, función y escala','Definición conceptual','Definición operacional','Indicador y unidad','Fuente o instrumento'],[
 ('Método de estimación\nVI de HG y H1\nNominal',
  'Procedimiento utilizado para estimar la carga de inicio de fractura a partir de geometría previa al ensayo.',
  'Comparar el método propuesto con la mediana del entrenamiento y la media por nivel de celdas. Para un nivel ausente, esta última usa la media global del entrenamiento. El algoritmo se definirá y documentará en el desarrollo metodológico.',
  'Categoría del método y configuración registrada. Su desempeño se mide mediante la VD.',
  'Código y configuración versionados; registro de predicciones sobre grupos reservados.'),
 ('Conjunto geométrico\nVI de H2\nNominal',
  'Información geométrica disponible para construir la predicción.',
  'Niveles: conjunto completo admisible y cuatro variables seleccionadas exclusivamente dentro del entrenamiento. Mantener el mismo método y reservas. Fijar el criterio de selección antes del contraste externo; excluir constantes con un filtro aprendido en entrenamiento.',
  'Tipo de conjunto; variables elegidas; frecuencia de selección [%].',
  'Diccionario geométrico; registro de selección interna y de transformaciones por partición.'),
 ('Condición del bloque geométrico\nVI de H3\nNominal',
  'Estado de la información conjunta de arquitectura y volúmenes utilizada por el método.',
  'Niveles: intacto, permutado conjuntamente y retirado con reajuste. Bloque: celdas Y, longitud de fibras, número de pivotes y volúmenes de fibras, pivotes y probeta. Mantener casos y reservas; no atribuir el resultado del bloque a cada componente.',
  'Condición del bloque; ΔMAE por permutación y por ablación [N].',
  'Código de perturbación y reajuste; predicciones emparejadas; registro de repeticiones.'),
 ('Error predictivo\nVD de HG y H1–H3\nCuantitativa continua; escala de razón',
  'Magnitud de la discrepancia entre la carga estimada y la carga observada para una probeta reservada.',
  'Para cada registro: eᵢ = |Fᵢ − F̂ᵢ|. Fᵢ es la carga observada y F̂ᵢ la predicción producida sin utilizar ese registro para entrenar ni seleccionar. Agregar por registro; recuperar la escala en N antes de calcular errores.',
  'Principal: MAE [N]. Complementarios: MSE [N²], RMSE [N] y R², adimensional.',
  'Resumen experimental de carga, tabla curada y predicciones reservadas vinculadas por identificador.'),
 ('Condiciones de comparación\nControles metodológicos',
  'Condiciones que permiten atribuir las diferencias observadas a la comparación definida.',
  'Usar los mismos registros y particiones. Configuración: combinación de celdas Y, altura de fibra y altura de pivote. Familia: nivel Y completo. Ajustar imputación, escalado y selección solo con entrenamiento; registrar semillas y presupuestos.',
  'Identidad de reservas; ausencia de solapamiento; trazabilidad de ajustes. Los grupos no son réplicas físicas acreditadas.',
  'Tabla de particiones; auditoría de entrenamiento; registro de ejecución. No constituyen otra hipótesis.')
 ],[1.6,1.7,3.0,1.65,1.75])

tabla('Indicadores y reglas de medición',
 ['Indicador','Definición operacional','Unidad','Interpretación','Condición de medición'],[
 ('MAE','MAE = Σ|Fᵢ − F̂ᵢ| / m. m es el total de registros evaluados.','N','Menor valor indica menor error absoluto medio; indicador principal.','Agrupar predicciones reservadas por registro. No sustituir por la media sin ponderar errores de grupos desiguales.'),
 ('MSE y RMSE','MSE = Σ(Fᵢ − F̂ᵢ)² / m.\nRMSE = √MSE.','N² y N','Cuantifican el error cuadrático y penalizan más las desviaciones grandes.','Calcular sobre las mismas predicciones que el MAE. Si discrepan con este, informar la discrepancia.'),
 ('R²','R² = 1 − Σ(Fᵢ − F̂ᵢ)² / Σ(Fᵢ − F̄)². F̄ es la media observada del conjunto evaluado.','Sin unidad','Puede ser negativo; no representa un porcentaje de exactitud.','Calcular sobre predicciones reservadas agregadas. Si la carga observada no varía, el indicador no es evaluable.'),
 ('Diferencia y reducción relativa del MAE','Δ = MAE propuesto − MAE referencia.\nReducción = 100 × (MAE referencia − MAE propuesto) / MAE referencia.','N y %','Δ < 0 y reducción > 0 indican mejora descriptiva frente a esa referencia.','HG: mejorar ambas referencias por configuración. H1: hacerlo con el mismo método en ambos protocolos. El porcentaje no se define si MAE referencia = 0.'),
 ('Conservación con cuatro variables','Δ reducido = MAE reducido − MAE completo.','N','H2 plantea Δ reducido ≤ 0 en ambos protocolos. No equivale a una prueba estadística de equivalencia.','Mantener el mismo método dentro de cada par y seleccionar las variables dentro del entrenamiento, sin consultar las reservas externas.'),
 ('Contribución del bloque geométrico','Δ permutación = MAE permutado − MAE original.\nΔ ablación = MAE sin bloque − MAE completo, tras reajustar.','N','H3 plantea que ambas diferencias sean positivas. Conservar también valores nulos o negativos; no implica causalidad.','Permutar el bloque conjuntamente; retirar el mismo bloque en ablación. Fijar repeticiones y semillas antes del contraste. La dispersión entre permutaciones es Monte Carlo.'),
 ('Frecuencia de selección','100 × entrenamientos externos en que se selecciona una variable / entrenamientos externos evaluados.','%','Describe recurrencia en la selección; no prueba importancia causal ni estabilidad poblacional.','Calcular por protocolo y por variable, sin escoger retrospectivamente las cuatro más frecuentes usando la evaluación externa.')
 ],[1.45,2.45,.65,2.35,2.8],nueva=True)

tabla('Geometría de entrada, respuesta experimental e identificador',
 ['Variable y función','Definición conceptual','Definición operacional e indicador','Escala y unidad','Fuente y correspondencia'],[
 ('Carga de inicio de fractura\nObjetivo supervisado',
  'Fuerza asociada al primer evento de rotura registrado en el resumen experimental.',
  'Leer la carga del evento vinculada a la probeta. No imputar cargas ausentes ni confundirla con carga máxima o terminal. Es la referencia Fᵢ para medir el error, no la VD metodológica.',
  'Continua, razón; N.',
  'Resumen experimental y tabla curada. Campo original: First_Failure_Load_N. No se dispone aquí de calibración o incertidumbre instrumental verificada.'),
 ('Celdas en Y\nEntrada y agrupación',
  'Arquitectura celular en la dirección Y.',
  'Leer el número de celdas declarado. Define la familia reservada; no representa el tamaño exterior de la probeta.',
  'Discreta, conteo.',
  'Archivo MATLAB y tabla curada: n_cells_Y.'),
 ('Dimensiones de fibras\nEntradas',
  'Altura y ancho de sección, y longitud total declarada del conjunto de fibras.',
  'Leer cada magnitud por separado: altura, base y longitud total. Usar únicamente información disponible antes del ensayo; no reconstruir valores discordantes sin respaldo.',
  'Continuas, razón; mm.',
  'Archivo MATLAB y tabla curada: Fiber_height, Fiber_base y Fiber_total_length.'),
 ('Dimensiones de pivotes\nEntradas',
  'Altura y radio de los conectores entre fibras.',
  'Leer ambas dimensiones declaradas. El radio constante se conserva en la fuente y se excluye de la matriz efectiva cuando el filtro de entrenamiento detecta varianza nula.',
  'Continuas, razón; mm.',
  'Archivo MATLAB y tabla curada: Pivot_height y Pivot_radius.'),
 ('Número de pivotes\nEntrada',
  'Cantidad de conectores de la estructura.',
  'Leer el conteo total declarado. Su dependencia con el número de celdas limita la atribución individual de importancia.',
  'Discreta, conteo.',
  'Archivo MATLAB y tabla curada: Pivot_total_number.'),
 ('Volúmenes geométricos\nEntradas',
  'Volúmenes declarados de fibras, pivotes y probeta.',
  'Conservar cada valor por separado. No sustituir el volumen global por la suma de componentes; documentar discrepancias y redundancias antes de cualquier corrección.',
  'Continuas, razón; mm³.',
  'Archivo MATLAB y tabla curada: Fiber_total_volume, Pivot_total_volume y Sample_total_volume.'),
 ('Identificador de caso\nMetadato',
  'Clave que relaciona geometría y respuesta del mismo registro experimental.',
  'Enlazar la tabla geométrica, la carga y las predicciones. Excluirlo de las entradas. Excluir también cargas terminales, energías y desplazamientos posteriores al ensayo.',
  'Nominal; sin unidad.',
  'Archivo MATLAB y tabla curada: Case_n. Las definiciones se respaldan en el diccionario científico y la trazabilidad documental del proyecto.')
 ],[1.6,1.6,3.0,1.05,2.45],nueva=True)

SALIDA.parent.mkdir(parents=True,exist_ok=True)
d.save(SALIDA)
print(SALIDA)
