"""Genera la revisión metodológica desde las métricas ya publicadas; no reentrena."""
from pathlib import Path
import csv
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_SECTION, WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / 'docs/semana12/Matriz_consistencia_operacionalizacion_semana12.docx'
BASE = 'https://github.com/melissaaylasb-sudo/T02_MIA14_SeccionB/blob/d0c92f0789be54d6809a184c917484506e2d16c4/'
with (RAIZ/'reports/semana12/metricas.csv').open(encoding='utf8') as f:
    METRICAS = {(r['protocolo'],r['procedimiento']):r for r in csv.DictReader(f)}
def mae(m,p='configuracion'):return float(METRICAS[p,m]['MAE_N'])
def num(v):return f'{v:.2f}'.replace('.',',')
def delta(a,b,p='configuracion'):return num(mae(a,p)-mae(b,p))

d = Document()
d.core_properties.title = 'Matriz de consistencia y operacionalización de variables'
d.core_properties.subject = 'Revisión metodológica del avance de semana 12'
d.core_properties.author = 'Melissa Dessire Aylas Barranca'
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Header','Footer']:
    s=d.styles[name];s.font.name='Times New Roman';s.font.color.rgb=RGBColor(0,0,0)
    s.font.size=Pt(12)
    rf=s.element.get_or_add_rPr().find(qn('w:rFonts'))
    for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        if qn('w:'+attr) in rf.attrib: del rf.attrib[qn('w:'+attr)]
    s.paragraph_format.space_after=Pt(6)
    s.paragraph_format.line_spacing=1.1
for name,size in [('Title',18),('Heading 1',15),('Heading 2',12)]:
    d.styles[name].font.size=Pt(size)
    d.styles[name].paragraph_format.keep_with_next=True
    d.styles[name].paragraph_format.space_before=Pt(10 if name!='Title' else 0)
for border in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
    border.set(qn('w:val'),'nil')

def layout(s,landscape=False):
    s.orientation=WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    s.page_width=Inches(11 if landscape else 8.5);s.page_height=Inches(8.5 if landscape else 11)
    s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1)
    s.header_distance=s.footer_distance=Inches(.45)
layout(d.sections[0])
h=d.sections[0].header.paragraphs[0];h.text='Maestría en Inteligencia Artificial — Revisión de semana 12'
h.style='Header';h.runs[0].font.size=Pt(9)
f=d.sections[0].footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)

salto_pendiente=False
def p(t='',style=None):
    par=d.add_paragraph(t,style)
    if d.sections[-1].orientation==WD_ORIENT.LANDSCAPE and style is None:
        par.paragraph_format.line_spacing=1.0
        par.paragraph_format.space_after=Pt(4)
        for run in par.runs:run.font.size=Pt(11)
    return par
def heading(t):
    global salto_pendiente
    par=d.add_heading(t,1)
    if salto_pendiente:par.paragraph_format.page_break_before=True;salto_pendiente=False
    return par
def sub(t):return d.add_heading(t,2)
def page(landscape=None):
    global salto_pendiente
    if landscape is None:salto_pendiente=True
    else:layout(d.add_section(WD_SECTION.NEW_PAGE),landscape)
def link(par,text,url):
    rid=par.part.relate_to(url,RT.HYPERLINK,is_external=True)
    hl=OxmlElement('w:hyperlink');hl.set(qn('r:id'),rid)
    r=OxmlElement('w:r');pr=OxmlElement('w:rPr')
    font=OxmlElement('w:rFonts');font.set(qn('w:ascii'),'Times New Roman');font.set(qn('w:hAnsi'),'Times New Roman');pr.append(font)
    co=OxmlElement('w:color');co.set(qn('w:val'),'225578');pr.append(co)
    un=OxmlElement('w:u');un.set(qn('w:val'),'single');pr.append(un)
    r.append(pr);t=OxmlElement('w:t');t.text=text;r.append(t);hl.append(r);par._p.append(hl)
def table(headers,rows,widths,size=10.5):
    tb=d.add_table(rows=1,cols=len(headers));tb.autofit=False
    for col,w in zip(tb.columns,widths):col.width=Inches(w)
    for cell,text in zip(tb.rows[0].cells,headers):cell.text=text
    for row in rows:
        for c,t in zip(tb.add_row().cells,row):c.text=str(t)
    for i,row in enumerate(tb.rows):
        trpr=row._tr.get_or_add_trPr();ns=OxmlElement('w:cantSplit');trpr.append(ns)
        if i==0:
            repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
        for c,w in zip(row.cells,widths):
            c.width=Inches(w)
            props=c._tc.get_or_add_tcPr()
            sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E4EAF0' if i==0 else ('F7F9FA' if i%2 else 'FFFFFF'));props.append(sh)
            borders=OxmlElement('w:tcBorders')
            for side in ['top','left','bottom','right']:
                e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
            props.append(borders)
            mar=OxmlElement('w:tcMar')
            for side in ['top','left','bottom','right']:
                e=OxmlElement('w:'+side);e.set(qn('w:w'),'65');e.set(qn('w:type'),'dxa');mar.append(e)
            props.append(mar)
            for par in c.paragraphs:
                par.paragraph_format.space_after=Pt(2);par.paragraph_format.line_spacing=1.0
                par.paragraph_format.keep_with_next=(i==0)
                if i and re.fullmatch(r'[-+−]?\d+,\d+',par.text):par.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                for run in par.runs:run.font.name='Times New Roman';run.font.size=Pt(size);run.bold=(i==0)
    return tb

# 1. Delimitación y relación con la guía recibida.
p('Matriz de consistencia y\noperacionalización de variables','Title')
p('Predicción de la carga de primera falla en estructuras pantográficas','Subtitle')
p('Melissa Dessire Aylas Barranca\nRevisión del 4 de diciembre de 2026 — Avance de semana 12')
heading('1. Problema y alcance de la revisión')
p('El problema investigado es la limitada transferencia de las predicciones de carga de primera falla cuando cambia la arquitectura pantográfica. Un error reducido al reservar una configuración dentro del dominio observado no demuestra igual desempeño ante un nivel de celdas Y ausente del entrenamiento. El estudio compara métodos sobre la misma campaña para determinar el aporte real de nuevas formulaciones predictivas, sin presuponer una mejora.')
p('La carga de primera falla es la fuerza asociada al primer evento de falla reportado en el resumen experimental. No equivale a la carga máxima ni a la rotura completa. La evaluación utiliza geometría disponible antes del ensayo; no incorpora cargas terminales, energías ni desplazamientos posteriores como predictores.')
sub('Alcance metodológico')
p('Se trata de una evaluación computacional comparativa, retrospectiva y exploratoria sobre datos experimentales secundarios. La unidad de observación es el registro de una probeta ensayada; la configuración nominal es una unidad de agrupación, no un sinónimo de probeta. No se han acreditado réplicas físicas independientes por cada grupo ni validación en una campaña nueva.')
sub('Criterio de actualización')
p('Se aplica la guía proporcionada, especialmente sus secciones 2–8: un objetivo y una hipótesis por fila; una propiedad evaluable; factores del estudio separados de entradas y objetivo del modelo. Los objetivos específicos estudian contribuciones al desempeño, no actividades como limpiar datos, entrenar o redactar.')
p('Esta matriz se reformula con resultados ya conocidos. Las hipótesis de mejora sirven para organizar la revisión y muestran también resultados desfavorables; no se presentan como formulaciones prerregistradas ni como confirmaciones estadísticas. El protocolo de semana 12 sí se fijó antes de sus cálculos, sobre una campaña que ya había sido explorada. Para una evaluación confirmatoria futura deberán fijarse de antemano hipótesis, comparadores y análisis de incertidumbre.')
par=p('Base de evidencia: ');link(par,'protocolo de semana 12',BASE+'docs/protocolo_semana12.md');par.add_run(' y ');link(par,'notebook ejecutado',BASE+'notebooks/12_Programacion_Genetica_Redes_Neuronales.ipynb');par.add_run('. Las versiones anteriores se conservan como antecedentes.')

# 2. Matriz horizontal.
page(True);heading('2. Matriz de consistencia')
p('PG/MLP + TPE: selección interna de estrategia genética o arquitectura neuronal y representación, seguida de optimización de la pareja elegida. La familia puede variar entre reservas. MAE: error absoluto medio en N; menor es mejor. XGB: XGBoost inicial con geometría original.')
matrix=[
('General. ¿Mejora PG/MLP + TPE el MAE frente a XGB al reservar configuraciones?',
 'OG. Determinar la diferencia de MAE entre PG/MLP + TPE y XGB al predecir la carga de primera falla mediante geometría previa al ensayo, bajo reserva de configuraciones.',
 'HG. PG/MLP + TPE obtiene menor MAE que XGB bajo reserva de configuraciones.',
 'VI: procedimiento predictivo.\nVD: error absoluto de predicción.\nIndicador: ΔMAE = MAE(PG/MLP + TPE) − MAE(XGB).'),
('Específico 1. ¿Algún candidato inicial mejora a XGB con la misma geometría original?',
 'OE1. Comparar el MAE de los candidatos genéticos y neuronales iniciales con XGB, utilizando geometría original bajo reserva de configuraciones.',
 'HE1. Al menos un candidato inicial obtiene menor MAE que XGB con geometría original bajo reserva de configuraciones.',
 'VI: modelo inicial.\nVD: error absoluto.\nIndicador: ΔMAE por candidato frente a XGB; informar todos los contrastes.'),
('Específico 2. ¿Qué cambio produce la representación compacta frente a la original?',
 'OE2. Estimar el cambio de MAE al sustituir la geometría original por la representación compacta en cada candidato inicial, bajo reserva de configuraciones.',
 'HE2. La representación compacta reduce el MAE respecto de la original en al menos un candidato inicial bajo reserva de configuraciones.',
 'VI: representación geométrica.\nVD: error absoluto.\nIndicador: ΔMAE(compacta − original), por candidato; modelo fijo dentro de cada par.'),
('Específico 3. ¿Qué aporta TPE a la selección interna con parámetros iniciales?',
 'OE3. Estimar el cambio de MAE al aplicar TPE a la pareja seleccionada internamente, respecto de conservar sus parámetros iniciales, bajo reserva de configuraciones.',
 'HE3. La selección seguida de TPE obtiene menor MAE que la selección con parámetros iniciales bajo reserva de configuraciones.',
 'VI: régimen de ajuste.\nVD: error absoluto.\nIndicador: ΔMAE(TPE − selección fija). Mantener la pareja seleccionada en cada reserva.'),
('Específico 4. ¿Mejora el procedimiento cuando el nivel Y evaluado no estuvo en entrenamiento?',
 'OE4. Comparar el MAE de PG/MLP + TPE con XGB al reservar un nivel Y completo, para delimitar el alcance de la transferencia entre arquitecturas.',
 'HE4. PG/MLP + TPE obtiene menor MAE que XGB al reservar un nivel Y completo.',
 'VI: procedimiento predictivo.\nVD: error absoluto.\nIndicador: ΔMAE frente a XGB en nivel Y ausente; contraste secundario.')]
table(['Nivel y pregunta','Objetivo','Hipótesis de investigación','Variables e indicador'],matrix,[2.0,2.55,2.05,2.4],10.5)
p('HG se evalúa mediante su propio contraste principal; no se decide contando hipótesis específicas favorables. La media por nivel se conserva como referencia de simplicidad y en la regla de adopción, sin sustituir a XGB en las hipótesis anteriores. La importancia de variables es un diagnóstico complementario, no una hipótesis de efecto físico causal.').paragraph_format.space_after=Pt(0)

# 3. Factores del estudio.
page();heading('3. Operacionalización de las variables del estudio')
p('Las VI son decisiones computacionales comparadas. La VD es el error de predicción; la carga observada es la referencia experimental para calcularlo. No se confunden estos roles con las columnas de entrada del modelo.')
table(['Variable y función','Definición conceptual y niveles','Definición operacional y control','Registro o instrumento'],[
('Procedimiento predictivo\nVI de HG y HE4\nNominal',
 'Forma completa de generar una predicción. Niveles: PG/MLP + TPE y XGB inicial.',
 'Comparar predicciones para los mismos registros reservados. PG/MLP + TPE incluye selección de modelo y representación dentro del entrenamiento, seguida de búsqueda solo para la pareja seleccionada.',
 'predicciones.csv; recetas.json; busquedas.csv; src/semana12_estudio.py.'),
('Modelo inicial\nVI de HE1\nNominal',
 'Regla de regresión con parámetros iniciales: PG parsimoniosa, PG Pareto, MLP de una capa, MLP de dos capas y XGB inicial.',
 'Fijar representación original, reservas y semillas. Comparar cada candidato con XGB. Las MLP son dos arquitecturas de una familia; las PG son dos estrategias evolutivas.',
 'metricas.csv; ajustes.csv; config/semana12.json; src/semana12_modelos.py.'),
('Representación geométrica\nVI de HE2\nNominal',
 'Información geométrica presentada al modelo. Niveles: original (A) y compacta.',
 'Mantener el candidato, sus parámetros iniciales, semilla y reservas dentro de cada par. Compacta conserva celdas Y, altura y ancho de fibra, altura de pivote, área y aspecto de fibra. Cambia selección y transformación conjuntamente.',
 'metricas.csv; predicciones.csv; transformación de atributos en src/avance_tesis.py.'),
('Régimen de ajuste\nVI de HE3\nNominal',
 'Procedimiento para elegir hiperparámetros. Niveles: selección fija y selección seguida de TPE.',
 'Dentro de cada reserva, mantener la pareja elegida con validación interna. TPE ejecuta 24 ensayos, incluido el control. Conservar parámetros iniciales si ninguna propuesta mejora el MAE interno.',
 'selecciones.csv; ensayos.csv; busquedas.csv; recetas.json.'),
('Error absoluto de predicción\nVD de HG y HE1–HE4\nCuantitativa, N',
 'Magnitud de la discrepancia entre carga observada y predicha para una probeta reservada.',
 'eᵢ = |Fᵢ − F̂ᵢ|. Indicador principal: MAE = Σeᵢ / m, con m como total de registros evaluados. Agregar por registro, no promediar sin ponderación errores de grupos desiguales.',
 'Carga observada y predicha en predicciones.csv; métricas recalculadas y verificadas en verificacion.json.')
],[1.7,2.2,3.2,1.9],10.5)
p('ΔMAE = MAE del tratamiento − MAE del comparador. Un valor negativo indica menor error observado; por sí solo no demuestra significancia, equivalencia ni utilidad mecánica. Las comparaciones son emparejadas sobre las mismas reservas. Las repeticiones de entrenamiento no son réplicas experimentales independientes.')

# 4. Predictores físicos, dos páginas con estructura común.
page();heading('4. Variables del modelo: arquitectura y dimensiones')
p('Fuente operativa: tabla geométrica curada derivada del archivo MATLAB. Son valores declarados del diseño, no mediciones nuevas realizadas en este avance. Se conserva el campo original para rastrear cada alias español; no se reemplazan discrepancias sin respaldo documental.')
table(['Alias español y campo original','Definición conceptual','Definición operacional e indicador','Tipo, unidad y función'],[
('celdas_y\nn_cells_Y','Celdas de la arquitectura en dirección Y.','Leer el conteo declarado. También define el nivel reservado; no representa un aumento del tamaño exterior.','Discreta, conteo. Predictor y agrupación.'),
('numero_pivotes\nPivot_total_number','Conectores entre fibras del diseño.','Leer el número total declarado de pivotes. Revisar dependencia con arquitectura; no tratarlo como evidencia mecánica independiente de Y.','Discreta, conteo. Predictor.'),
('altura_fibra\nFiber_height','Altura de la sección de una fibra.','Leer h en la tabla curada. Insumo del área h×b y del aspecto h/b. No sustituye una propiedad constitutiva del material.','Continua, mm. Predictor.'),
('ancho_fibra\nFiber_base','Base o ancho de la sección de una fibra.','Leer b en la tabla curada. Está incluido en las representaciones de semana 12; no se interpreta como área resistente de toda la probeta.','Continua, mm. Predictor.'),
('longitud_fibras\nFiber_total_length','Longitud total declarada del conjunto de fibras.','Leer la longitud registrada. Su dependencia con la arquitectura limita la atribución individual de importancia.','Continua, mm. Predictor original.'),
('altura_pivote\nPivot_height','Altura del conector entre fibras.','Leer la altura declarada del pivote. Se utiliza también para agrupar configuraciones nominales.','Continua, mm. Predictor y agrupación.'),
('radio_pivote\nPivot_radius','Radio de la sección del pivote.','Leer el radio declarado. Su valor constante observado es 0,5 mm. El filtro de varianza se ajusta solo con entrenamiento y lo excluye cuando no varía.','Continua, mm. Dato geométrico conservado; sin variación predictiva en la campaña.')
],[2.15,2.05,3.3,1.5],10.5)
par=p('Definiciones y procedencia: ');link(par,'diccionario científico',BASE+'docs/diccionario_datos.md');par.add_run(' y ');link(par,'trazabilidad de los datos',BASE+'docs/trazabilidad_datos.md');par.add_run('. La lista efectiva del avance se verifica en el código de semana 12.')

page();heading('4.1 Volúmenes, características derivadas y objetivo')
table(['Alias español y campo original','Definición conceptual','Definición operacional e indicador','Tipo, unidad y función'],[
('volumen_fibras\nFiber_total_volume','Volumen declarado del conjunto de fibras.','Conservar el valor registrado; no reconstruirlo con dimensiones discordantes para forzar coherencia.','Continua, mm³. Predictor original.'),
('volumen_pivotes\nPivot_total_volume','Volumen declarado del conjunto de pivotes.','Conservar el valor registrado y examinar su redundancia con otros volúmenes.','Continua, mm³. Predictor original.'),
('volumen_probeta\nSample_total_volume','Volumen global declarado para la probeta.','Leer el valor CAD consignado. No sustituirlo automáticamente por la suma de volúmenes de fibras y pivotes.','Continua, mm³. Predictor original.'),
('area_fibra\nDerivada de Fiber_height y Fiber_base','Área ideal de la sección rectangular de una fibra.','A = h×b, calculada después de la imputación aprendida en entrenamiento. No es una nueva medición ni el área resistente global.','Continua, mm². Predictor de compacta.'),
('aspecto_fibra\nDerivada de Fiber_height y Fiber_base','Relación entre altura y ancho de la sección.','r = h/b, para b positivo. Característica geométrica determinista; no introduce información experimental adicional.','Continua, adimensional. Predictor de compacta.'),
('carga_primera_falla_N\nFirst_Failure_Load_N','Fuerza asociada al primer evento de falla reportado.','Leer la respuesta del resumen experimental enlazada al caso. No imputar valores ausentes. Estandarizar solo durante el ajuste y devolver predicciones a N antes de evaluar.','Continua, N. Objetivo supervisado y referencia para calcular el error.'),
('caso\nCase_n','Identificador del registro de ensayo.','Enlazar geometría, respuesta y predicciones mediante el identificador. No usarlo como predictor ni interpretar su orden como una propiedad física.','Nominal, sin unidad. Trazabilidad.')
],[2.15,2.05,3.3,1.5],10.5)
sub('Variables excluidas y definiciones pendientes')
p('Ultimate_Load, desplazamientos y energías posteriores al ensayo quedan excluidos. La carga terminal requiere aclaración; no equivale automáticamente a la máxima. Los momentos de área y la razón logarítmica de volúmenes son antecedentes, no atributos de las variantes contrastadas aquí.')

# 5. Protocolo y medición.
page(False);heading('5. Condiciones de medición y evaluación')
sub('Reservas externas y selección interna')
p('La reserva principal agrupa por celdas Y, altura de fibra y altura de pivote. La secundaria aparta un nivel Y: el intermedio corresponde a interpolación y los extremos a extrapolación. Ambos protocolos reutilizan la campaña; no son validaciones independientes. En la selección interna por nivel, Y queda constante y el filtro lo retira, limitando la evaluación de transferencia.')
p('Solo la pareja modelo/representación con menor MAE interno recibe TPE. Imputación, filtro de varianza y escalado se ajustan exclusivamente en cada entrenamiento externo e interno. Los registros reservados no deciden parámetros. El reajuste final sobre la campaña no genera otra evaluación externa.')
sub('Indicadores complementarios')
table(['Indicador','Definición y uso'],[
('RMSE [N]','Raíz de la media de (F̂ − F)². Penaliza más los errores grandes; no sustituye el MAE principal.'),
('R² [sin unidad]','1 − Σ(F − F̂)² / Σ(F − media de F)², sobre predicciones reservadas agregadas. Puede ser negativo; no es porcentaje de exactitud.'),
('Sesgo [N]','Media de F̂ − F. Positivo indica sobreestimación; negativo, subestimación.'),
('Importancia por permutación [N]','MAE perturbado − MAE original. Se utilizan 40 repeticiones globales y dentro de Y, además de bloques geométricos. Puede generar combinaciones no observadas.'),
('SHAP [N]','Contribución a la predicción respecto del valor base, con fondo exclusivo de entrenamiento. Se verifica aditividad. No mide reducción de error ni efecto causal.')
],[1.65,4.85],10.5)
sub('Semillas, presupuesto y controles')
p('Semilla de estimadores: 73129; búsqueda TPE: 104729; explicaciones: 73129. Sensibilidad del estimador: 130363 y 155921, sin elegir la más favorable. XGBoost mantiene su semilla histórica 42. PG usa población 96 y 16 generaciones; las MLP, hasta 1200 iteraciones L-BFGS. TPE ejecuta 24 ensayos por estudio. Los presupuestos no equivalen en tiempo entre familias; los avisos de convergencia se conservan.')
sub('Decisión descriptiva e incertidumbre')
p('Las diferencias describen esta campaña; no se realizaron contrastes inferenciales. La dispersión entre reservas, semillas o permutaciones no acredita significancia. Una futura evaluación confirmatoria deberá definir incertidumbre y comparaciones múltiples respetando la dependencia entre grupos. No rechazar una hipótesis nula no demostraría equivalencia.')

# 6. Resultados con métricas existentes.
page();heading('6. Correspondencia con los resultados actuales')
p('Los valores siguientes proceden de las métricas publicadas en el avance de semana 12. Se mantienen las predicciones y las reglas originales; esta revisión documental no cambia los modelos ni vuelve a seleccionar candidatos.')
names=[('Media por nivel','Media_por_nivel'),('XGBoost inicial','XGB_A_inicial'),('PG Pareto, original','PG_pareto__A'),('MLP de dos capas, original','Red_dos_capas__A'),('Selección fija','Seleccion_fija'),('Selección seguida de TPE','Seleccion_TPE')]
table(['Procedimiento','MAE: configuración [N]','MAE: Y ausente [N]'],[(n,num(mae(k)),num(mae(k,'familia'))) for n,k in names],[3.1,1.7,1.7],11)
sub('Evaluación descriptiva de las hipótesis')
table(['Hipótesis','Evidencia actual','Conclusión descriptiva'],[
('HG',f'PG/MLP + TPE − XGB: +{delta("Seleccion_TPE","XGB_A_inicial")} N en configuraciones.','La reducción planteada no está respaldada.'),
('HE1',f'El mejor candidato original es PG Pareto: {num(mae("PG_pareto__A"))} N; XGB: {num(mae("XGB_A_inicial"))} N.','Ningún candidato inicial original mejora a XGB en el protocolo principal.'),
('HE2',f'Compacta − original: PG parsimoniosa +{delta("PG_parsimoniosa__compacta","PG_parsimoniosa__A")}; PG Pareto +{delta("PG_pareto__compacta","PG_pareto__A")}; MLP 1 capa {delta("Red_una_capa__compacta","Red_una_capa__A")}; MLP 2 capas {delta("Red_dos_capas__compacta","Red_dos_capas__A")} N.','Compatible con reducción en las MLP; no en las PG. No implica una mejora universal ni el efecto de un atributo individual.'),
('HE3',f'TPE − selección fija: {delta("Seleccion_TPE","Seleccion_fija")} N en configuraciones.','Compatible con mejora frente al control fijo; todavía peor que XGB y media por nivel.'),
('HE4',f'TPE − XGB: +{delta("Seleccion_TPE","XGB_A_inicial","familia")} N al reservar Y.','La reducción planteada no está respaldada en transferencia.')
],[.85,3.0,2.65],10.5)
p(f'La MLP de dos capas con geometría original sí muestra una mejora secundaria frente a XGB: {num(mae("XGB_A_inicial","familia")-mae("Red_dos_capas__A","familia"))} N menos de MAE con Y ausente. No se reemplaza retrospectivamente el procedimiento principal por ese resultado favorable.')
p('La regla de adopción original exige reducir al menos 1 N de MAE frente a media por nivel y XGB, no empeorar RMSE frente a ambos, mejorar en más de la mitad de grupos frente a ambos y no empeorar MAE por Y frente a XGB. No se cumple. El umbral de 1 N es operativo y descriptivo; no una tolerancia mecánica validada ni el umbral de las hipótesis reformuladas.')

# 7. Control de cambios, pendientes y fuentes.
page();heading('7. Cambios y asuntos pendientes')
table(['Elemento anterior','Revisión para semana 12'],[
('Geometría como VI y carga como VD de toda hipótesis.','Separar factores comparados y error de predicción de los atributos geométricos y el objetivo supervisado.'),
('Objetivos redactados como resultados favorables obligatorios.','Formular objetivos comparativos; reportar por separado las hipótesis de mejora y su evidencia desfavorable.'),
('Selección fija de cuatro variables y GridSearchCV como alcance vigente.','Documentar original/compacta, selección interna y Optuna TPE. Los análisis anteriores conservan su alcance histórico.'),
('Importancia y ablación usadas como si fueran el mismo contraste.','Distinguir permutación y SHAP de retirar atributos y reajustar. Semana 12 no valida la hipótesis histórica de ablación en seis modelos.')
],[2.6,3.9],10.5)
sub('Aclaraciones documentales prioritarias')
p('Solicitar a los investigadores la definición exacta del primer evento de falla y de Ultimate_Load; conciliar discrepancias geométricas entre MATLAB, capítulo 9 y apéndice A mediante ficha o CAD; precisar vínculos entre registros, lotes y réplicas; documentar las condiciones de uso y difusión del material compartido. Hasta recibir respuestas, estos puntos permanecen abiertos.')
sub('Evidencia adicional posterior')
p('Una vez resueltas las definiciones, considerar curvas completas, medición de daño y nuevos ensayos independientes para evaluar transferencia. Son recursos distintos de las aclaraciones documentales. No se condiciona una promesa de mejora a disponer de más variables ni se presenta como realizada una validación futura.')
heading('8. Fuentes de esta revisión')
p('Guía para formular objetivos, hipótesis y variables de investigación. Documento proporcionado por la usuaria: Guia_objetivos_hipotesis_variables_Maestria_IA.docx, secciones 2–8 y 10; sin autor o fecha declarados en el contenido consultado. Sus ejemplos no se trasladan como umbrales a esta investigación.').paragraph_format.space_after=Pt(5)
p('Aylas Barranca, M. D. (2026). Informe parcial, Proyecto de Investigación II, parte II y anexos A/C. Versión local Informe_Parcial_PI2_Parte_II_Matriz_GitHub_Aprobada.docx. Antecedente metodológico; no evidencia de aprobación de esta revisión.').paragraph_format.space_after=Pt(5)
par=p('Aylas Barranca, M. D. (2026). Avance de semana 12, versión d0c92f0. Evidencias: ')
for i,(label,path) in enumerate([('métricas','reports/semana12/metricas.csv'),('predicciones','reports/semana12/predicciones.csv'),('decisiones','reports/semana12/decisiones.csv'),('configuración','config/semana12.json'),('verificación','reports/semana12/verificacion.json')]):
    if i:par.add_run('; ')
    link(par,label,BASE+path)
par.add_run('. Los enlaces fijan la versión analizada.')
p('La definición experimental se toma del diccionario y la trazabilidad conservados en el repositorio, que remiten al archivo MATLAB y a Venditti (2024/2025). Esta revisión no equivale a una nueva conciliación directa de las fuentes experimentales.')

SALIDA.parent.mkdir(parents=True,exist_ok=True)
d.save(SALIDA)
print(SALIDA)
