"""Presentación en español; tablas y comentarios como texto, gráficos con valores."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from .semana13_estudio import SALIDA, VARIANTES
from .semana13_datos import ETIQUETAS

PROTO = {'configuracion': 'Configuraciones reservadas', 'familia': 'Nivel Y ausente'}
NOMBRES = {'completo': 'XGBoost completo', 'sin_arquitectura': 'Sin arquitectura',
           'sin_volumenes': 'Sin volúmenes', 'sin_bloque': 'Sin ambos bloques',
           'media_nivel': 'Media por nivel', 'mediana': 'Mediana de entrenamiento',
           'arquitectura': 'Arquitectura', 'volumenes': 'Volúmenes',
           'arquitectura_y_volumenes': 'Arquitectura y volúmenes',
           'global': 'Global', 'dentro_Y': 'Dentro del mismo Y', **ETIQUETAS}
COLORES = ['#3b7595', '#9b835c', '#4f8c76', '#b45f66', '#74787a', '#9b92a6']


def numero(valor, decimales=2):
    return f'{float(valor):.{decimales}f}'.replace('.', ',')


def texto(contenido):
    display(Markdown(contenido))


def interpretar(contenido):
    display(Markdown('<div style="background-color: #f0f8f2; color: #243a2b; padding: 12px; border: 0; border-radius: 5px;">\n\n'
                     + contenido + '\n\n</div>'))


def tabla(datos):
    d = datos.copy().drop(columns=['soporte', 'n'], errors='ignore')
    for c in d:
        if c == 'protocolo': d[c] = d[c].replace(PROTO)
        if c in ['variante', 'bloque', 'segmento', 'modo']: d[c] = d[c].replace(NOMBRES)
        if pd.api.types.is_bool_dtype(d[c]): d[c] = d[c].map({True: 'Sí', False: 'No'})
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: numero(v, 3 if c == 'R2' else 2) if pd.notna(v) else '—')
    d = d.rename(columns={'protocolo': 'Evaluación', 'variante': 'Modelo / variante',
        'MAE_N': 'MAE [N]', 'RMSE_N': 'RMSE [N]', 'R2': 'R²', 'sesgo_N': 'Sesgo [N]',
        'delta_MAE_N': 'Cambio de MAE [N]', 'delta_ablacion_N': 'Aumento al retirar [N]',
        'delta_permutacion_N': 'Aumento al permutar [N]', 'bloque': 'Bloque / variable',
        'cumple_umbral': 'Ambos aumentos ≥ 1 N', 'modo': 'Permutación',
        'segmento': 'Característica', 'valor': 'Valor', 'semilla': 'Semilla',
        'observado_N': 'Observado [N]', 'predicho_N': 'Predicho [N]', 'error_N': 'Error absoluto [N]',
        'residuo_N': 'Residuo [N]', 'caso': 'Caso', 'tasa': 'Probabilidad de ausencia',
        'p05_N': 'P05 [N]', 'p95_N': 'P95 [N]', 'desviacion_N': 'Desviación [N]',
        'delta_MAE_completo_N': 'Cambio frente al completo [N]',
        'delta_MAE_media_N': 'Cambio frente a media por nivel [N]',
        'delta_MAE_familia_N': 'Cambio con Y ausente [N]',
        'proponer_sustitucion': 'Cumple regla de sustitución'})
    display(Markdown(d.to_markdown(index=False)))


def guardar(figura, nombre):
    carpeta = SALIDA/'figuras'; carpeta.mkdir(exist_ok=True)
    figura.savefig(carpeta/(nombre+'.png'), dpi=140, bbox_inches='tight')
    plt.show(); plt.close(figura)


def estilo():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})


def barras(metricas):
    estilo()
    orden = ['media_nivel', *VARIANTES]
    fig, ejes = plt.subplots(1, 2, figsize=(13, 4.7))
    for ax, p in zip(ejes, PROTO):
        q = metricas.query('protocolo == @p').set_index('variante').loc[orden]
        b = ax.barh(range(len(q)), q.MAE_N, color=[COLORES[4], *COLORES[:4]], height=.65)
        ax.bar_label(b, labels=[numero(v) for v in q.MAE_N], padding=4)
        ax.set(yticks=range(len(q)), yticklabels=[NOMBRES[v] for v in orden],
               xlabel='MAE [N] · menor es mejor', title=PROTO[p], xlim=(0, q.MAE_N.max()*1.23))
        ax.invert_yaxis(); ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
    fig.tight_layout(); guardar(fig, 'comparacion_ablaciones')


def interpretar_ablaciones(metricas):
    m = metricas.set_index(['protocolo', 'variante'])
    frases = []
    for p in PROTO:
        base, reducido = m.loc[(p, 'completo')].MAE_N, m.loc[(p, 'sin_volumenes')].MAE_N
        delta = reducido-base
        frases.append(f'**{PROTO[p]}:** sin volúmenes, el MAE pasa de **{numero(base)} a {numero(reducido)} N** '
                      f'({"reducción" if delta < 0 else "aumento"} de {numero(abs(delta))} N; {numero(abs(delta)/base*100)} %).')
    a = m.loc[('configuracion', 'sin_bloque')].MAE_N
    interpretar('\n\n'.join(frases)+f'\n\nAl retirar ambos bloques, el MAE principal llega a **{numero(a)} N**. '
        'La simplificación sin volúmenes merece estudiarse, pero aún no cumple la regla de sustitución frente a la media por nivel y el modelo completo.')


def contribucion(datos):
    fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, p in zip(ejes, PROTO):
        q = datos.query('protocolo == @p').set_index('bloque').loc[
            ['arquitectura', 'volumenes', 'arquitectura_y_volumenes']]
        y = np.arange(len(q))
        for j, (col, etiqueta) in enumerate([('delta_ablacion_N', 'Retirar y reentrenar'),
                                           ('delta_permutacion_N', 'Permutar sin reentrenar')]):
            barras = ax.barh(y+(j-.5)*.34, q[col], height=.32, color=COLORES[j], label=etiqueta)
            ax.bar_label(barras, labels=[numero(v) for v in q[col]], padding=3, fontsize=8)
        ax.axvline(0, color='#555', linewidth=.8); ax.axvline(1, color='#555', linestyle=':', label='Umbral: 1 N')
        ax.set(yticks=y, yticklabels=[NOMBRES[v] for v in q.index], title=PROTO[p], xlabel='Cambio de MAE [N]')
        ax.invert_yaxis(); ax.margins(x=.24)
    handles, labels = ejes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, 1)); guardar(fig, 'contribucion_bloques')


def interpretar_contribucion(datos):
    q = datos.query("protocolo == 'configuracion'").set_index('bloque')
    b = q.loc['arquitectura_y_volumenes']; a = q.loc['arquitectura']
    interpretar(f'El bloque conjunto aumenta el MAE **{numero(b.delta_ablacion_N)} N al retirarlo** y '
        f'**{numero(b.delta_permutacion_N)} N al permutarlo**. '
        f'{"Ambos superan" if b.cumple_umbral else "No se alcanza conjuntamente"} el umbral propuesto de 1 N: '
        f'{"el contraste es compatible con H3" if b.cumple_umbral else "este contraste no respalda H3"}, de forma exploratoria.\n\n'
        f'Para arquitectura sola, retirar cambia el MAE **{numero(a.delta_ablacion_N)} N**, pero permutar lo cambia '
        f'**{numero(a.delta_permutacion_N)} N**. La dependencia de un modelo ya entrenado y la información que '
        'otro ajuste puede recuperar de variables correlacionadas son cosas distintas. La prioridad es estudiar el bloque '
        'y diseñar contrastes físicos que separen sus componentes; estos resultados no establecen efectos causales individuales.')


def importancia(datos):
    q = datos.query("protocolo == 'configuracion' and modo == 'global'")
    q = q[~q.bloque.isin(['arquitectura', 'volumenes', 'arquitectura_y_volumenes'])].sort_values('delta_MAE_N')
    fig, ax = plt.subplots(figsize=(10, 5))
    b = ax.barh([NOMBRES.get(x, x) for x in q.bloque], q.delta_MAE_N, color=COLORES[0])
    ax.bar_label(b, labels=[numero(v) for v in q.delta_MAE_N], padding=4, fontsize=9)
    ax.axvline(0, color='#555', linewidth=.8); ax.margins(x=.2)
    ax.set(xlabel='Aumento medio de MAE por permutación [N]', title='Sensibilidad del XGBoost completo por característica')
    fig.tight_layout(); guardar(fig, 'importancia_variables')
    return q


def mapas_segmentos(segmentos):
    fig, ejes = plt.subplots(2, 3, figsize=(14, 7.5))
    columnas = ['celdas_y', 'altura_fibra', 'altura_pivote']
    datos = segmentos[segmentos.variante.isin(['completo', 'sin_volumenes', 'sin_bloque'])]
    for i, p in enumerate(PROTO):
        maximo = datos.query('protocolo == @p').MAE_N.max()
        for j, campo in enumerate(columnas):
            ax = ejes[i, j]
            q = datos.query('protocolo == @p and segmento == @campo').pivot(index='variante', columns='valor', values='MAE_N')
            q = q.reindex(['completo', 'sin_volumenes', 'sin_bloque'])
            ax.imshow(q, cmap='YlOrBr', vmin=0, vmax=maximo, aspect='auto')
            for a in range(len(q)):
                for b in range(len(q.columns)):
                    v = q.iloc[a, b]
                    ax.text(b, a, numero(v), ha='center', va='center', color='white' if v > maximo*.65 else '#222')
            ax.set(xticks=range(len(q.columns)), xticklabels=[numero(v, 0 if campo == 'celdas_y' else 1) for v in q.columns],
                   yticks=range(len(q)), yticklabels=[NOMBRES[v] for v in q.index] if j == 0 else [],
                   title=NOMBRES[campo]+(' [mm]' if campo != 'celdas_y' else ''), xlabel=PROTO[p])
    fig.suptitle('MAE por segmento [N] · color más oscuro indica mayor error', y=1.02)
    fig.tight_layout(); guardar(fig, 'errores_segmentos')


def interpretar_segmentos(segmentos):
    frases = []
    for p in PROTO:
        q = segmentos.query('protocolo == @p and variante == "completo" and segmento == "celdas_y"')
        peor = q.sort_values('MAE_N', ascending=False).iloc[0]
        frases.append(f'**{PROTO[p]}:** el mayor MAE por nivel del modelo completo aparece en **Y = {int(peor.valor)}**, '
                      f'con **{numero(peor.MAE_N)} N** y sesgo **{numero(peor.sesgo_N)} N**.')
    interpretar('\n\n'.join(frases)+'\n\nEstos cortes se definieron antes del cálculo. Ayudan a localizar fallos, '
        'pero no demuestran que cada dimensión los cause; los segmentos comparten registros y condiciones geométricas.')


def diagnostico(pares):
    fig, ejes = plt.subplots(2, 2, figsize=(12, 8))
    for j, p in enumerate(PROTO):
        q = pares.query('protocolo == @p and variante == "completo"')
        for nivel, g in q.groupby('celdas_y'):
            ejes[0, j].scatter(g.observado_N, g.predicho_N, label=f'Y = {int(nivel)}', s=35)
            ejes[1, j].scatter(g.observado_N, g.residuo_N, label=f'Y = {int(nivel)}', s=35)
        limites = [min(q.observado_N.min(), q.predicho_N.min())-8,
                   max(q.observado_N.max(), q.predicho_N.max())+8]
        ejes[0, j].plot(limites, limites, '--', color='#777', linewidth=1)
        peor = q.loc[q.error_N.idxmax()]
        ejes[1, j].annotate(f'Caso {int(peor.caso)}\nResiduo: {numero(peor.residuo_N)} N',
            (peor.observado_N, peor.residuo_N), xytext=(.16, .90) if j == 0 else (.56, .27),
            textcoords='axes fraction', ha='left', fontsize=8,
            arrowprops={'arrowstyle': '-', 'color': '#555'})
        ejes[0, j].set(title=PROTO[p], xlabel='Carga observada [N]', ylabel='Carga predicha [N]')
        ejes[1, j].axhline(0, color='#777', linestyle='--')
        ejes[1, j].set(xlabel='Carga observada [N]', ylabel='Predicción − observación [N]')
        ejes[0, j].legend(fontsize=8); ejes[1, j].margins(y=.25)
    fig.tight_layout(); guardar(fig, 'diagnostico_errores')


def interpretar_errores(pares):
    frases = []
    for p in PROTO:
        q = pares.query('protocolo == @p and variante == "completo"')
        peor = q.loc[q.error_N.idxmax()]
        frases.append(f'**{PROTO[p]}:** el caso {int(peor.caso)} tiene carga observada **{numero(peor.observado_N)} N** '
            f'y predicha **{numero(peor.predicho_N)} N**; error absoluto **{numero(peor.error_N)} N**. '
            f'El sesgo agregado es **{numero(q.residuo_N.mean())} N**.')
    interpretar('\n\n'.join(frases)+'\n\nLos casos se conservan. Un residuo grande no prueba un error de medición. '
        'Las discrepancias de geometría y definición del evento siguen pendientes de aclaración con los investigadores.')


def semillas(metricas):
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, p in zip(ejes, PROTO):
        q = metricas.query('protocolo == @p').pivot(index='variante', columns='semilla', values='MAE_N').loc[VARIANTES]
        maximo = q.to_numpy().max()
        ax.imshow(q, cmap='Blues', vmin=0, vmax=maximo*1.2, aspect='auto')
        for i in range(len(q)):
            for j in range(len(q.columns)):
                ax.text(j, i, numero(q.iloc[i,j]), ha='center', va='center',
                        color='white' if q.iloc[i,j] > maximo*.75 else '#222')
        ax.set(xticks=range(len(q.columns)), xticklabels=q.columns.astype(str), title=PROTO[p],
               yticks=range(len(q)), yticklabels=[NOMBRES[v] for v in q.index], xlabel='Semilla · valores de MAE [N]')
    fig.tight_layout(); guardar(fig, 'sensibilidad_semillas')


def faltantes(resumen):
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, p in zip(ejes, PROTO):
        q = resumen.query('protocolo == @p')
        x = q.tasa.to_numpy()*100
        ax.fill_between(x, q.p05_N, q.p95_N, color=COLORES[0], alpha=.15, label='P05–P95 de las simulaciones')
        ax.plot(x, q.MAE_N, marker='o', color=COLORES[0], label='MAE medio')
        for a, b in zip(x, q.MAE_N):
            ax.annotate(numero(b), (a, b), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
        ax.set(title=PROTO[p], xlabel='Probabilidad de ausencia por entrada seleccionada [%]', ylabel='MAE [N]')
        ax.margins(y=.3); ax.legend(fontsize=8)
    fig.tight_layout(); guardar(fig, 'robustez_faltantes')


def interpretar_robustez(resumen):
    frases = []
    for p in PROTO:
        q = resumen.query('protocolo == @p').sort_values('tasa'); r = q.iloc[-1]
        frases.append(f'**{PROTO[p]}:** con probabilidad de ausencia de {numero(r.tasa*100, 0)} %, '
            f'el MAE medio es **{numero(r.MAE_N)} N**; cambio **{numero(r.delta_MAE_N)} N** frente al original.')
    interpretar('\n\n'.join(frases)+'\n\nEl efecto reducido se limita a las dimensiones perturbadas y al imputador utilizado. '
        'No demuestra tolerancia a perder la arquitectura, a otros mecanismos de ausencia ni a ruido de medición real. '
        'Una reducción accidental del error bajo perturbación no justifica eliminar datos.')


def conclusiones(estudio):
    m = estudio.tablas['metricas'].set_index(['protocolo', 'variante'])
    h = estudio.tablas['contribucion'].query('contraste_H3').iloc[0]
    base = m.loc[('configuracion', 'completo')].MAE_N
    reducido = m.loc[('configuracion', 'sin_volumenes')].MAE_N
    base_y = m.loc[('familia', 'completo')].MAE_N
    reducido_y = m.loc[('familia', 'sin_volumenes')].MAE_N
    media = m.loc[('configuracion', 'media_nivel')].MAE_N
    arquitectura = estudio.tablas['contribucion'].query(
        "protocolo == 'configuracion' and bloque == 'arquitectura'").iloc[0]
    niveles = estudio.tablas['segmentos'].query("variante == 'completo' and segmento == 'celdas_y'")
    peor_config = niveles.query("protocolo == 'configuracion'").sort_values('MAE_N', ascending=False).iloc[0]
    peor_familia = niveles.query("protocolo == 'familia'").sort_values('MAE_N', ascending=False).iloc[0]
    faltantes = estudio.tablas['robustez'].query("protocolo == 'configuracion'").sort_values('tasa').iloc[-1]
    return '\n\n'.join([
        f'1. **La exploración identifica una representación más sencilla.** Al retirar volúmenes, el MAE pasa de **{numero(base)} a {numero(reducido)} N** por configuración y de **{numero(base_y)} a {numero(reducido_y)} N** con Y ausente. Esta comparación modifica las entradas y conserva el algoritmo; su aporte es orientar la simplificación geométrica.',
        f'2. **La mejora parcial no basta para sustituir la referencia.** La media por nivel obtiene **{numero(media)} N** por configuración. '+('Alguna variante cumple la regla propuesta, pero requiere confirmación independiente.' if estudio.tablas['decisiones'].proponer_sustitucion.any() else 'Ninguna variante cumple toda la regla propuesta; retirar volúmenes tampoco alcanza la reducción principal de 1 N. Se conserva el modelo de referencia y la versión simplificada queda como candidata.')+' No se demuestra superioridad general frente a las referencias de la tesis.',
        f'3. **El bloque conjunto merece prioridad de medición y estudio físico.** Su retirada aumenta el MAE **{numero(h.delta_ablacion_N)} N** y su permutación **{numero(h.delta_permutacion_N)} N**. El contraste {"es compatible exploratoriamente con" if h.cumple_umbral else "no satisface"} el criterio de H3. La prioridad corresponde al bloque; no establece qué modificación física aumentaría la resistencia ni ordena causalmente sus componentes.',
        f'4. **Importancia y necesidad de una entrada no son equivalentes.** Para arquitectura sola, la ablación cambia el MAE **{numero(arquitectura.delta_ablacion_N)} N**, mientras la permutación lo cambia **{numero(arquitectura.delta_permutacion_N)} N** por configuración. El reajuste puede recuperar información mediante otras variables asociadas. Para la tesis, esto justifica contrastar permutación y ablación antes de declarar una característica indispensable.',
        f'5. **El análisis por grupos delimita el dominio de uso.** El mayor MAE por nivel aparece en **Y = {int(peor_config.valor)} ({numero(peor_config.MAE_N)} N)** al reservar configuraciones, y en **Y = {int(peor_familia.valor)} ({numero(peor_familia.MAE_N)} N)** al excluir un nivel. El promedio global oculta dificultades distintas; las futuras validaciones deben cubrir las arquitecturas donde se concentra el error.',
        '6. **La calidad y definición de las entradas siguen condicionando la interpretación.** Se conservaron los valores curados y los casos de mayor error. Las discrepancias entre fuentes y la identificación del evento de inicio de fractura requieren aclaración experimental; un residuo alto no justifica borrar una probeta o cambiar su carga. La prioridad documental es resolver esas definiciones antes de atribuir el error a un fenómeno mecánico.',
        f'7. **La reproducibilidad observada tiene un alcance concreto.** Las semillas produjeron el mismo MAE con la receta determinista utilizada. Con probabilidad de ausencia de **{numero(faltantes.tasa*100, 0)} %** en las dimensiones seleccionadas, el MAE principal medio fue **{numero(faltantes.MAE_N)} N**. Esto describe esta receta y esta perturbación; no prueba estabilidad entre campañas ni tolerancia a perder el bloque arquitectónico.',
        '8. **El aporte a la tesis es evidencia exploratoria trazable.** Los resultados permiten priorizar el bloque físico, proponer una simplificación y localizar fallos sin forzar una mejora general. La campaña ya fue explorada: queda pendiente confirmar las decisiones con ensayos independientes compatibles. H2, sobre cuatro variables seleccionadas internamente, no se volvió a evaluar y no se declara satisfecha en este sprint.',
    ])
