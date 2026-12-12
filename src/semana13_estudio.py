"""Ablación y diagnósticos del sprint 13; las evidencias previas son de solo lectura."""
from pathlib import Path
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from .avance_tesis import cargar_estudio, ContratoEspanol, metricas, guardar_json

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / 'reports/semana13'
VARIANTES = ['completo', 'sin_arquitectura', 'sin_volumenes', 'sin_bloque']


class SeleccionarColumnas(TransformerMixin, BaseEstimator):
    def __init__(self, columnas):
        self.columnas = columnas

    def fit(self, X, y=None):
        if not set(self.columnas).issubset(X.columns):
            raise ValueError('Faltan entradas declaradas')
        self.feature_names_in_ = np.asarray(self.columnas, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self)
        return X.loc[:, self.columnas].copy()

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.copy()


def crear_modelo(columnas, parametros, semilla):
    return Pipeline([
        ('contrato', ContratoEspanol()),
        ('columnas', SeleccionarColumnas(columnas)),
        ('imputacion', SimpleImputer(strategy='median', keep_empty_features=True)
         .set_output(transform='pandas')),
        ('varianza', VarianceThreshold()),
        ('modelo', XGBRegressor(**parametros, random_state=semilla)),
    ])


def resumir(datos, claves):
    return pd.DataFrame([
        {**dict(zip(claves, clave if isinstance(clave, tuple) else (clave,))),
         **metricas(g.observado_N, g.predicho_N)}
        for clave, g in datos.groupby(claves, sort=False, dropna=False)
    ])


class Estudio13:
    def __init__(self, configuracion):
        self.config = configuracion
        self.tabla, self.X, self.y, self.reservas, self.grupos = cargar_estudio()
        self.y = self.y.rename('carga_inicio_fractura_N')
        self.bloques = {k: list(v) for k, v in configuracion['bloques'].items()}
        self.bloques['arquitectura_y_volumenes'] = sum(self.bloques.values(), [])
        eliminar = {'completo': [], 'sin_arquitectura': self.bloques['arquitectura'],
                    'sin_volumenes': self.bloques['volumenes'],
                    'sin_bloque': self.bloques['arquitectura_y_volumenes']}
        self.columnas = {v: [c for c in self.X if c not in quitar]
                         for v, quitar in eliminar.items()}
        self.filas, self.ajustes, self.auditoria, self.avisos = [], [], [], []
        self.modelos = {}
        self.tablas = {}
        SALIDA.mkdir(parents=True, exist_ok=True)

    def registrar_prediccion(self, protocolo, pliegue, variante, semilla, indices, pred):
        if not np.isfinite(pred).all():
            raise ValueError('Predicción no finita')
        for i, valor in zip(indices, pred):
            self.filas.append({'protocolo': protocolo, 'pliegue': pliegue,
                'variante': variante, 'semilla': semilla, 'caso': int(self.X.index[i]),
                'observado_N': float(self.y.iloc[i]), 'predicho_N': float(valor)})

    def entrenar(self, semillas=None, mostrar_progreso=False):
        semillas = semillas or [self.config['semilla_principal'], *self.config['semillas_sensibilidad']]
        with threadpool_limits(limits=1):
            for semilla in semillas:
                for protocolo, particiones in self.reservas.items():
                    for pliegue, (tr, te) in enumerate(particiones, 1):
                        assert not set(tr) & set(te)
                        assert not set(self.grupos[protocolo].iloc[tr]) & set(self.grupos[protocolo].iloc[te])
                        for variante, columnas in self.columnas.items():
                            inicio = time.perf_counter()
                            modelo = crear_modelo(columnas, self.config['parametros'], semilla)
                            with warnings.catch_warnings(record=True) as avisos:
                                warnings.simplefilter('always')
                                modelo.fit(self.X.iloc[tr], self.y.iloc[tr])
                            pred = modelo.predict(self.X.iloc[te])
                            self.registrar_prediccion(protocolo, pliegue, variante, semilla, te, pred)
                            usadas = np.asarray(columnas)[modelo.named_steps['varianza'].get_support()].tolist()
                            np.testing.assert_allclose(modelo.named_steps['imputacion'].statistics_,
                                                       self.X.iloc[tr][columnas].median())
                            self.auditoria.append({'protocolo': protocolo, 'pliegue': pliegue,
                                'variante': variante, 'semilla': semilla,
                                'entrenamiento': self.X.index[tr].astype(int).tolist(),
                                'reserva': self.X.index[te].astype(int).tolist(),
                                'entradas': columnas, 'entradas_efectivas': usadas,
                                'medianas_entrenamiento': modelo.named_steps['imputacion'].statistics_.tolist()})
                            self.avisos.extend({'protocolo': protocolo, 'pliegue': pliegue,
                                'variante': variante, 'mensaje': str(a.message)} for a in avisos)
                            self.ajustes.append({'protocolo': protocolo, 'pliegue': pliegue,
                                'variante': variante, 'semilla': semilla,
                                'MAE_train_N': float(np.mean(abs(modelo.predict(self.X.iloc[tr])-self.y.iloc[tr]))),
                                'MAE_reserva_N': float(np.mean(abs(pred-self.y.iloc[te]))),
                                'tiempo_s': time.perf_counter()-inicio})
                            if semilla == self.config['semilla_principal']:
                                self.modelos[protocolo, pliegue, variante] = modelo
                    if mostrar_progreso:
                        print(f'Ajustes completados: {protocolo}, semilla {semilla}', flush=True)
        self.predicciones = pd.DataFrame(self.filas)
        self.tablas['metricas_semillas'] = resumir(self.predicciones, ['protocolo', 'variante', 'semilla'])
        self.tablas['ajustes'] = pd.DataFrame(self.ajustes)
        self.tablas['predicciones'] = self.predicciones.copy()
        self.guardar()

    def referencias(self):
        principal = self.config['semilla_principal']
        for protocolo, partes in self.reservas.items():
            for pliegue, (tr, te) in enumerate(partes, 1):
                medias = pd.DataFrame({'nivel': self.X.iloc[tr].celdas_y,
                                      'carga': self.y.iloc[tr]}).groupby('nivel').carga.mean()
                pred = self.X.iloc[te].celdas_y.map(medias).fillna(self.y.iloc[tr].mean())
                self.registrar_prediccion(protocolo, pliegue, 'media_nivel', principal, te, pred)
                self.registrar_prediccion(protocolo, pliegue, 'mediana', principal, te,
                                         np.repeat(self.y.iloc[tr].median(), len(te)))
        self.predicciones = pd.DataFrame(self.filas)
        self.principal = self.predicciones.query('semilla == @principal').copy()
        historico = pd.read_csv(RAIZ/'reports/semana12/predicciones.csv')
        diferencias = []
        for actual, anterior in [('completo', 'XGB_A_inicial'), ('media_nivel', 'Media_por_nivel')]:
            a = self.principal.query('variante == @actual')
            b = historico.query('procedimiento == @anterior')
            q = a.merge(b, on=['protocolo', 'pliegue', 'caso'], suffixes=('', '_previo'), validate='one_to_one')
            assert len(q) == len(a) == len(b)
            np.testing.assert_allclose(q.observado_N, q.observado_N_previo, atol=1e-10)
            np.testing.assert_allclose(q.predicho_N, q.predicho_N_previo, atol=1e-7, rtol=1e-8)
            diferencias.append({'referencia': actual,
                                'max_diferencia_prediccion_N': float(abs(q.predicho_N-q.predicho_N_previo).max())})
        self.tablas['reproduccion'] = pd.DataFrame(diferencias)
        self.tablas['predicciones'] = self.predicciones
        self.tablas['metricas'] = resumir(self.principal, ['protocolo', 'variante'])
        self.tablas['metricas_reservas'] = resumir(self.principal, ['protocolo', 'variante', 'pliegue'])
        claves = ['protocolo', 'pliegue', 'caso']
        base = self.principal.query("variante == 'completo'")[claves+['predicho_N']]
        pares = self.principal.merge(base, on=claves, suffixes=('', '_completo'), validate='many_to_one')
        pares['error_N'] = abs(pares.predicho_N-pares.observado_N)
        pares['error_completo_N'] = abs(pares.predicho_N_completo-pares.observado_N)
        pares['delta_error_N'] = pares.error_N-pares.error_completo_N
        pares['residuo_N'] = pares.predicho_N-pares.observado_N
        pares = pares.merge(self.X.reset_index().rename(columns={self.X.index.name: 'caso'}),
                            on='caso', validate='many_to_one')
        self.pares = pares
        self.tablas['errores_emparejados'] = pares
        segmentos = []
        for campo in self.config['segmentos']:
            for (protocolo, variante, valor), g in pares.groupby(['protocolo', 'variante', campo]):
                segmentos.append({'protocolo': protocolo, 'variante': variante, 'segmento': campo,
                    'valor': valor, 'soporte': len(g), **metricas(g.observado_N, g.predicho_N),
                    'delta_MAE_N': float(g.delta_error_N.mean())})
        self.tablas['segmentos'] = pd.DataFrame(segmentos)
        casos = pares[pares.variante.isin(['completo', 'sin_bloque'])].sort_values(
            ['protocolo', 'variante', 'error_N'], ascending=[True, True, False])
        self.tablas['casos_error'] = casos.groupby(['protocolo', 'variante'], sort=False).head(3)
        self.guardar()

    def permutar(self, mostrar_progreso=False):
        rep = self.config['repeticiones_permutacion']
        bloques = {**{c: [c] for c in self.X}, **self.bloques}
        filas = []
        for modo in ['global', 'dentro_Y']:
            rng = np.random.default_rng(self.config['semilla_permutacion'])
            donantes = np.tile(np.arange(len(self.X)), (rep, 1))
            for r in range(rep):
                if modo == 'global':
                    donantes[r] = rng.permutation(len(self.X))
                else:
                    for nivel in sorted(self.X.celdas_y.unique()):
                        ids = np.flatnonzero(self.X.celdas_y.eq(nivel))
                        donantes[r, ids] = rng.permutation(ids)
            for protocolo, partes in self.reservas.items():
                error = self.tablas['metricas'].query("protocolo == @protocolo and variante == 'completo'").MAE_N.iloc[0]
                for bloque, columnas in bloques.items():
                    pred = np.full((rep, len(self.X)), np.nan)
                    for pliegue, (_, te) in enumerate(partes, 1):
                        alterada = self.X.iloc[np.tile(te, rep)].copy()
                        alterada.loc[:, columnas] = self.X.iloc[donantes[:, te].ravel()][columnas].to_numpy()
                        p = self.modelos[protocolo, pliegue, 'completo'].predict(alterada)
                        pred[:, te] = p.reshape(rep, len(te))
                    assert np.isfinite(pred).all()
                    delta = np.mean(abs(pred-self.y.to_numpy()), axis=1)-error
                    filas.extend({'protocolo': protocolo, 'modo': modo, 'bloque': bloque,
                                  'repeticion': r+1, 'delta_MAE_N': float(v)} for r, v in enumerate(delta))
                if mostrar_progreso:
                    print(f'Permutación completada: {protocolo}, {modo}', flush=True)
        detalle = pd.DataFrame(filas)
        self.tablas['permutacion_repeticiones'] = detalle
        self.tablas['permutacion'] = detalle.groupby(['protocolo', 'modo', 'bloque']).agg(
            delta_MAE_N=('delta_MAE_N', 'mean'), desviacion_N=('delta_MAE_N', 'std'),
            p05_N=('delta_MAE_N', lambda s: s.quantile(.05)),
            p95_N=('delta_MAE_N', lambda s: s.quantile(.95))).reset_index()
        self.guardar()

    def robustez(self):
        rep = self.config['repeticiones_faltantes']
        columnas = self.config['columnas_faltantes']
        uniformes = np.random.default_rng(self.config['semilla_faltantes']).random((rep, len(self.X), len(columnas)))
        filas = []
        for tasa in self.config['tasas_faltantes']:
            mascara = uniformes < tasa
            for protocolo, partes in self.reservas.items():
                pred = np.full((rep, len(self.X)), np.nan)
                for pliegue, (_, te) in enumerate(partes, 1):
                    alterada = self.X.iloc[np.tile(te, rep)].copy()
                    valores = alterada[columnas].to_numpy()
                    valores[mascara[:, te, :].reshape(-1, len(columnas))] = np.nan
                    alterada.loc[:, columnas] = valores
                    p = self.modelos[protocolo, pliegue, 'completo'].predict(alterada)
                    pred[:, te] = p.reshape(rep, len(te))
                error = self.tablas['metricas'].query("protocolo == @protocolo and variante == 'completo'").MAE_N.iloc[0]
                for i in range(rep):
                    medidas = metricas(self.y, pred[i])
                    if tasa == 0:
                        np.testing.assert_allclose(medidas['MAE_N'], error)
                    filas.append({'protocolo': protocolo, 'tasa': tasa, 'repeticion': i+1,
                        'tasa_realizada': float(mascara[i].mean()), **medidas,
                        'delta_MAE_N': medidas['MAE_N']-error})
        detalle = pd.DataFrame(filas)
        self.tablas['faltantes_repeticiones'] = detalle
        self.tablas['robustez'] = detalle.groupby(['protocolo', 'tasa']).agg(
            MAE_N=('MAE_N', 'mean'), RMSE_N=('RMSE_N', 'mean'), sesgo_N=('sesgo_N', 'mean'),
            delta_MAE_N=('delta_MAE_N', 'mean'), desviacion_N=('MAE_N', 'std'),
            p05_N=('MAE_N', lambda s: s.quantile(.05)), p95_N=('MAE_N', lambda s: s.quantile(.95))).reset_index()
        self.guardar()

    def concluir(self):
        m = self.tablas['metricas'].set_index(['protocolo', 'variante'])
        filas = []
        for protocolo in self.reservas:
            for bloque, variante in [('arquitectura', 'sin_arquitectura'),
                                    ('volumenes', 'sin_volumenes'), ('arquitectura_y_volumenes', 'sin_bloque')]:
                delta = m.loc[(protocolo, variante), 'MAE_N']-m.loc[(protocolo, 'completo'), 'MAE_N']
                perm = self.tablas['permutacion'].query('protocolo == @protocolo and bloque == @bloque and modo == "global"').iloc[0]
                filas.append({'protocolo': protocolo, 'bloque': bloque, 'delta_ablacion_N': delta,
                    'delta_permutacion_N': perm.delta_MAE_N,
                    'cumple_umbral': bool(delta >= self.config['umbral_MAE_N'] and perm.delta_MAE_N >= self.config['umbral_MAE_N']),
                    'contraste_H3': protocolo == 'configuracion' and bloque == 'arquitectura_y_volumenes'})
        self.tablas['contribucion'] = pd.DataFrame(filas)
        decisiones = []
        for variante in VARIANTES[1:]:
            v = m.loc['configuracion', variante]
            b, simple = m.loc['configuracion', 'completo'], m.loc['configuracion', 'media_nivel']
            delta_y = m.loc['familia', variante].MAE_N-m.loc['familia', 'completo'].MAE_N
            cumple = (v.MAE_N <= b.MAE_N-self.config['umbral_MAE_N'] and
                      v.MAE_N <= simple.MAE_N-self.config['umbral_MAE_N'] and
                      v.RMSE_N <= min(b.RMSE_N, simple.RMSE_N) and delta_y <= 0)
            decisiones.append({'variante': variante, 'delta_MAE_completo_N': v.MAE_N-b.MAE_N,
                'delta_MAE_media_N': v.MAE_N-simple.MAE_N, 'delta_MAE_familia_N': delta_y,
                'proponer_sustitucion': bool(cumple)})
        self.tablas['decisiones'] = pd.DataFrame(decisiones)
        self.guardar()

    def verificar(self):
        for _, g in self.predicciones.groupby(['protocolo', 'variante', 'semilla']):
            assert g.caso.is_unique and set(g.caso) == set(self.X.index)
        for registro in self.auditoria:
            assert not set(registro['entrenamiento']) & set(registro['reserva'])
            assert set(registro['entradas_efectivas']).issubset(self.columnas[registro['variante']])
        for (protocolo, variante, segmento), g in self.tablas['segmentos'].groupby(['protocolo', 'variante', 'segmento']):
            esperado = self.tablas['metricas'].query('protocolo == @protocolo and variante == @variante').MAE_N.iloc[0]
            np.testing.assert_allclose(np.average(g.MAE_N, weights=g.soporte), esperado)
        control = {'reservas_disjuntas': True, 'referencias_reproducidas': True,
                   'predicciones_completas_y_finitas': True, 'segmentos_reconcilian_MAE': True,
                   'imputacion_solo_entrenamiento': True, 'sin_busqueda_de_hiperparametros': True,
                   'avisos': self.avisos}
        guardar_json(SALIDA/'verificacion.json', control)
        return control

    def guardar(self):
        for nombre, tabla in self.tablas.items():
            tabla.to_csv(SALIDA/(nombre+'.csv'), index=False)
        guardar_json(SALIDA/'auditoria.json', self.auditoria)
        guardar_json(SALIDA/'configuracion_ejecutada.json', self.config)
