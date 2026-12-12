"""Carga verificada y controles heredados; sin dependencias de otros sprints.

Conserva el orden, las huellas y los contratos del análisis publicado en 92308c4.
"""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
RAIZ = Path(__file__).resolve().parents[1]
TARGET = "First_Failure_Load_N"


GEOMETRY = ["n_cells_Y", "Fiber_height", "Fiber_base", "Fiber_total_length",
            "Fiber_total_volume", "Pivot_height", "Pivot_radius",
            "Pivot_total_number", "Pivot_total_volume", "Sample_total_volume"]


NOMBRES = dict(zip(GEOMETRY, ["celdas_y", "altura_fibra", "ancho_fibra", "longitud_fibras",
    "volumen_fibras", "altura_pivote", "radio_pivote", "numero_pivotes", "volumen_pivotes", "volumen_probeta"]))


ETIQUETAS = {"celdas_y":"Celdas Y", "altura_fibra":"Altura de fibra", "ancho_fibra":"Ancho de fibra",
    "longitud_fibras":"Longitud total de fibras", "volumen_fibras":"Volumen de fibras",
    "altura_pivote":"Altura de pivote", "radio_pivote":"Radio de pivote", "numero_pivotes":"Número de pivotes",
    "volumen_pivotes":"Volumen de pivotes", "volumen_probeta":"Volumen de probeta",
    "momento_h3":"Momento bh³/12", "momento_b3":"Momento hb³/12", "area_fibra":"Área de fibra",
    "aspecto_fibra":"Aspecto h/b"}


class GeometryContract(TransformerMixin, BaseEstimator):
    """Rechaza respuestas, identificadores, infinitos y geometrías no positivas.

    Se admiten NaN en transform para imputación con estadísticas de entrenamiento.
    Una columna completamente ausente en entrenamiento no permite estimar mediana.
    """
    def _validate(self, X):
        if not isinstance(X, pd.DataFrame) or set(X.columns) != set(GEOMETRY) or X.columns.duplicated().any():
            raise ValueError("Se requieren exclusivamente las columnas geométricas autorizadas; sin target ni identificadores.")
        x = X[GEOMETRY].apply(pd.to_numeric, errors="raise").astype(float)
        a = x.to_numpy()
        if np.isinf(a).any() or (a <= 0).any():
            raise ValueError("La geometría debe ser positiva y finita, o NaN para imputación.")
        for col in ["n_cells_Y", "Pivot_total_number"]:
            v = x[col].dropna().to_numpy()
            if not np.equal(v, np.floor(v)).all():
                raise ValueError("Los conteos geométricos deben ser enteros.")
        return x

    def fit(self, X, y=None):
        x = self._validate(X)
        if x.isna().all().any():
            raise ValueError("Una entrada carece de observaciones en entrenamiento.")
        self.feature_names_in_ = np.array(GEOMETRY, dtype=object)
        self.n_features_in_ = len(GEOMETRY)
        return self

    def transform(self, X):
        check_is_fitted(self)
        return self._validate(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.feature_names_in_.copy()


class ContratoEspanol(TransformerMixin, BaseEstimator):
    """Adaptador de nombres; reutiliza el contrato geométrico histórico."""
    def fit(self, X, y=None):
        self.contrato_ = GeometryContract().fit(X.rename(columns={v:k for k,v in NOMBRES.items()}))
        self.feature_names_in_ = np.array(list(NOMBRES.values()))
        return self

    def transform(self, X):
        check_is_fitted(self, "contrato_")
        return self.contrato_.transform(X.rename(columns={v:k for k,v in NOMBRES.items()})).rename(columns=NOMBRES)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def nominal_groups(frame, columns):
    if frame[columns].isna().any().any():
        raise ValueError("No se pueden verificar grupos nominales con claves ausentes.")
    return frame[columns].apply(lambda row: "|".join(format(float(v), ".12g") for v in row), axis=1)


def validar_particiones(datos, particiones, grupos, registros):
    """Exige exactamente los grupos y casos documentados, con cobertura OOF única."""
    if set(particiones) != {"configuracion", "familia"} or set(grupos) != set(particiones):
        raise ValueError("Se requieren los dos protocolos compartidos: configuración y familia.")
    claves = [(r["protocolo"], r["fold"]) for r in registros]
    esperadas = {(p, i) for p, partes in particiones.items() for i in range(1, len(partes) + 1)}
    if len(claves) != len(set(claves)) or set(claves) != esperadas:
        raise ValueError("Los registros no coinciden con las particiones compartidas.")
    registro_por_clave = dict(zip(claves, registros))
    for protocolo, partes in particiones.items():
        vistos = []
        if len(grupos[protocolo]) != len(datos):
            raise ValueError("Los grupos no se corresponden con las filas de datos.")
        for numero, (entrena, prueba) in enumerate(partes, 1):
            entrena, prueba = np.asarray(entrena), np.asarray(prueba)
            if not len(entrena) or not len(prueba):
                raise ValueError("Cada partición requiere entrenamiento y evaluación.")
            if not np.issubdtype(entrena.dtype, np.integer) or not np.issubdtype(prueba.dtype, np.integer):
                raise ValueError("Las particiones deben contener posiciones enteras.")
            if len(set(entrena)) != len(entrena) or len(set(prueba)) != len(prueba):
                raise ValueError("Una partición repite posiciones.")
            if set(entrena) & set(prueba) or set(entrena) | set(prueba) != set(range(len(datos))):
                raise ValueError("La partición no separa completamente entrenamiento y evaluación.")
            grupo_entrena = set(grupos[protocolo].iloc[entrena])
            grupo_prueba = set(grupos[protocolo].iloc[prueba])
            if grupo_entrena & grupo_prueba or len(grupo_prueba) != 1:
                raise ValueError("Hay fuga por grupo o no se excluye un grupo completo.")
            registro = registro_por_clave[(protocolo, numero)]
            if (datos.iloc[entrena].Case_n.astype(int).tolist() != registro["train_cases"] or
                    datos.iloc[prueba].Case_n.astype(int).tolist() != registro["test_cases"] or
                    str(grupos[protocolo].iloc[prueba[0]]) != registro["grupo_excluido"] or
                    len(entrena) != registro["n_train"] or len(prueba) != registro["n_test"]):
                raise ValueError("Los casos de las particiones difieren de los registros compartidos.")
            vistos.extend(prueba.tolist())
        if sorted(vistos) != list(range(len(datos))):
            raise ValueError("Cada caso debe evaluarse exactamente una vez por protocolo.")


def metricas(observada, predicha):
    return {"MAE_N":float(mean_absolute_error(observada, predicha)),
            "RMSE_N":float(np.sqrt(mean_squared_error(observada, predicha))),
            "R2":float(r2_score(observada, predicha)) if len(observada)>1 and np.ptp(observada)>0 else np.nan,
            "sesgo_N":float(np.mean(np.asarray(predicha)-np.asarray(observada)))}


def guardar_json(ruta, valor):
    def serializable(v):
        if isinstance(v, dict): return {k:serializable(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)): return [serializable(x) for x in v]
        if isinstance(v, np.generic): return serializable(v.item())
        if isinstance(v, float) and not np.isfinite(v): return str(v)
        return v
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(serializable(valor), ensure_ascii=False, indent=2, allow_nan=False,
        default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding="utf8")


def cargar_estudio():
    """Recupera las mismas entradas y reservas, sin recalcular la curaduría."""
    fuentes = {
        'data/processed/preliminary/model_table.csv': '2d0a17f54bdc6a6361aaa6e25a57cf67775c7d47a5e2adefb408f114defa21f8',
        'reports/feature_engineering/particiones.json': '763f20193cd8c58beeb471bc2024015588068a48a1cc0540c0b10ee25ff61e59',
    }
    for ruta, esperado in fuentes.items():
        if sha256((RAIZ/ruta).read_bytes()).hexdigest() != esperado:
            raise ValueError(f'La entrada histórica ha cambiado: {ruta}')
    tabla = pd.read_csv(RAIZ/'data/processed/preliminary/model_table.csv').sort_values('Case_n').reset_index(drop=True)
    if tabla.Case_n.isna().any() or tabla.Case_n.duplicated().any():
        raise ValueError('Los identificadores deben ser únicos y estar presentes.')
    if tabla[TARGET].isna().any() or not np.isfinite(tabla[TARGET]).all() or (tabla[TARGET] <= 0).any():
        raise ValueError('La carga debe ser observada, finita y positiva; no se imputa ni filtra.')
    GeometryContract().fit(tabla[GEOMETRY])
    registros = json.loads((RAIZ/'reports/feature_engineering/particiones.json').read_text(encoding='utf-8'))
    grupos = {'configuracion': nominal_groups(tabla, ['n_cells_Y','Fiber_height','Pivot_height']),
              'familia': tabla.n_cells_Y.astype(int).astype(str)}
    posiciones = {int(caso): i for i, caso in enumerate(tabla.Case_n)}
    reservas = {p: [] for p in ['configuracion','familia']}
    for protocolo in reservas:
        for registro in sorted((r for r in registros if r['protocolo']==protocolo), key=lambda r:r['fold']):
            reservas[protocolo].append(tuple(np.array([posiciones[c] for c in registro[k]], dtype=int)
                                              for k in ['train_cases','test_cases']))
    validar_particiones(tabla, reservas, grupos, registros)
    X = tabla.set_index('Case_n')[GEOMETRY].rename(columns=NOMBRES)
    y = pd.Series(tabla[TARGET].to_numpy(dtype=float), index=X.index, name='carga_primera_falla_N')
    return tabla, X, y, reservas, grupos
