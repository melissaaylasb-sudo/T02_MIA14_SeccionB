"""Cálculo del avance: selección y búsquedas restringidas al entrenamiento.

Los resultados nuevos se guardan en reports/avance_tesis. No modifica antecedentes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="IProgress not found.*")
    import optuna
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from .parcial_arboles import load_study, PARAMETERS, run_baselines, run_tuning
from .ajuste_modelos import inner_splits
from .feature_engineering import GeometryContract
from .transformaciones_eda import GEOMETRY, geometry_features
from .importar_matlab import load_matlab_samples

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "reports/avance_tesis"
NOMBRES = dict(zip(GEOMETRY, ["celdas_y", "altura_fibra", "ancho_fibra", "longitud_fibras",
    "volumen_fibras", "altura_pivote", "radio_pivote", "numero_pivotes", "volumen_pivotes", "volumen_probeta"]))
ETIQUETAS = {"celdas_y":"Celdas Y", "altura_fibra":"Altura de fibra", "ancho_fibra":"Ancho de fibra",
    "longitud_fibras":"Longitud total de fibras", "volumen_fibras":"Volumen de fibras",
    "altura_pivote":"Altura de pivote", "radio_pivote":"Radio de pivote", "numero_pivotes":"Número de pivotes",
    "volumen_pivotes":"Volumen de pivotes", "volumen_probeta":"Volumen de probeta",
    "momento_h3":"Momento bh³/12", "momento_b3":"Momento hb³/12", "area_fibra":"Área de fibra",
    "aspecto_fibra":"Aspecto h/b"}


def huella(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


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


def parametros_efectivos(modelo):
    """Lee la receta realmente utilizada, incluidos los valores predeterminados."""
    estimador = modelo.named_steps["modelo"]
    if isinstance(estimador, XGBRegressor):
        configuracion = json.loads(estimador.get_booster().save_config())
        arbol = configuracion["learner"]["gradient_booster"]["tree_train_param"]
        salida = {k:float(arbol[k]) for k in ["learning_rate", "min_child_weight", "subsample",
                                            "colsample_bytree", "reg_alpha", "reg_lambda"]}
        salida.update(n_estimators=estimador.get_booster().num_boosted_rounds(),
                      max_depth=int(arbol["max_depth"]), random_state=estimador.random_state)
        return salida
    return {k:v for k,v in estimador.get_params().items()
            if k in ["alpha", "solver", "C", "epsilon", "gamma", "kernel"]}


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


class Caracteristicas(TransformerMixin, BaseEstimator):
    def __init__(self, variante="A"):
        self.variante = variante

    def fit(self, X, y=None):
        self.columnas_ = self._construir(X).columns.to_numpy()
        return self

    def _construir(self, X):
        x = X.copy()
        derivadas = geometry_features(X.rename(columns={v:k for k,v in NOMBRES.items()}))
        if self.variante in ("B_h3", "B"):
            x["momento_h3"] = derivadas["I_fibra_bh3_mm4"]
        if self.variante in ("B_b3", "B"):
            x["momento_b3"] = derivadas["I_fibra_hb3_mm4"]
        if self.variante in ("S", "compacta"):
            x["area_fibra"] = derivadas["area_fibra_mm2"]
            x["aspecto_fibra"] = derivadas["aspecto_fibra"]
        if self.variante == "compacta":
            x = x[["celdas_y", "altura_fibra", "ancho_fibra", "altura_pivote", "area_fibra", "aspecto_fibra"]]
        if self.variante not in ("A", "B_h3", "B_b3", "B", "S", "compacta"):
            raise ValueError("Variante no declarada")
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError("Características no finitas")
        return x

    def transform(self, X):
        check_is_fitted(self, "columnas_")
        return self._construir(X)

    def get_feature_names_out(self, input_features=None):
        return self.columnas_


class BaseIndependiente(TransformerMixin, BaseEstimator):
    """Base secuencial del benchmark 04f7502, tolerancia y orden preservados."""
    def __init__(self, rtol=1e-10):
        self.rtol = rtol

    def fit(self, X, y=None):
        a = np.asarray(X, dtype=float)
        a = a - a.mean(axis=0)
        tolerancia = self.rtol * np.linalg.svd(a, compute_uv=False)[0]
        elegidas = []
        for i in range(a.shape[1]):
            if np.linalg.matrix_rank(a[:, elegidas+[i]], tol=tolerancia) > len(elegidas):
                elegidas.append(i)
        if not elegidas or np.linalg.matrix_rank(a, tol=tolerancia) != len(elegidas):
            raise ValueError("Base lineal ambigua")
        self.indices_ = np.array(elegidas)
        return self

    def transform(self, X):
        check_is_fitted(self, "indices_")
        return np.asarray(X)[:, self.indices_]


def preprocesamiento(variante, familia="XGBoost"):
    pasos = [("contrato", ContratoEspanol()),
             ("imputacion", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
             ("caracteristicas", Caracteristicas(variante)), ("varianza", VarianceThreshold())]
    if familia != "XGBoost":
        pasos.append(("escala", StandardScaler()))
    if familia == "Lineal":
        pasos.append(("base", BaseIndependiente()))
    return Pipeline(pasos)


def estimador(familia="XGBoost", parametros=None, semilla=42):
    parametros = parametros or {}
    if familia == "XGBoost":
        return XGBRegressor(**{**PARAMETERS["XGBoost"], "random_state":semilla, **parametros})
    if familia == "Lineal":
        return LinearRegression(fit_intercept=True)
    if familia == "Ridge_compacto":
        return Ridge(**{"alpha":1.0,"solver":"svd", **parametros})
    if familia == "SVR_compacto":
        return SVR(**{"kernel":"rbf","C":100.0,"epsilon":1.0,"gamma":"scale", **parametros})
    raise ValueError(familia)


def construir_modelo(familia, variante, parametros=None, semilla=42):
    return Pipeline([*preprocesamiento(variante, familia).steps,
                     ("modelo", estimador(familia, parametros, semilla))])


def metricas(observada, predicha):
    return {"MAE_N":float(mean_absolute_error(observada, predicha)),
            "RMSE_N":float(np.sqrt(mean_squared_error(observada, predicha))),
            "R2":float(r2_score(observada, predicha)) if len(observada)>1 and np.ptp(observada)>0 else np.nan,
            "sesgo_N":float(np.mean(np.asarray(predicha)-np.asarray(observada)))}


def resumir(predicciones):
    return pd.DataFrame([{"protocolo":p,"procedimiento":e,**metricas(g.observado_N,g.predicho_N)}
        for (p,e),g in predicciones.groupby(["protocolo","procedimiento"],sort=False)])


def cargar_estudio():
    tabla, x, y, reservas, grupos, registros = load_study(RAIZ)
    return tabla, x.rename(columns=NOMBRES), pd.Series(y, index=x.index, name="carga_primera_falla_N"), reservas, grupos


def auditar_datos(tabla, geometrias):
    fuente = load_matlab_samples(RAIZ/"data/raw/dati_campagna_venditti.m").set_index("Case_n")
    for campo in GEOMETRY+["First_Failure_Load_N"]:
        np.testing.assert_allclose(tabla[campo], fuente.loc[tabla.Case_n,campo], equal_nan=True, rtol=0, atol=1e-10)
    assert not tabla.Case_n.duplicated().any()
    assert not geometrias.duplicated().any()
    assert not geometrias.isna().any().any()
    suma = geometrias.volumen_fibras+geometrias.volumen_pivotes
    return pd.DataFrame([
        ["Fuente MATLAB y tabla de modelado","Valores equivalentes","Sin cambios numéricos"],
        ["Identificadores y geometrías repetidas","No detectados","No eliminar observaciones"],
        ["Ausencias geométricas","No detectadas en la tabla modelada","Mediana aprendida dentro de train como salvaguarda"],
        ["Radio de pivote","Constante","Filtro de varianza dentro de train"],
        ["Volumen de fibras + pivotes",f"Rango {suma.min():.2f}–{suma.max():.2f} mm³","Dependencia; no equivale a volumen CAD"],
        ["Discrepancias tesis / MATLAB / CAD","Pendientes de conciliación","No corregir sin evidencia"],
        ["Primera falla y carga terminal","Definición operacional por aclarar","Conservar objetivo publicado; excluir carga terminal de X"],
        ["Datos adicionales","Compatibilidad no verificada","No incorporar observaciones ni datos sintéticos"],
    ], columns=["Control","Hallazgo","Decisión"])


def reproducir_antecedentes():
    carpeta = SALIDA/"reproduccion"
    carpeta.mkdir(parents=True, exist_ok=True)
    _, pred, _ = run_baselines(RAIZ, carpeta)
    _, pred_t, _, _ = run_tuning(RAIZ, carpeta)
    for nombre, actual in [("baseline",pred),("tuneado",pred_t)]:
        previo = pd.read_csv(RAIZ/f"reports/parcial_arboles/predicciones_{nombre}.csv")
        claves=["protocolo","fold","caso","modelo","representacion"]
        pd.testing.assert_frame_equal(actual.set_index(claves).sort_index(), previo.set_index(claves).sort_index(),
            check_dtype=False, rtol=1e-9, atol=1e-8)
    return pred, pred_t


class MotorAvance:
    def __init__(self, tabla, geometrias, cargas, reservas, grupos, configuracion):
        self.tabla, self.X, self.y = tabla, geometrias, cargas
        self.reservas, self.grupos, self.config = reservas, grupos, configuracion
        self.predicciones, self.ajustes, self.busquedas, self.ensayos = [], [], [], []
        self.selecciones, self.auditoria, self.avisos = [], [], []
        self.modelos, self.recetas, self.cache = {}, {}, {}

    def preparar(self, entrenamiento, protocolo, variante, familia):
        clave=(tuple(entrenamiento),protocolo,variante,familia)
        if clave in self.cache:
            return self.cache[clave]
        internos=inner_splits(self.tabla,entrenamiento,protocolo)
        lotes=[]
        for numero,(a,b) in enumerate(internos,1):
            tr,va=np.asarray(entrenamiento)[a],np.asarray(entrenamiento)[b]
            assert not set(tr)&set(va)
            assert not set(self.grupos[protocolo].iloc[tr])&set(self.grupos[protocolo].iloc[va])
            transformacion=preprocesamiento(variante,familia)
            xa=transformacion.fit_transform(self.X.iloc[tr],self.y.iloc[tr])
            xb=transformacion.transform(self.X.iloc[va])
            lotes.append((xa,self.y.iloc[tr].to_numpy(),xb,self.y.iloc[va].to_numpy(),self.X.index[va].tolist()))
            self.auditoria.append({"protocolo":protocolo,"variante":variante,"familia":familia,"interno":numero,
                "entrenamiento_externo":self.X.index[entrenamiento].tolist(),
                "train":self.X.index[tr].tolist(),"validacion":self.X.index[va].tolist()})
        self.cache[clave]=lotes
        return lotes

    def evaluar_interno(self, lotes, familia, parametros=None, semilla=42, guardar=False):
        reales,predichas,identificadores=[],[],[]
        maes=[]
        for xa,ya,xb,yb,ids in lotes:
            modelo=estimador(familia,parametros,semilla)
            with warnings.catch_warnings(record=True) as avisos, threadpool_limits(limits=1):
                modelo.fit(xa,ya)
                p=modelo.predict(xb)
            self.avisos.extend(str(a.message) for a in avisos)
            if not np.isfinite(p).all():
                raise ValueError("Predicción interna no finita")
            reales.extend(yb); predichas.extend(p); identificadores.extend(ids)
            maes.append(mean_absolute_error(yb,p))
        assert len(identificadores)==len(set(identificadores))
        mae=float(mean_absolute_error(reales,predichas))
        if guardar:
            return mae, float(np.mean(maes)), list(zip(identificadores,reales,predichas))
        return mae

    def seleccionar_variante(self, entrenamiento, protocolo, pliegue):
        puntuaciones=[]
        for variante in self.config["variantes"]:
            lotes=self.preparar(entrenamiento,protocolo,variante,"XGBoost")
            mae=self.evaluar_interno(lotes,"XGBoost",semilla=self.config["semilla_modelo"])
            puntuaciones.append((variante,mae))
        minimo=min(m for _,m in puntuaciones)
        elegida=next(v for v,m in puntuaciones if m <= minimo+1e-10)
        self.selecciones.extend({"protocolo":protocolo,"pliegue":pliegue,"tipo":"caracteristicas",
            "opcion":v,"MAE_interno_N":m,"elegida":v==elegida} for v,m in puntuaciones)
        return elegida

    def seleccionar_alternativa(self, entrenamiento, protocolo, pliegue):
        puntuaciones=[]
        for familia in self.config["alternativas"]:
            lotes=self.preparar(entrenamiento,protocolo,"compacta",familia)
            puntuaciones.append((familia,self.evaluar_interno(lotes,familia)))
        minimo=min(m for _,m in puntuaciones)
        elegida=next(f for f,m in puntuaciones if m <= minimo+1e-10)
        self.selecciones.extend({"protocolo":protocolo,"pliegue":pliegue,"tipo":"alternativas",
            "opcion":f,"MAE_interno_N":m,"elegida":f==elegida} for f,m in puntuaciones)
        return elegida

    def objetivo(self, ensayo, lotes, familia):
        if familia=="XGBoost":
            e=self.config["espacio_xgboost"]
            parametros={
                "n_estimators":ensayo.suggest_int("n_estimators",*e["n_estimators"][:2],step=e["n_estimators"][2]),
                "learning_rate":ensayo.suggest_float("learning_rate",*e["learning_rate"],log=True),
                "max_depth":ensayo.suggest_int("max_depth",*e["max_depth"]),
                "min_child_weight":ensayo.suggest_int("min_child_weight",*e["min_child_weight"]),
                "subsample":ensayo.suggest_float("subsample",*e["subsample"]),
                "colsample_bytree":ensayo.suggest_float("colsample_bytree",*e["colsample_bytree"]),
                "reg_alpha":ensayo.suggest_float("reg_alpha",*e["reg_alpha"]),
                "reg_lambda":ensayo.suggest_float("reg_lambda",*e["reg_lambda"],log=True)}
        elif familia=="Ridge_compacto":
            parametros={"alpha":ensayo.suggest_float("alpha",*self.config["espacio_ridge"]["alpha"],log=True)}
        else:
            parametros={k:ensayo.suggest_float(k,*v,log=True) for k,v in self.config["espacio_svr"].items()}
        mae,mae_folds,_=self.evaluar_interno(lotes,familia,parametros,self.config["semilla_modelo"],guardar=True)
        ensayo.set_user_attr("MAE_medio_folds_N",mae_folds)
        return mae

    def iniciar_estudio(self, muestreador, familia):
        estudio=optuna.create_study(direction="minimize",sampler=muestreador)
        base={"XGBoost": {**PARAMETERS["XGBoost"],"subsample":1.0,"colsample_bytree":1.0,"reg_alpha":0.0,"reg_lambda":1.0},
              "Ridge_compacto":{"alpha":1.0}, "SVR_compacto":{"C":100.0,"epsilon":1.0}}
        claves=self.config["espacio_xgboost"] if familia=="XGBoost" else self.config["espacio_ridge"] if familia=="Ridge_compacto" else self.config["espacio_svr"]
        # SVR gamma='scale' se evalúa como control fijo, fuera del espacio numérico de TPE.
        if familia != "SVR_compacto":
            estudio.enqueue_trial({k:base[familia][k] for k in claves})
        return estudio

    def registrar_busqueda(self, estudio, lotes, familia, variante, protocolo, pliegue, procedimiento, segundos):
        completos=[e for e in estudio.trials if e.state.name=="COMPLETE"]
        if len(completos)!=self.config["ensayos"]:
            raise ValueError("Presupuesto incompleto")
        minimo=min(e.value for e in completos)
        elegido=next(e for e in completos if e.value<=minimo+1e-10)
        control=self.evaluar_interno(lotes,familia,semilla=self.config["semilla_modelo"])
        parametros=elegido.params if elegido.value < control-1e-10 else {}
        mejor=min(control,elegido.value)
        for ensayo in estudio.trials:
            self.ensayos.append({"procedimiento":procedimiento,"protocolo":protocolo,"pliegue":pliegue,
                "ensayo":ensayo.number+1,"estado":ensayo.state.name,"MAE_interno_N":ensayo.value,
                "parametros":json.dumps(ensayo.params,sort_keys=True),
                "duracion_s":ensayo.duration.total_seconds(),"semilla_busqueda":self.config["semilla_busqueda"]})
        self.busquedas.append({"procedimiento":procedimiento,"protocolo":protocolo,"pliegue":pliegue,
            "familia":familia,"variante":variante,"MAE_interno_N":mejor,"MAE_control_interno_N":control,
            "parametros":json.dumps(parametros,sort_keys=True),"ensayo_elegido":elegido.number+1 if parametros else 0,
            "tiempo_s":segundos,"semilla_busqueda":self.config["semilla_busqueda"],"semilla_modelo":self.config["semilla_modelo"]})
        return parametros

    def evaluar_externo(self, entrenamiento, prueba, protocolo, pliegue, procedimiento,
                        familia="XGBoost", variante="A", parametros=None, semilla=42):
        assert not set(entrenamiento)&set(prueba)
        assert not set(self.grupos[protocolo].iloc[entrenamiento])&set(self.grupos[protocolo].iloc[prueba])
        inicio=perf_counter()
        modelo=construir_modelo(familia,variante,parametros,semilla)
        with warnings.catch_warnings(record=True) as avisos, threadpool_limits(limits=1):
            modelo.fit(self.X.iloc[entrenamiento],self.y.iloc[entrenamiento])
            pred=modelo.predict(self.X.iloc[prueba])
            pred_train=modelo.predict(self.X.iloc[entrenamiento])
        self.avisos.extend(str(a.message) for a in avisos)
        if not np.isfinite(pred).all(): raise ValueError("Predicción externa no finita")
        self.ajustes.append({"procedimiento":procedimiento,"protocolo":protocolo,"pliegue":pliegue,
            "MAE_train_N":float(mean_absolute_error(self.y.iloc[entrenamiento],pred_train)),
            "MAE_validacion_N":float(mean_absolute_error(self.y.iloc[prueba],pred)),
            "tiempo_s":perf_counter()-inicio,"semilla_modelo":semilla})
        for pos,p in zip(prueba,pred):
            self.predicciones.append({"procedimiento":procedimiento,"protocolo":protocolo,"pliegue":pliegue,
                "caso":int(self.X.index[pos]),"nivel_y":int(self.X.iloc[pos].celdas_y),
                "observado_N":float(self.y.iloc[pos]),"predicho_N":float(p),"semilla_modelo":semilla})
        clave=(procedimiento,protocolo,pliegue)
        self.modelos[clave]=modelo
        self.recetas[clave]={"familia":familia,"variante":variante,"parametros":parametros or {},"semilla":semilla}
        return modelo

    def incorporar_previo(self, predicciones, procedimiento, modelo, variante):
        parte=predicciones.loc[predicciones.modelo.eq(modelo)&predicciones.representacion.eq(variante)].copy()
        parte=parte.rename(columns={"fold":"pliegue","familia_Y":"nivel_y"})
        parte["procedimiento"]=procedimiento; parte["semilla_modelo"]=42
        self.predicciones.extend(parte[["procedimiento","protocolo","pliegue","caso","nivel_y","observado_N","predicho_N","semilla_modelo"]].to_dict("records"))

    def guardar(self):
        SALIDA.mkdir(parents=True,exist_ok=True)
        for nombre,filas in [("predicciones",self.predicciones),("ajustes",self.ajustes),("busquedas",self.busquedas),
                             ("ensayos",self.ensayos),("selecciones",self.selecciones)]:
            pd.DataFrame(filas).to_csv(SALIDA/f"{nombre}.csv",index=False)
        resumir(pd.DataFrame(self.predicciones)).to_csv(SALIDA/"metricas.csv",index=False)
        guardar_json(SALIDA/"auditoria_particiones.json",self.auditoria)
        guardar_json(SALIDA/"avisos.json",sorted(set(self.avisos)))
        guardar_json(SALIDA/"recetas_externas.json",[{"procedimiento":k[0],"protocolo":k[1],"pliegue":k[2],**v} for k,v in self.recetas.items()])


def evaluar_adopcion(predicciones, candidato, configuracion):
    p=predicciones
    filas=[]
    for referencia in ["Media_por_nivel","XGB_A_inicial"]:
        a=p.loc[p.procedimiento.eq(candidato)&p.protocolo.eq("configuracion")]
        b=p.loc[p.procedimiento.eq(referencia)&p.protocolo.eq("configuracion")]
        q=a.merge(b,on=["protocolo","pliegue","caso"],suffixes=("","_ref"),validate="one_to_one")
        assert len(q)==len(a)==len(b)
        diferencia=abs(q.predicho_N-q.observado_N)-abs(q.predicho_N_ref-q.observado_N)
        delta=float(diferencia.mean())
        fraccion=float(diferencia.groupby(q.pliegue).mean().lt(-1e-10).mean())
        rmse=metricas(q.observado_N,q.predicho_N)["RMSE_N"]-metricas(q.observado_N,q.predicho_N_ref)["RMSE_N"]
        criterio=configuracion["criterio_adopcion"]
        cumple=(delta<=-criterio["mejora_MAE_N_vs_media_y_vs_xgb_inicial"] and rmse<=1e-10
                and fraccion>criterio["fraccion_grupos_mejora_min_exclusivo"])
        filas.append({"candidato":candidato,"referencia":referencia,"delta_MAE_N":delta,"delta_RMSE_N":rmse,
            "grupos_mejora_pct":100*fraccion,"cumple_nominal":bool(cumple)})
    tabla=resumir(p).set_index(["protocolo","procedimiento"])
    delta_familia=float(tabla.loc[("familia",candidato),"MAE_N"]-tabla.loc[("familia","XGB_A_inicial"),"MAE_N"])
    for f in filas:
        f["delta_MAE_familia_vs_XGB_N"]=delta_familia
        f["adoptar"]=bool(all(a["cumple_nominal"] for a in filas) and delta_familia<=1e-10)
    return pd.DataFrame(filas)
