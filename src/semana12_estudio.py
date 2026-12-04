"""Evaluación anidada de modelos genéticos y neuronales, con reservas históricas."""
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from .avance_tesis import cargar_estudio,preprocesamiento,construir_modelo,metricas,resumir,guardar_json
from .ajuste_modelos import inner_splits
from .semana12_modelos import MODELOS,crear_estimador

RAIZ=Path(__file__).resolve().parents[1]
SALIDA=RAIZ/'reports/semana12'


class ModeloPreparado:
    def __init__(self,nombre,variante,parametros=None,semilla=73129):
        self.nombre=nombre;self.variante=variante;self.parametros=parametros or {};self.semilla=semilla

    def fit(self,X,y):
        self.preparador_=preprocesamiento(self.variante,'Red')
        x=self.preparador_.fit_transform(X,y)
        self.media_y_=float(np.mean(y));self.escala_y_=float(np.std(y)) or 1.
        self.regresor_=crear_estimador(self.nombre,self.parametros,self.semilla)
        self.regresor_.fit(x,(np.asarray(y)-self.media_y_)/self.escala_y_)
        return self

    def predict(self,X):
        return self.regresor_.predict(self.preparador_.transform(X))*self.escala_y_+self.media_y_

    def informacion(self):
        columnas=self.preparador_.named_steps['caracteristicas'].get_feature_names_out()
        nombres=columnas[self.preparador_.named_steps['varianza'].get_support()].tolist()
        escala=self.preparador_.named_steps['escala']
        r={'modelo':self.nombre,'variante':self.variante,'parametros':self.regresor_.get_params(),
           'media_y_N':self.media_y_,'escala_y_N':self.escala_y_,'variables':nombres,
           'medias_X':escala.mean_.tolist(),'escalas_X':escala.scale_.tolist()}
        if self.nombre.startswith('PG'):
            r.update(expresion=self.regresor_.expresion_,nodos=self.regresor_.nodos_,
                     profundidad=self.regresor_.altura_,frente=self.regresor_.frente_)
        else:
            m=self.regresor_.modelo_
            r.update(capas=[m.n_features_in_,*m.hidden_layer_sizes,1],
                     parametros_entrenables=self.regresor_.parametros_entrenables_,
                     iteraciones=m.n_iter_,perdida_train=float(m.loss_))
        return r


class EstudioSemana12:
    def __init__(self,configuracion):
        self.config=configuracion
        self.tabla,self.X,self.y,self.reservas,self.grupos=cargar_estudio()
        self.predicciones=[];self.ajustes=[];self.selecciones=[];self.ensayos=[];self.busquedas=[]
        self.auditoria=[];self.avisos=[];self.historia_pg=[];self.modelos={};self.recetas={}
        self.cache={};self.cache_interno={}
        SALIDA.mkdir(parents=True,exist_ok=True)

    def preparar_internos(self,train,protocolo,variante):
        clave=(tuple(train),protocolo,variante)
        if clave in self.cache:return self.cache[clave]
        lotes=[]
        for a,b in inner_splits(self.tabla,train,protocolo):
            tr,va=np.asarray(train)[a],np.asarray(train)[b]
            assert not set(self.grupos[protocolo].iloc[tr])&set(self.grupos[protocolo].iloc[va])
            prep=preprocesamiento(variante,'Red')
            xa=prep.fit_transform(self.X.iloc[tr],self.y.iloc[tr]);xb=prep.transform(self.X.iloc[va])
            media=float(self.y.iloc[tr].mean());escala=float(self.y.iloc[tr].std(ddof=0)) or 1.
            lotes.append((xa,(self.y.iloc[tr].to_numpy()-media)/escala,xb,self.y.iloc[va].to_numpy(),media,escala))
            self.auditoria.append({'protocolo':protocolo,'variante':variante,
                'externo_train':self.X.index[train].tolist(),'train':self.X.index[tr].tolist(),'validacion':self.X.index[va].tolist(),
                'media_y_N':media,'escala_y_N':escala})
        self.cache[clave]=lotes
        return lotes

    def puntuar(self,lotes,nombre,parametros=None):
        reales=[];predichas=[]
        for xa,ya,xb,yb,media,escala in lotes:
            m=crear_estimador(nombre,parametros,self.config['semilla_modelos']).fit(xa,ya)
            p=m.predict(xb)*escala+media
            if not np.isfinite(p).all():raise ValueError('Predicción interna no finita')
            reales.extend(yb);predichas.extend(p)
            self.avisos.extend({'etapa':'interno','modelo':nombre,'mensaje':a} for a in m.avisos_)
        return float(mean_absolute_error(reales,predichas))

    def evaluar(self,train,test,protocolo,pliegue,procedimiento,nombre,variante,parametros=None,semilla=None):
        semilla=self.config['semilla_modelos'] if semilla is None else semilla
        inicio=time.perf_counter()
        m=ModeloPreparado(nombre,variante,parametros,semilla).fit(self.X.iloc[train],self.y.iloc[train])
        pred=m.predict(self.X.iloc[test]);p_train=m.predict(self.X.iloc[train])
        if not np.isfinite(pred).all():raise ValueError('Predicción externa no finita')
        self.modelos[procedimiento,protocolo,pliegue]=m
        self.recetas[procedimiento,protocolo,pliegue]={'nombre':nombre,'variante':variante,'parametros':parametros or {},'semilla':semilla}
        for i,v in zip(test,pred):
            self.predicciones.append({'procedimiento':procedimiento,'protocolo':protocolo,'pliegue':pliegue,
                'caso':int(self.X.index[i]),'nivel_y':float(self.X.iloc[i].celdas_y),'observado_N':float(self.y.iloc[i]),'predicho_N':float(v)})
        self.ajustes.append({'procedimiento':procedimiento,'protocolo':protocolo,'pliegue':pliegue,
            'modelo':nombre,'variante':variante,'MAE_train_N':mean_absolute_error(self.y.iloc[train],p_train),
            'MAE_reserva_N':mean_absolute_error(self.y.iloc[test],pred),'tiempo_s':time.perf_counter()-inicio,
            'avisos':len(m.regresor_.avisos_)})
        self.avisos.extend({'etapa':procedimiento,'modelo':nombre,'protocolo':protocolo,'pliegue':pliegue,'mensaje':a} for a in m.regresor_.avisos_)
        if nombre.startswith('PG'):
            self.historia_pg.extend({'procedimiento':procedimiento,'protocolo':protocolo,'pliegue':pliegue,**h} for h in m.regresor_.historia_)
        return m

    def referencias(self):
        antiguo=pd.read_csv(RAIZ/'reports/avance_tesis/predicciones.csv')
        for protocolo,particiones in self.reservas.items():
            for pliegue,(tr,te) in enumerate(particiones,1):
                xgb=construir_modelo('XGBoost','A',semilla=42).fit(self.X.iloc[tr],self.y.iloc[tr])
                medias=pd.DataFrame({'Y':self.X.iloc[tr].celdas_y,'carga':self.y.iloc[tr]}).groupby('Y').carga.mean()
                pred_media=self.X.iloc[te].celdas_y.map(medias).fillna(self.y.iloc[tr].mean()).to_numpy()
                for nombre,pred in [('Media_por_nivel',pred_media),('XGB_A_inicial',xgb.predict(self.X.iloc[te]))]:
                    previo=antiguo.query('procedimiento == @nombre and protocolo == @protocolo and pliegue == @pliegue').set_index('caso').loc[self.X.index[te]]
                    np.testing.assert_allclose(pred,previo.predicho_N,atol=1e-8,rtol=1e-9)
                    self.predicciones.extend(previo.rename_axis('caso').reset_index().to_dict('records'))

    def seleccionar(self,train,protocolo,pliegue):
        filas=[]
        for nombre in self.config['modelos']:
            for variante in self.config['variantes']:
                lotes=self.preparar_internos(train,protocolo,variante)
                mae=self.puntuar(lotes,nombre)
                filas.append({'protocolo':protocolo,'pliegue':pliegue,'modelo':nombre,'variante':variante,'MAE_interno_N':mae})
        menor=min(f['MAE_interno_N'] for f in filas)
        elegido=next(f for f in filas if f['MAE_interno_N']<=menor+1e-10)
        for f in filas:f['elegido']=f is elegido
        self.selecciones.extend(filas)
        return elegido.copy()

    def parametros_iniciales(self,nombre):
        if nombre.startswith('PG'):
            p={'profundidad':4,'nodos_maximos':31,'funciones':'ampliadas','cruce':.65,'mutacion':.25}
            p.update({'penalizacion':.002} if nombre=='PG_parsimoniosa' else {'tolerancia':.05})
            return p
        return {'ancho':8,'activacion':'tanh','alpha':.1}

    def sugerir(self,ensayo,nombre):
        if nombre.startswith('PG'):
            e=self.config['espacio_pg']
            p={'profundidad':ensayo.suggest_int('profundidad',*e['profundidad']),
               'nodos_maximos':ensayo.suggest_categorical('nodos_maximos',e['nodos_maximos']),
               'funciones':ensayo.suggest_categorical('funciones',e['funciones']),
               'cruce':ensayo.suggest_float('cruce',*e['cruce']),
               'mutacion':ensayo.suggest_float('mutacion',*e['mutacion'])}
            k='penalizacion' if nombre=='PG_parsimoniosa' else 'tolerancia'
            p[k]=ensayo.suggest_float(k,*e[k],log=k=='penalizacion')
            return p
        e=self.config['espacio_red']
        return {'ancho':ensayo.suggest_categorical('ancho',e['ancho']),
                'activacion':ensayo.suggest_categorical('activacion',e['activacion']),
                'alpha':ensayo.suggest_float('alpha',*e['alpha'],log=True)}

    def objetivo(self,ensayo,lotes,nombre):
        return self.puntuar(lotes,nombre,self.sugerir(ensayo,nombre))

    def registrar_busqueda(self,estudio,elegido,protocolo,pliegue):
        assert len(estudio.trials)==self.config['ensayos_tpe']
        assert all(e.state.name=='COMPLETE' for e in estudio.trials)
        menor=min(e.value for e in estudio.trials)
        mejor=next(e for e in estudio.trials if e.value<=menor+1e-10)
        control=elegido['MAE_interno_N']
        p=mejor.params if mejor.value<control-1e-10 else self.parametros_iniciales(elegido['modelo'])
        self.busquedas.append({'protocolo':protocolo,'pliegue':pliegue,'modelo':elegido['modelo'],'variante':elegido['variante'],
            'MAE_control_N':control,'MAE_elegido_N':min(control,mejor.value),'ensayo_elegido':mejor.number+1 if mejor.value<control-1e-10 else 0,
            'parametros':json.dumps(p),'semilla_busqueda':self.config['semilla_busqueda']})
        for e in estudio.trials:
            self.ensayos.append({'protocolo':protocolo,'pliegue':pliegue,'modelo':elegido['modelo'],'variante':elegido['variante'],
                'ensayo':e.number+1,'MAE_interno_N':e.value,'estado':e.state.name,'parametros':json.dumps(e.params),
                'tiempo_s':e.duration.total_seconds()})
        return p

    def guardar(self):
        for nombre in ['predicciones','ajustes','selecciones','ensayos','busquedas','historia_pg']:
            datos=getattr(self,nombre)
            if datos:pd.DataFrame(datos).to_csv(SALIDA/(nombre+'.csv'),index=False)
        if self.predicciones:resumir(pd.DataFrame(self.predicciones)).to_csv(SALIDA/'metricas.csv',index=False)
        guardar_json(SALIDA/'auditoria_particiones.json',self.auditoria)
        guardar_json(SALIDA/'avisos.json',self.avisos)
        guardar_json(SALIDA/'recetas.json',[{'procedimiento':k[0],'protocolo':k[1],'pliegue':k[2],**v} for k,v in self.recetas.items()])
        joblib.dump(self,SALIDA/'estudio_local.joblib')
