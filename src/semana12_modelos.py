"""Modelos de la semana 12: dos estrategias de PG y dos arquitecturas MLP."""
from copy import deepcopy
from functools import partial
import operator
import random
import warnings
import numpy as np
from deap import base, creator, gp, tools
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.neural_network import MLPRegressor
from sklearn.utils.validation import check_is_fitted

MODELOS = ['PG_parsimoniosa','PG_pareto','Red_una_capa','Red_dos_capas']


def acotar(x):
    return np.clip(np.nan_to_num(x,nan=0.,posinf=1e4,neginf=-1e4),-1e4,1e4)


def suma(a,b): return acotar(a+b)
def resta(a,b): return acotar(a-b)
def producto(a,b): return acotar(a*b)
def division(a,b):
    a,b=np.broadcast_arrays(a,b)
    return acotar(np.divide(a,b,out=np.ones_like(a,dtype=float),where=np.abs(b)>1e-3))
def cuadrado(a): return acotar(a*a)
def raiz(a): return np.sqrt(np.abs(a))


def primitivas(dimension,ampliadas=True):
    p=gp.PrimitiveSet('GEOMETRIA',dimension)
    for f,n in [(suma,2),(resta,2),(producto,2),(division,2)]:p.addPrimitive(f,n)
    if ampliadas:
        p.addPrimitive(cuadrado,1);p.addPrimitive(raiz,1)
    p.addEphemeralConstant('constante',partial(random.uniform,-2.,2.))
    return p


if not hasattr(creator,'AptitudS12Simple'):
    creator.create('AptitudS12Simple',base.Fitness,weights=(-1.,))
    creator.create('AptitudS12Pareto',base.Fitness,weights=(-1.,-1.))
    creator.create('ArbolS12Simple',gp.PrimitiveTree,fitness=creator.AptitudS12Simple)
    creator.create('ArbolS12Pareto',gp.PrimitiveTree,fitness=creator.AptitudS12Pareto)


class RegresionGenetica(RegressorMixin,BaseEstimator):
    def __init__(self,estrategia='parsimoniosa',poblacion=96,generaciones=16,
                 profundidad=4,nodos_maximos=31,penalizacion=.002,tolerancia=.05,
                 cruce=.65,mutacion=.25,torneo=4,funciones='ampliadas',semilla=73129):
        self.estrategia=estrategia;self.poblacion=poblacion;self.generaciones=generaciones
        self.profundidad=profundidad;self.nodos_maximos=nodos_maximos
        self.penalizacion=penalizacion;self.tolerancia=tolerancia
        self.cruce=cruce;self.mutacion=mutacion;self.torneo=torneo
        self.funciones=funciones;self.semilla=semilla

    def fit(self,X,y):
        X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float)
        assert np.isfinite(X).all() and np.isfinite(y).all()
        self.n_features_in_=X.shape[1]
        p=primitivas(self.n_features_in_,self.funciones=='ampliadas')
        estado=random.getstate();random.seed(self.semilla)
        try:
            pareto=self.estrategia=='pareto'
            clase=creator.ArbolS12Pareto if pareto else creator.ArbolS12Simple
            caja=base.Toolbox()
            caja.register('expresion',gp.genHalfAndHalf,pset=p,min_=1,max_=min(2,self.profundidad))
            caja.register('individuo',tools.initIterate,clase,caja.expresion)
            caja.register('cruzar',gp.cxOnePoint)
            caja.register('mutar',gp.mutUniform,expr=partial(gp.genFull,min_=0,max_=2),pset=p)
            for nombre in ['cruzar','mutar']:
                caja.decorate(nombre,gp.staticLimit(key=operator.attrgetter('height'),max_value=self.profundidad))
                caja.decorate(nombre,gp.staticLimit(key=len,max_value=self.nodos_maximos))
            cache={}
            def evaluar(arbol):
                clave=str(arbol)
                if clave not in cache:
                    f=gp.compile(arbol,p)
                    pred=np.broadcast_to(f(*X.T),y.shape)
                    cache[clave]=float(np.mean(abs(y-pred)))
                error=cache[clave]
                arbol.error_entrenamiento=error
                arbol.fitness.values=(error,len(arbol)) if pareto else (error+self.penalizacion*len(arbol),)
            poblacion=[caja.individuo() for _ in range(self.poblacion)]
            for a in poblacion:evaluar(a)
            archivo=tools.ParetoFront() if pareto else tools.HallOfFame(1)
            archivo.update(poblacion)
            if pareto:poblacion=tools.selNSGA2(poblacion,self.poblacion)
            self.historia_=[]
            for generacion in range(self.generaciones+1):
                self.historia_.append({'generacion':generacion,'MAE_train_escalado':min(a.error_entrenamiento for a in poblacion),
                                      'nodos_medios':float(np.mean([len(a) for a in poblacion]))})
                if generacion==self.generaciones:break
                padres=tools.selTournamentDCD(poblacion,self.poblacion) if pareto else tools.selTournament(poblacion,self.poblacion,self.torneo)
                hijos=[deepcopy(a) for a in padres]
                for i in range(0,len(hijos),2):
                    if random.random()<self.cruce:
                        hijos[i],hijos[i+1]=caja.cruzar(hijos[i],hijos[i+1])
                for i in range(len(hijos)):
                    if random.random()<self.mutacion:hijos[i],=caja.mutar(hijos[i])
                    evaluar(hijos[i])
                archivo.update(hijos)
                poblacion=tools.selNSGA2(poblacion+hijos,self.poblacion) if pareto else [deepcopy(archivo[0])]+hijos[:-1]
            if pareto:
                minimo=min(a.error_entrenamiento for a in archivo)
                admisibles=[a for a in archivo if a.error_entrenamiento<=minimo*(1+self.tolerancia)+1e-12]
                elegido=min(admisibles,key=lambda a:(len(a),a.error_entrenamiento,str(a)))
            else:elegido=archivo[0]
            self.expresion_=str(elegido);self.nodos_=len(elegido);self.altura_=elegido.height
            self.frente_=[{'expresion':str(a),'MAE_train_escalado':a.error_entrenamiento,'nodos':len(a)} for a in archivo]
            self.avisos_=[]
        finally:random.setstate(estado)
        return self

    def predict(self,X):
        check_is_fitted(self,'expresion_')
        X=np.asarray(X,dtype=float)
        f=gp.compile(self.expresion_,primitivas(self.n_features_in_,self.funciones=='ampliadas'))
        return np.broadcast_to(f(*X.T),(len(X),)).copy()


class RedNeuronal(RegressorMixin,BaseEstimator):
    def __init__(self,capas=1,ancho=8,activacion='tanh',alpha=.1,iteraciones=1200,semilla=73129):
        self.capas=capas;self.ancho=ancho;self.activacion=activacion;self.alpha=alpha
        self.iteraciones=iteraciones;self.semilla=semilla

    def fit(self,X,y):
        arquitectura=(self.ancho,) if self.capas==1 else (self.ancho,max(2,self.ancho//2))
        self.modelo_=MLPRegressor(hidden_layer_sizes=arquitectura,activation=self.activacion,
            solver='lbfgs',alpha=self.alpha,random_state=self.semilla,max_iter=self.iteraciones,
            max_fun=20000,tol=1e-6,early_stopping=False)
        with warnings.catch_warnings(record=True) as registro:
            warnings.simplefilter('always')
            self.modelo_.fit(X,y)
        self.avisos_=[str(a.message) for a in registro]
        self.n_features_in_=self.modelo_.n_features_in_
        self.parametros_entrenables_=sum(w.size for w in self.modelo_.coefs_)+sum(b.size for b in self.modelo_.intercepts_)
        return self

    def predict(self,X):
        check_is_fitted(self,'modelo_')
        return self.modelo_.predict(X)


def crear_estimador(nombre,parametros=None,semilla=73129):
    p=parametros or {}
    if nombre=='PG_parsimoniosa':return RegresionGenetica(estrategia='parsimoniosa',semilla=semilla,**p)
    if nombre=='PG_pareto':return RegresionGenetica(estrategia='pareto',semilla=semilla,**p)
    if nombre=='Red_una_capa':return RedNeuronal(capas=1,semilla=semilla,**p)
    if nombre=='Red_dos_capas':return RedNeuronal(capas=2,semilla=semilla,**p)
    raise ValueError(nombre)
