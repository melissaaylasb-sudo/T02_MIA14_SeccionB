import json
import random
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from src.semana12_modelos import RegresionGenetica,RedNeuronal
from src.semana12_estudio import EstudioSemana12,ModeloPreparado,RAIZ


class Semana12(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limite=threadpool_limits(1);cls.limite.__enter__()
        cls.config=json.loads((RAIZ/'config/semana12.json').read_text())

    @classmethod
    def tearDownClass(cls):cls.limite.__exit__(None,None,None)

    def test_genetica_reproducible_y_sin_alterar_rng_global(self):
        r=np.random.default_rng(22);x=r.normal(size=(18,3));y=x[:,0]*x[:,1]
        estado=random.getstate()
        a=RegresionGenetica(poblacion=32,generaciones=3,semilla=123).fit(x,y)
        b=RegresionGenetica(poblacion=32,generaciones=3,semilla=123).fit(x,y)
        self.assertEqual(estado,random.getstate());self.assertEqual(a.expresion_,b.expresion_)
        np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_frente_pareto_y_limites_de_arbol(self):
        r=np.random.default_rng(3);x=r.normal(size=(18,3));y=x[:,0]**2-x[:,2]
        a=RegresionGenetica(estrategia='pareto',poblacion=32,generaciones=4,profundidad=3,nodos_maximos=15).fit(x,y)
        self.assertLessEqual(a.nodos_,15);self.assertLessEqual(a.altura_,3)
        for f in a.frente_:
            for g in a.frente_:
                domina=g['MAE_train_escalado']<=f['MAE_train_escalado'] and g['nodos']<=f['nodos'] and (g['MAE_train_escalado']<f['MAE_train_escalado'] or g['nodos']<f['nodos'])
                self.assertFalse(domina)

    def test_arquitecturas_neuronales_distintas(self):
        r=np.random.default_rng(11);x=r.normal(size=(18,3));y=np.sin(x[:,0])
        a=RedNeuronal(capas=1,ancho=4).fit(x,y);b=RedNeuronal(capas=2,ancho=4).fit(x,y)
        self.assertEqual(len(a.modelo_.coefs_),2);self.assertEqual(len(b.modelo_.coefs_),3)
        self.assertTrue(np.isfinite(b.predict(x)).all())

    def test_reserva_externa_no_afecta_seleccion_interna(self):
        a=EstudioSemana12(self.config);b=EstudioSemana12(self.config)
        tr,te=a.reservas['configuracion'][0]
        b.X.iloc[te]=b.X.iloc[te]*17;b.y.iloc[te]=b.y.iloc[te]+9999
        la=a.preparar_internos(tr,'configuracion','compacta');lb=b.preparar_internos(tr,'configuracion','compacta')
        for xa,xb in zip(la,lb):
            for va,vb in zip(xa,xb):np.testing.assert_array_equal(va,vb)
        for fila in a.auditoria:
            self.assertFalse(set(fila['train'])&set(a.X.index[te]))
            self.assertFalse(set(fila['validacion'])&set(a.X.index[te]))

    def test_normalizacion_objetivo_coincide_con_pipeline_completo(self):
        from src.ajuste_modelos import inner_splits
        a=EstudioSemana12(self.config);tr,_=a.reservas['configuracion'][0]
        i,j=inner_splits(a.tabla,tr,'configuracion')[0]
        lote=a.preparar_internos(tr,'configuracion','compacta')[0]
        from src.semana12_modelos import crear_estimador
        xa,ya,xb,yb,media,escala=lote
        m=crear_estimador('Red_una_capa',semilla=a.config['semilla_modelos']).fit(xa,ya)
        completo=ModeloPreparado('Red_una_capa','compacta',semilla=a.config['semilla_modelos']).fit(a.X.iloc[tr[i]],a.y.iloc[tr[i]])
        np.testing.assert_allclose(m.predict(xb)*escala+media,completo.predict(a.X.iloc[tr[j]]),atol=1e-8)

    def test_referencias_conservan_identificador_caso(self):
        import pandas as pd
        a=EstudioSemana12(self.config);a.referencias()
        p=pd.DataFrame(a.predicciones)
        self.assertFalse(p.caso.isna().any())
        self.assertNotIn('Case_n',p.columns)
        for _,g in p.groupby(['procedimiento','protocolo']):
            self.assertEqual(set(g.caso),set(a.X.index))
            self.assertFalse(g.caso.duplicated().any())


if __name__=='__main__':unittest.main()
