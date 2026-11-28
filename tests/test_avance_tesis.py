import json
import unittest
import numpy as np
from sklearn.metrics import mean_absolute_error
from src.avance_tesis import (RAIZ, Caracteristicas, MotorAvance, cargar_estudio,
    construir_modelo, ContratoEspanol)
from src.ajuste_modelos import inner_splits


class AvanceSinFuga(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabla,cls.x,cls.y,cls.reservas,cls.grupos=cargar_estudio()
        cls.config=json.loads((RAIZ/"config/avance_tesis.json").read_text(encoding="utf8"))

    def nuevo(self,x=None,y=None):
        return MotorAvance(self.tabla,self.x.copy() if x is None else x,self.y.copy() if y is None else y,
                           self.reservas,self.grupos,self.config)

    def test_objetivo_y_id_no_entran_como_predictores(self):
        for nombre in ["carga_primera_falla_N","caso"]:
            with self.assertRaises(ValueError):
                ContratoEspanol().fit(self.x.assign(**{nombre:1.0}))

    def test_ablaciones_son_formulas_no_objetivo(self):
        h,b=self.x.altura_fibra,self.x.ancho_fibra
        a=Caracteristicas("A").fit_transform(self.x)
        completo=Caracteristicas("B").fit_transform(self.x)
        np.testing.assert_array_equal(a,self.x)
        np.testing.assert_allclose(completo.momento_h3,b*h**3/12)
        np.testing.assert_allclose(completo.momento_b3,h*b**3/12)
        for variante,nombre in [("B_h3","momento_h3"),("B_b3","momento_b3")]:
            solo=Caracteristicas(variante).fit_transform(self.x)
            self.assertEqual(list(solo.columns),list(a.columns)+[nombre])

    def test_cache_interna_equivale_a_pipeline_ajustado_en_cada_train(self):
        motor=self.nuevo()
        train,_=self.reservas["configuracion"][0]
        lotes=motor.preparar(train,"configuracion","S","XGBoost")
        obtenido=motor.evaluar_interno(lotes,"XGBoost",{"max_depth":1},42)
        reales,predichas=[],[]
        for a,b in inner_splits(self.tabla,train,"configuracion"):
            ta,tb=np.asarray(train)[a],np.asarray(train)[b]
            modelo=construir_modelo("XGBoost","S",{"max_depth":1},42)
            modelo.fit(self.x.iloc[ta],self.y.iloc[ta])
            reales.extend(self.y.iloc[tb]);predichas.extend(modelo.predict(self.x.iloc[tb]))
        self.assertAlmostEqual(obtenido,mean_absolute_error(reales,predichas),places=10)

    def test_cambiar_reserva_externa_no_cambia_objetivo_interno(self):
        train,test=self.reservas["familia"][0]
        original=self.nuevo()
        x,y=self.x.copy(),self.y.copy()
        x.iloc[test]=x.iloc[test]*7
        y.iloc[test]=1e9
        alterado=self.nuevo(x,y)
        a=original.preparar(train,"familia","compacta","Ridge_compacto")
        b=alterado.preparar(train,"familia","compacta","Ridge_compacto")
        self.assertAlmostEqual(original.evaluar_interno(a,"Ridge_compacto"),
                               alterado.evaluar_interno(b,"Ridge_compacto"),places=12)
        for registro in alterado.auditoria:
            self.assertFalse(set(registro["train"]+registro["validacion"])&set(self.x.index[test]))


if __name__=="__main__":
    unittest.main()
