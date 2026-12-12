"""Controles de fuga y de ablación que podrían invalidar el contraste físico."""
import json
import unittest
from pathlib import Path
import numpy as np
from src.semana13_estudio import Estudio13, crear_modelo


class ControlesSprint13(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raiz = Path(__file__).resolve().parents[1]
        cls.config = json.loads((raiz/'config/semana13.json').read_text(encoding='utf-8'))
        cls.e = Estudio13(cls.config)
        cls.tr, cls.te = cls.e.reservas['configuracion'][0]

    def test_bloque_retirado_no_reaparece_por_derivados(self):
        e = self.e
        m = crear_modelo(e.columnas['sin_bloque'], self.config['parametros'], 42).fit(e.X.iloc[self.tr], e.y.iloc[self.tr])
        alterada = e.X.iloc[self.te].copy()
        alterada.loc[:, e.bloques['arquitectura_y_volumenes']] *= 3
        np.testing.assert_array_equal(m.predict(alterada), m.predict(e.X.iloc[self.te]))
        self.assertFalse(set(m.named_steps['imputacion'].feature_names_in_) & set(e.bloques['arquitectura_y_volumenes']))

    def test_imputacion_usa_solo_entrenamiento(self):
        e = self.e
        m = crear_modelo(e.columnas['completo'], self.config['parametros'], 42).fit(e.X.iloc[self.tr], e.y.iloc[self.tr])
        alterada = e.X.iloc[self.te].copy()
        alterada['altura_fibra'] = np.nan
        a = m.named_steps['columnas'].transform(m.named_steps['contrato'].transform(alterada))
        salida = m.named_steps['imputacion'].transform(a)
        np.testing.assert_allclose(salida.altura_fibra, e.X.iloc[self.tr].altura_fibra.median())
        np.testing.assert_allclose(m.named_steps['imputacion'].statistics_, e.X.iloc[self.tr].median())

    def test_respuestas_reservadas_no_alteran_el_ajuste(self):
        e = self.e
        y2 = e.y.copy(); y2.iloc[self.te] += 1e6
        m1 = crear_modelo(e.columnas['completo'], self.config['parametros'], 42).fit(e.X.iloc[self.tr], e.y.iloc[self.tr])
        m2 = crear_modelo(e.columnas['completo'], self.config['parametros'], 42).fit(e.X.iloc[self.tr], y2.iloc[self.tr])
        np.testing.assert_array_equal(m1.predict(e.X.iloc[self.te]), m2.predict(e.X.iloc[self.te]))

    def test_reservas_excluyen_grupos_completos(self):
        for protocolo, partes in self.e.reservas.items():
            for tr, te in partes:
                self.assertFalse(set(self.e.grupos[protocolo].iloc[tr]) & set(self.e.grupos[protocolo].iloc[te]))


if __name__ == '__main__':
    unittest.main()
