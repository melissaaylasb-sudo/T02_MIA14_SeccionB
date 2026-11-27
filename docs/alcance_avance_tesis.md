# Alcance fijado antes de ejecutar el avance

Fecha: 27 de noviembre de 2026. Base: `parcial`, `fb81ff8`.

Objetivo: carga de primera falla observada; geometría previa al ensayo exclusivamente. Se conservan fuentes, particiones, notebooks y resultados anteriores. Las discrepancias documentales no se corrigen eligiendo la fuente que produzca menor error.

## Experimentos

1. Reproducir árboles A/B y tuning histórico en una carpeta nueva. Recuperar y verificar la referencia lineal del benchmark `04f7502`.
2. XGBoost fijo con A, un momento bh³/12, el momento hb³/12, ambos (B) y área/aspecto (S). Son descriptores de sección rectangular ideal; no rigidez EI ni resistencia certificada. Reutilizar las fórmulas existentes.
3. Seleccionar representación con predicciones internas del XGBoost fijo. Evaluar separadamente A fijo, selección FE fija, A con TPE y selección FE con TPE. Mantener los mismos parámetros de búsqueda para ambas ramas; si FE elige A, reutilizar exactamente su estudio.
4. Optuna TPE, presupuesto fijo de 50 ensayos, sin pruning ni early stopping. El primer ensayo reproduce el candidato fijo. Reservas externas intactas; preprocessing aprendido en cada train interno y reutilizado solo entre ensayos del mismo train. El MAE interno pondera observaciones; el GridSearchCV anterior ponderaba folds. Se incluye control de rejilla con ponderación por observación para distinguir ese cambio.
5. Si las ramas XGBoost no cumplen la regla de adopción, evaluar dos alternativas: Ridge y SVR-RBF sobre geometría compacta (Y, altura y ancho de fibra, altura de pivote, área y aspecto de fibra). La hipótesis es reducir descriptores redundantes; no afirmar novedad del algoritmo, pues ambos tienen antecedentes en el repositorio. Selección del candidato dentro de cada train externo con parámetros fijos y tuning solo del seleccionado. No elegirlo con errores externos.
6. Sensibilidad a semillas del estimador con los parámetros ya elegidos, sin volver a buscar. Importancia por permutación cruzada del candidato nominal y SHAP cuando el estimador sea compatible. No usar explicaciones para rediseñar este mismo experimento.

## Decisiones predefinidas

La configuración externa es el protocolo principal; nivel Y ausente es el secundario. El nivel intermedio reservado evalúa interpolación entre niveles; reservar los extremos evalúa extrapolación. No llamar extrapolación a toda reserva Y.

Se exige una reducción de MAE de al menos 1 N frente a media por nivel y XGBoost A inicial, RMSE no mayor frente a ambos y mejora en más de la mitad de grupos nominales frente a ambos. Además, el MAE por nivel no debe empeorar frente a XGBoost A inicial. Es un criterio operativo descriptivo, no significación estadística ni tolerancia de ingeniería. El modelo lineal histórico se presenta adicionalmente para evitar llamar ganador global al mejor árbol.

No se promete mejora. La reutilización de una campaña ya explorada limita toda conclusión; la validación anidada no elimina esa historia. La elección final por resultados externos se etiqueta retrospectiva, y su receta final necesita ensayos nuevos.

## Fuentes adicionales y aclaraciones

Búsqueda acotada del 27/11/2026: `pantographic structures experimental tensile failure dataset Venditti`, `site.zenodo.org pantographic tensile data`, `site.data.mendeley.com pantographic`. No se incorporó un dataset adicional: no se verificó una tabla compatible con la misma geometría, poliamida SLS, protocolo cíclico y definición de primera falla. Esto no demuestra que no exista.

| Fuente examinada | Compatibilidad y decisión |
|---|---|
| [Ganzosch et al., 3D-Measurements](https://journals.ub.ovgu.de/index.php/techmech/article/view/578) | Ensayos pantográficos y medición 3D; la página no acredita una tabla compatible lista para fusionar. Referencia, no observaciones añadidas. |
| [Ciallella et al., ruptura y disipación](https://ricerca.univaq.it/handle/11697/189132) | Ciclos y primera ruptura; requiere verificar material, geometría, definición del objetivo y acceso a datos individuales. No fusionado. |
| [FAIR Train](https://zenodo.org/records/19007867) | Ensayos de muestras metálicas; incompatibles con el objetivo y arquitectura de esta campaña. No fusionado. |

Primero solicitar definición operacional y selección exacta de First_Failure_Load; conciliación MATLAB/CAD/apéndice por caso; significado de carga terminal y de ciclos ausentes; procedencia y condiciones de uso. Luego solicitar curvas completas, réplicas identificadas, lote, masa medida y nuevos niveles Y con geometría controlada. DIC sería una ampliación posterior. Estas peticiones no se enviaron a terceros.

## Referencias técnicas

- [Optuna 4.5: TPESampler](https://optuna.readthedocs.io/en/v4.5.0/reference/samplers/generated/optuna.samplers.TPESampler.html): propuesta adaptativa de parámetros a partir de resultados internos previos; semilla explícita y estudios secuenciales.
- [XGBoost 3.0: parámetros](https://xgboost.readthedocs.io/en/release_3.0.0/parameter.html): profundidad y peso mínimo controlan particiones; tasas, rondas, muestreo y penalizaciones regulan el ajuste.
- [Ridge](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html) y [SVR](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVR.html): penalización L2 y regresión por margen con núcleo RBF, respectivamente.

Los rangos y semillas se fijan en `config/avance_tesis.json`. El presupuesto no se ampliará según el resultado externo.
