# Auditoría del SQN de referencia (#119)

Fuente primaria: [Xin et al. (2020)](https://arxiv.org/pdf/2006.05779), sección 3.1, algoritmo 1 y sección 4.1.4.

## Método y adaptaciones

| Elemento | Paper | Proyecto |
|---|---|---|
| Cabezas | Supervisada y Q | Codificador compartido, salida supervisada y Q lineal |
| Objetivo | CE y error TD | L = L_s + L_Q; peso de L_Q igual a uno |
| Escala TD del código | Scripts oficiales llaman TRFL (contrato publicado: medio error cuadrático) | MSE completa, conservada para comparaciones internas |
| Double Q | Dos redes alternadas | SwapStep alterna redes aprendibles; no las sincroniza |
| Inferencia | Cabeza supervisada | Recomienda red a, cabeza supervisada; Q no puntúa directamente |
| Descuento | Valor habitual 0.5 | Configuración actual 0.5 |
| Recompensa | Compra/click con razón 5 | Reescucha/descubrimiento; base B con razón 2 |
| Evaluación | Sesiones de comercio y siguiente evento | Descubrimientos musicales, corte temporal por usuario, listas Top-10 |

El protocolo musical es una adaptación declarada, no una réplica exacta del experimento de comercio. Exclusiones y terminales siguen ADR-002/007.

## Recompensa por casos

Para el ítem descubierto a_t: r_t=d si no se vuelve a escuchar en la ventana de train; r_t=l si tiene al menos una reescucha en esa ventana. Los valores de reescucha no usan val/test.

| Candidata | d | l | Razón l/d | Cota positiva l/(1-gamma) |
|---|---|---|---|---|
| A | 1.0 | 5.0 | 5.0 | 10.0 |
| B | 1.0 | 2.0 | 2.0 | 4.0 |
| C | 0.2 | 1.0 | 5.0 | 2.0 |
| D | 0.5 | 1.0 | 2.0 | 2.0 |
| E | 0.0 | 1.0 | sin razón finita | 2.0 |

A conserva razón 5 a mayor escala; B conserva la señal elegida por estabilidad/calidad; C conserva razón 5 con máximo uno elegido por el proyecto; D cambia la escala de una razón 2; E elimina el premio de descubrimiento sin reescucha. Son recompensas de relevancia/estabilidad, no anti-sesgo.

La sección consultada del paper establece la razón. La inspección posterior del código oficial confirma defaults 0.2/1 en SASRec_AC/TH de ambos datasets y 1/5 en RC15/GRU_AC: los scripts no usan una única escala universal. B sigue siendo una adaptación declarada; este hallazgo no reabre C. Igual razón no implica igual entrenamiento al combinar CE y TD cuadrático.

## Decisión y alcance

Se conserva B como adaptación de la familia de señal de relevancia, con parametrización ajustada por decisiones de investigación y validation. No se afirma igualdad numérica con el paper. C es una transformación afín de B (C=0.8*B-0.6); no una escala pura. Por decisión de Elias no se ejecuta la corrida adicional C (#129, not planned). La comparación central mantiene B fija y añade el término anti-sesgo; no requiere variar la referencia de relevancia.

No se repite B por la corrección de recarga: los pesos de inferencia ya se reconstruían con la clase correcta; se corrigió restaurar reward/gamma/next_topk/target_every desde config.json para preservar metadatos y futuras comparaciones.

Actualización 2026-11-24: se accedió al ZIP oficial mediante descarga pública selectiva. Se inspeccionaron seis archivos SASRec_AC/TH y GRU_AC; la procedencia, hashes y hallazgos están en [la investigación SAC](../docs/research/sac_xin_investigacion.md) y su JSON de fuentes. Esto amplía la auditoría de pérdidas/recompensas, sin afirmar equivalencia completa línea por línea. El [contrato de TRFL](https://github.com/google-deepmind/trfl/blob/master/docs/trfl.md) y la diferencia de normalización TD quedan declarados.

## Evidencia reproducible

Referencia persistida: reward={'discover': 1.0, 'relisten': 2.0}, gamma=0.5, double_q=swap.

- `config/data.yaml` SHA256 `099d826b81c8d64d068fc85d854f6aeb56ef5ef93fe72f75ab0b019c03b806e2`
- `src/models/sqn/model.py` SHA256 `8fa8d14a68ce07f574dcedffac955e485b3ce0ad0aae7fcbe3186de21c508103`
- `src/models/sqn/loss.py` SHA256 `379e89e3368a8f256962de46a2d17817f1ba0baae53f3c05587cf91f9751796a`
- `src/models/sqn/data.py` SHA256 `87a4a6c38e96204b423739d9ca574d608557f0ee9ae1a672ded2624570cc80e8`
- `src/models/sqn/recommender.py` SHA256 `aec2995e9c3a6c7317e5538540fd621015806f66ef2aca2ffc372651f276c681`

Pruebas: tests/test_sqn.py, tests/test_sqn_td_variants.py, tests/test_sqn_reference.py. Resultados históricos: reports/sqn_eval.md y reports/sqn_stability_paper.md. Regenerar con python -m src.report.sqn_reference_audit.

## Próximo experimento

Mantener B sin penalización como control e incorporar la señal de mitigación en #49/#50, con escala/piloto #56/#57/#54. C no forma parte del alcance activo. Handoffs: handoff/carlos.md y handoff/diego.md.
