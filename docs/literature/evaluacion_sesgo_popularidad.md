# Evaluación offline bajo sesgo de popularidad

Referencias para la pendiente "Cómo evaluar si los ítems de nicho que se recomiendan le gustarían al usuario" de
[`docs/decisions/README.md`](../decisions/README.md). Se agregaron el 2026-11-05. Las citas se verificaron contra
Crossref, DBLP o la página del editor; el resumen de cada una dice lo que se usa de ella aquí y no reemplaza
leerla antes de citarla en el informe.

## El problema: el test favorece lo popular

Las escuchas guardadas no son una muestra al azar de lo que le gusta al usuario. Los ítems populares se
muestran más, así que también se escuchan más. El feedback es *missing-not-at-random* (MNAR), y un test armado
con esas escuchas premia recomendar lo popular. Un modelo que recomienda bien la cola larga puede sacar menos
nDCG sin ser peor.

## Referencias

- **Steck, H. (2011).** Item popularity and recommendation accuracy. En *Proceedings of the 5th ACM Conference
  on Recommender Systems (RecSys '11)*, pp. 125–132. ACM.
  [doi:10.1145/2043932.2043957](https://doi.org/10.1145/2043932.2043957)
  - Las recomendaciones de la cola larga suelen considerarse más valiosas, pero el acierto medido cae hacia la
    cola. El paper cuantifica ese trade-off.
  - Es la cita para "bajar el sesgo puede bajar el nDCG medido".

- **Bellogín, A., Castells, P. y Cantador, I. (2017).** Statistical biases in Information Retrieval metrics for
  recommender systems. *Information Retrieval Journal*, 20(6), 606–634.
  [doi:10.1007/s10791-017-9312-z](https://doi.org/10.1007/s10791-017-9312-z)
  ([PDF del autor](https://abellogin.github.io/2017/irj.pdf))
  - Identifica dos sesgos al usar métricas de IR (precision, nDCG) para evaluar recomendadores: el de dispersión
    (*sparsity*) y el de popularidad.
  - Analiza cómo distorsionan la medición y propone dos diseños experimentales para reducirlos.
  - Es la cita para "el nDCG offline está sesgado hacia lo popular", y el lugar donde buscar diseños de test
    alternativos (opción 1 de la pendiente).

- **Yang, L., Cui, Y., Xuan, Y., Wang, C., Belongie, S. y Estrin, D. (2018).** Unbiased offline recommender
  evaluation for missing-not-at-random implicit feedback. En *Proceedings of the 12th ACM Conference on
  Recommender Systems (RecSys '18)*, pp. 279–287. ACM.
  [doi:10.1145/3240323.3240355](https://doi.org/10.1145/3240323.3240355)
  ([PDF](https://par.nsf.gov/servlets/purl/10349185))
  - Sostiene que, por el sesgo de popularidad de las plataformas, los datos implícitos registrados son MNAR.
  - Propone un evaluador offline con *inverse propensity scoring* (IPS), donde la propensión se estima a partir
    de la popularidad del ítem.
  - Es la base de la opción 2 de la pendiente: un nDCG con pesos por propensión.
  - Nota: DBLP lista a Wang antes que a Xuan; el orden de arriba es el del PDF del paper.
