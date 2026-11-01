# ADR-005 — Timestamps anómalos y desempate de eventos

- **Estado:** decidida
- **Fecha:** 2026-11-01
- **Decidió:** Elias Ayaach, a cargo del tema
- **Tarea:** F1.2 ([#13](https://github.com/carlosiskindacool/rsys-g10-proyecto/issues/13))
- **Configuración:** sección `sequences` de `config/data.yaml`

## Contexto

Para construir secuencias temporales por usuario (F1.1) hay que ordenar los 252.984.396 eventos del archivo
de timestamps. El barrido de `reports/rl_feasibility.md` encontró dos problemas:

1. **Un timestamp imposible.** El mínimo del archivo es `1970-01-01 01:00:36`, el epoch de Unix: un valor
   centinela, no una escucha real. Afecta a un solo usuario, `user_id` 20744, con 4.473 eventos y última
   escucha en 2017. Ningún otro usuario tiene escuchas anteriores a 2005; el percentil 0,1% de la primera
   escucha es febrero de 2005.
2. **Empates.** 95.915 eventos (0,038%) comparten el segundo exacto con otro evento del mismo usuario. Sin
   una regla, el orden entre ellos depende de la implementación y dos corridas pueden producir trayectorias
   distintas.

## Decisión

1. **Se descarta completo al usuario con timestamps inválidos.** Es inválido todo timestamp anterior a
   `2002-01-01` (Last.fm/Audioscrobbler no existía antes). Hoy esto excluye solo al usuario 20744.
   Descartar al usuario completo, y no solo sus eventos inválidos, evita una trayectoria con un hueco o un
   salto de décadas.
2. **Los empates se ordenan según su orden de aparición en el archivo descargado.** En la práctica: ordenar
   por (timestamp, posición de la fila en el archivo).

## Consecuencias

- La regla es determinista: el mismo archivo produce siempre la misma trayectoria. F1.1 debe verificarlo con
  un test (dos corridas, el mismo hash de secuencias).
- El archivo viene mayoritariamente en orden descendente de tiempo dentro de cada usuario, así que entre
  eventos empatados el orden que se conserva probablemente sea el inverso del real. Con 0,16% de eventos
  afectados (conteo exacto de F1.1) y sin información para saber el orden verdadero, aceptamos ese costo a
  cambio de una regla simple.
- **No cambia los resultados de H1.** El split aleatorio de H1 no usa timestamps. El usuario 20744 sale solo
  de los splits temporales (F1.5 en adelante).
- La sección `sequences` no entra en las huellas de caché actuales (`build_fingerprint`,
  `config_fingerprint`), así que agregarla no fuerza a reconstruir `data/processed/`. F1.1 debe incluirla en
  la huella de las secuencias.

## Nota de implementación (F1.1, 2026-11-01)

Al implementar F1.1 se encontró que el archivo **no** viene agrupado por usuario, como suponía
`reports/rl_feasibility.md`: los usuarios aparecen intercalados en tramos cortos. Por eso el conteo de empates
de arriba (95.915), que viene de ese reporte, solo comparaba filas adyacentes.

La decisión no cambia. `src/data/temporal.py` ordena en dos pasadas y desempata explícitamente por la posición
de la fila en el archivo, así que el orden de aparición queda bien definido aunque el mismo usuario aparezca
en muchos tramos. El conteo exacto es **404.713 eventos (0,16%)** que comparten el segundo con el evento anterior del mismo
usuario, cuatro veces lo que estimaba el reporte; queda en `data/processed/sequences/info.json`
(`ties_within_user`). Con 0,16% la conclusión de arriba se mantiene. Ver la discrepancia D8 en `planning/project_plan.yaml`.
