## Qué hace

<!-- Una o dos frases. -->

Closes #<!-- número de la issue; usa "Refs #N" si el trabajo es parcial -->

## Evidencia

<!-- Archivos, tablas, figuras o cifras que produce. Cómo reproducirlo. -->

## Checklist

- [ ] `python planning/plan.py status <ID> done` (o `in_progress` si es parcial) y el cambio del YAML va en este PR
- [ ] `python planning/plan.py unblocked --apply`
- [ ] `python planning/plan.py check` sin errores
- [ ] `pytest -q` pasa
- [ ] Bitácora (`docs/decisions/README.md`) y `README.md` actualizados si corresponde
- [ ] Ninguna decisión usa test; popularidad y perfiles solo desde train
