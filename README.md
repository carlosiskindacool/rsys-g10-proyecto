# rsys-g10-proyecto
Repositorio desarrollo proyecto final IIC3633 Sistemas Recomendadores

## Capa de datos (Deezer, Zenodo 13309698, CC BY 4.0)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name rsys-g10 --display-name "Python (rsys-g10)"
make all        # descarga+md5 → validación → tablas → split → go/no-go → tests
```

```python
from src.data import load_dataset
data = load_dataset(seed=42)
data.train, data.test, data.users, data.items, data.user_profiles
data.train_csr                      # scipy CSR (n_users × n_items), binaria
data.user_to_idx, data.item_to_idx, data.idx_to_user, data.idx_to_item
data.get_artist_country("origin")   # Series por item_idx: ISO-2 | UNKNOWN | UNMAPPED  (origin|active|musicbrainz)
data.eval_user_idx                  # usuarios evaluables (≥1 en train y ≥1 en test)
```

- Todas las decisiones ambiguas viven en [config/data.yaml](config/data.yaml). Reportes: [reports/data_quality.md](reports/data_quality.md), [reports/go_no_go.md](reports/go_no_go.md).
- `data/raw/deezer` es inmutable (con md5); `data/processed` se regenera. Splits en `data/processed/splits/seed_<seed>/`.
- Popularidad y perfiles de usuario se calculan **solo con train**; los índices (`user_idx`, `item_idx`) son estables entre seeds (orden por id original).
- `train_csr` tiene una fila por usuario válido; los usuarios no evaluables (<min_interactions) tienen fila vacía. Usar `eval_user_idx`.
- `interaction_count` = streams (suma de `n_streams`) en train; `unique_user_count` = usuarios distintos en train. `popularity` usa `popularity.base_metric`.
- Sin timestamps en el dataset: el split es aleatorio por usuario, no temporal.
