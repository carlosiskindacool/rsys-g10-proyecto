"""F4.1 y F4.2 — Métricas de exposición: cuánta cola larga entra al Top-K y cómo se reparte el catálogo.

%ΔMedian y ARP dicen cuán popular es lo recomendado, pero no si el modelo abre el catálogo. Dos modelos
pueden tener el mismo ARP y uno recomendar siempre las mismas 50 canciones a todos. Estas métricas lo
distinguen.

Por usuario (F4.1):

    APLT@k(u) = |{i ∈ L_u : grupo(i) ∈ LONG_TAIL}| / k

    Fracción de la lista de u que es cola larga (Abdollahpouri et al., 2019, "Managing Popularity Bias in
    Recommender Systems with Personalized Re-ranking"). Se agrega con la media entre usuarios.
    El grupo de cada ítem es el `item_group` calculado solo con train (head / middle / tail / unseen).
    Cuenta como cola larga `tail` y también `unseen`: un ítem sin ninguna escucha en train es aún menos
    popular que uno de la cola, y dejarlo fuera premiaría al modelo que no lo recomienda.

Sobre todas las listas (F4.2):

    exposure(i)  = número de listas Top-K en que aparece i
    Coverage@k   = |{i : exposure(i) > 0}| / n_items
    Gini@k       = Σ_j (2j − n − 1) · x_(j) / (n · Σ_j x_(j)),  x_(1) ≤ … ≤ x_(n) las exposiciones ordenadas

    n es el catálogo COMPLETO (n_items), incluidos los ítems nunca recomendados (exposición 0), como en
    el resto del protocolo (no se filtra el catálogo por popularidad). Gini = 0 si todos los ítems se
    recomiendan lo mismo; tiende a 1 si unos pocos acaparan todas las listas (el máximo exacto es
    (n − 1) / n, cuando un solo ítem recibe toda la exposición).
"""
import numpy as np

LONG_TAIL_GROUPS = ("tail", "unseen")


def long_tail_mask(item_group, groups=LONG_TAIL_GROUPS):
    """Vector booleano por item_idx: True si el ítem es cola larga. `item_group` ordenado por item_idx."""
    return np.isin(np.asarray(item_group, dtype=object), groups)


def aplt(recs, is_long_tail):
    """APLT@k por usuario: fracción de la lista (n_users, k) que cae en la cola larga."""
    recs = np.asarray(recs)
    return is_long_tail[recs].mean(axis=1)


def item_exposure(recs, n_items):
    """Veces que cada ítem (0..n_items-1) aparece en el conjunto de listas."""
    return np.bincount(np.asarray(recs).ravel(), minlength=n_items)


def coverage(recs, n_items):
    """Fracción del catálogo recomendada al menos una vez."""
    return float((item_exposure(recs, n_items) > 0).sum() / n_items)


def gini(x):
    """Coeficiente de Gini de un vector de exposiciones no negativas (0 = reparto parejo)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    j = np.arange(1, n + 1)
    return float(((2 * j - n - 1) * x).sum() / (n * total))


def exposure_summary(recs, n_items, is_long_tail=None):
    """Fila resumen de exposición de un modelo a partir de sus listas (n_users, k)."""
    recs = np.asarray(recs)
    k = recs.shape[1]
    exp = item_exposure(recs, n_items)
    out = {f"Coverage@{k}": float((exp > 0).sum() / n_items),
           f"Gini@{k}": gini(exp),
           "ítems recomendados": int((exp > 0).sum())}
    if is_long_tail is not None:
        out[f"APLT@{k}"] = float(aplt(recs, is_long_tail).mean())
    return out
