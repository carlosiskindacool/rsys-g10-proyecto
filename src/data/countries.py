"""Normalización de países a ISO-2. Reglas en config/data.yaml (countries)."""
import pandas as pd
import pycountry

UNMAPPED = "UNMAPPED"


def _build_lookup(cfg_countries):
    iso = {c.alpha_2 for c in pycountry.countries}
    names = {}
    for c in pycountry.countries:
        for attr in ("name", "official_name", "common_name"):
            v = getattr(c, attr, None)
            if v:
                names[v.lower()] = c.alpha_2
    overrides = {str(k).lower(): v for k, v in (cfg_countries.get("name_to_iso2") or {}).items()}
    return iso, names, overrides


def normalize_country(series, cfg_countries):
    """Devuelve (serie normalizada, DataFrame de valores no mapeados con conteo).

    0 / vacío -> UNKNOWN. Valores sin regla -> UNMAPPED (no se infiere nada).
    """
    iso, names, overrides = _build_lookup(cfg_countries)
    unknown_vals = {str(v) for v in cfg_countries["unknown_values"]}
    unknown = cfg_countries["unknown_label"]
    ambiguous = {str(v) for v in cfg_countries.get("ambiguous_values") or []}
    cache = {}

    def one(v):
        if v in cache:
            return cache[v]
        v_s = v.strip() if isinstance(v, str) else ""
        if v_s in unknown_vals:
            r = unknown
        elif v_s in ambiguous:
            r = UNMAPPED
        elif v_s.lower() in overrides:
            r = overrides[v_s.lower()]
        elif v_s in iso:
            r = v_s
        elif v_s.upper() in iso and len(v_s) == 2:
            r = v_s.upper()
        elif v_s.lower() in names:
            r = names[v_s.lower()]
        else:
            r = UNMAPPED
        cache[v] = r
        return r

    out = series.map(one)
    bad = series[out == UNMAPPED].value_counts().rename_axis("raw_value").reset_index(name="n")
    return out, bad
