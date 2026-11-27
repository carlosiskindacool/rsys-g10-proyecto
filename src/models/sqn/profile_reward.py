"""Per-discovery popularity penalties, using the train profile of the listener (ADR-015)."""
import math
from numbers import Real
from pathlib import Path

import numpy as np
import yaml


CANDIDATES = ("relative_clipped", "symmetric_ratio")
VERSION = "profile_median_v1"


def validate_profile_reward(spec):
    if set(spec) != {"candidate", "alpha", "discover", "relisten", "version"}:
        raise ValueError("expected candidate, alpha, discover, relisten and version")
    if spec["version"] != VERSION or spec["candidate"] not in CANDIDATES:
        raise ValueError("unsupported profile reward candidate or version")
    if (spec["discover"], spec["relisten"]) != (1., 2.):
        raise ValueError("profile mitigation requires B=(1,2)")
    alpha = spec["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")


def read_profile_reward(path):
    spec = yaml.safe_load(Path(path).read_text())
    if not isinstance(spec, dict):
        raise ValueError("expected a reward mapping")
    validate_profile_reward(spec)
    return spec


def penalty(popularity, median, kind):
    """Costs in [0,1]; invalid user reference falls back to B."""
    p, m = np.broadcast_arrays(np.asarray(popularity, float), np.asarray(median, float))
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('item popularity must be finite and nonnegative')
    valid = np.isfinite(m) & (m > 0)
    out = np.zeros(p.shape, dtype=float)
    if kind == 'relative_clipped':
        out[valid] = np.minimum(np.abs(p[valid] / m[valid] - 1), 1)
    elif kind == 'symmetric_ratio':
        out[valid] = np.abs(p[valid] - m[valid]) / (p[valid] + m[valid])
    else:
        raise ValueError(kind)
    return out, valid
