"""Control supervisado ponderado por recompensa inmediata (F10.10, #127)."""
from .loss import WeightedCEStep, normalize_weights, reward_weights, validate_weighting, weighted_ce
from .recommender import WeightedCERecommender, load_weighted_ce_config

__all__ = ["WeightedCEStep", "WeightedCERecommender", "load_weighted_ce_config", "normalize_weights",
           "reward_weights", "validate_weighting", "weighted_ce"]
