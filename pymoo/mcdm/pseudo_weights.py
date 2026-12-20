"""Pseudo-weights decision making method."""

import numpy as np

from pymoo.core.decision_making import DecisionMaking


class PseudoWeights(DecisionMaking):
    def __init__(self, weights, **kwargs) -> None:
        super().__init__(**kwargs)
        self.weights = weights

    def _do(self, F, return_pseudo_weights=False, **kwargs):
        ideal, nadir = self.ideal, self.nadir

        if ideal is None:
            ideal = F.min(axis=0)
        if nadir is None:
            nadir = F.max(axis=0)

        # normalized distance to the worst solution; an objective that is
        # constant over the front (nadir == ideal) contributes zero instead
        # of dividing by zero and turning every pseudo weight into NaN
        objective_range = nadir - ideal
        pseudo_weights = np.divide(
            nadir - F,
            objective_range,
            out=np.zeros_like(F, dtype=float),
            where=objective_range != 0,
        )

        # normalize weights to sum up to one; a point at the nadir in every
        # objective (including a single-point front) gets uniform weights
        totals = np.sum(pseudo_weights, axis=1, keepdims=True)
        pseudo_weights = np.divide(
            pseudo_weights,
            totals,
            out=np.full_like(pseudo_weights, 1.0 / F.shape[1]),
            where=totals != 0,
        )

        # search for the closest individual having this pseudo weights
        I = np.argmin(np.sum(np.abs(pseudo_weights - self.weights), axis=1))  # noqa: E741

        if return_pseudo_weights:
            return I, pseudo_weights
        else:
            return I
