"""MOPSO-CD: personal-best update and initial evaluations."""

import numpy as np

from pymoo.algorithms.moo.mopso_cd import MOPSO_CD
from pymoo.core.population import Population
from pymoo.optimize import minimize
from pymoo.problems.multi import ZDT1


def _algorithm_with_pbest(F_pbest):
    algorithm = MOPSO_CD(pop_size=len(F_pbest))
    algorithm.random_state = np.random.default_rng(1)
    F_pbest = np.asarray(F_pbest, dtype=float)
    algorithm.pbest = Population.new("X", np.zeros((len(F_pbest), 2)), "F", F_pbest)
    algorithm.pbest_f = F_pbest.copy()
    return algorithm


def test_pbest_follows_dominance():
    algorithm = _algorithm_with_pbest([[1.0, 1.0], [1.0, 1.0]])
    new = Population.new("X", np.ones((2, 2)), "F", np.array([[0.5, 0.5], [2.0, 2.0]]))
    algorithm._update_pbest(new)
    np.testing.assert_array_equal(algorithm.pbest_f, [[0.5, 0.5], [1.0, 1.0]])


def test_pbest_takes_non_dominated_positions_half_of_the_time():
    # The new position and the personal best do not dominate each other. The crowding
    # distance of two points is infinite for both, so it cannot break the tie; the new
    # position must still be taken sometimes (with probability 0.5).
    n = 400
    algorithm = _algorithm_with_pbest(np.tile([1.0, 2.0], (n, 1)))
    new = Population.new("X", np.ones((n, 2)), "F", np.tile([2.0, 1.0], (n, 1)))
    algorithm._update_pbest(new)
    taken = np.mean(algorithm.pbest_f[:, 0] == 2.0)
    assert 0.35 < taken < 0.65


def test_initial_population_is_evaluated_once():
    res = minimize(ZDT1(), MOPSO_CD(pop_size=20), ("n_gen", 3), seed=1, verbose=False)
    # 20 initial evaluations plus 20 for each of the 2 following generations.
    assert res.algorithm.evaluator.n_eval == 60
