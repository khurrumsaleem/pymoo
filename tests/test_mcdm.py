import numpy as np
from numpy.testing import assert_allclose

from pymoo.mcdm.pseudo_weights import PseudoWeights


def test_pseudo_weights_constant_objective():
    # The second objective is constant, so it cannot discriminate between
    # the points; the choice must follow the first objective alone.
    F = np.array([[0.0, 5.0], [0.5, 5.0], [1.0, 5.0]])
    index, pseudo_weights = PseudoWeights(np.array([1.0, 0.0])).do(F, return_pseudo_weights=True)
    assert index == 0
    # The last point sits at the nadir of every varying objective, so
    # its weights fall back to uniform instead of NaN.
    assert_allclose(pseudo_weights, [[1.0, 0.0], [1.0, 0.0], [0.5, 0.5]])


def test_pseudo_weights_single_point():
    index, pseudo_weights = PseudoWeights(np.array([0.5, 0.5])).do(np.array([[1.0, 2.0]]), return_pseudo_weights=True)
    assert index == 0
    assert_allclose(pseudo_weights, [[0.5, 0.5]])


def test_pseudo_weights_unchanged_for_varying_objectives():
    F = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    index, pseudo_weights = PseudoWeights(np.array([0.5, 0.5])).do(F, return_pseudo_weights=True)
    assert index == 1
    assert_allclose(pseudo_weights, [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])


def test_pseudo_weights_all_objectives_constant():
    F = np.full((3, 2), 2.0)
    index, pseudo_weights = PseudoWeights(np.array([0.5, 0.5])).do(F, return_pseudo_weights=True)
    assert not np.isnan(pseudo_weights).any()
    assert_allclose(pseudo_weights, 0.5)


def test_pseudo_weights_explicit_ideal_equals_nadir():
    F = np.array([[0.0, 1.0], [1.0, 0.0]])
    ideal = nadir = np.array([0.0, 0.0])
    _, pseudo_weights = PseudoWeights(np.array([0.5, 0.5])).do(F, ideal=ideal, nadir=nadir, return_pseudo_weights=True)
    assert not np.isnan(pseudo_weights).any()
