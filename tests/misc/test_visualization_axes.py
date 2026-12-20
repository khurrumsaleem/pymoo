"""The radial plot helpers must draw on the axes they are given (#836)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pymoo.visualization.petal import Petal
from pymoo.visualization.radar import Radar
from pymoo.visualization.util import (
    get_uniform_points_around_circle,
    plot_axes_lines,
    plot_circle,
    plot_radar_line,
)

F = np.array([[0.2, 0.5, 0.8], [0.6, 0.3, 0.4]])


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "helper",
    [
        lambda ax: plot_circle(ax),
        lambda ax: plot_radar_line(ax, get_uniform_points_around_circle(3)),
        lambda ax: plot_axes_lines(ax, get_uniform_points_around_circle(3)),
    ],
    ids=["plot_circle", "plot_radar_line", "plot_axes_lines"],
)
def test_helper_draws_on_given_axes_not_current_axes(helper):
    _, (target, current) = plt.subplots(1, 2)
    assert plt.gca() is current

    helper(target)

    assert len(target.lines) > 0
    assert len(current.lines) == 0


# Each subplot gets its own outline: the circle and one line per objective for
# Petal, the outer polygon and one line per objective for Radar.
@pytest.mark.parametrize("plot_cls", [Petal, Radar])
def test_every_subplot_gets_its_own_outline(plot_cls):
    plot = plot_cls(bounds=[0, 1])
    plot.add(F)
    plot.do()

    n_lines = [len(ax.lines) for ax in plot.ax.flat]
    assert n_lines == [1 + F.shape[1]] * len(F)
