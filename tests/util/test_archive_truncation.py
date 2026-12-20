import numpy as np

from pymoo.core.population import Population
from pymoo.util.archive import MultiObjectiveArchive as Archive


def _pop(n):
    X = np.random.default_rng(0).random((n, 2))
    return Population.new(X=X, F=np.column_stack([X[:, 0], 1 - X[:, 0]]))


def test_legacy_truncation_signature_still_works():
    calls = []

    def legacy(sols, k):
        calls.append(k)
        return sols[:k]

    archive = Archive(max_size=5, truncation=legacy)
    archive = archive.add(_pop(10), random_state=np.random.default_rng(1))

    assert calls == [5]
    assert len(archive) == 5


def test_truncation_receives_random_state():
    seen = []

    def new(sols, k, random_state=None):
        seen.append(random_state)
        return sols[:k]

    rs = np.random.default_rng(1)
    Archive(max_size=5, truncation=new).add(_pop(10), random_state=rs)

    assert seen == [rs]
