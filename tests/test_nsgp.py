import numpy as np

import nsgp
import rule
import search


def test_objectives_put_least_and_pop_at_the_corners():
    b = {"LEAST": (0.6, 0.1), "POP": (1.2, 0.7)}
    assert np.allclose(nsgp.objectives(0.6, 0.1, b), (1.0, 0.0))
    assert np.allclose(nsgp.objectives(1.2, 0.7, b), (0.0, 1.0))
    assert nsgp.objectives(1.0, float("nan"), b) == (nsgp.WORST, nsgp.WORST)


def test_objectives_match_the_single_objective_fitness():
    b = {"LEAST": (0.6, 0.1), "POP": (1.2, 0.7)}
    f1, f2 = nsgp.objectives(0.9, 0.3, b)
    assert np.isclose(0.5 * f1 + 0.5 * f2, search.fitness(0.9, 0.3, b))


def test_nondominated_ranks():
    F = [(0, 1), (1, 0), (0.5, 0.5), (1, 1), (2, 2), (1, 1)]
    assert nsgp.nondominated_ranks(F).tolist() == [0, 0, 0, 1, 2, 1]


def test_crowding_gives_the_ends_infinity():
    d = nsgp.crowding([(0, 1), (0.25, 0.5), (1, 0)])
    assert np.isinf(d[0]) and np.isinf(d[2])
    assert np.isclose(d[1], 1.0 + 1.0)          # (1 - 0) / 1 on each objective


def test_hypervolume():
    assert np.isclose(nsgp.hv([(0.5, 0.5)], (1, 1)), 0.25)
    assert np.isclose(nsgp.hv([(0, 0.5), (0.5, 0), (0.6, 0.6)], (1, 1)), 0.75)   # third point dominated
    assert nsgp.hv([(1.2, 0.0)], (1, 1)) == 0.0                                    # outside the reference


def test_igd_is_zero_on_the_reference_front():
    ref = [(0, 1), (1, 0)]
    assert nsgp.igd(ref, ref) == 0.0
    assert np.isclose(nsgp.igd([(0, 1)], ref), np.sqrt(2) / 2)


def test_select_keeps_the_best_and_front_lists_each_rule_once():
    pool = [rule.from_text(t) for t in ["AV", "AV", "CR", "HEAD", "TA"]]
    for ind, obj in zip(pool, [(0, 1), (0, 1), (1, 0), (0.5, 0.5), (2, 2)]):
        ind.obj = obj
    kept = nsgp.select(pool, 4)
    assert sorted(rule.to_text(i) for i in kept) == ["AV", "AV", "CR", "HEAD"]
    assert [rule.to_text(i) for i in nsgp.front(kept)] == ["AV", "HEAD", "CR"]
