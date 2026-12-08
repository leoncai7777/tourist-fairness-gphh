import numpy as np

import sim
from conftest import DATE, make_world


def test_crowding_splits_an_interval_over_hours():
    crowd = sim.Crowding([(0, 30.0, 90.0)], peak=np.array([1.0]))
    assert crowd.table == {(0, 0): 30.0, (0, 1): 30.0}
    assert crowd.at(0, 45.0) == 0.5             # 30 person-minutes / 60 / peak 1
    assert crowd.at(0, 150.0) == 0


def test_replay_of_the_observed_day(day):
    assert day.evaluated.tolist() == [True, True, False]
    assert day.observed.A[:2].tolist() == [1.5, 0.75]
    assert np.allclose(day.observed.T[:2], 10 / 60)
    assert day.observed.x.tolist() == [1, 2, 2]


def test_observed_order_keeps_routes_and_entries(day):
    res = sim.simulate(day, sim.ObservedOrder(), replicate=0)
    assert res.stops.tolist() == [2, 2, 0]       # background visitors are not simulated
    assert np.array_equal(res.new.A[:2], day.observed.A[:2])
    assert np.allclose(res.new.T[:2], day.observed.T[:2])
    assert res.new.x.tolist() == [1, 2, 2]       # every entry of the day is counted once
    assert res.r.shape == (2,)


def test_same_replicate_gives_the_same_day(day):
    a = sim.simulate(day, sim.RandomNext(), replicate=3)
    b = sim.simulate(day, sim.RandomNext(), replicate=3)
    assert np.array_equal(a.r, b.r) and a.g_hat == b.g_hat


def test_stop_limit_and_reasons(day):
    res = sim.simulate(day, sim.pop, replicate=0)
    assert all(res.stops[v] <= day.limit[v] for v in range(day.n) if day.evaluated[v])
    assert res.end_reason[2] == "background"
    assert res.end_reason[0] == "limit"


def test_a_tight_budget_ends_the_day_early():
    day = make_world(budget_a=70.0).day(DATE)    # after site 1 nothing fits by 9:00 + 70 minutes
    res = sim.simulate(day, sim.pop, replicate=0)
    assert res.stops[0] == 1
    assert res.end_reason[0] == "none feasible"


def test_reference_policies_choose_as_described(day):
    state = sim.State(day)
    candidates = np.array([1, 2])
    state.entries[:] = [0, 5, 1]
    assert sim.pop(state, candidates) == 1       # site index 1 has A = 0.5 > 0.25
    assert sim.least(state, candidates) == 2     # site index 2 has fewer entries
