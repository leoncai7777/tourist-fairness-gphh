import random

import numpy as np
from deap import gp
import pandas as pd

import figures
import rule
import search
import sim


def test_protected_div():
    assert rule.protected_div(np.array([4.0, 3.0]), np.array([2.0, 0.0])).tolist() == [2.0, 1.0]


def test_rule_text_round_trip():
    text = "add(mul(AV, HEAD), div(CR, RemT))"
    assert rule.to_text(rule.from_text(text)) == text


def test_terminals_have_one_value_per_candidate(day):
    state = sim.State(day)
    state.now, state.visitor, state.here, state.stops = 600.0, 0, 0, 1
    values = rule.terminals(state, np.array([1, 2]))
    assert len(values) == len(rule.TERMINALS) == 13
    assert all(np.shape(x) == (2,) for x in values)
    named = dict(zip(rule.TERMINALS, values))
    assert named["TA"].tolist() == [10.0, 10.0]
    assert named["RemT"].tolist() == [240.0, 240.0]          # 540 + 300 - 600
    assert named["STOPS"].tolist() == [1.0, 1.0]


def test_gp_policy_takes_the_highest_score_and_breaks_ties_by_site(day):
    state = sim.State(day)
    state.now, state.visitor, state.here = 600.0, 0, 0
    candidates = np.array([1, 2])
    assert rule.GPPolicy(rule.from_text("AV"))(state, candidates) == 1
    assert rule.GPPolicy(rule.from_text("sub(AV, AV)"))(state, candidates) == 1


def test_fitness_scaling():
    b = {"LEAST": (0.6, 0.1), "POP": (1.2, 0.7)}
    assert np.isclose(search.fitness(0.6, 0.1, b), 0.5)
    assert np.isclose(search.fitness(1.2, 0.7, b), 0.5)
    assert np.isclose(search.fitness(1.2, 0.1, b), 0.0)


def test_schedule_visits_every_day_before_repeating():
    dates = list(pd.date_range("2019-03-04", periods=5))
    plan = search.schedule(1, dates, generations=12)
    assert len(plan) == 13
    assert sorted(d for d, _ in plan[:5]) == dates
    assert plan == search.schedule(1, dates, generations=12)
    assert all(rep >= search.FIRST_TRAINING_REPLICATE + 100 for _, rep in plan)


def test_monitor_days_come_from_different_months():
    dates = list(pd.date_range("2019-01-01", "2019-12-31"))
    picked = search.monitor_dates(dates, 10)
    assert len({d.month for d in picked}) == 10


def test_convergence_rule():
    still_falling = pd.Series(np.linspace(1.0, 0.0, 51))
    flat_end = pd.Series(np.r_[np.linspace(1.0, 0.0, 41), np.zeros(10)])
    assert not figures.converged(still_falling)[0]
    assert figures.converged(flat_end)[0]


def test_grow_keeps_within_depth_and_mutation_spares_the_root():
    random.seed(0)
    for _ in range(200):
        assert gp.PrimitiveTree(rule.grow(rule.PSET)).height <= 3
    tb = rule.toolbox()
    parent = "add(mul(AV, CR), sub(HEAD, TA))"
    for _ in range(50):
        (child,) = tb.mutate(rule.from_text(parent))
        assert child[0].name == "add"                # the root is never the mutation point


def test_initial_population_has_no_duplicates():
    random.seed(0)
    pop = rule.toolbox().population(n=200)
    assert len({str(i) for i in pop}) == 200
