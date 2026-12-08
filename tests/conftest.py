"""A tiny world of three sites and three visitors on one date, so the tests need no real data."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sim  # noqa: E402

DATE = pd.Timestamp("2019-03-04")   # a Monday


def make_world(budget_a=300.0):
    """Sites 1, 2, 3 open 8:00-18:00, 10 minutes apart on foot.
    Visitor a: site 1 at 9:00, site 2 at 10:20. Visitor b: site 2 at 10:00, site 3 at 10:50.
    Visitor c: one stop, site 3 at 11:40 (background)."""
    sites = pd.DataFrame({"A": [1.0, 0.5, 0.25], "d": [60.0, 30.0, 30.0], "usual_peak": [2.0, 2.0, 2.0],
                          "o": [480.0] * 3, "c": [1080.0] * 3}, index=pd.Index([1, 2, 3], name="site"))
    hours = pd.DataFrame(columns=["site", "month", "o", "c"])
    walk = {(a, b): (0.0 if a == b else 10.0) for a in (1, 2, 3) for b in (1, 2, 3)}
    visitors = pd.DataFrame({"visitor": ["a", "b", "c"], "date": [DATE] * 3, "start": [540.0, 600.0, 700.0],
                             "budget": [budget_a, 300.0, 30.0], "stops": [2, 2, 1]})
    visits = pd.DataFrame({"visitor": ["a", "a", "b", "b", "c"], "date": [DATE] * 5, "stop": [1, 2, 1, 2, 1],
                           "site": [1, 2, 2, 3, 3], "t": [540.0, 620.0, 600.0, 650.0, 700.0],
                           "next_t": [620.0, None, 650.0, None, None], "walk": [10.0, None, 10.0, None, None]})
    return sim.World(sites, hours, visitors, visits, {DATE: [1, 2, 3]}, walk)


@pytest.fixture
def world():
    return make_world()


@pytest.fixture
def day(world):
    return world.day(DATE)
