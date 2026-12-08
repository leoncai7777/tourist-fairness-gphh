import numpy as np
import pandas as pd

import data


def test_gini_hat():
    assert data.gini_hat([5, 5, 5]) == 0
    assert np.isclose(data.gini_hat([0, 0, 9]), 1)
    assert np.isnan(data.gini_hat([4]))
    assert np.isnan(data.gini_hat([0, 0]))


def test_clean_keeps_known_sites_and_first_entry_per_site():
    entries = pd.DataFrame({"card": ["x"] * 4, "date": [pd.Timestamp("2019-03-04")] * 4,
                            "site_name": ["Duomo", "Arena", "Arena", "Somewhere else"],
                            "t": [600.0, 540.0, 700.0, 560.0]})
    d = data.clean(entries)
    assert d.site.tolist() == [49, 52]          # Arena first in time, then Duomo; repeat and unknown dropped
    assert d.stop.tolist() == [1, 2]
    assert d.visitor.unique().tolist() == ["x_20190304"]


def test_stay_is_gap_minus_walk():
    d = pd.DataFrame({"visitor": ["v", "v"], "date": [pd.Timestamp("2019-03-04")] * 2,
                      "stop": [1, 2], "site": [49, 52], "t": [540.0, 620.0]})
    out = data.add_stays(d, {(49, 52): 15.0})
    assert out.stay.iloc[0] == 65
    assert np.isnan(out.stay.iloc[1])


def test_split_keeps_whole_weeks():
    dates = pd.date_range("2019-01-07", "2019-01-27")      # ISO weeks 2, 3 and 4
    days = data.split_days(dates)
    assert set(days[days.week == 2].split) == {"test"}
    assert set(days[days.week.isin([3, 4])].split) == {"train"}


def test_occupancy_interval_is_cut_at_the_next_entry_but_never_negative():
    visits = pd.DataFrame({"visitor": ["v"] * 3, "date": [pd.Timestamp("2019-03-04")] * 3, "site": [1, 2, 3],
                           "t": [540.0, 570.0, 575.0], "next_t": [570.0, 575.0, np.nan],
                           "walk": [10.0, 10.0, np.nan]})
    iv = data.occupancy_intervals(visits, pd.Series({1: 60.0, 2: 30.0, 3: 30.0}))
    assert iv.end.tolist() == [560.0, 570.0, 605.0]     # cut at 570 - 10; max(t, 565) = 570; last stop t + d


def test_budget_includes_waiting_for_opening():
    d = pd.DataFrame({"visitor": ["v", "v"], "date": [pd.Timestamp("2019-03-04")] * 2,
                      "site": [1, 2], "t": [500.0, 560.0]})
    s = pd.DataFrame({"d": [30.0, 30.0]}, index=[1, 2])
    window = lambda site, month: (480.0, 1080.0) if site == 1 else (600.0, 1080.0)   # noqa: E731
    row = data.visitor_table(d, s, window, {(1, 2): 10.0}).iloc[0]
    assert row.span == 90                       # 560 - 500 + 30
    assert row.budget == 130                    # site 2 opens at 600: 600 + 30 - 500


def test_availability_needs_half_of_the_weekdays_and_never_site_300():
    mondays = pd.to_datetime(["2019-03-04", "2019-03-11", "2019-03-18"])
    train = pd.DataFrame({"date": list(mondays) * 2 + [mondays[0]] * 2,
                          "site": [49] * 3 + [300] * 3 + [61, 52]})
    train = pd.concat([train, pd.DataFrame({"date": [mondays[1]], "site": [52]})])
    calendar = data.weekday_calendar(train)
    open_ = data.available_sites(calendar, [pd.Timestamp("2019-03-25")])[pd.Timestamp("2019-03-25")]
    assert 49 in open_ and 52 in open_          # 3 of 3 and 2 of 3 Mondays
    assert 61 not in open_                      # 1 of 3 Mondays
    assert 300 not in open_                     # never, whatever the data
