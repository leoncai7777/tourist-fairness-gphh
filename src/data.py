"""
Data preparation for the VeronaCard 2019 entries.

Cleans the entries, splits the days into training and test days, and computes
what the simulator needs: site statistics, monthly opening hours, the
availability calendar, the visitors with their time budgets, and a table of
days. Every statistic comes from the training days only.

Run from the repository root:  python3 src/data.py
Reads   data/verona/veronacard_2019_opendata.csv and data/verona/poi_time_travel.csv
Writes  data/verona/prepared/
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "verona"
OUT = DATA / "prepared"

SITE_ID = {"Arena": 49, "Casa Giulietta": 61, "Torre Lamberti": 59, "Castelvecchio": 71,
           "Santa Anastasia": 54, "Duomo": 52, "Teatro Romano": 42, "Palazzo della Ragione": 58,
           "San Fermo": 62, "Tomba Giulietta": 202, "San Zeno": 63, "Museo Lapidario": 76,
           "Giardino Giusti": 75, "Museo Storia": 201, "Museo Miniscalchi": 300}
NEVER_AVAILABLE = {300}      # Museo Miniscalchi: too few entries to infer when it is open
TEST_WEEKS = {2, 5, 8}       # ISO week number mod 10; about 30% of the days


# ---------------------------------------------------------------- entries

def load_entries(path=DATA / "veronacard_2019_opendata.csv"):
    """Card id, date, entry time in minutes after midnight, and site name."""
    raw = pd.read_csv(path)
    out = pd.DataFrame({"card": raw.id_veronacard,
                        "date": pd.to_datetime(raw.data_visita.astype(str), format="%d/%m/%y"),
                        "site_name": raw.sito_nome})
    hours_minutes = raw.ora_visita.str.split(":", expand=True).astype(int)
    out["t"] = (hours_minutes[0] * 60 + hours_minutes[1]).astype(float)
    return out


def load_walk(path=DATA / "poi_time_travel.csv"):
    """Walking time in minutes between two site ids."""
    w = pd.read_csv(path)
    return {(a, b): float(t) for a, b, t in zip(w.poi_start, w.poi_dest, w.time_travel)}


def clean(entries):
    """The 15 sites only; a visitor is one card on one date; only the first entry of a site
    in a visitor's day; stops numbered in time order."""
    d = entries[entries.site_name.isin(SITE_ID)].copy()
    d["site"] = d.site_name.map(SITE_ID)
    d["visitor"] = d.card + "_" + d.date.dt.strftime("%Y%m%d")
    d = d.sort_values(["visitor", "t"], kind="stable")
    d = d[~d.duplicated(["visitor", "site"])].copy()
    d["stop"] = d.groupby("visitor").cumcount() + 1
    return d[["visitor", "date", "stop", "site", "t"]].reset_index(drop=True)


def add_stays(d, walk):
    """Stay = next entry - entry - walk to the next site. The last stop has no stay."""
    d = d.copy()
    by_visitor = d.groupby("visitor")
    d["next_site"] = by_visitor.site.shift(-1)
    d["next_t"] = by_visitor.t.shift(-1)
    has_next = d.next_site.notna()
    d["walk"] = np.nan
    d.loc[has_next, "walk"] = [walk[(a, int(b))] for a, b in zip(d.site[has_next], d.next_site[has_next])]
    d["stay"] = d.next_t - d.t - d.walk
    return d


# ---------------------------------------------------------------- split

def split_days(dates):
    """Whole ISO weeks: week number mod 10 in TEST_WEEKS is test, the rest training."""
    days = pd.DataFrame({"date": sorted(pd.to_datetime(pd.Series(dates).unique()))})
    days["week"] = days.date.dt.isocalendar().week.astype(int)
    days["split"] = np.where((days.week % 10).isin(TEST_WEEKS), "test", "train")
    return days


# ---------------------------------------------------------------- site statistics

def occupancy_intervals(visits, d):
    """Each observed entry occupies [t, max(t, min(t + d_i, next entry - walk))]; a last stop [t, t + d_i]."""
    end = visits.t + visits.site.map(d)
    end = np.fmin(end, visits.next_t - visits.walk)   # fmin ignores the missing value of a last stop
    return pd.DataFrame({"visitor": visits.visitor, "date": visits.date, "site": visits.site,
                         "start": visits.t, "end": np.maximum(end, visits.t)})


def usual_peaks(train, d):
    """95th percentile of people inside, over the (day, hour) pairs in which the site has an entry.
    People inside in an hour = person-minutes in that hour / 60."""
    iv = occupancy_intervals(train, d)
    hours = range(int(iv.start.min() // 60), int(iv.start.max() // 60) + 1)
    peaks = {}
    for site, g in iv.groupby("site"):
        values = []
        for h in hours:
            minutes = (np.minimum(g.end, 60 * (h + 1)) - np.maximum(g.start, 60 * h)).clip(lower=0)
            inside = minutes.groupby(g.date).sum() / 60
            entered = g[(g.start // 60) == h].date.unique()
            values.append(inside[inside.index.isin(entered)])
        peaks[site] = pd.concat(values).quantile(0.95)
    return pd.Series(peaks)


def site_statistics(train):
    """n (distinct visitors), A = n / max n, d (median positive stay), yearly o and c, usual peak."""
    s = pd.DataFrame({"n": train.groupby("site").visitor.nunique()})
    s["A"] = s.n / s.n.max()
    s["d"] = train[train.stay > 0].groupby("site").stay.median()
    s["o"] = train.groupby("site").t.min()
    s["c"] = train.groupby("site").t.max() + s.d
    s["usual_peak"] = usual_peaks(train, s.d)
    s.insert(0, "name", s.index.map({i: name for name, i in SITE_ID.items()}))
    s.index.name = "site"
    return s


def monthly_hours(train, s):
    """o = earliest and c = latest entry + d, by site and month with training entries."""
    h = (train.assign(month=train.date.dt.month).groupby(["site", "month"]).t
         .agg(o="min", c="max").reset_index())
    h["c"] = h.c + h.site.map(s.d)
    return h


def hours_lookup(hours, s):
    """(site, month) -> (o, c); a month without training entries uses the yearly hours."""
    table = {(i, m): (o, c) for i, m, o, c in zip(hours.site, hours.month, hours.o, hours.c)}
    return lambda site, month: table.get((site, month), (s.o[site], s.c[site]))


# ---------------------------------------------------------------- visitors

def visitor_table(d, s, window, walk):
    """One row per visitor: first and last site, start, stops (= stop limit), observed span and budget.
    Budget = max(span, time to finish the route under expected stays, waiting for opening)."""
    rows = []
    for visitor, g in d.groupby("visitor", sort=False):
        stops, times = g.site.tolist(), g.t.tolist()
        date, start = g.date.iloc[0], times[0]
        span = times[-1] - start + s.d[stops[-1]]
        entry = start
        for a, b in zip(stops, stops[1:]):
            entry = max(entry + s.d[a] + walk[(a, b)], window(b, date.month)[0])
        finish = entry + s.d[stops[-1]] - start
        rows.append((visitor, date, stops[0], start, stops[-1], len(stops), span, max(span, finish)))
    return pd.DataFrame(rows, columns=["visitor", "date", "first_site", "start", "last_site",
                                       "stops", "span", "budget"])


# ---------------------------------------------------------------- availability and days

def gini_hat(x):
    """Gini of visit counts scaled so that its maximum is 1; undefined for fewer than 2 sites or no visits."""
    x = np.asarray(x, float)
    n, mean = len(x), x.mean() if len(x) else 0.0
    if n < 2 or mean == 0:
        return np.nan
    return np.abs(x[:, None] - x[None, :]).sum() / (2 * n * n * mean) / (1 - 1 / n)


def weekday_calendar(train):
    """Site by weekday (Monday = 0): share of the training days of that weekday with entries at the site."""
    days_per_weekday = train.date.drop_duplicates().dt.dayofweek.value_counts()
    seen = (train.assign(weekday=train.date.dt.dayofweek).groupby(["site", "weekday"]).date.nunique()
            .unstack(fill_value=0).reindex(index=sorted(SITE_ID.values()), columns=range(7), fill_value=0))
    return seen.div(days_per_weekday.reindex(range(7)), axis=1)


def available_sites(calendar, dates):
    """Sites available on each date: share at least 0.5 on its weekday; never Museo Miniscalchi."""
    return {date: [i for i in calendar.index
                   if calendar.loc[i, date.dayofweek] >= 0.5 and i not in NEVER_AVAILABLE]
            for date in dates}


def day_table(d, days, available):
    """Per date: entries, available sites, available sites without entries, entries at unavailable
    sites, and G_hat over the available sites (zeros included)."""
    counts = (d.groupby(["date", "site"]).size().unstack(fill_value=0)
              .reindex(index=days.date, columns=sorted(SITE_ID.values()), fill_value=0))
    rows = []
    for date, x in counts.iterrows():
        open_ = available[date]
        rows.append((date, int(x.sum()), len(open_), int((x[open_] == 0).sum()),
                     int(x.sum() - x[open_].sum()), gini_hat(x[open_].values)))
    table = pd.DataFrame(rows, columns=["date", "entries", "available_sites", "available_without_entries",
                                        "entries_at_unavailable", "G_hat"])
    return days.merge(table, on="date")


# ---------------------------------------------------------------- all together

def prepare(entries, walk, train_dates):
    """Every table, with the statistics from train_dates."""
    d = add_stays(clean(entries), walk)
    train = d[d.date.isin(train_dates)]
    s = site_statistics(train)
    hours = monthly_hours(train, s)
    visitors = visitor_table(d, s, hours_lookup(hours, s), walk)
    calendar = weekday_calendar(train)
    return {"visits": d, "sites": s, "hours": hours, "visitors": visitors, "calendar": calendar}


def main():
    entries, walk = load_entries(), load_walk()
    days = split_days(entries.date)
    out = prepare(entries, walk, set(days.date[days.split == "train"]))
    available = available_sites(out["calendar"], days.date)
    days = day_table(out["visits"], days, available)

    OUT.mkdir(parents=True, exist_ok=True)
    split = dict(zip(days.date, days.split))
    out["visits"].assign(split=out["visits"].date.map(split)).to_csv(OUT / "visits.csv.gz", index=False)
    out["visitors"].assign(split=out["visitors"].date.map(split)).to_csv(OUT / "visitors.csv.gz", index=False)
    out["sites"].to_csv(OUT / "sites.csv")
    out["hours"].to_csv(OUT / "site_hours.csv", index=False)
    out["calendar"].to_csv(OUT / "calendar.csv")
    pd.DataFrame([(date, i) for date, ids in available.items() for i in ids],
                 columns=["date", "site"]).to_csv(OUT / "available_sites.csv", index=False)
    days.to_csv(OUT / "days.csv", index=False)
    print(days.split.value_counts().to_string())
    print(out["sites"].round(3).to_string())


if __name__ == "__main__":
    main()
