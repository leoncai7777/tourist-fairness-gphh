"""
The GP rule: one tree scores every feasible site when a visitor finishes a visit,
and the visitor goes to the site with the highest score (ties: lowest site id).

Terminals (13), computed at the decision time t for visitor v at site h and candidate j:
    AV  attractiveness A_j          DUR  expected visit length d_j
    TO  o_j - t                     TC   c_j - t
    CR  people inside j / usual peak of j
    HEAD  visitors on the way to j / usual peak of j
    VS  entries at j so far / their mean over the available sites (1 if none yet)
    TA  walking time from h to j    TSV  max(TO, TA)    TFV  TSV + DUR
    SL  TC - TA                     RemT  start_v + budget_v - t
    STOPS  stops made by v so far
Functions: +, -, *, protected division (1 when dividing by zero), max, min. No constants, as in the
reference paper (Zhang, Mei and Zhang 2019). Crossover and mutation points: a terminal with probability
0.1, a function node other than the root with probability 0.9, as in that paper. Subtree mutation grows
the new subtree as ECJ's GrowBuilder with depth 4 does in her code (github.com/fangfang-zhang/MTGP,
multipletreegp-dynamic-NSGA2.params): each node drawn uniformly from all functions and terminals, a
terminal at the deepest level; the initial population avoids duplicate rules (100 retries), as there.
"""

import operator
import random

import numpy as np
from deap import base, creator, gp, tools

TERMINALS = ["AV", "DUR", "TO", "TC", "CR", "HEAD", "VS", "TA", "TSV", "TFV", "SL", "RemT", "STOPS"]


def protected_div(a, b):
    """a / b, and 1 where b is zero."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    out = np.ones_like(a)
    np.divide(a, b, out=out, where=b != 0)
    return out


def make_primitive_set():
    pset = gp.PrimitiveSet("RULE", len(TERMINALS))
    pset.renameArguments(**{f"ARG{k}": name for k, name in enumerate(TERMINALS)})
    pset.addPrimitive(np.add, 2, name="add")
    pset.addPrimitive(np.subtract, 2, name="sub")
    pset.addPrimitive(np.multiply, 2, name="mul")
    pset.addPrimitive(protected_div, 2, name="div")
    pset.addPrimitive(np.maximum, 2, name="max")
    pset.addPrimitive(np.minimum, 2, name="min")
    return pset


PSET = make_primitive_set()
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Rule", gp.PrimitiveTree, fitness=creator.FitnessMin)


def terminals(state, candidates):
    """The 13 terminal values for the candidate sites, as arrays (same order as TERMINALS)."""
    day, w, t, v = state.day, state.day.world, state.now, state.visitor
    j = candidates
    TA = w.walk[state.here, j]
    TO, TC = day.o[j] - t, day.c[j] - t
    DUR = w.d[j]
    TSV = np.maximum(TO, TA)
    open_entries = state.entries[day.available]
    mean = open_entries.mean() if open_entries.size else 0.0
    VS = state.entries[j] / mean if mean > 0 else np.ones(j.size)
    n = j.size
    return [w.A[j], DUR, TO, TC, state.inside[j] / w.peak[j], state.on_way[j] / w.peak[j], VS,
            TA, TSV, TSV + DUR, TC - TA, np.full(n, day.start[v] + day.budget[v] - t),
            np.full(n, float(state.stops))]


class GPPolicy:
    """A compiled tree as a policy for sim.simulate."""

    def __init__(self, tree):
        self.tree = tree
        self.func = gp.compile(tree, PSET)

    def __call__(self, state, candidates):
        scores = np.broadcast_to(np.asarray(self.func(*terminals(state, candidates)), float), candidates.shape)
        scores = np.where(np.isfinite(scores), scores, 0.0)   # a non-finite score counts as 0
        return candidates[int(np.argmax(scores))]            # first maximum = lowest site id


def to_text(tree):
    return str(tree)


def from_text(text):
    return creator.Rule(gp.PrimitiveTree.from_string(text, PSET))


TERMINAL_RATE = 0.1   # chance that a crossover or mutation point is a terminal


def grow(pset, type_=None, max_height=3):
    """ECJ-style grow: every node drawn uniformly from all functions and terminals; terminals only at
    max_height (DEAP height 3 = ECJ depth 4)."""
    nodes = pset.primitives[pset.ret] + pset.terminals[pset.ret]
    expr, stack = [], [0]
    while stack:
        depth = stack.pop()
        node = random.choice(pset.terminals[pset.ret] if depth == max_height else nodes)
        if isinstance(node, type):            # an ephemeral constant class (none in this set)
            node = node()
        expr.append(node)
        stack.extend([depth + 1] * node.arity)
    return expr


def mutate_biased(tree, expr, pset, termpb=TERMINAL_RATE):
    """Subtree mutation at a point that is a terminal with probability termpb, else a function node
    other than the root."""
    functions = [k for k, node in enumerate(tree) if node.arity > 0 and k > 0]
    leaves = [k for k, node in enumerate(tree) if node.arity == 0]
    pool = leaves if (random.random() < termpb or not functions) else functions
    k = random.choice(pool)
    span = tree.searchSubtree(k)
    tree[span] = expr(pset=pset, type_=tree[k].ret)
    return (tree,)


def distinct_population(make, n, retries=100):
    """n rules; a new rule that repeats an earlier one is redrawn up to `retries` times."""
    population, seen = [], set()
    for _ in range(n):
        for _ in range(retries + 1):
            ind = make()
            if str(ind) not in seen:
                break
        seen.add(str(ind))
        population.append(ind)
    return population


def toolbox(max_height=7):
    """Ramped half-and-half initialisation (heights 1-5, depth 2-6 counted in nodes), one-point crossover and
    subtree mutation at biased points;
    trees are kept within max_height (DEAP height 7 = depth 8 counted in nodes)."""
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=PSET, min_=1, max_=5)
    tb.register("individual", tools.initIterate, creator.Rule, tb.expr)
    tb.register("population", distinct_population, tb.individual)
    tb.register("mate", gp.cxOnePointLeafBiased, termpb=TERMINAL_RATE)
    tb.register("mutate_expr", grow, max_height=3)
    tb.register("mutate", mutate_biased, expr=tb.mutate_expr, pset=PSET)
    limit = gp.staticLimit(key=operator.attrgetter("height"), max_value=max_height)
    tb.decorate("mate", limit)
    tb.decorate("mutate", limit)
    return tb
