"""

State  : frozenset of ground facts.
Action : preconditions / add / delete (actions.py).
Search : A* (or UCS) from the initial state to any state containing the goal facts.

Heuristic  h(s) = ceil(#goal facts not yet true / max goal facts one action adds) * min action cost
  Admissible: an action makes at most `max_add` goal facts true, so at least that
  many actions are still needed. Consistent: one action lowers h by at most its cost.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass
from typing import Callable, FrozenSet, List, Optional

from kb import Fact

from .actions import Action


class PlanError(Exception):
    """A plan that is invalid (precondition violated, goal missed...)."""


@dataclass
class SearchOutcome:
    steps: Optional[List[Action]]
    expanded: int
    generated: int
    time_ms: float
    limit_reached: bool = False


def find_plan(initial: FrozenSet[Fact], goal: FrozenSet[Fact], actions: List[Action],
              method: str = "astar", max_expanded: int = 200_000) -> SearchOutcome:
    if method not in ("astar", "ucs"):
        raise ValueError("method must be 'astar' or 'ucs'")
    t0 = time.perf_counter()
    min_cost = min((a.cost for a in actions), default=1.0)
    max_add = max((len(a.add & goal) for a in actions), default=1) or 1

    def h(s):
        return 0.0 if method == "ucs" else math.ceil(len(goal - s) / max_add) * min_cost

    counter = itertools.count()
    best = {initial: 0.0}
    parent = {initial: None}
    frontier = [(h(initial), 0.0, next(counter), initial)]    # (f, -g, tie, state)
    expanded = generated = 0

    def outcome(steps, limit=False):
        return SearchOutcome(steps, expanded, generated, (time.perf_counter() - t0) * 1000, limit)

    while frontier:
        _, neg_g, _, state = heapq.heappop(frontier)
        g = -neg_g
        if g > best[state]:
            continue                                  # outdated queue entry
        if goal <= state:                             # goal test when REMOVED from the frontier
            steps = []
            while parent[state] is not None:
                state, a = parent[state]
                steps.append(a)
            return outcome(steps[::-1])
        expanded += 1
        if expanded > max_expanded:
            return outcome(None, limit=True)
        for a in actions:
            if not a.pre <= state:
                continue
            nxt = (state - a.delete) | a.add
            if nxt == state:
                continue
            g2 = g + a.cost
            if g2 < best.get(nxt, math.inf):
                best[nxt] = g2
                parent[nxt] = (state, a)
                generated += 1
                heapq.heappush(frontier, (g2 + h(nxt), -g2, next(counter), nxt))
    return outcome(None)


def order_by_priority(steps: List[Action], initial: FrozenSet[Fact], goal: FrozenSet[Fact],
                      priority_of: Callable[[str], int]) -> List[Action]:
    """Same actions, nicer order: releases first, then the most urgent patient's
    actions as soon as they are applicable. Falls back to the original order if the
    re-ordering would not be valid."""
    state, remaining, out = initial, list(enumerate(steps)), []
    while remaining:
        ready = [(i, a) for i, a in remaining if a.pre <= state]
        if not ready:
            return steps
        i, a = min(ready, key=lambda t: (0 if t[1].name == "Release" else 1,
                                         priority_of(t[1].patient), t[1].patient, t[0]))
        out.append(a)
        state = (state - a.delete) | a.add
        remaining.remove((i, a))
    return out if goal <= state else steps


def validate(steps: List[Action], initial: FrozenSet[Fact], goal: FrozenSet[Fact]) -> FrozenSet[Fact]:
    """Simulate the plan. Raises PlanError if a precondition fails or the goal is missed."""
    state = initial
    for i, a in enumerate(steps, 1):
        if not a.pre <= state:
            raise PlanError(f"step {i} {a}: unsatisfied precondition(s) {a.missing(state)}")
        state = (state - a.delete) | a.add
    if not goal <= state:
        raise PlanError(f"goal not reached, missing: {sorted(map(str, goal - state))}")
    return state