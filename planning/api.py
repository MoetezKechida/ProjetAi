"""
    from planning import make_plan, Executor
    plan = make_plan(env, reasoner)              # runs Search (Block 4) if no allocation is given
    for step in plan.steps: print(step)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional

from environment import State
from kb import Fact
from search import allocate, catalogue_of

from .actions import ASSIGN_ACTIONS, Action
from .builder import ground, initial_state
from .planner import PlanError, find_plan, order_by_priority, validate


@dataclass
class Plan:
    feasible: bool
    steps: List[Action]
    initial: FrozenSet[Fact]
    goal: FrozenSet[Fact]
    final: Optional[FrozenSet[Fact]]
    cost: float
    method: str
    expanded: int
    time_ms: float
    notes: List[str] = field(default_factory=list)
    allocation: object = None          # the Block 4 Allocation this plan achieves

    def __len__(self):
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    def __str__(self) -> str:
        if not self.feasible:
            return "NO PLAN: " + "; ".join(self.notes)
        lines = [f"Plan ({self.method}): {len(self.steps)} actions, cost {self.cost:g}, "
                 f"{self.expanded} states expanded, {self.time_ms:.2f} ms"]
        lines += [f"  {i:2}. {a}" for i, a in enumerate(self.steps, 1)]
        if not self.steps:
            lines.append("  (nothing to do: the goal already holds)")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    def explain(self, limit: Optional[int] = None) -> str:
        """Preconditions and effects of every step (for the report / demo)."""
        lines = ["Goal facts: " + ", ".join(sorted(map(str, self.goal)))]
        shown = self.steps if limit is None else self.steps[:limit]
        lines += [f"{i:2}. {a.describe()}" for i, a in enumerate(shown, 1)]
        if len(shown) < len(self.steps):
            lines.append(f"... ({len(self.steps) - len(shown)} more steps)")
        return "\n".join(lines)


def plan_allocation(allocation, initial: FrozenSet[Fact], catalogue, requirements,
                    method: str = "astar") -> Plan:
    """Block 5 on plain data."""
    def failed(note, expanded=0, ms=0.0):
        return Plan(False, [], initial, frozenset(), None, math.inf, method, expanded, ms,
                    [note], allocation)

    if not allocation.feasible or allocation.goal_state is None:
        return failed("the allocation is not feasible: nothing to plan")

    actions, goal, notes = ground(allocation, catalogue, requirements)

    # A patient who gives up the bed/room he was in is no longer there: what depended on that
    # location (PatientAt, Monitored, Reevaluated) must be planned again at the new one.
    left = {p for p, r in allocation.releases if catalogue[r][0] in ("Bed", "Room")}
    initial = frozenset(f for f in initial
                        if not (f.predicate in ("PatientAt", "Monitored", "Reevaluated")
                                and f.args[0] in left))

    out = find_plan(initial, goal, actions, method)
    if out.steps is None:
        why = "search limit reached" if out.limit_reached else "no sequence of actions reaches the goal"
        return failed(why, out.expanded, out.time_ms)

    def priority_of(pid):
        return (requirements.get(pid) or {}).get("priority") or 99

    steps = order_by_priority(out.steps, initial, goal, priority_of)
    final = validate(steps, initial, goal)                 # raises PlanError if invalid
    return Plan(True, steps, initial, goal, final, sum(a.cost for a in steps), method,
                out.expanded, out.time_ms, notes, allocation)


def make_plan(env, reasoner, allocation=None, method: str = "astar",
              progress=(), cfg=None) -> Plan:
    """Block 5 on the live agent. Call it after a COMPLETE external event."""
    if allocation is None:
        allocation = allocate(env, reasoner, cfg=cfg)
    return plan_allocation(allocation, initial_state(env.kb, progress), catalogue_of(env),
                           reasoner.requirements(), method)


def verify_against_block1(plan: Plan, world: State) -> State:
    """Apply the plan to a Block 1 State (refuses busy resources / inactive patients) and
    check that it ends in the very allocation Search selected."""
    for a in plan.steps:
        if a.name == "Release":
            world = world.release(*a.args)
        elif a.name in ASSIGN_ACTIONS:
            world = world.assign(*a.args)
        elif a.name == "StartMonitoring" and a.args[0] in world.waiting:
            world = world.start_treatment(a.args[0])
    target = plan.allocation.goal_state if plan.allocation is not None else None
    if target is not None and (world.free != target.free or world.assignments != target.assignments):
        raise PlanError("the plan does not lead to the allocation selected by Search")
    return world