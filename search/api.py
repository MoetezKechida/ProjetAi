"""Public entry point of Block 4: what Blocks 5 and 6 call.

    from search import allocate
    result = allocate(env, reasoner)            # A* by default
    result.assignments                          # [("P4", "EB1"), ("P4", "D1"), ...]
    result.goal_state                           # Block 1 State to hand to Planning
"""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from environment import State

from .algorithms import UCS, Astar, Greedy
from .allocation import AllocationConfig, AllocationProblem, Kind

METHODS = {"ucs": UCS, "astar": Astar, "greedy": Greedy}


@dataclass
class Allocation:
    """Result of one search. Every list is in decision order (priority, patient)."""
    feasible: bool                               # False only in hard mode
    assignments: List[Tuple[str, str]]           # NEW (patient, resource) pairs to make
    fallbacks: List[Tuple[str, Tuple[str, str], str]]   # (patient, need, substitute) - subset of assignments
    unmet: List[Tuple[str, Tuple[str, str]]]     # (patient, need) left without a resource
    kept: List[Tuple[str, Tuple[str, str], str]]  # (patient, need, resource) already held, untouched
    releases: List[Tuple[str, str]]              # (patient, resource) held but no longer needed: free first
    cost: float
    goal_state: Optional[State]                  # world after the new assignments
    quality: Dict[int, Dict[str, int]] = field(default_factory=dict)  # per priority
    method: str = ""
    expanded: int = 0
    time_ms: float = 0.0

    def __str__(self):
        if not self.feasible:
            return (f"NO FEASIBLE ALLOCATION ({self.method}, {self.expanded} expanded, "
                    f"{self.time_ms:.2f} ms): the hard constraints cannot all be met")
        fb = {(p, r) for p, _, r in self.fallbacks}
        lines = [f"Allocation ({self.method}): cost {self.cost:g}, "
                 f"{self.expanded} states expanded, {self.time_ms:.2f} ms"]
        lines += [f"  release   {p} -> {r}  (no longer needed)" for p, r in self.releases]
        lines += [f"  kept      {p} {':'.join(n)} -> {r}" for p, n, r in self.kept]
        lines += [f"  {'fallback' if (p, r) in fb else 'assign':<9} {p} -> {r}"
                  for p, r in self.assignments]
        lines += [f"  unmet     {p} {':'.join(n)}" for p, n in self.unmet]
        lines.append("  quality: " + " | ".join(
            f"priority {prio}: {q['met']}/{q['needs']} met, {q['fallback']} fallback, {q['unmet']} unmet"
            for prio, q in sorted(self.quality.items())))
        return "\n".join(lines)


def catalogue_of(env) -> Dict[str, Tuple[str, str]]:
    """{resource id: (kind, subtype)} from the Block 1 environment."""
    return {rid: (r.kind, r.subtype) for rid, r in env.resources.items()}


def search(requirements, state: State, catalogue, method="astar",
           cfg: Optional[AllocationConfig] = None) -> Allocation:
    """Block 4 on plain data: Reasoner.requirements() format + a Block 1 State."""
    problem = AllocationProblem(requirements, state, catalogue, cfg)
    algo = METHODS[method](problem)
    start = time.perf_counter()
    goal = algo.solve()
    ms = (time.perf_counter() - start) * 1000

    decisions = goal.path() if goal else []
    quality = {}
    for prio in sorted({p for _, p, _ in problem.needs} | {p for _, p, _, _ in problem.kept}):
        quality[prio] = {"needs": 0, "met": 0, "fallback": 0, "unmet": 0}
    for _, prio, need, rid in problem.kept:     # held from before: exact type or a substitute
        quality[prio]["needs"] += 1
        quality[prio]["met" if catalogue.get(rid) == need else "fallback"] += 1
    for (_, prio, _), d in zip(problem.needs, decisions):
        q = quality[prio]
        q["needs"] += 1
        q[{Kind.ASSIGN: "met", Kind.FALLBACK: "fallback", Kind.UNMET: "unmet"}[d.kind]] += 1

    return Allocation(
        feasible=goal is not None,
        assignments=[(d.patient, d.resource) for d in decisions if d.resource],
        fallbacks=[(d.patient, d.need, d.resource) for d in decisions if d.kind is Kind.FALLBACK],
        unmet=[(d.patient, d.need) for d in decisions if d.kind is Kind.UNMET],
        kept=[(p, n, r) for p, _, n, r in problem.kept],
        releases=list(problem.released),
        cost=goal.cost if goal else float("inf"),
        goal_state=goal.state.world if goal else None,
        quality=quality, method=method, expanded=algo.expanded, time_ms=ms,
    )


def allocate(env, reasoner, method="astar", cfg: Optional[AllocationConfig] = None) -> Allocation:
    """Block 4 on the live agent: current requirements + current state of the world.
    Call it again after any change (replanning): resources a patient already holds
    are kept, and only the remaining needs are searched."""
    return search(reasoner.requirements(), env.snapshot(), catalogue_of(env), method, cfg)
