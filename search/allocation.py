from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

from environment import State
from .problem import Problem


class Kind(Enum):
    ASSIGN = "assign"
    FALLBACK = "fallback"
    UNMET = "unmet"


@dataclass(frozen=True)
class Decision:
    kind: Kind
    patient: str
    need: Tuple[str, str]           # ("Bed", "ICU")
    resource: Optional[str] = None  # None when UNMET

    def __str__(self):
        need = ":".join(self.need)
        if self.kind is Kind.UNMET:
            return f"UNMET     {self.patient} {need}"
        return f"{self.kind.name:<9} {self.patient} {need} -> {self.resource}"


@dataclass(frozen=True)
class SearchState:
    i: int        # index of the next need to decide
    world: State  # Block 1 state after the decisions so far


@dataclass
class AllocationConfig:
    allow_skip: bool = True
    unmet_penalty: dict = field(default_factory=lambda: {1: 100, 2: 30, 3: 5})
    fallbacks: dict = field(default_factory=lambda: {
        ("Bed", "ICU"): ("Bed", "Emergency"),
        ("Doctor", "Cardiology"): ("Doctor", "General"),
    })
    fallback_penalty: float = 40
    resource_cost: float = 1
    # Offer only the first free resource of each type: identical resources are
    # interchangeable as long as the cost does not depend on WHICH one is used.
    symmetry: bool = True


class AllocationProblem(Problem):
    def __init__(self, requirements, snapshot, catalogue, cfg=None):
        self.cfg = cfg or AllocationConfig()
        self.start = snapshot
        self.catalogue = catalogue          # {"ICU1": ("Bed", "ICU"), ...}
        self.needs = []                     # [(pid, priority, need), ...]
        for pid, req in requirements.items():   # already sorted by the Reasoner
            for need in req["needs"]:
                self.needs.append((pid, req["priority"], need))

    def initial_state(self):
        return SearchState(0, self.start)

    def is_goal(self, s):
        return s.i == len(self.needs)

    def _free(self, world, need):
        return sorted(r for r in world.free if self.catalogue[r] == need)

    def _candidates(self, world, need):
        free = self._free(world, need)
        return free[:1] if self.cfg.symmetry else free

    def actions(self, s):
        pid, prio, need = self.needs[s.i]
        acts = [Decision(Kind.ASSIGN, pid, need, r) for r in self._candidates(s.world, need)]
        fb = self.cfg.fallbacks.get(need)
        if fb:
            acts += [Decision(Kind.FALLBACK, pid, need, r) for r in self._candidates(s.world, fb)]
        if self.cfg.allow_skip:
            acts.append(Decision(Kind.UNMET, pid, need))
        return acts

    def result(self, s, a):
        if a.kind is Kind.UNMET:
            return SearchState(s.i + 1, s.world)
        return SearchState(s.i + 1, s.world.assign(a.patient, a.resource))

    def step_cost(self, s, a):
        prio = self.needs[s.i][1]
        if a.kind is Kind.ASSIGN:
            return self.cfg.resource_cost
        if a.kind is Kind.FALLBACK:
            return self.cfg.resource_cost + self.cfg.fallback_penalty
        return self.cfg.unmet_penalty[prio]

    def key(self, s):
        """The future depends only on the next need and on what is still free:
        who holds the taken resources no longer changes any later choice or cost."""
        return (s.i, s.world.free)

    def _cheapest(self, world, prio, need):
        """Cheapest option for one need, looking only at what is free in `world`."""
        options = []
        if self._free(world, need):
            options.append(self.cfg.resource_cost)
        fb = self.cfg.fallbacks.get(need)
        if fb and self._free(world, fb):
            options.append(self.cfg.resource_cost + self.cfg.fallback_penalty)
        if self.cfg.allow_skip:
            options.append(self.cfg.unmet_penalty[prio])
        return min(options) if options else float("inf")   # inf = dead end

    def h(self, s):
        """Sum, over the needs still to decide, of their cheapest option right now.

        Admissible: resources are only ever taken, never freed, during the search,
        so a need can never get cheaper than it looks now. Two needs may count the
        same free resource, which only makes h more optimistic (still admissible).
        Consistent too: deciding need i costs at least its cheapest option, and the
        other needs can only get more expensive.
        """
        return sum(self._cheapest(s.world, prio, need)
                   for _, prio, need in self.needs[s.i:])
