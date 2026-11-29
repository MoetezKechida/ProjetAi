"""

Before each step the Executor rebuilds the planning state from the CURRENT
Knowledge Base and refuses to run an action whose preconditions are false:
that is how an obsolete plan is detected (Block 6 reacts by replanning).
It also remembers `progress` (Evaluated, PatientAt...), which Block 1 does not store.
"""
from __future__ import annotations

from typing import List, Tuple

from .actions import ASSIGN_ACTIONS, PROGRESS_PREDICATES
from .builder import initial_state


class PlanInvalid(ValueError):
    """A step cannot be executed: the plan is obsolete."""


class Executor:
    def __init__(self, env) -> None:
        self.env = env
        self.progress = set()
        self.log: List[str] = []

    def valid_progress(self):
        """Progress facts that still make sense (a patient who lost his bed is no longer 'at' it)."""
        held = set(self.env.snapshot().assignments)
        keep = set()
        for f in self.progress:
            if f.predicate == "PatientAt" and tuple(f.args) in held:
                keep.add(f)
            elif f.predicate == "Evaluated":
                keep.add(f)
        located = {f.args[0] for f in keep if f.predicate == "PatientAt"}
        for f in self.progress:
            if f.predicate in ("Monitored", "Reevaluated") and f.args[0] in located:
                keep.add(f)
        return frozenset(keep)

    def state(self):
        return initial_state(self.env.kb, self.valid_progress())

    def still_valid(self, plan, from_step: int = 0) -> Tuple[bool, str]:
        """Can steps[from_step:] still be executed from the current state?"""
        state = self.state()
        for i, a in enumerate(plan.steps[from_step:], start=from_step + 1):
            if not a.pre <= state:
                return False, f"step {i} {a}: missing {a.missing(state)}"
            state = (state - a.delete) | a.add
        return True, "all remaining steps are still applicable"

    def execute_step(self, a) -> None:
        state = self.state()
        if not a.pre <= state:
            raise PlanInvalid(f"{a} cannot be executed: missing {a.missing(state)}")
        p = a.patient
        if a.name == "Release":
            self.env.release(*a.args)
        elif a.name in ASSIGN_ACTIONS:
            self.env.assign(*a.args)
        elif a.name == "StartMonitoring" and self.env.patient(p).status == "Waiting":
            self.env.start_treatment(p)
        for f in a.add:
            if f.predicate in PROGRESS_PREDICATES:
                self.progress.add(f)
        self.log.append(str(a))

    def run(self, plan, n=None, start: int = 0) -> int:
        """Execute n steps (all if None) starting at `start`. Returns how many were run."""
        steps = plan.steps[start:] if n is None else plan.steps[start:start + n]
        for a in steps:
            self.execute_step(a)
        return len(steps)