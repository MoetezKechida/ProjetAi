"""
An Action has preconditions, add effects and delete effects over ground facts
(kb.Fact). The names follow the project brief: AssignDoctor, ReserveICUBed...
Facts reuse the Block 1 predicates (Available, NotAvailable, DoctorAssigned,
BedAssigned...) plus four planning facts: Evaluated, PatientAt, Monitored,
Reevaluated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, Tuple

from kb import F, Fact

# Block 1 predicate produced when a resource of this kind is assigned
ASSIGNED = {"Doctor": "DoctorAssigned", "Nurse": "NurseAssigned", "Bed": "BedAssigned",
            "Room": "RoomAssigned", "Equipment": "EquipmentAssigned"}

ASSIGN_ACTIONS = frozenset({"AssignDoctor", "AssignNurse", "ReserveICUBed", "ReserveBed",
                            "ReserveRoom", "AssignEquipment"})

# Facts that exist only in the plan (not in the Block 1 environment)
PROGRESS_PREDICATES = ("Evaluated", "PatientAt", "Monitored", "Reevaluated")


def _fs(facts: Iterable[Fact]) -> FrozenSet[Fact]:
    return frozenset(facts)


@dataclass(frozen=True)
class Action:
    name: str
    args: Tuple[str, ...]
    pre: FrozenSet[Fact]
    add: FrozenSet[Fact]
    delete: FrozenSet[Fact] = frozenset()
    cost: float = 1.0
    patient: str = ""

    def __str__(self) -> str:
        return f"{self.name}({','.join(self.args)})"

    __repr__ = __str__

    def applicable(self, state: FrozenSet[Fact]) -> bool:
        return self.pre <= state

    def missing(self, state: FrozenSet[Fact]):
        return sorted(map(str, self.pre - state))

    def apply(self, state: FrozenSet[Fact]) -> FrozenSet[Fact]:
        """New state = (state - delete) + add. Refuses if a precondition is false."""
        if not self.pre <= state:
            raise ValueError(f"{self}: unsatisfied precondition(s) {self.missing(state)}")
        return (state - self.delete) | self.add

    def describe(self) -> str:
        j = lambda fs: ", ".join(sorted(map(str, fs))) or "-"
        return (f"{self}\n      pre:     {j(self.pre)}\n"
                f"      adds:    {j(self.add)}\n      deletes: {j(self.delete)}")


# --------------------------------------------------------------------------
# Resource actions
# --------------------------------------------------------------------------
def assign_name(kind: str, subtype: str) -> str:
    if kind == "Doctor":
        return "AssignDoctor"
    if kind == "Nurse":
        return "AssignNurse"
    if kind == "Bed":
        return "ReserveICUBed" if subtype == "ICU" else "ReserveBed"
    if kind == "Room":
        return "ReserveRoom"
    return "AssignEquipment"


def assign(p: str, r: str, kind: str, subtype: str) -> Action:
    """AssignDoctor(P1,D1): needs Active(P1), Available(D1);
    gives DoctorAssigned(P1,D1), NotAvailable(D1); removes Available(D1)."""
    pre = {F("Active", p), F("Available", r)}
    if kind == "Bed" and subtype == "ICU":
        pre.add(F("CriticalRisk", p))          # PDF: ReserveICUBed requires CriticalRisk(P1)
    return Action(assign_name(kind, subtype), (p, r), _fs(pre),
                  _fs({F(ASSIGNED[kind], p, r), F("NotAvailable", r)}),
                  _fs({F("Available", r)}), patient=p)


def release(p: str, r: str, kind: str) -> Action:
    return Action("Release", (p, r), _fs({F(ASSIGNED[kind], p, r)}),
                  _fs({F("Available", r)}),
                  _fs({F(ASSIGNED[kind], p, r), F("NotAvailable", r)}), patient=p)


# --------------------------------------------------------------------------
# Patient-flow actions
# --------------------------------------------------------------------------
def urgent_evaluation(p: str, d: str) -> Action:
    return Action("UrgentEvaluation", (p, d),
                  _fs({F("DoctorAssigned", p, d), F("Active", p)}),
                  _fs({F("Evaluated", p)}), patient=p)


def transfer(p: str, x: str, kind: str, needs_evaluation: bool) -> Action:
    """Transfer needs the bed/room to be reserved first (and the urgent evaluation done)."""
    pre = {F(ASSIGNED[kind], p, x)}
    if needs_evaluation:
        pre.add(F("Evaluated", p))
    return Action("Transfer", (p, x), _fs(pre), _fs({F("PatientAt", p, x)}), patient=p)


def start_monitoring(p: str, x: str) -> Action:
    return Action("StartMonitoring", (p, x), _fs({F("PatientAt", p, x)}),
                  _fs({F("Monitored", p), F("PatientUnderTreatment", p)}),
                  _fs({F("PatientWaiting", p)}), patient=p)


def reevaluate(p: str, d: str) -> Action:
    return Action("Reevaluate", (p, d),
                  _fs({F("DoctorAssigned", p, d), F("Monitored", p)}),
                  _fs({F("Reevaluated", p)}), patient=p)