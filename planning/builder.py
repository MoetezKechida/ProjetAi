"""

  initial_state(kb, progress)  -> the facts the planner may rely on (read from the KB)
  ground(allocation, ...)      -> (actions, goal, notes)

Actions are grounded ONLY on the (patient, resource) pairs chosen by Search
(Block 4): Search decides WHAT, Planning decides in WHICH ORDER.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Tuple

from kb import F, Fact, KnowledgeBase

from . import actions as A

# Predicates copied from the Knowledge Base into the planning state
STATE_PREDICATES = ("Active", "CriticalRisk", "Available", "NotAvailable",
                    "PatientWaiting", "PatientUnderTreatment",
                    "DoctorAssigned", "NurseAssigned", "BedAssigned",
                    "RoomAssigned", "EquipmentAssigned")


def initial_state(kb: KnowledgeBase, progress=()) -> FrozenSet[Fact]:
    facts = set()
    for pred in STATE_PREDICATES:
        facts.update(kb.facts(pred))
    for pred in ("PatientWaiting", "PatientUnderTreatment"):   # Active even without the Reasoner
        facts.update(F("Active", f.args[0]) for f in kb.facts(pred))
    facts.update(progress)
    return frozenset(facts)


def ground(allocation, catalogue: Dict[str, Tuple[str, str]], requirements: dict):
    """Return (actions, goal_facts, notes) for one Allocation of Block 4."""
    notes: List[str] = []
    acts: List[A.Action] = []
    goal = set()
    world = allocation.goal_state

    # 1. Releases first, so that a resource can be handed over to another patient
    reassigned = {r for _, r in allocation.assignments}
    for p, r in allocation.releases:
        acts.append(A.release(p, r, catalogue[r][0]))
        if r not in reassigned:
            goal.add(F("Available", r))

    # 2. New assignments (fallbacks included: the real resource type names the action)
    for p, r in allocation.assignments:
        kind, subtype = catalogue[r]
        acts.append(A.assign(p, r, kind, subtype))

    # 3. Every assignment of the target state must hold at the end
    held: Dict[str, List[str]] = {}
    for p, r in sorted(world.assignments):
        goal.add(F(A.ASSIGNED[catalogue[r][0]], p, r))
        held.setdefault(p, []).append(r)

    # 4. Patient flow: evaluate -> transfer -> monitor -> re-evaluate
    for p in sorted(held):
        res = held[p]
        doctors = [r for r in res if catalogue[r][0] == "Doctor"]
        places = sorted((r for r in res if catalogue[r][0] in ("Bed", "Room")),
                        key=lambda r: (catalogue[r][0] != "Bed", r))
        urgent = bool((requirements.get(p) or {}).get("urgent_evaluation"))
        do_eval = urgent and bool(doctors)
        if urgent and not doctors:
            notes.append(f"{p}: urgent evaluation required but no doctor allocated: not planned")
        if do_eval:
            for d in doctors:
                acts.append(A.urgent_evaluation(p, d))
            goal.add(F("Evaluated", p))
        if places:
            x = places[0]
            acts.append(A.transfer(p, x, catalogue[x][0], do_eval))
            acts.append(A.start_monitoring(p, x))
            goal |= {F("PatientAt", p, x), F("Monitored", p)}
            if do_eval:
                for d in doctors:
                    acts.append(A.reevaluate(p, d))
                goal.add(F("Reevaluated", p))
        else:
            notes.append(f"{p}: no bed or room in the allocation: no transfer planned")

    for p, need in allocation.unmet:
        notes.append(f"{p}: need {':'.join(need)} unmet: the patient keeps waiting")
    return acts, frozenset(goal), notes