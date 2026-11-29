# Block 5 – Planning and intelligent decision making

**Question answered:** once the agent has selected a solution (Block 4), what sequence of
actions should it perform to achieve it?

```
python -m planning.demo                      # selection -> plan -> execution -> change -> replanning
python -m unittest planning.test_block5 -v   # 16 tests
python cli.py scenario_example.json          # interactive: type 'help'
```

CLI commands (in `planning/cli_commands.py`, forwarded by `cli.py`):

| command | effect |
|---|---|
| `plan [astar\|ucs]` | runs Search (Block 4), then builds the ordered action plan |
| `explain` | preconditions and effects of every step of the last plan |
| `execute [n]` | executes the next n steps (default: all) on the environment |
| `valid` | is the rest of the plan still applicable? (`VALID` / `OBSOLETE`) |
| `progress` | facts achieved by the executed steps (`Evaluated`, `PatientAt`...) |

Typical session: `risk P1 DL Critical 0.91` → `plan` → `explain` → `execute 3` → `valid` →
`down ICU1` → `valid` (OBSOLETE) → `plan` (replanning) → `execute`.

## Search vs Planning

| | Search (Block 4) | Planning (Block 5) |
|---|---|---|
| Question | *Which* configuration? | *In which order*, with which actions? |
| State | `(i, State)`: next need to decide + who holds what | set of ground facts |
| Output | `Allocation` (target `goal_state`) | ordered list of actions |
| Cost | priorities, penalties, fallbacks | number of actions |

Planning never chooses resources. Actions are grounded **only** on the (patient, resource)
pairs selected by Search, so Planning cannot contradict Search. What Planning adds is the
ordering constraints that Search ignores: a bed must be reserved before the transfer, a
doctor must be assigned before the evaluation, a resource must be released before it is
given to someone else.

## Representation

State = frozenset of ground facts (`kb.Fact`), read from the Knowledge Base
(`Active`, `CriticalRisk`, `Available`, `NotAvailable`, `PatientWaiting`, `DoctorAssigned`,
`BedAssigned`...) plus four facts that exist only in the plan: `Evaluated`, `PatientAt`,
`Monitored`, `Reevaluated`.

An action has preconditions, add effects and delete effects (STRIPS). Applying it gives
`(state - delete) + add`, and is refused if a precondition is false.

| action | preconditions | adds | deletes |
|---|---|---|---|
| `AssignDoctor(P,D)` | `Active(P)`, `Available(D)` | `DoctorAssigned(P,D)`, `NotAvailable(D)` | `Available(D)` |
| `AssignNurse(P,N)` | same | `NurseAssigned(P,N)`, `NotAvailable(N)` | `Available(N)` |
| `ReserveICUBed(P,B)` | `Active(P)`, `CriticalRisk(P)`, `Available(B)` | `BedAssigned(P,B)`, `NotAvailable(B)` | `Available(B)` |
| `ReserveBed(P,B)` | `Active(P)`, `Available(B)` | `BedAssigned(P,B)`, `NotAvailable(B)` | `Available(B)` |
| `ReserveRoom(P,R)` | `Active(P)`, `Available(R)` | `RoomAssigned(P,R)`, `NotAvailable(R)` | `Available(R)` |
| `AssignEquipment(P,E)` | `Active(P)`, `Available(E)` | `EquipmentAssigned(P,E)`, `NotAvailable(E)` | `Available(E)` |
| `Release(P,R)` | `<Kind>Assigned(P,R)` | `Available(R)` | `<Kind>Assigned(P,R)`, `NotAvailable(R)` |
| `UrgentEvaluation(P,D)` | `DoctorAssigned(P,D)`, `Active(P)` | `Evaluated(P)` | |
| `Transfer(P,X)` | `BedAssigned(P,X)` or `RoomAssigned(P,X)`, and `Evaluated(P)` if an urgent evaluation is planned | `PatientAt(P,X)` | |
| `StartMonitoring(P,X)` | `PatientAt(P,X)` | `Monitored(P)`, `PatientUnderTreatment(P)` | `PatientWaiting(P)` |
| `Reevaluate(P,D)` | `DoctorAssigned(P,D)`, `Monitored(P)` | `Reevaluated(P)` | |

`ReserveICUBed` requires `CriticalRisk(P)`, as in the project brief. A fallback (an emergency
bed for an ICU need) uses `ReserveBed`: the real type of the resource names the action.

## Goal construction (`builder.ground`)

From an `Allocation` the builder creates:
1. a `Release` for every resource that is held but no longer needed (releases come first, so
   the resource can be handed over to another patient);
2. one assignment action per new `(patient, resource)` pair;
3. the goal facts: every assignment of Search's `goal_state` must hold at the end;
4. for each patient, the flow *evaluate → transfer → monitor → re-evaluate*. The urgent
   evaluation is planned only if the Reasoner flagged `urgent_evaluation` and a doctor is
   allocated. A patient without bed or room gets no transfer, and a note says so.

Needs left unmet by Search are reported as notes ("the patient keeps waiting").

## Algorithm (`planner.py`)

* Forward state-space search from the initial facts to any state containing the goal facts.
* **A\*** with `h(s) = ceil(#goal facts not yet true / max goal facts added by one action) × min cost`.
  *Admissible*: one action makes at most `max_add` goal facts true, so at least that many
  actions are still needed. *Consistent*: one action lowers `h` by at most its cost.
* **UCS** (`h = 0`) is available for comparison; both always give plans of the same length.
* The goal test is done when a node is *removed* from the frontier, with a closed/best-cost table.
* **Priority re-ordering** (`order_by_priority`): same actions, but releases first, then the most
  urgent patient's actions as soon as they are applicable. The result is simulated again, and
  the original order is kept if the new one were invalid.

Result on the scenario of the brief (P1 critical thanks to the DL evidence):

```
 1. ReserveICUBed(P1,ICU1)      6. StartMonitoring(P1,ICU1)
 2. AssignDoctor(P1,D1)         7. Reevaluate(P1,D1)
 3. AssignEquipment(P1,ECG1)    8. ReserveRoom(P2,ROOM1)
 4. UrgentEvaluation(P1,D1)     9. Transfer(P2,ROOM1)
 5. Transfer(P1,ICU1)          10. StartMonitoring(P2,ROOM1)
 note: P3: need Room:Examination unmet: the patient keeps waiting
```

## Validity guarantees

1. `validate`: the finished plan is simulated from the initial state; a false precondition
   or a missed goal raises `PlanError`. An invalid plan is never returned.
2. `verify_against_block1`: the plan is applied to the Block 1 `State` (which refuses a busy
   resource or an inactive patient) and must end in exactly the allocation selected by Search.
3. `Executor`: before every step, the planning state is rebuilt from the *current* Knowledge
   Base and the step is refused (`PlanInvalid`) if a precondition is false.

## Dynamic environment (for Block 6)

* `Executor.still_valid(plan, from_step)` replays the remaining steps on the current state.
  After ICU1 fails: `OBSOLETE: step 5 Transfer(P1,ICU1): missing ['BedAssigned(P1,ICU1)']`.
* `Executor.valid_progress()` keeps the progress facts that still make sense (`Evaluated`
  stays; `PatientAt(P1,ICU1)` is dropped if P1 lost that bed), so a new plan does not repeat
  what was already done. In the demo the new plan contains no second `UrgentEvaluation` for
  an already evaluated patient.
* Replanning = `allocate(...)` (Block 4 keeps what is still needed) then `make_plan(...,
  progress=executor.valid_progress())`.

```python
from planning import make_plan, Executor, PlanInvalid
plan = make_plan(env, reasoner, progress=executor.valid_progress())
ok, why = executor.still_valid(plan, next_step)   # False -> replan
executor.execute_step(action)                     # raises PlanInvalid if obsolete
```

Call `make_plan` after a *complete* external event, not from inside the event cascade
(one `update_vitals` triggers several Reasoner recomputations).

## Limits

* The planner mostly *orders* actions already chosen by Search: with the allocation fixed,
  the search space is small (about 10 states expanded). The heuristic matters little at this size.
* No durations and no parallel actions: `MinimizeWaitingTime` is not modelled (as in Block 4).
* `Evaluated` is not invalidated when the vitals worsen; a new evaluation is not forced.
* Only one location per patient (the first bed, otherwise the room).
* Nurses are never planned: Block 2 produces no nurse requirement.
* A needed resource that Search leaves unmet is only reported in a note, not re-negotiated.