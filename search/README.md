# Block 4 – Search and intelligent resource allocation

**Question answered:** given the requirements derived by the Reasoner (Block 2, fed by Block 3)
and the current state of the hospital (Block 1), which allocation of the limited resources
should the agent select?

```
python -m search.demo                        # the brief's scenario + replanning
python -m search.benchmark                   # UCS vs A* on generated scenarios + ablation
python -m unittest search.test_block4 -v     # 28 tests
python cli.py scenario_example.json          # interactive: type 'help'
```

CLI commands (in `search/cli_commands.py`, forwarded by `cli.py` like the Block 2 ones):

| command | effect |
|---|---|
| `allocate [astar\|ucs]` | best allocation for the current requirements |
| `compare` | UCS vs A\* on the current problem: cost, states expanded, time |
| `apply` | carry out the last allocation; refused if the environment changed since (re-run `allocate`) |
| `hard on\|off` | hard constraints vs penalties |
| `penalty <unmet1\|unmet2\|unmet3\|fallback\|resource> <value>` | change a cost |
| `searchcfg` | current settings |

Typical session: `risk P1 DL Critical 0.91` → `allocate` → `apply` → `events scenario_dynamic_events.json`
→ `allocate` (replanning) → `hard on` → `allocate` (no solution) → `hard off` → `compare`.

## For Blocks 5 and 6: how to use it

```python
from search import allocate, AllocationConfig

result = allocate(env, reasoner)             # A* by default; method="ucs" also available
```

`allocate` reads `reasoner.requirements()` and `env.snapshot()`; it changes nothing.
It returns an `Allocation`:

| field | meaning |
|---|---|
| `feasible` | `False` only when the constraints are hard (`allow_skip=False`) and cannot all be met |
| `releases` | `[(patient, resource)]` held but no longer needed: **release these first** |
| `assignments` | `[(patient, resource)]` **new** assignments to make (includes fallbacks) |
| `fallbacks` | `[(patient, need, resource)]` assignments that use a substitute (e.g. an emergency bed for an ICU need) |
| `unmet` | `[(patient, need)]` needs left without a resource |
| `kept` | `[(patient, need, resource)]` already held and still needed: untouched |
| `goal_state` | the Block 1 `State` once releases and assignments are applied: **the target for Planning** |
| `cost`, `quality` | total cost; per priority: needs, met, fallback, unmet |
| `method`, `expanded`, `time_ms` | search statistics |

Applying the result (what the demo does, and what the plan should achieve):

```python
for pid, rid in result.releases:    env.release(pid, rid)
for pid, rid in result.assignments: env.assign(pid, rid)
assert env.snapshot() == result.goal_state
```

**Replanning (Block 6):** call `allocate` again after any change. Resources a patient already
holds and still needs are kept, resources no longer needed are released, and only the remaining
needs are searched. Call it after a *complete* external event, not from inside the event cascade:
one `update_vitals` triggers several Reasoner recomputations, and a requirement can disappear
for a moment in between.

## Formulation

The requirements are flattened into an ordered list of **needs**
`(patient, priority, (kind, subtype))`, sorted by priority then patient (the Reasoner's order).
Needs the patient already covers are removed first (replanning).

| element | definition |
|---|---|
| **State** | `SearchState(i, world)`: `i` = index of the next need to decide, `world` = Block 1 `State` (waiting, in treatment, free resources, assignments). `i` is needed because leaving a need unmet does not change `world`. |
| **Initial state** | `(0, env.snapshot())`, after releasing resources no longer needed |
| **Actions** for need `i` of patient `p` | `Assign(p, r)`: `r` free and of the needed type · `Fallback(p, r)`: `r` free and of the allowed substitute type · `Unmet(p, need)`: leave it (if `allow_skip`) |
| **Transition** | `(i, world) → (i+1, world.assign(p, r))`, or `(i+1, world)` for Unmet. `State.assign` (Block 1) refuses a busy resource or an inactive patient: **no resource can ever be given twice** |
| **Goal test** | `i == number of needs`: every need has been decided |
| **Cost** | Assign: 1 · Fallback: 1 + 40 · Unmet: 100 / 30 / 5 for priority 1 / 2 / 3 |

### Why this cost function

* **Unmet penalties follow the priority.** Leaving a critical need unmet (100) is worse than any
  combination of lower-priority losses a single resource could fix (30, 5). The search therefore
  gives scarce resources to the most critical patients first: this is `PrioritizeCritical`.
* **A fallback (41) is cheaper than leaving a critical need unmet (100), but more expensive than
  leaving a priority 2 or 3 need unmet (30, 5):** a critical patient in an emergency bed is better
  than no bed, but a substitute is not worth taking from the pool for a less urgent case. (The
  fallbacks defined today, ICU → emergency bed and cardiologist → general doctor, only concern
  critical needs anyway.)
* **Each resource costs 1:** among equally good allocations, the one that uses fewer resources wins
  (`EfficientResourceUse`).
* **Hard vs soft constraints.** With `allow_skip=False` and no fallbacks, `SatisfyRequirements` is a
  hard constraint, as in `objectives.py`. As soon as resources are scarce (ICU1 fails and a second
  critical patient arrives), **no solution exists** (shown in the demo). With penalties, the search
  always finds the *least bad* allocation, which is what an emergency department has to do.
  `AvoidConflicts` stays hard (enforced by `State.assign`).
* All numbers are in `AllocationConfig` and can be changed without touching the code.

## Algorithms

`problem.py` is a generic problem (initial state, actions, result, step cost, goal test, `h`, `key`);
`algorithms.py` knows nothing about hospitals. It is tested on a small graph as well as on the hospital.

* **UCS** expands the frontier node with the lowest `g(n)`; the goal is tested when a node is
  *removed* from the frontier, so the first goal found is the cheapest.
* **A\*** is UCS with priority `f(n) = g(n) + h(n)` (it only overrides `priority`).
* **Graph search:** a closed set avoids expanding two equivalent states. Two states are equivalent
  when `key(state)` is equal; for the hospital, `key = (i, free resources)`, because the future
  choices and costs depend only on the next need and on what is still free, not on who holds the
  resources already taken.
* **Symmetry pruning:** identical resources (ICU1/ICU2) are interchangeable, so only the first free
  one of each type is offered. Valid as long as the cost does not depend on *which* resource is used.

### Heuristic

`h(s)` = sum, over the needs still to decide, of the cheapest option for that need **given what is
free now**: 1 if a matching resource is free, else 41 if a substitute is free, else the unmet penalty.

* **Admissible:** resources are only taken during the search, never freed, so a need can only become
  more expensive than it looks now. Two needs may count the same free resource: this makes `h`
  more optimistic, never pessimistic.
* **Consistent:** deciding need `i` costs at least its cheapest option, and the other needs can only
  become more expensive, so `h(s) ≤ cost(s, s') + h(s')`. This is what makes graph search with A\*
  optimal.

## Results

All variants return the same (optimal) cost; this is checked by the tests and by the benchmark.

**Ablation**, 8 generated patients (13 needs), UCS:

| graph search | symmetry | states expanded | time |
|---|---|---|---|
| no | no | 17 044 | 10.2 s |
| no | yes | 1 103 | 42 ms |
| yes | no | 184 | 2.4 ms |
| yes | yes | **68** | **0.5 ms** |

**UCS vs A\*** (both optimisations on):

| patients | needs | UCS expanded | UCS time | A\* expanded | A\* time |
|---|---|---|---|---|---|
| 8 | 13 | 68 | 0.5 ms | 61 | 1.5 ms |
| 12 | 20 | 143 | 1.2 ms | 136 | 4.5 ms |
| 20 | 31 | 251 | 1.7 ms | 223 | 8.8 ms |
| 30 | 47 | 2 344 | 43 ms | 1 911 | 199 ms |

On the demo's replanning problem: UCS expands 16 states, A\* 7, same cost.

**Discussion.** A\* always expands fewer states, but it is slower here: computing `h` costs
O(remaining needs) per state, and `h` ignores competition between patients for the same resource,
so it guides poorly when most of the cost comes from unavoidable unmet penalties. A stronger
heuristic that lets each free resource be counted only once was tried and gained almost nothing.
The decisive gains came from the **formulation** (equivalent states, interchangeable resources),
not from the heuristic: 250× fewer states at 8 patients.

## Limits

* `MinimizeWaitingTime` is not modelled: the state has no notion of time.
* Needs are decided independently: a patient can get a bed but no doctor. An "all or nothing per
  patient" penalty could be added to the cost.
* Ties between patients of the same priority go to the first in the Reasoner's order.
* A patient already holding a fallback (emergency bed for an ICU need) keeps it when replanning,
  even if an ICU bed has become free again: no upgrade.
* The frontier is a list (`min` + `remove`, O(n) per step); a binary heap would be the next step
  for much larger hospitals.
