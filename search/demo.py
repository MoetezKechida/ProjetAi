"""Block 4 demonstration. Run from the repository root:  python -m search.demo

1. The brief's scenario: P1 is critical (DL evidence) -> Search gives it ICU1.
2. The allocation is applied to the environment (Block 5/6 would do this).
3. P4 arrives critical and ICU1 fails -> hard constraints have no solution,
   soft constraints re-plan: P1 keeps D1 and ECG1, the beds are re-allocated.
4. UCS vs A* on the re-planning problem.
5. The new allocation is applied: the world matches the search goal state.
"""
import os

from environment import Environment
from interface import apply_event, load_events, load_scenario
from reasoning import Reasoner

from . import AllocationConfig, allocate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def title(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def show_requirements(reasoner):
    for pid, req in reasoner.requirements().items():
        needs = ", ".join(":".join(n) for n in req["needs"])
        print(f"  {pid}  priority {req['priority']}  needs {needs}")


def main():
    env = Environment()
    load_scenario(env, os.path.join(ROOT, "scenario_example.json"))
    reasoner = Reasoner(env)
    env.record_risk("P1", "DL", "Critical", 0.91)      # Block 3 evidence (as in the brief)

    title("1. INITIAL ALLOCATION (requirements from the Reasoner, Block 2)")
    show_requirements(reasoner)
    first = allocate(env, reasoner)
    print(first)

    title("2. THE ALLOCATION IS APPLIED (what Planning / the agent would execute)")
    for pid, rid in first.assignments:
        env.assign(pid, rid)
        print(f"  env.assign({pid}, {rid})")

    title("3. THE WORLD CHANGES: P4 arrives critical, ICU1 fails")
    for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
        apply_event(env, ev)
        print(f"  event: {ev['type']}")
    print(f"  P1 now holds: {sorted(env.snapshot().assigned_to('P1'))}")
    show_requirements(reasoner)

    print("\nHard constraints (no fallback, no unmet need allowed):")
    print(allocate(env, reasoner, cfg=AllocationConfig(allow_skip=False, fallbacks={})))
    print("\nSoft constraints (penalties) - the agent re-plans:")
    second = allocate(env, reasoner)
    print(second)

    title("4. UCS vs A* on the re-planning problem")
    for method in ("ucs", "astar"):
        r = allocate(env, reasoner, method=method)
        print(f"  {method:<6} cost {r.cost:g}   expanded {r.expanded:>4}   {r.time_ms:6.2f} ms")
    print("  (python -m search.benchmark for larger generated scenarios)")

    title("5. THE NEW ALLOCATION IS APPLIED")
    for pid, rid in second.releases:
        env.release(pid, rid)
        print(f"  env.release({pid}, {rid})")
    for pid, rid in second.assignments:
        env.assign(pid, rid)
        print(f"  env.assign({pid}, {rid})")
    assert env.snapshot() == second.goal_state      # Search's target = the real world after applying it
    print("  the environment now matches result.goal_state")


if __name__ == "__main__":
    main()
