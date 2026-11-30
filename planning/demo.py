"""

1. ML/DL evidence -> requirements (Blocks 2-3)
2. Search chooses the allocation (Block 4)
3. Planning orders the actions (Block 5), validated against Block 1
4. The first steps are executed
5. The world changes: P4 arrives critical, ICU1 fails, P2 deteriorates
6. The old plan is detected obsolete -> new allocation + new plan
7. The new plan is executed
"""
import os

from environment import Environment
from interface import apply_event, load_events, load_scenario
from reasoning import Reasoner
from search import allocate

from . import Executor, make_plan, verify_against_block1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def title(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def main():
    env = Environment()
    load_scenario(env, os.path.join(ROOT, "scenario_example.json"))
    reasoner = Reasoner(env)

    title("1. EVIDENCE AND REQUIREMENTS")
    print(env.record_risk("P1", "ML", "High", 0.87))
    print(env.record_risk("P1", "DL", "Critical", 0.91))
    print(reasoner.describe_requirements())

    title("2. SEARCH (Block 4) selects the allocation")
    allocation = allocate(env, reasoner)
    print(allocation)

    title("3. PLANNING (Block 5): ordered actions with preconditions and effects")
    plan = make_plan(env, reasoner, allocation)
    print(plan)
    print()
    print(plan.explain(limit=4))
    verify_against_block1(plan, env.snapshot())
    print("\nChecked: applying the plan to the Block 1 State gives Search's goal state.")

    title("4. EXECUTION of the first 4 steps")
    executor = Executor(env)
    k = 4
    executor.run(plan, k)
    for a in plan.steps[:k]:
        print(f"  done: {a}")

    title("5. THE WORLD CHANGES before the plan is finished")
    for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
        apply_event(env, ev)
        print(f"  event: {ev['type']}")
    ok, why = executor.still_valid(plan, k)
    print(f"\nIs the old plan still valid?  {ok}\n  {why}")

    title("6. REPLANNING: new allocation, new plan (progress is reused)")
    print(reasoner.describe_requirements())
    allocation2 = allocate(env, reasoner)
    print()
    print(allocation2)
    plan2 = make_plan(env, reasoner, allocation2, progress=executor.valid_progress())
    print()
    print(plan2)
    verify_against_block1(plan2, env.snapshot())
    print("\nChecked: the new plan leads to the new Search goal state.")

    title("7. THE NEW PLAN IS EXECUTED")
    executor.run(plan2)
    for a in plan2.steps:
        print(f"  done: {a}")
    assert env.snapshot().assignments == allocation2.goal_state.assignments
    print("\n  The environment now matches the allocation selected by Search.")
    print(env.describe())


if __name__ == "__main__":
    main()