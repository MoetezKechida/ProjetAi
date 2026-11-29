"""UCS vs A* on generated scenarios of growing size.

Run from the repository root:  python -m search.benchmark

The scenarios bypass Blocks 1-2: requirements are generated in the same format
as Reasoner.requirements(), and the world is a Block 1 State built directly.
"""
import random
import time

from environment import State

from .algorithms import UCS, Astar
from .allocation import AllocationConfig, AllocationProblem

# What each priority level needs (same shape as the Reasoner's output)
NEEDS = {
    1: [("Bed", "ICU"), ("Doctor", "Cardiology"), ("Equipment", "ECG")],
    2: [("Bed", "Emergency"), ("Doctor", "General")],
    3: [("Room", "Examination")],
}

# A small hospital: deliberately short on ICU beds and cardiologists
RESOURCES = {
    "ICU1": ("Bed", "ICU"), "ICU2": ("Bed", "ICU"),
    "D1": ("Doctor", "Cardiology"),
    "D2": ("Doctor", "General"), "D3": ("Doctor", "General"),
    "ECG1": ("Equipment", "ECG"), "ECG2": ("Equipment", "ECG"),
    "EB1": ("Bed", "Emergency"), "EB2": ("Bed", "Emergency"), "EB3": ("Bed", "Emergency"),
    "ROOM1": ("Room", "Examination"), "ROOM2": ("Room", "Examination"),
}


def generate(n_patients, seed=0):
    """Return (requirements, state, catalogue) with n random patients."""
    rng = random.Random(seed)
    pids = [f"P{k}" for k in range(1, n_patients + 1)]
    prio = {pid: rng.choices([1, 2, 3], weights=[2, 3, 3])[0] for pid in pids}
    order = sorted(pids, key=lambda pid: (prio[pid], int(pid[1:])))
    requirements = {pid: {"priority": prio[pid], "needs": list(NEEDS[prio[pid]]),
                          "urgent_evaluation": prio[pid] < 3} for pid in order}
    state = State(waiting=frozenset(pids), in_treatment=frozenset(),
                  free=frozenset(RESOURCES), assignments=frozenset())
    return requirements, state, dict(RESOURCES)


def run(algo, budget_s):
    """Solve with a time budget; returns (goal, expanded, ms) or None if over budget."""
    start = time.perf_counter()
    original = algo.problem.is_goal

    def is_goal_with_budget(s):          # piggyback on the goal test to stop early
        if time.perf_counter() - start > budget_s:
            raise TimeoutError
        return original(s)

    algo.problem.is_goal = is_goal_with_budget
    try:
        goal = algo.solve()
    except TimeoutError:
        return None
    finally:
        algo.problem.is_goal = original
    return goal, algo.expanded, (time.perf_counter() - start) * 1000


def ablation(n=8, budget_s=20):
    """Which optimisation buys what, on one scenario."""
    print(f"\nAblation on {n} patients (UCS):")
    for graph in (False, True):
        for symmetry in (False, True):
            problem = AllocationProblem(*generate(n), AllocationConfig(symmetry=symmetry))
            res = run(UCS(problem, graph=graph), budget_s)
            label = f"graph={graph!s:<5} symmetry={symmetry!s:<5}"
            if res is None:
                print(f"  {label}  > {budget_s} s")
            else:
                goal, expanded, ms = res
                print(f"  {label}  expanded: {expanded:>6}  {ms:>8.1f} ms  cost: {goal.cost}")


def main(sizes=(2, 4, 6, 8, 10, 12, 16, 20, 30), budget_s=20):
    print(f"{'patients':>8} {'needs':>5} | {'UCS expanded':>12} {'ms':>9} | "
          f"{'A* expanded':>11} {'ms':>9} | cost")
    for n in sizes:
        problem = AllocationProblem(*generate(n))
        cells, costs = [], set()
        for algo in (UCS(problem), Astar(problem)):
            res = run(algo, budget_s)
            if res is None:
                cells.append(f"{'> ' + str(budget_s) + ' s':>12} {'-':>9}")
                continue
            goal, expanded, ms = res
            costs.add(goal.cost)
            cells.append(f"{expanded:>12} {ms:>9.1f}")
        assert len(costs) <= 1, f"UCS and A* disagree: {costs}"
        print(f"{n:>8} {len(problem.needs):>5} | {cells[0]} | {cells[1]} | "
              f"{costs.pop() if costs else '-'}")


if __name__ == "__main__":
    main()
    ablation()
