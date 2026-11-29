"""Run from the repository root:  python -m search.demo"""
import os
import time

from environment import Environment
from interface import apply_event, load_events, load_scenario
from reasoning import Reasoner

from .algorithms import UCS, Astar
from .allocation import AllocationConfig, AllocationProblem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(title, env, reasoner, cfg):
    catalogue = {rid: (r.kind, r.subtype) for rid, r in env.resources.items()}
    problem = AllocationProblem(reasoner.requirements(), env.snapshot(), catalogue, cfg)
    print(f"\n--- {title} ---   needs: {len(problem.needs)}")
    goal = None
    for algo in (UCS(problem), Astar(problem)):
        start = time.perf_counter()
        goal = algo.solve()
        ms = (time.perf_counter() - start) * 1000
        cost = goal.cost if goal else "NO SOLUTION"
        print(f"{type(algo).__name__:<6} expanded: {algo.expanded:<4} time: {ms:6.2f} ms   cost: {cost}")
    if goal:
        for d in goal.path():
            print("  ", d)


def main():
    env = Environment()
    load_scenario(env, os.path.join(ROOT, "scenario_example.json"))
    r = Reasoner(env)
    run("base scenario", env, r, AllocationConfig())

    for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
        apply_event(env, ev)
    run("after events, hard (no skip, no fallback)", env, r,
        AllocationConfig(allow_skip=False, fallbacks={}))
    run("after events, soft", env, r, AllocationConfig())


if __name__ == "__main__":
    main()
