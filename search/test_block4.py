"""Block 4 tests. Run from the repository root:

    python -m unittest search.test_block4 -v
"""
import contextlib
import io
import os
import unittest

from environment import Environment, State
from interface import apply_event, load_events, load_scenario
from reasoning import Reasoner

from . import allocate, search
from .algorithms import UCS, Astar, Greedy
from .allocation import AllocationConfig, AllocationProblem, Kind
from .benchmark import generate
from .problem import Problem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------
# 1. The generic algorithms on a toy graph (no hospital involved)
# ----------------------------------------------------------------------------
class GraphProblem(Problem):
    """Weighted graph; states are node names, actions are the next node."""

    def __init__(self, edges, start, goals, h=None):
        self.edges, self.start, self.goals, self._h = edges, start, goals, h or {}

    def initial_state(self):
        return self.start

    def actions(self, s):
        return [child for child, _ in self.edges.get(s, [])]

    def result(self, s, a):
        return a

    def step_cost(self, s, a):
        return dict(self.edges[s])[a]

    def is_goal(self, s):
        return s in self.goals

    def h(self, s):
        return self._h.get(s, 0)


TOY = {
    "A": [("B", 2), ("C", 1), ("D", 3)],
    "B": [("E", 3)],
    "C": [("F", 4), ("G", 3)],
    "D": [("H", 2)],
    "E": [("I", 1), ("J", 2)],
    "G": [("K", 2)],
    "H": [("L", 1), ("M", 4)],
}


class TestGenericSearch(unittest.TestCase):
    def path(self, node):
        return [self.problem.start] + node.path()

    def setUp(self):
        self.problem = GraphProblem(TOY, "A", {"K", "L"})

    def test_ucs_finds_cheapest_goal(self):
        for graph in (False, True):
            goal = UCS(self.problem, graph=graph).solve()
            self.assertEqual(goal.cost, 6)
            self.assertIn(self.path(goal), (["A", "C", "G", "K"], ["A", "D", "H", "L"]))

    def test_astar_with_admissible_h_is_optimal(self):
        # exact distances to the nearest goal: a perfect heuristic
        h = {"A": 6, "C": 5, "G": 2, "D": 3, "H": 1, "B": 99, "E": 99, "F": 99}
        problem = GraphProblem(TOY, "A", {"K", "L"}, h)
        astar, ucs = Astar(problem), UCS(problem)
        self.assertEqual(astar.solve().cost, 6)
        ucs.solve()
        self.assertLessEqual(astar.expanded, ucs.expanded)

    def test_unreachable_goal_returns_none(self):
        self.assertIsNone(UCS(GraphProblem(TOY, "A", {"Z"})).solve())

    def test_start_is_goal(self):
        goal = UCS(GraphProblem(TOY, "A", {"A"})).solve()
        self.assertEqual((goal.cost, goal.path()), (0, []))


# ----------------------------------------------------------------------------
# 2. AllocationProblem on hand-made cases
# ----------------------------------------------------------------------------
def world(patients, resources):
    return State(waiting=frozenset(patients), in_treatment=frozenset(),
                 free=frozenset(resources), assignments=frozenset())


def solve(requirements, catalogue, cfg=None, algo=UCS):
    problem = AllocationProblem(requirements, world(requirements, catalogue), catalogue, cfg)
    return algo(problem).solve()


def decisions(goal, kind):
    return [d for d in goal.path() if d.kind is kind]


ICU, EMERG, CARDIO = ("Bed", "ICU"), ("Bed", "Emergency"), ("Doctor", "Cardiology")
ROOM = ("Room", "Examination")


def req(priority, *needs):
    return {"priority": priority, "needs": list(needs), "urgent_evaluation": priority < 3}


class TestAllocation(unittest.TestCase):
    def test_one_patient_one_resource(self):
        goal = solve({"P1": req(1, ICU)}, {"ICU1": ICU})
        self.assertEqual(goal.cost, 1)
        self.assertEqual([(d.patient, d.resource) for d in goal.path()], [("P1", "ICU1")])

    def test_second_critical_patient_gets_the_fallback(self):
        goal = solve({"P1": req(1, ICU), "P2": req(1, ICU)}, {"ICU1": ICU, "EB1": EMERG})
        self.assertEqual(goal.cost, 1 + (1 + 40))
        self.assertEqual(len(decisions(goal, Kind.ASSIGN)), 1)
        self.assertEqual(decisions(goal, Kind.FALLBACK)[0].resource, "EB1")

    def test_scarcity_hurts_the_lowest_priority(self):
        goal = solve({"P1": req(2, ROOM), "P2": req(3, ROOM)}, {"ROOM1": ROOM})
        self.assertEqual(goal.cost, 1 + 5)
        self.assertEqual([d.patient for d in decisions(goal, Kind.UNMET)], ["P2"])

    def test_fallback_not_used_when_unmet_is_cheaper(self):
        cfg = AllocationConfig(unmet_penalty={1: 100, 2: 30, 3: 5})
        goal = solve({"P1": req(3, ICU)}, {"EB1": EMERG}, cfg)
        self.assertEqual(goal.cost, 5)       # 5 (unmet) < 41 (fallback)

    def test_hard_mode_fails_under_scarcity(self):
        cfg = AllocationConfig(allow_skip=False, fallbacks={})
        self.assertIsNone(solve({"P1": req(1, ICU), "P2": req(1, ICU)}, {"ICU1": ICU}, cfg))

    def test_hard_mode_succeeds_when_resources_suffice(self):
        cfg = AllocationConfig(allow_skip=False, fallbacks={})
        goal = solve({"P1": req(1, ICU), "P2": req(1, ICU)}, {"ICU1": ICU, "ICU2": ICU}, cfg)
        self.assertEqual(goal.cost, 2)

    def test_no_resource_is_given_twice(self):
        requirements, state, catalogue = generate(12)
        goal = UCS(AllocationProblem(requirements, state, catalogue)).solve()
        used = [d.resource for d in goal.path() if d.resource]
        self.assertEqual(len(used), len(set(used)))
        self.assertTrue(set(used) <= state.free)
        self.assertEqual(len(goal.path()), sum(len(r["needs"]) for r in requirements.values()))


# ----------------------------------------------------------------------------
# 3. Optimality: every variant finds the same cost; h is admissible
# ----------------------------------------------------------------------------
class TestOptimality(unittest.TestCase):
    def test_all_variants_agree(self):
        for n in range(1, 7):
            for seed in range(3):
                data = generate(n, seed)
                reference = UCS(AllocationProblem(*data, AllocationConfig(symmetry=False)),
                                graph=False).solve().cost          # plain tree search
                for symmetry in (False, True):
                    problem = AllocationProblem(*data, AllocationConfig(symmetry=symmetry))
                    for algo in (UCS(problem), Astar(problem)):
                        with self.subTest(n=n, seed=seed, symmetry=symmetry,
                                          algo=type(algo).__name__):
                            self.assertEqual(algo.solve().cost, reference)

    def test_greedy_is_valid_but_not_always_optimal(self):
        worse = 0
        for n in (4, 6, 8):
            for seed in range(5):
                data = generate(n, seed)
                optimal = UCS(AllocationProblem(*data)).solve().cost
                greedy = Greedy(AllocationProblem(*data)).solve()
                self.assertIsNotNone(greedy)                     # always reaches a goal
                self.assertGreaterEqual(greedy.cost, optimal)    # never better than optimal
                worse += greedy.cost > optimal
        self.assertGreater(worse, 0)                             # ...and sometimes worse

    def test_heuristic_never_overestimates(self):
        for n in (4, 8, 12):
            problem = AllocationProblem(*generate(n, seed=1))
            goal = Astar(problem).solve()
            node = goal
            while node is not None:     # along the optimal path, h <= true cost-to-go
                self.assertLessEqual(problem.h(node.state), goal.cost - node.cost + 1e-9)
                node = node.parent


# ----------------------------------------------------------------------------
# 4. Integration with Blocks 1-2: the scenario of the repository
# ----------------------------------------------------------------------------
class TestRealScenario(unittest.TestCase):
    def setUp(self):
        self.env = Environment()
        load_scenario(self.env, os.path.join(ROOT, "scenario_example.json"))
        self.reasoner = Reasoner(self.env)
        for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
            apply_event(self.env, ev)
        self.catalogue = {rid: (r.kind, r.subtype) for rid, r in self.env.resources.items()}

    def problem(self, cfg=None):
        return AllocationProblem(self.reasoner.requirements(), self.env.snapshot(),
                                 self.catalogue, cfg)

    def test_hard_constraints_fail_after_icu_breaks(self):
        self.assertIsNone(UCS(self.problem(AllocationConfig(allow_skip=False, fallbacks={}))).solve())

    def test_soft_constraints_find_an_allocation(self):
        goal = UCS(self.problem()).solve()
        self.assertIsNotNone(goal)
        self.assertEqual(goal.cost, Astar(self.problem()).solve().cost)
        p4_bed = [d for d in goal.path() if d.patient == "P4" and d.need == ICU][0]
        self.assertIs(p4_bed.kind, Kind.FALLBACK)     # ICU1 is down: P4 gets an emergency bed

    def test_result_is_applicable_to_block1_state(self):
        world = self.env.snapshot()
        for d in UCS(self.problem()).solve().path():
            if d.resource:
                world = world.assign(d.patient, d.resource)   # raises if anything is invalid


# ----------------------------------------------------------------------------
# 5. Public API and replanning
# ----------------------------------------------------------------------------
class TestAllocateAndReplan(unittest.TestCase):
    def setUp(self):
        self.env = Environment()
        load_scenario(self.env, os.path.join(ROOT, "scenario_example.json"))
        self.reasoner = Reasoner(self.env)
        self.env.record_risk("P1", "DL", "Critical", 0.91)

    def apply(self, result):
        for pid, rid in result.releases:
            self.env.release(pid, rid)
        for pid, rid in result.assignments:
            self.env.assign(pid, rid)

    def test_allocate_gives_icu_to_the_critical_patient(self):
        result = allocate(self.env, self.reasoner)
        self.assertTrue(result.feasible)
        self.assertIn(("P1", "ICU1"), result.assignments)
        self.assertEqual(result.quality[1], {"needs": 3, "met": 3, "fallback": 0, "unmet": 0})

    def test_ucs_and_astar_agree_through_the_api(self):
        self.assertEqual(allocate(self.env, self.reasoner, "ucs").cost,
                         allocate(self.env, self.reasoner, "astar").cost)

    def test_goal_state_matches_the_world_once_applied(self):
        result = allocate(self.env, self.reasoner)
        self.apply(result)
        self.assertEqual(self.env.snapshot(), result.goal_state)

    def test_replanning_right_after_applying_changes_nothing(self):
        self.apply(allocate(self.env, self.reasoner))
        again = allocate(self.env, self.reasoner)
        self.assertEqual((again.assignments, again.releases), ([], []))
        self.assertEqual(len(again.kept), 4)          # P1 x3 + P2's room

    def test_replanning_after_icu_failure(self):
        self.apply(allocate(self.env, self.reasoner))
        for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
            apply_event(self.env, ev)
        result = allocate(self.env, self.reasoner)
        kept = {(p, r) for p, _, r in result.kept}
        self.assertTrue({("P1", "D1"), ("P1", "ECG1")} <= kept)       # not re-assigned
        self.assertNotIn("D1", [r for _, r in result.assignments])    # never given twice
        self.assertIn(("P2", "ROOM1"), result.releases)               # P2 no longer needs it
        self.assertIn(("P3", "ROOM1"), result.assignments)            # ... so P3 gets it
        self.apply(result)
        self.assertEqual(self.env.snapshot(), result.goal_state)

    def test_release_can_be_disabled(self):
        self.apply(allocate(self.env, self.reasoner))
        for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
            apply_event(self.env, ev)
        result = allocate(self.env, self.reasoner, cfg=AllocationConfig(release_unneeded=False))
        self.assertEqual(result.releases, [])
        self.assertIn(("P3", ("Room", "Examination")), result.unmet)

    def test_kept_fallback_counts_as_fallback(self):
        self.apply(allocate(self.env, self.reasoner))
        for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
            apply_event(self.env, ev)
        self.apply(allocate(self.env, self.reasoner))     # P1 now holds EB1 for its ICU need
        again = allocate(self.env, self.reasoner)
        self.assertIn(("P1", ICU, "EB1"), again.kept)
        self.assertEqual(again.quality[1]["fallback"], 3)

    def test_infeasible_result(self):
        result = search({"P1": req(1, ICU)}, world(["P1"], []), {},
                        cfg=AllocationConfig(allow_skip=False, fallbacks={}))
        self.assertFalse(result.feasible)
        self.assertIsNone(result.goal_state)
        self.assertEqual(result.assignments, [])


# ----------------------------------------------------------------------------
# 6. CLI commands (cli.py forwards them to search/cli_commands.py)
# ----------------------------------------------------------------------------
class TestCli(unittest.TestCase):
    def setUp(self):
        import cli
        self.cli = cli
        self.env = Environment()
        load_scenario(self.env, os.path.join(ROOT, "scenario_example.json"))
        self.reasoner = Reasoner(self.env)

    def run_cmd(self, line):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.cli.run(self.env, line, self.reasoner)
        return out.getvalue()

    def test_allocate_then_apply(self):
        self.run_cmd("risk P1 DL Critical 0.91")
        self.assertIn("P1 -> ICU1", self.run_cmd("allocate"))
        self.run_cmd("apply")
        self.assertIn(("P1", "ICU1"), self.env.snapshot().assignments)

    def test_apply_refuses_an_obsolete_allocation(self):
        self.run_cmd("allocate")
        self.run_cmd("down EB1")
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.run_cmd("apply")

    def test_hard_mode_and_penalties(self):
        # forward slashes: cli.py splits lines with shlex, which drops Windows backslashes
        self.run_cmd("events " + os.path.join(ROOT, "scenario_dynamic_events.json").replace("\\", "/"))
        self.run_cmd("hard on")
        self.assertIn("NO FEASIBLE", self.run_cmd("allocate"))
        self.run_cmd("hard off")
        self.run_cmd("penalty unmet2 50")
        self.assertIn("priority 2: 50", self.run_cmd("searchcfg"))
        with self.assertRaises(ValueError):
            self.run_cmd("penalty resource -1")

    def test_help_lists_search_commands(self):
        self.assertIn("Search (Block 4)", self.run_cmd("help"))


if __name__ == "__main__":
    unittest.main()
