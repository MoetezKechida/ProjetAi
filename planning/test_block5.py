import contextlib
import io
import os
import unittest

from environment import Environment
from interface import load_scenario
from kb import F
from reasoning import Reasoner
from search import AllocationConfig, allocate

from . import Action, Executor, PlanInvalid, find_plan, make_plan, verify_against_block1
from interface import apply_event, load_events
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def act(name, pre, add, delete=()):
    return Action(name, (), frozenset(F(x) for x in pre), frozenset(F(x) for x in add),
                  frozenset(F(x) for x in delete))


class TestAction(unittest.TestCase):
    def test_apply_effects(self):
        a = act("a", ["A"], ["B"], ["A"])
        self.assertEqual(a.apply(frozenset({F("A")})), frozenset({F("B")}))

    def test_unsatisfied_precondition(self):
        with self.assertRaises(ValueError):
            act("a", ["A"], ["B"]).apply(frozenset())


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.chain = [act("a1", ["A"], ["B"]), act("a2", ["B"], ["C"]), act("noise", ["A"], ["D"])]
        self.start = frozenset({F("A")})

    def names(self, out):
        return [a.name for a in out.steps]

    def test_chain(self):
        self.assertEqual(self.names(find_plan(self.start, frozenset({F("C")}), self.chain)), ["a1", "a2"])

    def test_delete_effects_force_the_order(self):
        acts = [act("T1", ["Free"], ["Has1"], ["Free"]), act("G1", ["Has1"], ["Free", "Done1"], ["Has1"]),
                act("T2", ["Free"], ["Has2"], ["Free"])]
        out = find_plan(frozenset({F("Free")}), frozenset({F("Done1"), F("Has2")}), acts)
        self.assertEqual(self.names(out), ["T1", "G1", "T2"])

    def test_unreachable_goal(self):
        self.assertIsNone(find_plan(self.start, frozenset({F("Z")}), self.chain).steps)

    def test_astar_and_ucs_same_length(self):
        goal = frozenset({F("C"), F("D")})
        self.assertEqual(len(find_plan(self.start, goal, self.chain, "astar").steps),
                         len(find_plan(self.start, goal, self.chain, "ucs").steps))


class ScenarioCase(unittest.TestCase):
    def setUp(self):
        self.env = Environment()
        load_scenario(self.env, os.path.join(ROOT, "scenario_example.json"))
        self.reasoner = Reasoner(self.env)
        self.env.record_risk("P1", "DL", "Critical", 0.91)


class TestPlanningOnScenario(ScenarioCase):
    def test_plan_contents_and_order(self):
        plan = make_plan(self.env, self.reasoner)
        self.assertTrue(plan.feasible)
        names = [str(a) for a in plan.steps]
        self.assertEqual(len(names), 10)
        before = lambda x, y: self.assertLess(names.index(x), names.index(y), f"{x} before {y}")
        before("AssignDoctor(P1,D1)", "UrgentEvaluation(P1,D1)")
        before("UrgentEvaluation(P1,D1)", "Transfer(P1,ICU1)")
        before("ReserveICUBed(P1,ICU1)", "Transfer(P1,ICU1)")      # PDF: no transfer before the reservation
        before("Transfer(P1,ICU1)", "StartMonitoring(P1,ICU1)")
        before("StartMonitoring(P1,ICU1)", "Reevaluate(P1,D1)")
        before("ReserveRoom(P2,ROOM1)", "Transfer(P2,ROOM1)")
        p1 = [i for i, a in enumerate(plan.steps) if a.patient == "P1"]
        p2 = [i for i, a in enumerate(plan.steps) if a.patient == "P2"]
        self.assertLess(max(p1), min(p2))                           # critical patient first

    def test_plan_leads_to_search_goal_state(self):
        plan = make_plan(self.env, self.reasoner)
        world = verify_against_block1(plan, self.env.snapshot())
        self.assertEqual(world.assignments, plan.allocation.goal_state.assignments)

    def test_astar_and_ucs_same_length(self):
        self.assertEqual(len(make_plan(self.env, self.reasoner, method="astar")),
                         len(make_plan(self.env, self.reasoner, method="ucs")))

    def test_executor_reaches_goal_state(self):
        plan = make_plan(self.env, self.reasoner)
        Executor(self.env).run(plan)
        self.assertEqual(self.env.snapshot().assignments, plan.allocation.goal_state.assignments)
        self.assertEqual(self.env.patient("P1").status, "UnderTreatment")
        self.assertEqual(self.env.patient("P2").status, "UnderTreatment")

    def test_replan_after_completion_is_empty(self):
        ex = Executor(self.env)
        ex.run(make_plan(self.env, self.reasoner))
        again = make_plan(self.env, self.reasoner, progress=ex.valid_progress())
        self.assertTrue(again.feasible)
        self.assertEqual(len(again), 0)

    def test_obsolete_plan_detected(self):
        plan = make_plan(self.env, self.reasoner)
        ex = Executor(self.env)
        self.assertTrue(ex.still_valid(plan)[0])
        self.env.set_resource_available("ICU1", False, "test")
        ok, why = ex.still_valid(plan)
        self.assertFalse(ok)
        self.assertIn("ICU1", why)
        icu_step = next(a for a in plan.steps if a.name == "ReserveICUBed")
        with self.assertRaises(PlanInvalid):
            ex.execute_step(icu_step)

    def test_replan_after_icu_failure_reuses_progress(self):
        ex = Executor(self.env)
        ex.run(make_plan(self.env, self.reasoner))
        self.env.set_resource_available("ICU1", False, "test")       # P1 loses its ICU bed
        plan2 = make_plan(self.env, self.reasoner, progress=ex.valid_progress())
        names = [str(a) for a in plan2.steps]
        self.assertTrue(plan2.feasible)
        self.assertIn("ReserveBed(P1,EB1)", names)                    # fallback: emergency bed
        self.assertIn("Transfer(P1,EB1)", names)
        self.assertFalse(any(n.startswith("UrgentEvaluation") for n in names))  # already done
        ex.run(plan2)
        self.assertIn(("P1", "EB1"), self.env.snapshot().assignments)

    def test_infeasible_allocation_gives_no_plan(self):
        alloc = allocate(self.env, self.reasoner, cfg=AllocationConfig(allow_skip=False, fallbacks={}))
        self.assertFalse(alloc.feasible)
        plan = make_plan(self.env, self.reasoner, alloc)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.steps, [])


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

    def test_plan_then_execute(self):
        self.run_cmd("risk P1 DL Critical 0.91")
        self.assertIn("ReserveICUBed(P1,ICU1)", self.run_cmd("plan"))
        self.run_cmd("execute")
        self.assertIn(("P1", "ICU1"), self.env.snapshot().assignments)

    def test_execute_refuses_obsolete_plan(self):
        self.run_cmd("plan")
        self.run_cmd("down EB1")
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.run_cmd("execute")

class TestReleasePath(ScenarioCase):
    def test_release_then_reassign_room(self):
        ex = Executor(self.env)
        ex.run(make_plan(self.env, self.reasoner))          # P2 now holds ROOM1
        for ev in load_events(os.path.join(ROOT, "scenario_dynamic_events.json")):
            apply_event(self.env, ev)
        plan2 = make_plan(self.env, self.reasoner, progress=ex.valid_progress())
        names = [str(a) for a in plan2.steps]
        self.assertTrue(plan2.feasible)
        self.assertLess(names.index("Release(P2,ROOM1)"), names.index("ReserveRoom(P3,ROOM1)"))
        verify_against_block1(plan2, self.env.snapshot())
        ex.run(plan2)
        self.assertEqual(self.env.snapshot().assignments, plan2.allocation.goal_state.assignments)
if __name__ == "__main__":
    unittest.main()