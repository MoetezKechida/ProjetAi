import os
import unittest
import warnings

warnings.filterwarnings("ignore")

from interface import load_events

from agent import EmergencyAgent, requirement_changes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIO = os.path.join(ROOT, "scenario_example.json")
DYNAMIC = os.path.join(ROOT, "scenario_dynamic_events.json")
ICU_RESTORED = os.path.join(ROOT, "agent", "scenarios", "icu_restored.json")
DETERIORATION = os.path.join(ROOT, "agent", "scenarios", "deterioration.json")

P4 = {"type": "add_patient", "patient": {
    "id": "P4", "age": 66, "symptoms": ["chest pain", "fainting"],
    "vitals": {"heart_rate": 140, "systolic": 80, "diastolic": 50, "spo2": 85,
               "temperature": 37.5, "resp_rate": 28}}}
ICU_DOWN = {"type": "set_available", "resource": "ICU1", "available": False, "reason": "failure"}


def new_agent(**kw):
    agent = EmergencyAgent.from_scenario(SCENARIO, **kw)
    agent.deliberate("initial situation")
    return agent


class TestCompleteScenario(unittest.TestCase):
    def setUp(self):
        self.agent = new_agent()

    def test_models_are_loaded_and_write_evidence(self):
        self.assertEqual(self.agent.learning_error, "")
        ev = self.agent.evidence()
        self.assertEqual(set(ev), {"P1", "P2", "P3"})
        for pid in ev:
            self.assertEqual(set(ev[pid]), {"ML", "DL"})

    def test_dl_evidence_leads_to_icu(self):
        r = self.agent.reasoner
        self.assertTrue(r.holds("RequiresICU(P1)"))
        self.assertEqual(r.justification("CriticalRisk(P1)").rule.id, "R7")
        self.assertIn("RequiresICU(P1)", self.agent.cycles[0].explanations)

    def test_search_and_plan_follow_the_requirements(self):
        c = self.agent.cycles[0]
        self.assertEqual(c.requirements["P1"]["priority"], 1)
        self.assertIn(("P1", "ICU1"), c.allocation.assignments)
        self.assertTrue(c.plan.feasible)
        steps = [str(s) for s in c.plan.steps]
        self.assertLess(steps.index("ReserveICUBed(P1,ICU1)"), steps.index("Transfer(P1,ICU1)"))

    def test_full_execution_reaches_the_allocation(self):
        goal = self.agent.allocation.goal_state
        self.agent.step(None)
        self.assertTrue(self.agent.finished)
        self.assertEqual(self.agent.env.snapshot().assignments, goal.assignments)

    def test_learning_changes_the_decision(self):
        rules_only = new_agent(use_learning=False)
        self.assertFalse(rules_only.reasoner.holds("RequiresICU(P1)"))
        self.assertNotIn(("P1", "ICU1"), rules_only.allocation.assignments)

    def test_cycle_exports(self):
        c = self.agent.cycles[0]
        self.assertIn("Planning (Block 5)", c.to_text())
        self.assertNotIn("Perceived events", c.to_text(brief=True))
        d = c.to_dict()
        self.assertEqual(d["requirements"]["P1"]["priority"], 1)
        self.assertEqual(len(d["plan"]["steps"]), len(c.plan.steps))


class TestDynamicEnvironment(unittest.TestCase):
    def setUp(self):
        self.agent = new_agent()
        self.agent.step(4)

    def test_irrelevant_event_keeps_the_plan(self):
        self.assertIsNone(self.agent.perceive({"type": "advance_time", "time": 5}))
        self.assertEqual(len(self.agent.cycles), 1)

    def test_new_critical_patient_triggers_replanning(self):
        c = self.agent.perceive(P4)
        self.assertIsNotNone(c)
        self.assertIn("P4 is new", c.trigger)
        self.assertIn("P4", c.requirements)
        self.assertEqual(c.requirements["P4"]["priority"], 1)

    def test_icu_failure_invalidates_the_plan(self):
        self.agent.env.set_resource_available("ICU1", False, "failure")
        ok, why = self.agent.plan_status()
        self.assertFalse(ok)
        c = self.agent.perceive({"type": "advance_time", "time": 1})
        self.assertIsNotNone(c)
        self.assertNotIn("ICU1", {r for _, r in c.allocation.assignments})
        self.assertTrue(c.plan.feasible)

    def test_step_refuses_an_obsolete_plan(self):
        self.agent.perceive(ICU_DOWN, replan=False)
        before = len(self.agent.cycles)
        done = self.agent.step(1)
        self.assertEqual(done, [])
        self.assertEqual(len(self.agent.cycles), before + 1)

    def test_whole_dynamic_scenario(self):
        for ev in load_events(DYNAMIC):
            self.agent.perceive(ev)
        self.agent.run_to_completion()
        self.assertTrue(self.agent.finished)
        held = {r for _, r in self.agent.env.snapshot().assignments}
        self.assertNotIn("ICU1", held)
        self.assertGreaterEqual(len(self.agent.cycles), 4)

    def test_new_icu_bed_upgrades_a_fallback(self):
        for ev in load_events(DYNAMIC):
            self.agent.perceive(ev)
        self.agent.run_to_completion()
        c = None
        for ev in load_events(ICU_RESTORED):
            c = self.agent.perceive(ev) or c
        self.assertIsNotNone(c)
        self.assertTrue(any("gives back" in x for x in c.changes))
        self.agent.run_to_completion()
        holders = {p for p, r in self.agent.env.snapshot().assignments if r == "ICU2"}
        self.assertEqual(len(holders), 1)
        self.assertTrue(self.agent.reasoner.holds(f"CriticalRisk({holders.pop()})"))


class TestDeterioration(unittest.TestCase):
    def test_models_rerun_and_requirements_change(self):
        agent = new_agent()
        agent.run_to_completion()
        first = agent.evidence()["P3"]
        for ev in load_events(DETERIORATION):
            agent.perceive(ev)
        self.assertNotEqual(agent.evidence()["P3"], first)
        self.assertEqual(agent.reasoner.requirements()["P3"]["priority"], 1)
        agent.run_to_completion()
        self.assertTrue(agent.finished)
        self.assertTrue(agent.env.patient("P3").assigned)


class TestRequirementChanges(unittest.TestCase):
    def test_diff(self):
        old = {"P1": {"priority": 2, "needs": [("Bed", "Emergency")], "urgent_evaluation": True}}
        new = {"P1": {"priority": 1, "needs": [("Bed", "ICU")], "urgent_evaluation": True},
               "P2": {"priority": 3, "needs": [], "urgent_evaluation": False}}
        out = requirement_changes(old, new)
        self.assertIn("P1 priority 2 -> 1", out)
        self.assertTrue(any(x.startswith("P1 needs") for x in out))
        self.assertIn("P2 is new (priority 3)", out)
        self.assertEqual(requirement_changes(new, new), [])


if __name__ == "__main__":
    unittest.main()