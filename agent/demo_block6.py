import os
import warnings

warnings.filterwarnings("ignore")

from interface import load_events

from agent import EmergencyAgent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIO = os.path.join(ROOT, "scenario_example.json")
DYNAMIC = os.path.join(ROOT, "scenario_dynamic_events.json")
ICU_RESTORED = os.path.join(ROOT, "agent", "scenarios", "icu_restored.json")
DETERIORATION = os.path.join(ROOT, "agent", "scenarios", "deterioration.json")


def title(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def describe_event(ev):
    detail = ", ".join(f"{k}={v}" for k, v in ev.items() if k != "type")
    return f"{ev['type']}({detail})"


def react(agent, ev):
    print(f"\n>>> EVENT {describe_event(ev)}")
    cycle = agent.perceive(ev)
    if cycle is None:
        ok, why = agent.plan_status()
        print(f"    plan kept: {why}")
    else:
        print(cycle.to_text(brief=True))
    return cycle


def main():
    title("SCENARIO 1 - COMPLETE: from patient information to an executed plan")
    agent = EmergencyAgent.from_scenario(SCENARIO)
    if agent.learning_error:
        print(f"(models not loaded, rules only: {agent.learning_error})")
    print(agent.env.describe())
    cycle = agent.deliberate("initial situation")
    print(cycle.to_text())
    print("\nExecution:")
    for a in agent.step(None):
        print(f"  done: {a}")
    print(f"\nPlan finished: {agent.finished}")
    print(agent.env.describe())

    title("SCENARIO 2 - WHY LEARNING MATTERS: same patients, rules only")
    rules_only = EmergencyAgent.from_scenario(SCENARIO, use_learning=False)
    c2 = rules_only.deliberate("initial situation, models switched off")
    p1_with, p1_without = cycle.requirements["P1"], c2.requirements["P1"]
    fmt = lambda r: f"priority {r['priority']}, needs " + ", ".join(f"{k}:{s}" for k, s in r["needs"])
    print(f"P1 with ML/DL    : {fmt(p1_with)}")
    print(f"P1 rules only    : {fmt(p1_without)}")
    print("The vitals alone only give HighRisk(P1) (rule R1). The GRU sees the 5-hour")
    print("deterioration and adds DL_Risk(P1,Critical,p>=0.8), so rule R7 derives CriticalRisk(P1)")
    print("and the agent reserves the ICU bed instead of an emergency bed.")

    title("SCENARIO 3 - DYNAMIC: the world changes while the plan is being executed")
    agent = EmergencyAgent.from_scenario(SCENARIO)
    print(agent.deliberate("initial situation").to_text(brief=True))
    print("\nExecuting the first 4 steps:")
    for a in agent.step(4):
        print(f"  done: {a}")
    for ev in load_events(DYNAMIC):
        react(agent, ev)
    print("\nFull trace of the last decision:")
    print(agent.cycles[-1].to_text())
    print("\nExecuting the new plan:")
    for a in agent.run_to_completion():
        print(f"  done: {a}")
    print(agent.env.describe())

    title("SCENARIO 4 - NEW RESOURCE: an ICU bed becomes available")
    for ev in load_events(ICU_RESTORED):
        react(agent, ev)
    for a in agent.run_to_completion():
        print(f"  done: {a}")
    print(agent.env.describe())

    title("SCENARIO 5 - DETERIORATION: the models re-run after every new measurement")
    agent = EmergencyAgent.from_scenario(SCENARIO)
    agent.deliberate("initial situation")
    agent.run_to_completion()
    print("Initial plan executed. P3:", agent.cycles[-1].requirements["P3"])
    for ev in load_events(DETERIORATION):
        react(agent, ev)
        if ev["type"] == "update_vitals":
            ml, dl = agent.evidence()["P3"]["ML"], agent.evidence()["P3"]["DL"]
            print(f"    P3 evidence now: ML_Risk={ml[0]} ({ml[1]:g})  DL_Risk={dl[0]} ({dl[1]:g})")
    for a in agent.run_to_completion():
        print(f"  done: {a}")
    print(agent.env.describe())
    print(f"\nThe agent deliberated {len(agent.cycles)} times in this scenario.")


if __name__ == "__main__":
    main()