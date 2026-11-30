import json
import os
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st

from agent import EmergencyAgent
from interface import dump_scenario, load_events, load_scenario

ROOT = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = {
    "Project example (P1, P2, P3)": os.path.join(ROOT, "scenario_example.json"),
}
EVENT_FILES = {
    "P4 arrives critical, ICU1 fails, P2 deteriorates": os.path.join(ROOT, "scenario_dynamic_events.json"),
    "A new ICU bed (ICU2) is added": os.path.join(ROOT, "agent", "scenarios", "icu_restored.json"),
    "P3 deteriorates (3 measurements)": os.path.join(ROOT, "agent", "scenarios", "deterioration.json"),
}
KINDS = {"Doctor": ["Cardiology", "General"], "Nurse": ["General"], "Bed": ["ICU", "Emergency"],
         "Room": ["Examination"], "Equipment": ["ECG"]}
SYMPTOMS = ["chest pain", "shortness of breath", "fainting", "moderate fever", "abdominal pain",
            "headache", "confusion", "cough"]
VITALS = [("heart_rate", "Heart rate (bpm)"), ("systolic", "Systolic BP (mmHg)"),
          ("diastolic", "Diastolic BP (mmHg)"), ("spo2", "SpO2 (%)"),
          ("temperature", "Temperature (°C)"), ("resp_rate", "Respiratory rate (/min)")]
ICONS = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}

st.set_page_config(page_title="Emergency AI Agent", page_icon="🏥", layout="wide")


def start(source, use_learning, method):
    agent = EmergencyAgent(use_learning=use_learning, method=method)
    load_scenario(agent.env, source)
    agent.deliberate("initial situation")
    st.session_state.agent = agent
    st.session_state.flash = ("info", "Scenario loaded: the agent built its first decision.")


def flash(kind, text):
    st.session_state.flash = (kind, text)


def perceive(events, label):
    agent = st.session_state.agent
    try:
        cycle = agent.perceive(events)
    except (ValueError, KeyError) as e:
        flash("error", f"{label}: {e}")
        return
    if cycle is None:
        flash("success", f"{label} → the current plan is still valid, no replanning needed.")
    else:
        flash("warning", f"{label} → the agent replanned (cycle {cycle.number}). Reason: {cycle.trigger}")


def vitals_inputs(prefix):
    values = {}
    cols = st.columns(2)
    for i, (key, label) in enumerate(VITALS):
        v = cols[i % 2].number_input(label, value=None, step=1.0, key=f"{prefix}_{key}")
        if v is not None:
            values[key] = v
    return values


def sidebar():
    agent = st.session_state.agent
    env = agent.env
    st.sidebar.title("🏥 Emergency AI Agent")

    with st.sidebar.expander("Setup", expanded=False):
        choice = st.selectbox("Scenario", list(SCENARIOS) + ["Upload a JSON file"])
        uploaded = st.file_uploader("Scenario JSON", type="json") if choice == "Upload a JSON file" else None
        use_learning = st.toggle("Use ML / DL models (Block 3)", value=True)
        method = st.radio("Search and planning algorithm", ["astar", "ucs"], horizontal=True)
        if st.button("Load / reset", type="primary", width="stretch"):
            try:
                source = json.load(uploaded) if uploaded is not None else SCENARIOS.get(choice)
                if source is None:
                    flash("error", "Choose a JSON file first.")
                else:
                    start(source, use_learning, method)
            except (ValueError, KeyError) as e:
                flash("error", f"Invalid scenario: {e}")
            st.rerun()

    with st.sidebar.expander("➕ New patient arrives"):
        with st.form("new_patient", clear_on_submit=True):
            pid = st.text_input("Patient id", value=f"P{len(env.patients) + 1}")
            age = st.number_input("Age", min_value=0, max_value=120, value=50)
            symptoms = st.multiselect("Symptoms", SYMPTOMS)
            other = st.text_input("Other symptoms (comma separated)")
            vitals = vitals_inputs("np")
            bp = st.selectbox("Blood pressure category (optional)", ["", "Low", "Normal", "High"])
            if st.form_submit_button("Add patient", width="stretch"):
                symptoms += [s.strip() for s in other.split(",") if s.strip()]
                if bp:
                    vitals["blood_pressure"] = bp
                patient = {"id": pid.strip(), "age": int(age), "symptoms": symptoms}
                if vitals:
                    patient["vitals"] = vitals
                perceive({"type": "add_patient", "patient": patient}, f"New patient {pid}")
                st.rerun()

    active = [p.id for p in env.patients.values() if p.status != "Discharged"]
    with st.sidebar.expander("🩺 Patient update"):
        if not active:
            st.caption("No active patient.")
        else:
            pid = st.selectbox("Patient", active, key="upd_patient")
            with st.form("vitals", clear_on_submit=True):
                st.caption("New measurement")
                vitals = vitals_inputs("uv")
                if st.form_submit_button("Record measurement", width="stretch"):
                    if vitals:
                        perceive({"type": "update_vitals", "patient": pid, "vitals": vitals},
                                 f"New vitals for {pid}")
                    else:
                        flash("error", "Enter at least one value.")
                    st.rerun()
            symptom = st.text_input("Symptom", key="symptom")
            c1, c2 = st.columns(2)
            if c1.button("Add symptom", width="stretch") and symptom.strip():
                perceive({"type": "add_symptom", "patient": pid, "symptom": symptom}, f"{pid}: + {symptom}")
                st.rerun()
            if c2.button("Remove symptom", width="stretch") and symptom.strip():
                perceive({"type": "remove_symptom", "patient": pid, "symptom": symptom}, f"{pid}: - {symptom}")
                st.rerun()
            if st.button(f"Discharge {pid}", width="stretch"):
                perceive({"type": "discharge", "patient": pid}, f"{pid} discharged")
                st.rerun()

    with st.sidebar.expander("🛏️ Resources"):
        rid = st.selectbox("Resource", list(env.resources), key="res")
        reason = st.text_input("Reason", value="equipment failure")
        c1, c2 = st.columns(2)
        if c1.button("Make unavailable", width="stretch"):
            perceive({"type": "set_available", "resource": rid, "available": False, "reason": reason},
                     f"{rid} unavailable")
            st.rerun()
        if c2.button("Make available", width="stretch"):
            perceive({"type": "set_available", "resource": rid, "available": True, "reason": "restored"},
                     f"{rid} available again")
            st.rerun()
        st.divider()
        with st.form("new_resource", clear_on_submit=True):
            st.caption("Add a resource")
            new_id = st.text_input("Resource id", placeholder="ICU2")
            kind = st.selectbox("Kind", list(KINDS))
            subtype = st.text_input("Type / specialty", placeholder=", ".join(sum(KINDS.values(), [])))
            if st.form_submit_button("Add resource", width="stretch"):
                if new_id.strip():
                    perceive({"type": "add_resource",
                              "resource": {"id": new_id.strip(), "kind": kind, "subtype": subtype.strip()}},
                             f"New resource {new_id}")
                else:
                    flash("error", "Give the resource an id.")
                st.rerun()

    with st.sidebar.expander("⏱️ Time and scripted events"):
        t = st.number_input("Advance clock to", min_value=float(env.clock), value=float(env.clock) + 1)
        if st.button("Advance time", width="stretch"):
            perceive({"type": "advance_time", "time": t}, f"Time t={t:g}")
            st.rerun()
        st.divider()
        name = st.selectbox("Event file", list(EVENT_FILES))
        events = load_events(EVENT_FILES[name])
        st.caption(" → ".join(e["type"] for e in events))
        c1, c2 = st.columns(2)
        if c1.button("Apply one by one", width="stretch"):
            for ev in events:
                perceive(ev, name)
            n = len(st.session_state.agent.cycles)
            flash("warning", f"{name}: {len(events)} events applied, the agent has made {n} decisions so far "
                             "(see History).")
            st.rerun()
        if c2.button("Apply together", width="stretch"):
            perceive(events, name)
            st.rerun()

    st.sidebar.download_button("💾 Save current scenario", json.dumps(dump_scenario(env), indent=2),
                               file_name="scenario_saved.json", mime="application/json",
                               width="stretch")
    st.sidebar.caption("Simulation only: an educational decision-support prototype, not medical advice.")


def patients_table(agent):
    env, ev, reqs = agent.env, agent.evidence(), agent.reasoner.requirements()
    rows = []
    for p in env.patients.values():
        v = p.current
        e = ev.get(p.id, {})
        r = reqs.get(p.id, {})
        rows.append({
            "Patient": p.id, "Age": p.age, "Status": p.status,
            "HR": v.heart_rate if v else None, "BP": f"{v.systolic or '-'}/{v.diastolic or '-'}" if v else "",
            "SpO2": v.spo2 if v else None, "Temp": v.temperature if v else None, "RR": v.resp_rate if v else None,
            "Symptoms": ", ".join(sorted(p.symptoms)),
            "ML risk": f"{ICONS.get(e['ML'][0], '')} {e['ML'][0]} ({e['ML'][1]:.2f})" if "ML" in e else "-",
            "DL risk": f"{ICONS.get(e['DL'][0], '')} {e['DL'][0]} ({e['DL'][1]:.2f})" if "DL" in e else "-",
            "Priority": r.get("priority"),
            "Holds": ", ".join(sorted(p.assigned)),
            "Measurements": len(p.history),
        })
    return pd.DataFrame(rows)


def resources_table(env):
    rows = []
    for r in env.resources.values():
        status = "🟢 free" if r.is_free else (f"🔵 used by {r.assigned_to}" if r.assigned_to else "🔴 unavailable")
        rows.append({"Resource": r.id, "Kind": r.kind, "Type": r.subtype, "Status": status})
    return pd.DataFrame(rows)


def tab_situation(agent):
    env = agent.env
    snap = env.snapshot()
    ok, why = agent.plan_status()
    c = st.columns(5)
    c[0].metric("Clock", f"t = {env.clock:g}")
    c[1].metric("Waiting", len(snap.waiting))
    c[2].metric("Under treatment", len(snap.in_treatment))
    c[3].metric("Free resources", f"{len(snap.free)} / {len(env.resources)}")
    c[4].metric("Decisions", len(agent.cycles))
    if agent.finished:
        st.success("The current plan is completely executed.")
    elif ok:
        st.info(f"Plan status: valid ({why}).")
    else:
        st.error(f"Plan status: obsolete ({why}).")
    st.subheader("Patients")
    st.dataframe(patients_table(agent), hide_index=True, width="stretch")
    st.subheader("Resources")
    st.dataframe(resources_table(env), hide_index=True, width="stretch")


def tab_decision(agent):
    cycle = agent.cycles[-1]
    st.markdown(f"#### Decision {cycle.number} (t = {cycle.time:g})")
    st.markdown(f"**Trigger:** {cycle.trigger}")
    for change in cycle.changes:
        st.markdown(f"- {change}")

    st.markdown("##### 1 · Learned evidence (Block 3 → Knowledge Base)")
    if agent.learning_error:
        st.warning(f"Models not loaded, the agent uses the rules only: {agent.learning_error}")
    rows = [{"Patient": pid,
             "ML_Risk (Random Forest, current vitals)": f"{ICONS.get(e['ML'][0], '')} {e['ML'][0]} ({e['ML'][1]:.2f})" if "ML" in e else "-",
             "DL_Risk (GRU, vital-sign history)": f"{ICONS.get(e['DL'][0], '')} {e['DL'][0]} ({e['DL'][1]:.2f})" if "DL" in e else "-"}
            for pid, e in cycle.evidence.items()]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("##### 2 · Reasoning (Block 2) → requirements")
    rows = [{"Patient": pid, "Priority": r["priority"],
             "Needs": ", ".join(f"{k}:{s}" for k, s in r["needs"]) or "-",
             "Urgent evaluation": "yes" if r["urgent_evaluation"] else ""}
            for pid, r in cycle.requirements.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for fact, tree in cycle.explanations.items():
        with st.expander(f"Why {fact}?"):
            st.code(tree, language=None)

    st.markdown("##### 3 · Search (Block 4) → resource allocation")
    a = cycle.allocation
    st.caption(f"{a.method.upper()}: cost {a.cost:g}, {a.expanded} states expanded, {a.time_ms:.2f} ms")
    fb = {(p, r) for p, _, r in a.fallbacks}
    rows = [{"Decision": "release", "Patient": p, "Need": "", "Resource": r} for p, r in a.releases]
    rows += [{"Decision": "kept", "Patient": p, "Need": ":".join(n), "Resource": r} for p, n, r in a.kept]
    rows += [{"Decision": "fallback" if (p, r) in fb else "assign", "Patient": p, "Need": "", "Resource": r}
             for p, r in a.assignments]
    rows += [{"Decision": "unmet", "Patient": p, "Need": ":".join(n), "Resource": "-"} for p, n in a.unmet]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("##### 4 · Planning (Block 5) → ordered actions")
    plan = agent.plan
    if not plan.feasible:
        st.error("No plan: " + "; ".join(plan.notes))
        return
    st.caption(f"{plan.method.upper()}: {len(plan.steps)} actions, {plan.expanded} states expanded, "
               f"{plan.time_ms:.2f} ms")
    rows = []
    for i, step in enumerate(plan.steps):
        state = "✅ done" if i < agent.next_step else ("▶️ next" if i == agent.next_step else "⏳ pending")
        rows.append({"#": i + 1, "Action": str(step), "State": state,
                     "Preconditions": ", ".join(sorted(map(str, step.pre))),
                     "Effects": ", ".join(sorted(map(str, step.add)))})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("Nothing to do: the goal already holds.")
    for note in plan.notes:
        st.caption(f"note: {note}")

    c1, c2, c3 = st.columns(3)
    if c1.button("▶️ Execute next step", width="stretch", disabled=not agent.remaining):
        before = len(agent.cycles)
        done = agent.step(1)
        if done:
            flash("success", f"Executed {done[0]}")
        if len(agent.cycles) > before:
            flash("warning", f"The step was refused, the agent replanned: {agent.cycles[-1].trigger}")
        st.rerun()
    if c2.button("⏩ Execute whole plan", width="stretch", disabled=not agent.remaining):
        before = len(agent.cycles)
        done = agent.run_to_completion()
        extra = len(agent.cycles) - before
        flash("success", f"{len(done)} actions executed" + (f", {extra} replanning(s) on the way." if extra else "."))
        st.rerun()
    if c3.button("🔄 Deliberate again now", width="stretch"):
        agent.deliberate("manual request")
        flash("info", "New decision computed.")
        st.rerun()


def tab_reasoning(agent):
    r = agent.reasoner
    st.markdown("##### Derived facts about a patient")
    ids = list(agent.env.patients)
    if ids:
        pid = st.selectbox("Patient", ids, key="derived_pid")
        st.code("\n".join(sorted(map(str, r.derived(pid)))) or "(none)", language=None)
    st.markdown("##### Proof tree (forward chaining)")
    fact = st.text_input("Fact", value=f"RequiresICU({ids[0]})" if ids else "")
    if fact:
        try:
            st.code(r.why(fact), language=None)
        except ValueError as e:
            st.error(str(e))
    st.markdown("##### Resolution refutation (formal proof)")
    query = st.text_input("Query", value=f"RequiresUrgentEvaluation({ids[0]})" if ids else "")
    if st.button("Prove") and query:
        try:
            result = r.ask(query)
            (st.success if result else st.error)(f"{query} {'follows' if result else 'does not follow'} "
                                                 "from the Knowledge Base")
            st.code(str(result), language=None)
        except ValueError as e:
            st.error(str(e))
    with st.expander("Rule base"):
        st.code(r.describe_rules(), language=None)


def tab_kb(agent):
    kb = agent.env.kb
    facts = kb.facts()
    c1, c2 = st.columns(2)
    preds = sorted({f.predicate for f in facts})
    pred = c1.selectbox("Predicate", ["(all)"] + preds)
    subject = c2.text_input("Subject (e.g. P1, ICU1)")
    rows = [{"Fact": str(f), "Predicate": f.predicate, "Source": kb.source_of(f)} for f in facts
            if (pred == "(all)" or f.predicate == pred) and (not subject or (f.args and str(f.args[0]) == subject))]
    st.caption(f"{len(rows)} facts. Sources: env = Block 1, ML / DL = Block 3, derived = Block 2.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=500)


def tab_history(agent):
    st.markdown("##### Decisions of the agent")
    for cycle in reversed(agent.cycles):
        with st.expander(f"Decision {cycle.number} · t={cycle.time:g} · {cycle.trigger}"):
            st.code(cycle.to_text(), language=None)
    st.markdown("##### Executed actions")
    st.code("\n".join(agent.actions_log) or "(none yet)", language=None)
    st.markdown("##### Environment events")
    st.code("\n".join(str(e) for e in reversed(agent.env.events)), language=None)


def main():
    if "agent" not in st.session_state:
        with st.spinner("Loading the models and the scenario..."):
            start(SCENARIOS["Project example (P1, P2, P3)"], True, "astar")
    sidebar()
    agent = st.session_state.agent
    st.title("Integrated AI Agent for Emergency Management")
    st.caption("Environment (Block 1) → ML / DL evidence (Block 3) → Reasoning (Block 2) → "
               "Search (Block 4) → Planning (Block 5) → Execution and adaptation (Block 6)")
    message = st.session_state.pop("flash", None)
    if message:
        getattr(st, message[0])(message[1])
    tabs = st.tabs(["🏥 Situation", "🧠 Agent decision", "🔎 Reasoning", "📚 Knowledge Base", "🕓 History"])
    with tabs[0]:
        tab_situation(agent)
    with tabs[1]:
        tab_decision(agent)
    with tabs[2]:
        tab_reasoning(agent)
    with tabs[3]:
        tab_kb(agent)
    with tabs[4]:
        tab_history(agent)


main()