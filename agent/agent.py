from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple, Union

from environment import Environment
from interface import apply_event, load_events, load_scenario
from planning import Executor, PlanInvalid, make_plan, verify_against_block1
from reasoning import Reasoner
from search import AllocationConfig, catalogue_of, search

METHODS = ("astar", "ucs")
NEW_RESOURCE_EVENTS = ("resource_added", "resource_restored")


@dataclass
class Cycle:
    number: int
    trigger: str
    time: float
    version: int
    events: List[str]
    evidence: Dict[str, Dict[str, Tuple[str, float]]]
    inferences: List[str]
    requirements: Dict[str, dict]
    explanations: Dict[str, str]
    allocation: object
    plan: object
    changes: List[str] = field(default_factory=list)

    def to_text(self, brief: bool = False) -> str:
        bar = "-" * 78
        out = [bar, f"CYCLE {self.number}  (t={self.time:g}, environment v{self.version})",
               f"Trigger: {self.trigger}", bar]
        if self.events and not brief:
            out.append("Perceived events:")
            out += [f"  {e}" for e in self.events]
        if self.changes:
            out.append("What changed for the agent:")
            out += [f"  {c}" for c in self.changes]
        out.append("Learned evidence (Block 3 -> KB):")
        if self.evidence:
            for pid, ev in self.evidence.items():
                out.append("  " + "   ".join(f"{src}_Risk({pid},{lvl},{p:g})" for src, (lvl, p) in ev.items()))
        else:
            out.append("  none (models not loaded)")
        if self.inferences and not brief:
            out.append("Reasoning (Block 2), changes in derived facts:")
            out += [f"  {line}" for line in self.inferences]
        out.append("Requirements (Block 2 -> Block 4):")
        for pid, req in self.requirements.items():
            needs = ", ".join(f"{k}:{s}" for k, s in req["needs"]) or "-"
            urgent = "  [urgent evaluation]" if req["urgent_evaluation"] else ""
            out.append(f"  {pid}  priority {req['priority']}  needs {needs}{urgent}")
        for fact, tree in ({} if brief else self.explanations).items():
            out.append(f"Why {fact}?")
            out += [f"  {line}" for line in tree.splitlines()]
        out.append("Search (Block 4):")
        out += [f"  {line}" for line in str(self.allocation).splitlines()]
        out.append("Planning (Block 5):")
        out += [f"  {line}" for line in str(self.plan).splitlines()]
        return "\n".join(out)

    def to_dict(self) -> dict:
        a, p = self.allocation, self.plan
        return {
            "number": self.number, "trigger": self.trigger, "time": self.time,
            "version": self.version, "events": self.events, "changes": self.changes,
            "evidence": {pid: {src: {"level": lvl, "probability": prob} for src, (lvl, prob) in ev.items()}
                         for pid, ev in self.evidence.items()},
            "inferences": self.inferences,
            "requirements": {pid: {"priority": r["priority"], "needs": [list(n) for n in r["needs"]],
                                   "urgent_evaluation": r["urgent_evaluation"]}
                             for pid, r in self.requirements.items()},
            "explanations": self.explanations,
            "allocation": {"feasible": a.feasible, "method": a.method, "cost": a.cost,
                           "expanded": a.expanded, "time_ms": round(a.time_ms, 3),
                           "assignments": [list(x) for x in a.assignments],
                           "fallbacks": [[pt, list(n), r] for pt, n, r in a.fallbacks],
                           "unmet": [[pt, list(n)] for pt, n in a.unmet],
                           "kept": [[pt, list(n), r] for pt, n, r in a.kept],
                           "releases": [list(x) for x in a.releases]},
            "plan": {"feasible": p.feasible, "method": p.method, "cost": p.cost,
                     "expanded": p.expanded, "time_ms": round(p.time_ms, 3),
                     "steps": [str(s) for s in p.steps], "notes": p.notes},
        }


class EmergencyAgent:
    def __init__(self, env: Optional[Environment] = None, use_learning: bool = True,
                 method: str = "astar", cfg: Optional[AllocationConfig] = None) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.env = env if env is not None else Environment()
        self.method = method
        self.cfg = cfg
        self.reasoner = Reasoner(self.env)
        self.predictor = None
        self.learning_error = ""
        if use_learning:
            try:
                from learning import RiskPredictor
                self.predictor = RiskPredictor.load()
                self.predictor.attach(self.env)
            except Exception as e:
                self.learning_error = f"{type(e).__name__}: {e}"
        self.executor = Executor(self.env)
        self.plan = None
        self.allocation = None
        self.next_step = 0
        self.plan_requirements: Dict[str, dict] = {}
        self.cycles: List[Cycle] = []
        self.actions_log: List[str] = []
        self._seen_events = len(self.env.events)
        self._seen_inferences = len(self.reasoner.history)
        self._pending: List[str] = []

    @classmethod
    def from_scenario(cls, source, **kwargs) -> "EmergencyAgent":
        agent = cls(**kwargs)
        load_scenario(agent.env, source)
        return agent

    def _collect_events(self) -> List[str]:
        new = [str(e) for e in self.env.events[self._seen_events:]]
        self._seen_events = len(self.env.events)
        self._pending += new
        return new

    def perceive(self, events: Union[dict, list, str], replan: bool = True) -> Optional[Cycle]:
        batch = [events] if isinstance(events, dict) else load_events(events)
        before = len(self.env.events)
        for ev in batch:
            apply_event(self.env, ev)
        kinds = {e.kind for e in self.env.events[before:]}
        self._collect_events()
        if not replan:
            return None
        reasons = self.check(kinds)
        if reasons:
            return self.deliberate("; ".join(reasons))
        return None

    def plan_status(self) -> Tuple[bool, str]:
        if self.plan is None:
            return False, "no plan yet"
        if not self.plan.feasible:
            return False, "the current plan is not feasible"
        state = self.executor.state()
        for i, a in enumerate(self.plan.steps[self.next_step:], start=self.next_step + 1):
            if not a.pre <= state:
                return False, f"step {i} {a} is no longer executable (missing {', '.join(a.missing(state))})"
            state = a.apply(state)
        lost = self.plan.goal - state
        if lost:
            return False, f"the plan no longer reaches its goal (lost {', '.join(sorted(map(str, lost)))})"
        return True, "the remaining steps are executable and reach the goal"

    def check(self, event_kinds=()) -> List[str]:
        if self.plan is None:
            return ["no plan yet"]
        reasons = []
        changes = requirement_changes(self.plan_requirements, self.reasoner.requirements())
        if changes:
            reasons.append("requirements changed (" + "; ".join(changes) + ")")
        ok, why = self.plan_status()
        if not ok:
            reasons.append(why)
        a = self.allocation
        if a is not None and (a.unmet or a.fallbacks) and set(event_kinds) & set(NEW_RESOURCE_EVENTS):
            reasons.append("a resource became available while some needs were unmet or covered by a fallback")
        return reasons

    def evidence(self) -> Dict[str, Dict[str, Tuple[str, float]]]:
        out: Dict[str, Dict[str, Tuple[str, float]]] = {}
        for pred, src in (("ML_Risk", "ML"), ("DL_Risk", "DL")):
            for f in self.env.kb.facts(pred):
                pid, level, prob = f.args
                out.setdefault(pid, {})[src] = (level, prob)
        return dict(sorted(out.items()))

    def _explanations(self, requirements) -> Dict[str, str]:
        out = {}
        for pid, req in requirements.items():
            if req["priority"] == 1:
                for fact in (f"RequiresICU({pid})", f"CriticalRisk({pid})"):
                    if self.reasoner.holds(fact):
                        out[fact] = self.reasoner.why(fact)
                        break
        return out

    def deliberate(self, trigger: str = "manual") -> Cycle:
        self._collect_events()
        self.reasoner.run(f"deliberation: {trigger}")
        inferences = []
        for res in self.reasoner.history[self._seen_inferences:]:
            inferences += [f"+ {f}" for f in res.added] + [f"- {f}" for f in res.removed]
        self._seen_inferences = len(self.reasoner.history)

        requirements = self.reasoner.requirements()
        changes = requirement_changes(self.plan_requirements, requirements) if self.plan else []
        allocation, upgrades = self._allocate(requirements)
        changes += upgrades
        plan = make_plan(self.env, self.reasoner, allocation, method=self.method,
                         progress=self.executor.valid_progress(), cfg=self.cfg)
        if plan.feasible:
            verify_against_block1(plan, self.env.snapshot())

        self.allocation, self.plan, self.next_step = allocation, plan, 0
        self.plan_requirements = requirements
        cycle = Cycle(len(self.cycles) + 1, trigger, self.env.clock, self.env.version,
                      self._pending, self.evidence(), inferences, requirements,
                      self._explanations(requirements), allocation, plan, changes)
        self._pending = []
        self.cycles.append(cycle)
        return cycle

    def _allocate(self, requirements):
        cfg = self.cfg or AllocationConfig()
        snapshot, catalogue = self.env.snapshot(), catalogue_of(self.env)
        base = search(requirements, snapshot, catalogue, self.method, cfg)
        upgrades = fallback_upgrades(requirements, snapshot, catalogue, cfg)
        if not upgrades:
            return base, []
        world = snapshot
        for pid, rid, _ in upgrades:
            world = world.release(pid, rid)
        alt = search(requirements, world, catalogue, self.method, cfg)
        if not alt.feasible or score(alt, cfg) >= score(base, cfg):
            return base, []
        given_back = [(pid, rid) for pid, rid, _ in upgrades]
        regained = {(p, r) for p, r in alt.assignments if (p, r) in given_back}
        allocation = replace(
            alt,
            assignments=[x for x in alt.assignments if x not in regained],
            fallbacks=[f for f in alt.fallbacks if (f[0], f[2]) not in regained],
            kept=alt.kept + [f for f in alt.fallbacks if (f[0], f[2]) in regained],
            releases=[x for x in given_back if x not in regained] + list(alt.releases),
        )
        notes = [f"{pid} gives back {rid} (fallback): a {':'.join(need)} is free again"
                 for pid, rid, need in upgrades if (pid, rid) not in regained]
        notes.append(f"re-optimised allocation: score {score(base, cfg):g} -> {score(alt, cfg):g}")
        return allocation, notes

    @property
    def remaining(self) -> list:
        return self.plan.steps[self.next_step:] if self.plan is not None else []

    def step(self, n: Optional[int] = 1) -> List[str]:
        done = []
        count = len(self.remaining) if n is None else n
        for _ in range(count):
            if not self.remaining:
                break
            reasons = self.check()
            if reasons:
                self.deliberate("; ".join(reasons))
                break
            action = self.plan.steps[self.next_step]
            try:
                self.executor.execute_step(action)
            except PlanInvalid as e:
                self.deliberate(f"execution refused: {e}")
                break
            self.next_step += 1
            self.actions_log.append(str(action))
            done.append(str(action))
            self._seen_events = len(self.env.events)
            self._seen_inferences = len(self.reasoner.history)
        return done

    def run_to_completion(self, max_cycles: int = 10) -> List[str]:
        done = []
        for _ in range(max_cycles):
            if self.plan is None or self.check():
                self.deliberate("; ".join(self.check()) or "start")
            if not self.plan.feasible:
                break
            done += self.step(None)
            if not self.remaining and not self.check():
                break
        return done

    @property
    def finished(self) -> bool:
        return self.plan is not None and not self.remaining and not self.check()


def score(allocation, cfg: AllocationConfig) -> float:
    total = 0.0
    for prio, q in allocation.quality.items():
        total += (q["met"] * cfg.resource_cost
                  + q["fallback"] * (cfg.resource_cost + cfg.fallback_penalty)
                  + q["unmet"] * cfg.unmet_penalty.get(prio, max(cfg.unmet_penalty.values())))
    return total


def fallback_upgrades(requirements, snapshot, catalogue, cfg) -> List[Tuple[str, str, tuple]]:
    free = Counter(catalogue[r] for r in snapshot.free)
    held: Dict[str, set] = {}
    for pid, rid in snapshot.assignments:
        held.setdefault(pid, set()).add(rid)
    out = []
    for pid, req in requirements.items():
        mine = set(held.get(pid, ()))
        for need in req["needs"]:
            exact = sorted(r for r in mine if catalogue[r] == need)
            if exact:
                mine.discard(exact[0])
                continue
            fb = cfg.fallbacks.get(need)
            sub = sorted(r for r in mine if fb and catalogue[r] == fb)
            if not sub:
                continue
            mine.discard(sub[0])
            if free[need] > 0:
                free[need] -= 1
                out.append((pid, sub[0], need))
    return out


def requirement_changes(old: Dict[str, dict], new: Dict[str, dict]) -> List[str]:
    out = []
    for pid in sorted(set(old) | set(new)):
        a, b = old.get(pid), new.get(pid)
        if a is None:
            out.append(f"{pid} is new (priority {b['priority']})")
        elif b is None:
            out.append(f"{pid} no longer needs anything")
        else:
            if a["priority"] != b["priority"]:
                out.append(f"{pid} priority {a['priority']} -> {b['priority']}")
            if a["needs"] != b["needs"]:
                fmt = lambda ns: ", ".join(f"{k}:{s}" for k, s in ns) or "-"
                out.append(f"{pid} needs [{fmt(a['needs'])}] -> [{fmt(b['needs'])}]")
            if a["urgent_evaluation"] != b["urgent_evaluation"]:
                out.append(f"{pid} urgent evaluation {a['urgent_evaluation']} -> {b['urgent_evaluation']}")
    return out