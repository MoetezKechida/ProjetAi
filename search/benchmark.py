"""UCS vs A* vs Greedy best-first on generated scenarios of growing size.

Run from the repository root:  python -m search.benchmark

Prints the tables and saves them in search/reports/:
    benchmark.json   raw numbers (every scenario, every method)
    benchmark.md     the tables used in the report
    benchmark.png    chart (only if matplotlib is installed)

The scenarios bypass Blocks 1-2: requirements are generated in the same format
as Reasoner.requirements(), and the world is a Block 1 State built directly.
"""
import json
import os
import random
import statistics
import time

from environment import State

from .algorithms import UCS, Astar, Greedy
from .allocation import AllocationConfig, AllocationProblem, Kind

REPORTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")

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

METHODS = {"UCS": UCS, "A*": Astar, "Greedy": Greedy}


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


def critical_served(problem, goal):
    """Share of priority-1 needs served by their exact resource (allocation quality)."""
    crit = [d for (_, prio, _), d in zip(problem.needs, goal.path()) if prio == 1]
    return sum(d.kind is Kind.ASSIGN for d in crit) / len(crit) if crit else 1.0


# ----------------------------------------------------------------------------
def compare(sizes=(4, 6, 8, 10, 12, 16, 20, 30), seeds=range(5), budget_s=20):
    """Every method on every (size, seed). UCS gives the optimal cost."""
    rows = []
    for n in sizes:
        for seed in seeds:
            data = generate(n, seed)
            optimal = None
            for name, cls in METHODS.items():
                problem = AllocationProblem(*data)
                res = run(cls(problem), budget_s)
                if res is None:
                    rows.append({"patients": n, "seed": seed, "method": name, "timeout": True})
                    continue
                goal, expanded, ms = res
                if name == "UCS":
                    optimal = goal.cost
                rows.append({"patients": n, "needs": len(problem.needs), "seed": seed,
                             "method": name, "timeout": False, "cost": goal.cost,
                             "optimal": optimal, "expanded": expanded, "ms": round(ms, 3),
                             "critical_served": round(critical_served(problem, goal), 3)})
    return rows


def summarise(rows):
    """Mean over the seeds, per (patients, method)."""
    out = []
    for n in sorted({r["patients"] for r in rows}):
        for name in METHODS:
            done = [r for r in rows if r["patients"] == n and r["method"] == name and not r["timeout"]]
            if not done:
                continue
            out.append({
                "patients": n, "needs": round(statistics.mean(r["needs"] for r in done), 1),
                "method": name, "runs": len(done),
                "expanded": round(statistics.mean(r["expanded"] for r in done)),
                "ms": round(statistics.mean(r["ms"] for r in done), 2),
                "cost": round(statistics.mean(r["cost"] for r in done), 1),
                "optimal_runs": sum(r["cost"] == r["optimal"] for r in done),
                "extra_cost_pct": round(statistics.mean(
                    100 * (r["cost"] - r["optimal"]) / r["optimal"] for r in done), 1),
                "critical_served_pct": round(100 * statistics.mean(r["critical_served"] for r in done)),
            })
    return out


def ablation(n=8, budget_s=20):
    """Which optimisation buys what, on one scenario (UCS)."""
    rows = []
    for graph in (False, True):
        for symmetry in (False, True):
            problem = AllocationProblem(*generate(n), AllocationConfig(symmetry=symmetry))
            res = run(UCS(problem, graph=graph), budget_s)
            row = {"graph_search": graph, "symmetry": symmetry, "timeout": res is None}
            if res:
                goal, expanded, ms = res
                row.update(expanded=expanded, ms=round(ms, 2), cost=goal.cost)
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------
def markdown(summary, abl, n_abl, seeds):
    lines = [f"# Block 4 benchmark",
             "",
             f"Generated scenarios (`search/benchmark.py`), mean over {len(seeds)} seeds per size. "
             "Hospital of 12 resources: 2 ICU beds, 1 cardiologist, 2 general doctors, 2 ECGs, "
             "3 emergency beds, 2 examination rooms. UCS gives the optimal cost.",
             "",
             "## UCS vs A* vs Greedy best-first",
             "",
             "| patients | needs | method | states expanded | time (ms) | cost | optimal | extra cost | critical needs served |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['patients']} | {r['needs']:g} | {r['method']} | {r['expanded']:,} | "
                     f"{r['ms']:.2f} | {r['cost']:g} | {r['optimal_runs']}/{r['runs']} | "
                     f"{r['extra_cost_pct']:+.1f}% | {r['critical_served_pct']}% |")
    lines += ["", f"## Ablation ({n_abl} patients, UCS)", "",
              "| graph search | symmetry | states expanded | time (ms) | cost |",
              "|---|---|---:|---:|---:|"]
    for r in abl:
        if r["timeout"]:
            lines.append(f"| {r['graph_search']} | {r['symmetry']} | timeout | | |")
        else:
            lines.append(f"| {r['graph_search']} | {r['symmetry']} | {r['expanded']:,} | "
                         f"{r['ms']:.2f} | {r['cost']:g} |")
    return "\n".join(lines) + "\n"


def chart(summary, path):
    """Three small multiples sharing the x axis (patients): states, time, extra cost."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    colors = {"UCS": "#2a78d6", "A*": "#eb6834", "Greedy": "#1baf7a"}   # categorical slots 1-3
    markers = {"UCS": "o", "A*": "s", "Greedy": "^"}                   # secondary encoding
    ink, muted, grid, axis, surface = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    panels = [("expanded", "States expanded (log scale)", True),
              ("ms", "Time in ms (log scale)", True),
              ("extra_cost_pct", "Cost above the optimum (%)", False)]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=surface)
    for ax, (key, label, log) in zip(axes, panels):
        ax.set_facecolor(surface)
        ends = {}
        for name in METHODS:
            pts = [(r["patients"], r[key]) for r in summary if r["method"] == name]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=colors[name], linewidth=2, marker=markers[name],
                    markersize=7, markeredgecolor=surface, markeredgewidth=1.5, label=name)
            ends[name] = (xs[-1], ys[-1])
        # direct labels at the line ends; UCS and A* end close together, so split them
        if key == "extra_cost_pct":
            x, y = ends["A*"]
            ax.annotate("UCS = A* (optimal)", (x, y), xytext=(-4, 8), textcoords="offset points",
                        ha="right", fontsize=9, color=ink)
            labels = {"Greedy": 0}
        else:
            above = "UCS" if ends["UCS"][1] >= ends["A*"][1] else "A*"
            labels = {"UCS": 7 if above == "UCS" else -7, "A*": 7 if above == "A*" else -7,
                      "Greedy": 0}
        for name, dy in labels.items():
            ax.annotate(name, ends[name], xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=9, color=ink)
        if log:
            ax.set_yscale("log")
        ax.set_title(label, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("patients", fontsize=9, color=muted)
        ax.grid(True, axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        ax.tick_params(colors=muted, labelsize=8)
        ax.margins(x=0.12)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=ink, loc="upper left")
    fig.suptitle("Block 4 - UCS vs A* vs Greedy best-first (mean over 5 generated scenarios per size)",
                 x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    return True


def main(seeds=range(5), n_ablation=8):
    rows = compare(seeds=seeds)
    summary = summarise(rows)
    abl = ablation(n_ablation)
    md = markdown(summary, abl, n_ablation, seeds)
    print(md)

    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": rows, "summary": summary, "ablation": abl}, f, indent=1)
    with open(os.path.join(REPORTS, "benchmark.md"), "w", encoding="utf-8") as f:
        f.write(md)
    drawn = chart(summary, os.path.join(REPORTS, "benchmark.png"))
    print(f"saved in {REPORTS}" + ("" if drawn else "  (no chart: matplotlib not installed)"))


if __name__ == "__main__":
    main()
