"""
cli_commands.py - Block 4 commands for the interactive CLI (cli.py).

Kept separate so cli.py only needs to forward unknown commands here,
the same way reasoning/cli_commands.py does for Block 2.
"""
from __future__ import annotations

import weakref
from dataclasses import replace
from typing import List

from .allocation import AllocationConfig
from .api import Allocation, allocate

HELP = """Search (Block 4)
  allocate [astar|ucs|greedy]   best allocation for the current requirements (default A*)
  compare                       UCS vs A* vs Greedy on the current problem: cost, states, time
  apply                         apply the last allocation (releases, then assignments)
  hard on|off                   hard constraints (every need served, no fallback) or penalties
  penalty <name> <value>        change a cost: unmet1 unmet2 unmet3 fallback resource
  searchcfg                     current search settings
"""

COMMANDS = {"allocate", "compare", "apply", "hard", "penalty", "searchcfg"}

PENALTIES = {"unmet1", "unmet2", "unmet3", "fallback", "resource"}


class _Session:
    """What the CLI remembers between Block 4 commands."""

    def __init__(self):
        self.cfg = AllocationConfig()
        self.hard = False
        self.last: Allocation | None = None
        self.last_version = -1          # env.version when `last` was computed

    def config(self) -> AllocationConfig:
        return replace(self.cfg, allow_skip=False, fallbacks={}) if self.hard else self.cfg


_sessions: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def handle(env, reasoner, cmd: str, args: List[str]) -> bool:
    """Execute a Block 4 command. Returns False if `cmd` is not one of ours."""
    if cmd not in COMMANDS:
        return False
    s = _sessions.setdefault(env, _Session())

    if cmd == "allocate":
        method = (args[0] if args else "astar").lower()
        if method not in ("astar", "ucs", "greedy"):
            raise ValueError("usage: allocate [astar|ucs|greedy]")
        s.last = allocate(env, reasoner, method, s.config())
        s.last_version = env.version
        print(s.last)
        if s.last.feasible and (s.last.releases or s.last.assignments):
            print("  'apply' to carry it out")

    elif cmd == "compare":
        results = [allocate(env, reasoner, m, s.config()) for m in ("ucs", "astar", "greedy")]
        print(f"  {'method':<7}{'cost':>8}{'expanded':>10}{'time':>11}")
        for r in results:
            cost = f"{r.cost:g}" if r.feasible else "none"
            print(f"  {r.method:<7}{cost:>8}{r.expanded:>10}{r.time_ms:>8.2f} ms")

    elif cmd == "apply":
        if s.last is None:
            raise ValueError("nothing to apply: run 'allocate' first")
        if s.last_version != env.version:
            raise ValueError("the environment changed since the last 'allocate' "
                             "(the allocation may be obsolete): run 'allocate' again")
        if not s.last.feasible:
            raise ValueError("the last allocation is not feasible")
        for pid, rid in s.last.releases:
            env.release(pid, rid)
            print(f"  released {rid} from {pid}")
        for pid, rid in s.last.assignments:
            env.assign(pid, rid)
            print(f"  assigned {rid} to {pid}")
        if not (s.last.releases or s.last.assignments):
            print("  nothing to change")
        s.last = None                   # applied: cannot be applied twice

    elif cmd == "hard":
        if args not in (["on"], ["off"]):
            raise ValueError("usage: hard on|off")
        s.hard = args[0] == "on"
        print("  hard constraints: every need must be served by its exact resource"
              if s.hard else "  soft constraints: penalties for unmet needs and fallbacks")

    elif cmd == "penalty":
        if len(args) != 2 or args[0] not in PENALTIES:
            raise ValueError("usage: penalty <" + "|".join(sorted(PENALTIES)) + "> <value>")
        name, value = args[0], float(args[1])
        if value < 0:
            raise ValueError("a cost cannot be negative (UCS and A* would no longer be optimal)")
        if name.startswith("unmet"):
            s.cfg.unmet_penalty = {**s.cfg.unmet_penalty, int(name[-1]): value}
        elif name == "fallback":
            s.cfg.fallback_penalty = value
        else:
            s.cfg.resource_cost = value
        print(f"  {name} = {value:g}")

    elif cmd == "searchcfg":
        c = s.config()
        fallbacks = ", ".join(f"{':'.join(a)} -> {':'.join(b)}" for a, b in c.fallbacks.items())
        print(f"  mode       {'hard' if s.hard else 'soft'}")
        print(f"  unmet      " + "  ".join(f"priority {p}: {v:g}" for p, v in sorted(c.unmet_penalty.items()))
              + ("   (not allowed in hard mode)" if s.hard else ""))
        print(f"  fallback   +{c.fallback_penalty:g}   {fallbacks or 'none'}")
        print(f"  resource   {c.resource_cost:g} each")
        print(f"  release resources no longer needed: {'yes' if c.release_unneeded else 'no'}")
    return True
