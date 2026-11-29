"""cli_commands.py - Block 5 commands for the interactive CLI (cli.py)."""
from __future__ import annotations

import weakref
from typing import List

from search import cli_commands as search_cli

from .api import Plan, make_plan
from .executor import Executor

HELP = """Planning (Block 5)
  plan [astar|ucs]   allocation (Block 4) + ordered action plan
  explain            preconditions and effects of every step of the last plan
  execute [n]        execute the next n steps (default: all) on the environment
  valid              is the rest of the last plan still applicable?
  progress           facts achieved by the executed steps
"""

COMMANDS = {"plan", "explain", "execute", "valid", "progress"}


class _Session:
    def __init__(self):
        self.plan: Plan = None
        self.executor: Executor = None
        self.next = 0
        self.version = -1


_sessions: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def handle(env, reasoner, cmd: str, args: List[str]) -> bool:
    if cmd not in COMMANDS:
        return False
    s = _sessions.setdefault(env, _Session())
    if s.executor is None:
        s.executor = Executor(env)

    if cmd == "plan":
        method = (args[0] if args else "astar").lower()
        if method not in ("astar", "ucs"):
            raise ValueError("usage: plan [astar|ucs]")
        cfg = search_cli._sessions.setdefault(env, search_cli._Session()).config()  # 'hard on' etc.
        s.plan = make_plan(env, reasoner, method=method, progress=s.executor.valid_progress(), cfg=cfg)
        s.next, s.version = 0, env.version
        print(s.plan)

    elif cmd == "explain":
        if s.plan is None:
            raise ValueError("run 'plan' first")
        print(s.plan.explain())

    elif cmd == "execute":
        if s.plan is None:
            raise ValueError("nothing to execute: run 'plan' first")
        if s.version != env.version:
            raise ValueError("the environment changed since the last 'plan' "
                             "(the plan may be obsolete): run 'plan' again")
        if not s.plan.feasible:
            raise ValueError("the last plan is not feasible")
        n = int(args[0]) if args else len(s.plan.steps) - s.next
        for a in s.plan.steps[s.next:s.next + n]:
            s.executor.execute_step(a)
            s.next += 1
            s.version = env.version
            print(f"  done: {a}")
        if s.next >= len(s.plan.steps):
            print("  plan completed")

    elif cmd == "valid":
        if s.plan is None:
            raise ValueError("run 'plan' first")
        ok, why = s.executor.still_valid(s.plan, s.next)
        print(f"  {'VALID' if ok else 'OBSOLETE'}: {why}")

    elif cmd == "progress":
        facts = sorted(map(str, s.executor.valid_progress()))
        print("  " + ("\n  ".join(facts) if facts else "nothing executed yet"))
    return True