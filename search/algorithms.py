from dataclasses import dataclass
from typing import Any, List, Optional

from .problem import Problem


@dataclass
class Node:
    state: Any
    parent: "Optional[Node]"
    action: Any
    depth: int
    cost: float
    f: float = 0     # priority, computed once when the node is created

    def path(self) -> List[Any]:
        """Actions from the start to this node (walks the parents)."""
        actions, node = [], self
        while node.parent is not None:
            actions.append(node.action)
            node = node.parent
        return actions[::-1]


@dataclass
class UCS:
    problem: Problem
    graph: bool = True   # True: never expand two states with the same key
    expanded: int = 0

    def priority(self, node: Node):
        return node.cost

    def solve(self) -> Optional[Node]:
        p = self.problem
        self.expanded = 0
        closed = set()
        start = Node(p.initial_state(), None, None, 0, 0)
        start.f = self.priority(start)
        frontier = [start]
        while frontier:
            node: Node = min(frontier, key=lambda n: n.f)
            frontier.remove(node)

            if self.graph:
                k = p.key(node.state)
                if k in closed:          # an equivalent state was already expanded, cheaper
                    continue
                closed.add(k)

            if p.is_goal(node.state):
                return node
            self.expanded += 1

            for action in p.actions(node.state):
                child = p.result(node.state, action)
                if self.graph and p.key(child) in closed:
                    continue
                g = node.cost + p.step_cost(node.state, action)
                n = Node(child, node, action, node.depth + 1, g)
                n.f = self.priority(n)
                frontier.append(n)
        return None


class Astar(UCS):
    def priority(self, node: Node):
        return node.cost + self.problem.h(node.state)


class Greedy(UCS):
    """Greedy best-first: follows h only and ignores the cost already paid.
    Fast, but NOT optimal - kept as a baseline to show why A* needs g + h."""
    def priority(self, node: Node):
        return self.problem.h(node.state)
