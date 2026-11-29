from abc import ABC, abstractmethod
from typing import Any, List


class Problem(ABC):
    """Generic search problem: knows nothing about hospitals.
    A state and an action can be anything the subclass decides."""

    @abstractmethod
    def initial_state(self) -> Any:
        pass

    @abstractmethod
    def actions(self, state: Any) -> List[Any]:
        pass

    @abstractmethod
    def result(self, state: Any, action: Any) -> Any:
        pass

    @abstractmethod
    def step_cost(self, state: Any, action: Any) -> float:
        pass

    @abstractmethod
    def is_goal(self, state: Any) -> bool:
        pass

    def h(self, state: Any) -> float:
        return 0

    def key(self, state: Any) -> Any:
        """What the future depends on. Two states with the same key are
        interchangeable, so graph search expands only the cheaper one.
        Must be hashable. Default: the state itself."""
        return state
