"""Block 4 - Search and intelligent resource allocation.

    from search import allocate, AllocationConfig
    result = allocate(env, reasoner, method="astar")

See search/README.md.
"""
from .allocation import AllocationConfig, AllocationProblem, Decision, Kind
from .api import Allocation, allocate, catalogue_of, search

__all__ = ["allocate", "search", "catalogue_of", "Allocation",
           "AllocationConfig", "AllocationProblem", "Decision", "Kind"]
