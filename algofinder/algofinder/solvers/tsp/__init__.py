"""TSP solver package: importing this module registers all solvers."""

from algofinder.solvers.tsp import (  # noqa: F401
    city_specialist,
    distance_ranked,
    euclidean_local_search,
    general_two_opt,
    held_karp,
    incremental_exact,
    learned_candidate,
    strong_ils,
)

__all__ = [
    "city_specialist",
    "distance_ranked",
    "euclidean_local_search",
    "general_two_opt",
    "held_karp",
    "incremental_exact",
    "learned_candidate",
    "strong_ils",
]
