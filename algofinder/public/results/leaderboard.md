# Leaderboard

## bin-packing:large-items

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bp-exact-dfs | 4 | 0.00 | 0.00 | 4 | 4 | yes | 0.001 | 4 | 0 | 0 | 0 | 0 | 0 |
| bp-ffd | 8 | 0.00 | 0.00 | 8 | 8 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| bp-large-items-exact | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |
| bp-large-items-greedy | 8 | 0.00 | 0.00 | 8 | 8 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| bp-learned-order | 8 | 3.71 | 3.71 | 8 | 4 | no | 0.045 | 0 | 0 | 0 | 0 | 0 | 0 |

## bin-packing:vector

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bp-exact-dfs | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |
| bp-ffd | 8 | 0.00 | 0.00 | 8 | 8 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| bp-learned-order | 8 | 7.32 | 7.32 | 8 | 3 | no | 0.148 | 0 | 0 | 0 | 0 | 0 | 0 |

## disjunctive:flow-shop

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fssp-iterated-greedy | 0 | - | - | 0 | 0 | no | - | 0 | 0 | 0 | 8 | 0 | 0 |
| fssp-neh | 8 | - | - | 0 | 0 | no | 0.003 | 0 | 0 | 0 | 0 | 0 | 0 |

## disjunctive:job-shop

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jssp-dispatch | 13 | - | - | 0 | 0 | no | 0.024 | 0 | 0 | 0 | 0 | 0 | 0 |
| jssp-iterated-greedy | 0 | - | - | 0 | 0 | no | - | 0 | 0 | 0 | 13 | 0 | 0 |
| jssp-tabu | 2 | - | - | 0 | 0 | no | 24.318 | 0 | 0 | 0 | 11 | 0 | 0 |

## disjunctive:parallel-dag

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdag-list-scheduling | 6 | - | - | 0 | 0 | no | 0.169 | 0 | 0 | 0 | 0 | 0 | 0 |

## knapsack:0-1

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knapsack-bnb-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.192 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-dp-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-greedy-density | 8 | 0.44 | - | 0 | 4 | no | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |

## knapsack:multidimensional

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knapsack-bnb-exact | 5 | 0.00 | - | 0 | 5 | yes | 4.693 | 0 | 0 | 0 | 3 | 0 | 0 |
| knapsack-greedy-density | 8 | 2.78 | - | 0 | 0 | no | 0.002 | 0 | 0 | 0 | 0 | 0 | 0 |

## knapsack:subset-sum

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knapsack-bnb-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.112 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-dp-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-greedy-density | 8 | 0.30 | - | 0 | 1 | no | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |

## parallel-scheduling:forest

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ps-exact | 1 | 0.00 | 0.00 | 1 | 1 | yes | 11.951 | 7 | 0 | 0 | 0 | 0 | 0 |
| ps-hu | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-cp-list | 8 | 16.19 | 16.19 | 8 | 1 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-list-scheduling | 8 | 16.19 | 16.19 | 8 | 1 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-learned-priority | 8 | 23.82 | 23.82 | 8 | 1 | no | 0.075 | 0 | 0 | 0 | 0 | 0 | 0 |

## parallel-scheduling:general

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ps-exact | 3 | 0.00 | 0.00 | 3 | 3 | yes | 8.370 | 5 | 0 | 0 | 0 | 0 | 0 |
| ps-cp-list | 8 | 12.78 | 12.78 | 3 | 0 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-list-scheduling | 8 | 18.89 | 18.89 | 3 | 0 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-learned-priority | 8 | 22.22 | 22.22 | 3 | 0 | no | 0.126 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:gcd

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 2 | - | - | 0 | 0 | no | 0.117 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 2 | - | - | 0 | 0 | no | 0.065 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 2 | - | - | 0 | 0 | no | 0.030 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 2 | - | - | 0 | 0 | no | 0.963 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:multiply

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 6 | - | - | 0 | 0 | no | 0.074 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 6 | - | - | 0 | 0 | no | 0.022 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 6 | - | - | 0 | 0 | no | 0.015 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 6 | - | - | 0 | 0 | no | 0.146 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:multipoint-eval

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 2 | - | - | 0 | 0 | no | 0.076 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 2 | - | - | 0 | 0 | no | 0.050 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 2 | - | - | 0 | 0 | no | 0.007 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 2 | - | - | 0 | 0 | no | 0.079 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:ntt

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 1 | - | - | 0 | 0 | no | 0.155 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 1 | - | - | 0 | 0 | no | 0.011 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 1 | - | - | 0 | 0 | no | 0.065 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 1 | - | - | 0 | 0 | no | 0.187 | 0 | 0 | 0 | 0 | 0 | 0 |

## scheduling:flow-shop-2

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| johnson-flow-shop | 12 | 0.00 | 0.00 | 12 | 12 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| learned-flow-shop | 12 | 0.00 | 0.00 | 12 | 12 | no | 0.011 | 0 | 0 | 0 | 0 | 0 | 0 |

## scheduling:job-shop

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jobshop-bnb-exact | 12 | 0.00 | 0.00 | 12 | 12 | yes | 0.061 | 0 | 0 | 0 | 0 | 0 | 0 |
| jobshop-greedy | 12 | 27.92 | 27.92 | 12 | 1 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |

## shortest-path:dag

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dag-topological-relaxation | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| dijkstra | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| learned-sp-pruning | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.075 | 0 | 0 | 0 | 0 | 0 | 0 |

## shortest-path:general

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dijkstra | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |

## sparse-reorder:fill-reducing

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse-amd | 16 | - | - | 0 | 0 | no | 0.043 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-cholmod-cascade | 16 | - | - | 0 | 0 | no | 0.042 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-natural | 16 | - | - | 0 | 0 | no | 0.016 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-nd | 16 | - | - | 0 | 0 | no | 0.032 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-portfolio | 16 | - | - | 0 | 0 | no | 0.077 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-rcm | 16 | - | - | 0 | 0 | no | 0.017 | 0 | 0 | 0 | 0 | 0 | 0 |

## tsp:clustered

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chained-2opt-euclidean | 4 | - | - | 0 | 0 | no | 0.096 | 0 | 0 | 0 | 0 | 0 | 0 |
| city-river-specialist | 0 | - | - | 0 | 0 | no | - | 4 | 0 | 0 | 0 | 0 | 0 |
| distance-ranked-2opt | 4 | - | - | 0 | 0 | no | 0.071 | 0 | 0 | 0 | 0 | 0 | 0 |
| general-2opt | 4 | - | - | 0 | 0 | no | 0.175 | 0 | 0 | 0 | 0 | 0 | 0 |
| held-karp | 1 | - | - | 0 | 0 | yes | 5.773 | 3 | 0 | 0 | 0 | 0 | 0 |
| incremental-exact | 0 | - | - | 0 | 0 | no | - | 3 | 0 | 0 | 1 | 0 | 0 |
| learned-candidate-2opt | 4 | - | - | 0 | 0 | no | 0.213 | 0 | 0 | 0 | 0 | 0 | 0 |
| strong-ils-euclidean | 4 | - | - | 0 | 0 | no | 0.866 | 0 | 0 | 0 | 0 | 0 | 0 |

## tsp:euclidean

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| strong-ils-euclidean | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.629 | 0 | 0 | 0 | 0 | 0 | 0 |
| chained-2opt-euclidean | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.079 | 0 | 0 | 0 | 0 | 0 | 0 |
| distance-ranked-2opt | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.058 | 0 | 0 | 0 | 0 | 0 | 0 |
| learned-candidate-2opt | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.192 | 0 | 0 | 0 | 0 | 0 | 0 |
| held-karp | 7 | -0.00 | 0.00 | 6 | 6 | yes | 0.834 | 13 | 0 | 0 | 0 | 0 | 0 |
| incremental-exact | 8 | 0.00 | 0.00 | 6 | 6 | yes | 0.027 | 9 | 0 | 0 | 3 | 0 | 0 |
| general-2opt | 20 | 0.01 | 0.01 | 6 | 5 | no | 0.203 | 0 | 0 | 0 | 0 | 0 | 0 |
| city-river-specialist | 0 | - | - | 0 | 0 | no | - | 20 | 0 | 0 | 0 | 0 | 0 |
| concorde | 0 | - | - | 0 | 0 | no | - | 0 | 20 | 0 | 0 | 0 | 0 |
| gaeax | 0 | - | - | 0 | 0 | no | - | 0 | 20 | 0 | 0 | 0 | 0 |
| lkh | 0 | - | - | 0 | 0 | no | - | 0 | 20 | 0 | 0 | 0 | 0 |

## tsp:general

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| held-karp | 5 | -0.00 | 0.00 | 5 | 5 | yes | 1.178 | 3 | 0 | 0 | 0 | 0 | 0 |
| incremental-exact | 8 | -0.00 | 0.00 | 8 | 8 | yes | 0.048 | 0 | 0 | 0 | 0 | 0 | 0 |
| general-2opt | 8 | 4.82 | 4.82 | 8 | 1 | no | 0.005 | 0 | 0 | 0 | 0 | 0 | 0 |
| lkh | 0 | - | - | 0 | 0 | no | - | 0 | 8 | 0 | 0 | 0 | 0 |

## unit-commitment:classic

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uc-exact-dp | 8 | -0.00 | 0.00 | 8 | 8 | yes | 0.159 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-learned-commitment | 8 | 7.54 | 7.54 | 8 | 1 | no | 0.078 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-priority-list | 8 | 7.58 | 7.58 | 8 | 2 | no | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |

## unit-commitment:storage

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uc-storage-dp | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.054 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-storage-learned | 8 | 0.85 | 0.85 | 8 | 0 | no | 0.075 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-storage-threshold | 8 | 5.67 | 5.67 | 8 | 0 | no | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |

## vrp:cvrp

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vrp-savings-ls | 16 | - | 31.29 | 16 | 0 | no | 0.008 | 0 | 0 | 0 | 0 | 0 | 0 |
| vrp-ils | 0 | - | - | 0 | 0 | no | - | 0 | 0 | 0 | 16 | 0 | 0 |

## vrp:vrptw

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vrp-savings-ls | 8 | - | 56.09 | 8 | 0 | no | 0.007 | 0 | 0 | 0 | 0 | 0 | 0 |
| vrp-ils | 0 | - | - | 0 | 0 | no | - | 0 | 0 | 0 | 8 | 0 | 0 |

## Summary

- problems with runs: 26
- solver cells: 861
- ok: 659
- ok runs scored against a certified bound: 320
- skipped: 71
- unsupported: 68
- error: 0
- invalid: 0
- timeout: 63
- memory_limit: 0

