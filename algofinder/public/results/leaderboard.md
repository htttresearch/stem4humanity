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
| bp-learned-order | 8 | 7.32 | 7.32 | 8 | 3 | no | 0.145 | 0 | 0 | 0 | 0 | 0 | 0 |

## disjunctive:flow-shop

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fssp-iterated-greedy | 0 | - | - | 0 | 0 | no | - | 0 | 0 | 0 | 8 | 0 | 0 |
| fssp-neh | 8 | - | - | 0 | 0 | no | 0.002 | 0 | 0 | 0 | 0 | 0 | 0 |

## disjunctive:job-shop

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jssp-dispatch | 13 | - | - | 0 | 0 | no | 0.014 | 0 | 0 | 0 | 0 | 0 | 0 |
| jssp-iterated-greedy | 0 | - | - | 0 | 0 | no | - | 0 | 0 | 0 | 13 | 0 | 0 |
| jssp-tabu | 2 | - | - | 0 | 0 | no | 24.806 | 0 | 0 | 0 | 11 | 0 | 0 |

## disjunctive:parallel-dag

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdag-list-scheduling | 6 | - | - | 0 | 0 | no | 0.093 | 0 | 0 | 0 | 0 | 0 | 0 |

## knapsack:0-1

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knapsack-bnb-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.101 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-dp-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-greedy-density | 8 | 0.44 | - | 0 | 4 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |

## knapsack:multidimensional

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knapsack-bnb-exact | 6 | 0.00 | - | 0 | 6 | yes | 5.028 | 0 | 0 | 0 | 2 | 0 | 0 |
| knapsack-greedy-density | 8 | 2.78 | - | 0 | 0 | no | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |

## knapsack:subset-sum

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knapsack-bnb-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.058 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-dp-exact | 8 | 0.00 | - | 0 | 8 | yes | 0.001 | 0 | 0 | 0 | 0 | 0 | 0 |
| knapsack-greedy-density | 8 | 0.30 | - | 0 | 1 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |

## parallel-scheduling:forest

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ps-exact | 1 | 0.00 | 0.00 | 1 | 1 | yes | 6.478 | 7 | 0 | 0 | 0 | 0 | 0 |
| ps-hu | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-cp-list | 8 | 16.19 | 16.19 | 8 | 1 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-list-scheduling | 8 | 16.19 | 16.19 | 8 | 1 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-learned-priority | 8 | 23.82 | 23.82 | 8 | 1 | no | 0.040 | 0 | 0 | 0 | 0 | 0 | 0 |

## parallel-scheduling:general

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ps-exact | 3 | 0.00 | 0.00 | 3 | 3 | yes | 4.577 | 5 | 0 | 0 | 0 | 0 | 0 |
| ps-cp-list | 8 | 12.78 | 12.78 | 3 | 0 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-list-scheduling | 8 | 18.89 | 18.89 | 3 | 0 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| ps-learned-priority | 8 | 22.22 | 22.22 | 3 | 0 | no | 0.060 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:gcd

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 2 | - | - | 0 | 0 | no | 0.058 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 2 | - | - | 0 | 0 | no | 0.034 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 2 | - | - | 0 | 0 | no | 0.015 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 2 | - | - | 0 | 0 | no | 0.497 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:multiply

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 6 | - | - | 0 | 0 | no | 0.034 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 6 | - | - | 0 | 0 | no | 0.010 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 6 | - | - | 0 | 0 | no | 0.007 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 6 | - | - | 0 | 0 | no | 0.080 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:multipoint-eval

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 2 | - | - | 0 | 0 | no | 0.041 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 2 | - | - | 0 | 0 | no | 0.025 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 2 | - | - | 0 | 0 | no | 0.003 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 2 | - | - | 0 | 0 | no | 0.039 | 0 | 0 | 0 | 0 | 0 | 0 |

## poly-arith:ntt

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poly-autotune | 1 | - | - | 0 | 0 | no | 0.089 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-fast | 1 | - | - | 0 | 0 | no | 0.008 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-fixed-reference | 1 | - | - | 0 | 0 | no | 0.029 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly-threshold-ladder | 1 | - | - | 0 | 0 | no | 0.065 | 0 | 0 | 0 | 0 | 0 | 0 |

## scheduling:flow-shop-2

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| johnson-flow-shop | 12 | 0.00 | 0.00 | 12 | 12 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| learned-flow-shop | 12 | 0.00 | 0.00 | 12 | 12 | no | 0.005 | 0 | 0 | 0 | 0 | 0 | 0 |

## scheduling:job-shop

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jobshop-bnb-exact | 12 | 0.00 | 0.00 | 12 | 12 | yes | 0.035 | 0 | 0 | 0 | 0 | 0 | 0 |
| jobshop-greedy | 12 | 27.92 | 27.92 | 12 | 1 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |

## shortest-path:dag

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dag-topological-relaxation | 8 | 0.00 | 0.00 | 7 | 8 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| dijkstra | 8 | 0.00 | 0.00 | 7 | 8 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| learned-sp-pruning | 8 | 0.00 | 0.00 | 7 | 8 | yes | 0.043 | 0 | 0 | 0 | 0 | 0 | 0 |

## shortest-path:general

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dijkstra | 8 | 0.00 | 0.00 | 6 | 8 | yes | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |

## sparse-reorder:fill-reducing

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse-amd | 16 | - | - | 0 | 0 | no | 0.023 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-cholmod-cascade | 16 | - | - | 0 | 0 | no | 0.023 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-natural | 16 | - | - | 0 | 0 | no | 0.011 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-nd | 16 | - | - | 0 | 0 | no | 0.018 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-portfolio | 16 | - | - | 0 | 0 | no | 0.045 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparse-rcm | 16 | - | - | 0 | 0 | no | 0.010 | 0 | 0 | 0 | 0 | 0 | 0 |

## tsp:clustered

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chained-2opt-euclidean | 4 | - | - | 0 | 0 | no | 0.049 | 0 | 0 | 0 | 0 | 0 | 0 |
| city-river-specialist | 0 | - | - | 0 | 0 | no | - | 4 | 0 | 0 | 0 | 0 | 0 |
| distance-ranked-2opt | 4 | - | - | 0 | 0 | no | 0.034 | 0 | 0 | 0 | 0 | 0 | 0 |
| general-2opt | 4 | - | - | 0 | 0 | no | 0.113 | 0 | 0 | 0 | 0 | 0 | 0 |
| held-karp | 1 | - | - | 0 | 0 | yes | 2.979 | 3 | 0 | 0 | 0 | 0 | 0 |
| incremental-exact | 1 | - | - | 0 | 0 | yes | 26.909 | 3 | 0 | 0 | 0 | 0 | 0 |
| learned-candidate-2opt | 4 | - | - | 0 | 0 | no | 0.078 | 0 | 0 | 0 | 0 | 0 | 0 |
| strong-ils-euclidean | 4 | - | - | 0 | 0 | no | 0.452 | 0 | 0 | 0 | 0 | 0 | 0 |

## tsp:euclidean

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| strong-ils-euclidean | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.328 | 0 | 0 | 0 | 0 | 0 | 0 |
| chained-2opt-euclidean | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.042 | 0 | 0 | 0 | 0 | 0 | 0 |
| distance-ranked-2opt | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.032 | 0 | 0 | 0 | 0 | 0 | 0 |
| learned-candidate-2opt | 20 | -0.00 | 0.00 | 6 | 6 | no | 0.096 | 0 | 0 | 0 | 0 | 0 | 0 |
| held-karp | 7 | -0.00 | 0.00 | 6 | 6 | yes | 0.431 | 13 | 0 | 0 | 0 | 0 | 0 |
| incremental-exact | 8 | 0.00 | 0.00 | 6 | 6 | yes | 0.017 | 9 | 0 | 0 | 3 | 0 | 0 |
| general-2opt | 20 | 0.01 | 0.01 | 6 | 5 | no | 0.105 | 0 | 0 | 0 | 0 | 0 | 0 |
| city-river-specialist | 0 | - | - | 0 | 0 | no | - | 20 | 0 | 0 | 0 | 0 | 0 |
| concorde | 0 | - | - | 0 | 0 | no | - | 0 | 20 | 0 | 0 | 0 | 0 |
| gaeax | 0 | - | - | 0 | 0 | no | - | 0 | 20 | 0 | 0 | 0 | 0 |
| lkh | 0 | - | - | 0 | 0 | no | - | 0 | 20 | 0 | 0 | 0 | 0 |

## tsp:general

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| held-karp | 5 | -0.00 | 0.00 | 5 | 5 | yes | 0.651 | 3 | 0 | 0 | 0 | 0 | 0 |
| incremental-exact | 8 | -0.00 | 0.00 | 8 | 8 | yes | 0.027 | 0 | 0 | 0 | 0 | 0 | 0 |
| general-2opt | 8 | 4.82 | 4.82 | 8 | 1 | no | 0.003 | 0 | 0 | 0 | 0 | 0 | 0 |
| lkh | 0 | - | - | 0 | 0 | no | - | 0 | 8 | 0 | 0 | 0 | 0 |

## unit-commitment:classic

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uc-exact-dp | 8 | -0.00 | 0.00 | 8 | 8 | yes | 0.091 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-learned-commitment | 8 | 7.54 | 7.54 | 8 | 1 | no | 0.043 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-priority-list | 8 | 7.58 | 7.58 | 8 | 2 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |

## unit-commitment:storage

| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on | Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uc-storage-dp | 8 | 0.00 | 0.00 | 8 | 8 | yes | 0.033 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-storage-learned | 8 | 0.85 | 0.85 | 8 | 0 | no | 0.041 | 0 | 0 | 0 | 0 | 0 | 0 |
| uc-storage-threshold | 8 | 5.67 | 5.67 | 8 | 0 | no | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |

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
- ok: 661
- ok runs scored against a certified bound: 315
- skipped: 71
- unsupported: 68
- error: 0
- invalid: 0
- timeout: 61
- memory_limit: 0

