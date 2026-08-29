# Portfolio report

- instances with ok runs: 222 (ok runs: 659)
- splits present in runs: test
- virtual-best instances: 222

## Virtual best vs solvers

| Solver | Instances | Wins | Mean regret % | Median regret % | Max regret % |
|---|---|---|---|---|---|
| bp-exact-dfs | 12 | 12 | 0.0 | 0.0 | 0.0 |
| bp-ffd | 16 | 16 | 0.0 | 0.0 | 0.0 |
| bp-large-items-exact | 8 | 8 | 0.0 | 0.0 | 0.0 |
| bp-large-items-greedy | 8 | 8 | 0.0 | 0.0 | 0.0 |
| dag-topological-relaxation | 8 | 8 | 0.0 | 0.0 | 0.0 |
| dijkstra | 16 | 16 | 0.0 | 0.0 | 0.0 |
| fssp-neh | 8 | 8 | 0.0 | 0.0 | 0.0 |
| held-karp | 13 | 9 | 0.0 | 0.0 | 0.0 |
| incremental-exact | 16 | 8 | 0.0 | 0.0 | 0.0 |
| jobshop-bnb-exact | 12 | 12 | 0.0 | 0.0 | 0.0 |
| johnson-flow-shop | 12 | 12 | 0.0 | 0.0 | 0.0 |
| jssp-tabu | 2 | 2 | 0.0 | 0.0 | 0.0 |
| knapsack-bnb-exact | 21 | 21 | 0.0 | 0.0 | 0.0 |
| knapsack-dp-exact | 16 | 16 | 0.0 | 0.0 | 0.0 |
| learned-flow-shop | 12 | 12 | 0.0 | 0.0 | 0.0 |
| learned-sp-pruning | 8 | 8 | 0.0 | 0.0 | 0.0 |
| pdag-list-scheduling | 6 | 6 | 0.0 | 0.0 | 0.0 |
| ps-exact | 4 | 4 | 0.0 | 0.0 | 0.0 |
| ps-hu | 8 | 8 | 0.0 | 0.0 | 0.0 |
| sparse-portfolio | 16 | 16 | 0.0 | 0.0 | 0.0 |
| strong-ils-euclidean | 24 | 23 | 0.0 | 0.0 | 0.0 |
| uc-exact-dp | 8 | 8 | 0.0 | 0.0 | 0.0 |
| uc-storage-dp | 8 | 8 | 0.0 | 0.0 | 0.0 |
| vrp-savings-ls | 24 | 24 | 0.0 | 0.0 | 0.0 |
| learned-candidate-2opt | 24 | 10 | 0.3743 | 0.0 | 1.7775 |
| chained-2opt-euclidean | 24 | 11 | 0.3929 | 0.0 | 2.0694 |
| distance-ranked-2opt | 24 | 10 | 0.5072 | 0.0 | 3.049 |
| jssp-dispatch | 13 | 11 | 0.5288 | 0.0 | 3.75 |
| sparse-amd | 16 | 12 | 0.5738 | 0.0 | 4.5292 |
| sparse-cholmod-cascade | 16 | 12 | 0.5738 | 0.0 | 4.5292 |
| knapsack-greedy-density | 24 | 8 | 0.8097 | 0.2922 | 7.5032 |
| uc-storage-learned | 8 | 0 | 0.8491 | 0.729 | 1.3961 |
| general-2opt | 32 | 3 | 3.1704 | 1.955 | 11.9884 |
| bp-learned-order | 16 | 7 | 5.5161 | 6.5126 | 18.1818 |
| uc-storage-threshold | 8 | 0 | 5.6729 | 5.421 | 9.21 |
| poly-autotune | 11 | 9 | 6.374 | 0.0 | 62.8472 |
| uc-learned-commitment | 8 | 1 | 7.5412 | 6.1149 | 19.5402 |
| uc-priority-list | 8 | 2 | 7.5793 | 6.2881 | 19.5402 |
| ps-cp-list | 16 | 6 | 10.4911 | 12.1429 | 25.0 |
| ps-list-scheduling | 16 | 1 | 15.3438 | 16.6667 | 25.0 |
| ps-learned-priority | 16 | 2 | 20.0268 | 17.1569 | 50.0 |
| jobshop-greedy | 12 | 1 | 27.9199 | 29.5139 | 64.1026 |
| sparse-rcm | 16 | 2 | 116.274 | 92.2163 | 299.1486 |
| sparse-nd | 16 | 2 | 154.9269 | 52.9703 | 861.7968 |
| poly-fixed-reference | 11 | 1 | 311.3788 | 53.8355 | 2807.0219 |
| poly-fixed-fast | 11 | 0 | 604.575 | 238.1554 | 1964.9929 |
| poly-threshold-ladder | 11 | 1 | 689.0328 | 703.4577 | 2113.1325 |
| sparse-natural | 16 | 0 | 1161.3945 | 648.8566 | 5661.4865 |

## Feature cost

| Feature set | Records | Mean timing s | Median timing s | Mean peak RSS B |
|---|---|---|---|---|
| etsp-geometry@1 | 36 | 0.004984 | 0.002478 | 64262144 |
| etsp-geometry@2 | 36 | 0.007556 | 0.004296 | 65991566 |
| params@1 | 370 | 2.5e-05 | 2.3e-05 | 62713723 |

## Per-split gap vs virtual best

- test: 659 ok runs, mean gap 63.9657%
