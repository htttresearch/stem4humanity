# Copy 5, Track D — searches under a real matched wall-clock budget

Registered as amendment A2 in `docs/prereg-copy5-fresh-data-exploration.md`;
run 2026-08-30 from commit `2801a8c` (both arms deadline-driven; default genome
≡ baseline at 0.20 s: −0.003 %, CI −0.033..+0.031). Each arm had its own
fresh pair and opened `test_iid` (42) once. Evidence:
`copy5-hir-matched-trackD-*.json`.

| arm | candidates | dev gaps < 0 | median dev gap | champion dev gap | holdout `test_iid` | 95 % CI | W / T / L | wall ratio |
|---|---|---|---|---|---|---|---|---|
| D-evolution (seed 6 834, pair 50 260 831) | 64 | 22 / 64 | +0.057 % | −0.272 % | **+0.093 %** | −0.130 .. +0.307 | 22 / 10 / 10 | 0.99 |
| D-model `qwen3.5:9b` (seed 6 833, pair 50 260 830) | 48 | 12 / 48 | +0.177 % | −0.052 % | **−0.036 %** | −0.108 .. +0.023 | 2 / 35 / 5 | 1.00 |

Compare Tracks B / B2 / C (unmatched): 56/64, 46/62, 37/46 development gaps
negative. Once the budget is real, most candidates are *worse* than the
baseline and the best are within noise. That is the honest fitness landscape
of this lane at 50–100 cities and 0.20 s.

**D-evolution champion** = default genome with `top_k` 4 (baseline 8): a
cheaper 2-opt scan buys more restarts in the same time. Characterisation, 3
timing repeats, matched 0.20 s, one process, arms interleaved per instance:

| split | n | vs `distance-ranked-2opt` | vs `strong-ils-euclidean` | (`strong-ils` vs baseline) |
|---|---|---|---|---|
| test_iid | 42 | +0.065 % (−0.180..+0.293) | −0.120 % (−0.387..+0.153) | +0.182 % (−0.002..+0.368) |
| test_family_ood | 36 | −0.022 % (−0.155..+0.104) | −0.134 % (−0.382..+0.108) | +0.108 % (−0.114..+0.344) |
| test_parameter_ood | 36 | +0.111 % (−0.132..+0.366) | −0.210 % (−0.569..+0.160) | +0.312 % (−0.049..+0.641) |

**D-model champion** = default genome with `stagnation_limit` changed, which is
inert under a deadline; 35 of 42 holdout costs are exact ties with the
baseline. Screen yield: 218 drawn → 80 admitted (37 %); 112 behavioural
duplicates (51 %), 23 no-op edits, 3 type errors. Compared with Track C
(48 % rejected), the model recycles the same few edits once the easy
"more restarts" moves stop paying.

## Verdict
No win, confirmed or partial, that survives a reader: both holdout intervals
contain zero, D-model's is centred on it. **The decisive number is the last
column**: at a matched 0.20 s the repo's strong ILS beats `distance-ranked-2opt`
by only +0.18 % (IID). The TSP HIR lane at this size and budget has essentially
no headroom — the same "denominator unusable" verdict the record gives the
synthetic city — so a null search result here is the expected outcome, not a
failure of the search. The distribution with verified headroom is the
fleet-cost CVRP family (`vrp-headroom-by-construction.md`: +2.2 % / +4.7 %
for a known operator); that is where a search can be won or lost.
