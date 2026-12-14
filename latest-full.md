## WHADRO benchmark (full)

`8c7203002a51` | Python 3.12.16 | 2026-12-14T18:13:11+00:00 | 323.9 s

### Plan quality (objective F under the true forecast; higher is better)

| Method | mean F | utility | weather compat | travel min | stops | feasible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| preference_greedy | 1.163 | 1.851 | 0.686 | 81.8 | 3.6 | 100% |
| hotel_distance_sort | 1.310 | 1.611 | 0.737 | 35.0 | 4.0 | 100% |
| nearest_neighbor | 1.186 | 1.462 | 0.688 | 32.1 | 4.0 | 100% |
| weather_unaware_alns | 2.895 | 3.651 | 0.756 | 90.7 | 7.7 | 100% |
| deterministic_weather_alns | 3.368 | 4.103 | 0.911 | 88.1 | 7.2 | 100% |
| whadro_alns | 3.368 | 4.102 | 0.912 | 88.1 | 7.2 | 100% |
| whadro_no_break | 2.571 | 3.055 | 0.910 | 58.0 | 5.2 | 100% |

WHADRO matches or beats the best baseline on 87% of 54 instances.

### Optimality gap (7 POIs, 10 instances)

Mean gap 0.00%, max 0.00%, optimal on 100%; heuristic better than exact (must be 0): 0.

### Replay: static vs adaptive (40 simulated days, 25 POIs)

| Policy | utility | skipped stops | late min | replans | stability Δ | composite (late=1) | composite (late=4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| static | 3.373 | 0.50 | 5.2 | 0.00 | n/a | 2.573 | 2.311 |
| adaptive | 3.335 | 0.17 | 0.2 | 1.52 | 0.49 | 2.622 | 2.611 |
| adaptive_no_stability | 3.355 | 0.15 | 0.2 | 1.57 | 0.68 | 2.636 | 2.625 |

Adaptive vs static at lateness weight 1: 14 wins, 15 losses, 11 ties.

Adaptive vs static at lateness weight 4: 18 wins, 11 losses, 11 ties.

Composite = utility - beta*travel/Tref - weight*late_hours. The result depends on how heavily lateness is priced, so read the separate columns too.
