# Knot Souls: 20-Seed Verification Results

Exact output of `python3 Souls_Topology.py --trials 20 --seed 1` (with smoothed repulsive tube-overlap resolution and hub-farthest start progression enabled):

| seed | halls | 1-way | b1 | Wr | spine | unlocked | spokes | bound | all | overlap% |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 2 | 8 | -0.65 | 110 | 50 | 42 | 48 | 42 | 0 |
| 2 | 0 | 3 | 7 | +1.58 | 87 | 62 | 34 | 36 | 34 | 0 |
| 3 | 1 | 2 | 7 | -0.81 | 79 | 59 | 33 | 34 | 25 | 0 |
| 4 | 0 | 4 | 8 | -1.61 | 109 | 80 | 48 | 49 | 44 | 0 |
| 5 | 2 | 1 | 7 | +1.79 | 86 | 40 | 41 | 48 | 40 | 0 |
| 6 | 3 | 1 | 8 | +0.89 | 82 | 48 | 38 | 39 | 38 | 0 |
| 7 | 1 | 2 | 7 | +0.17 | 80 | 72 | 33 | 35 | 33 | 0 |
| 8 | 0 | 3 | 7 | +1.39 | 72 | 72 | 31 | 34 | 31 | 0 |
| 9 | 2 | 3 | 9 | +1.86 | 108 | 67 | 53 | 54 | 44 | 0 |
| 10 | 1 | 3 | 8 | -2.18 | 131 | 108 | 54 | 55 | 54 | 0 |
| 11 | 2 | 2 | 8 | +0.99 | 90 | 51 | 31 | 32 | 27 | 0 |
| 12 | 2 | 2 | 8 | +2.92 | 144 | 81 | 63 | 63 | 51 | 0 |
| 13 | 1 | 4 | 9 | +1.35 | 135 | 58 | 48 | 54 | 45 | 0 |
| 14 | 2 | 2 | 8 | -2.55 | 127 | 102 | 55 | 56 | 40 | 0 |
| 15 | 0 | 3 | 7 | -5.21 | 119 | 119 | 37 | 40 | 37 | 0 |
| 16 | 1 | 3 | 8 | +4.25 | 101 | 94 | 45 | 47 | 45 | 0 |
| 17 | 1 | 3 | 8 | -0.92 | 66 | 35 | 24 | 26 | 20 | 0 |
| 18 | 2 | 2 | 8 | +2.34 | 113 | 76 | 50 | 55 | 37 | 0 |
| 19 | 1 | 2 | 7 | +0.62 | 129 | 79 | 55 | 61 | 43 | 0 |
| 20 | 3 | 2 | 9 | +1.83 | 122 | 89 | 48 | 50 | 38 | 0 |

## Summary over 20 seeds (all invariants asserted on every level)
- **1-cells $m$:** mean `6.8`; $b_1 \in [7, 9]$; levels with no standard hall: `4`
- **Writhe:** $\mathrm{Wr} \in [-5.21, +4.25]$; levels with $|\mathrm{Wr} - \mathrm{round}(\mathrm{Wr})| < 0.05$: `1`
- **Holonomy error:** max `1.0e-08 rad`; seam mismatch: median `1.24` (raw) $\to$ max `1.9e-03` (closed)
- **Mean max distance to hub:** spine `105`, standard halls `86`, + one-way doors `72`, spokes only `43`, everything `38` (**63% reduction**)
- **Spokes-only distance / bound:** mean `95%`, max `99.9%`
- **Tube overlap:** raw mean `45.6%` $\to$ resolved mean `0.0%`, range `[0%, 0%]`
