# Dataset analysis (computed from data/raw)

Hourly records: 77,584 (2018-01-01 .. 2026-11-07 UTC). Daily record: 17,113 days at Guerneville (1980-01-01 .. 2026-11-07).

## Wave travel time (cross-correlation of discharge on high-flow hours)

- Healdsburg (11464000) -> Guerneville (11467000): best lag 10 h, r = 0.9552, implied celerity 0.90 m/s (assuming 32.5 km of river; distances are project assumptions, not in the data package).
- Hopland (11462500) -> Guerneville (11467000): best lag 18 h, r = 0.8253, implied celerity 1.36 m/s (assuming 88.0 km of river; distances are project assumptions, not in the data package).
- Hopland (11462500) -> Healdsburg (11464000): best lag 7 h, r = 0.8642, implied celerity 2.20 m/s (assuming 55.5 km of river; distances are project assumptions, not in the data package).

## Flood episodes (observed Guerneville stage >= 29 ft, hourly, 2018-2026)

10 episodes, 506 hours in total. Hours by month: 1: 169, 2: 207, 3: 77, 11: 53.

- 2019-02-15: crest 36.93 ft, 51 h above 29 ft
- 2019-02-28: crest 47.38 ft, 81 h above 29 ft
- 2023-01-10: crest 34.02 ft, 134 h above 29 ft
- 2023-03-11: crest 30.30 ft, 19 h above 29 ft
- 2023-03-15: crest 32.21 ft, 31 h above 29 ft
- 2024-02-06: crest 31.03 ft, 25 h above 29 ft
- 2024-02-21: crest 30.13 ft, 23 h above 29 ft
- 2024-11-23: crest 37.26 ft, 53 h above 29 ft
- 2025-02-05: crest 38.74 ft, 54 h above 29 ft
- 2026-01-07: crest 32.78 ft, 35 h above 29 ft

## Laguna de Santa Rosa negative discharge

214 negative readings. Guerneville stage at those times: median 17.3 ft; 39% when Guerneville stage >= 20 ft. Laguna is therefore not used as a model input (flow can reverse; hydraulic backwater is a plausible cause, not tested here).

## Station distributions

| station   |   stage_p99 |   stage_max |   Q_p99_cfs |   Q_max_cfs |
|:----------|------------:|------------:|------------:|------------:|
| gue       |        26.4 |        47.6 |     22600   |       72000 |
| hea       |        11.9 |        26.8 |     14400   |       67300 |
| hop       |        12.3 |        23   |      4920   |       22200 |
| cal       |        11.7 |        21.6 |      1740   |        7740 |
| lag       |        63.5 |        75.2 |       949.9 |        4670 |
| dry       |         9.6 |        15.8 |      2760   |        8430 |
