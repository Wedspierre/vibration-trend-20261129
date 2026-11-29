# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20, winner-take-all).

## What it does

`main.py` (Python 3, standard library only) reads a vibration series
(`{"timestamps": [...], "values": [...]}`) from
`$MAKEFUN_INPUT_DIR/*.in` and writes one JSON line per case to
`$MAKEFUN_OUTPUT_DIR/<stem>.out`:

```json
{"label": "sustained_rise", "onset_time": 42.09}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`. `onset_time` is `null` for
`no_change` and `insufficient_data`.

## Method

1. **Floor readings** (a low cluster at ~3% of the level, separated by a
   ≥2x gap) are inactive values, not a regime — they are excluded from
   the analysis but still count toward rules A/B.
2. **Glitches** (single readings >6x away from both the lower and upper
   level of a wide window) are excluded from trend fitting.
3. **Recurring operating levels**: when the series alternates between
   two levels all through, the upper cluster is the running level.
4. **Spike first**: a sustained elevation that then recovers by at
   least half the log-distance is a `spike_recovery`, judged on its own
   shape. A run ends when two consecutive readings drop >0.30 log
   below the run's peak, or at a genuine data gap; recovery is judged
   on all readings after the run.
5. **Split**: the split with the largest upward level shift, with the
   brief's confirmation rules (≥6 readings spanning 10 days before,
   ≥7 readings spanning 14 days after). The transition is refined by
   where the rolling 70th percentile crosses the midpoint between the
   two levels.
6. **Shape**: the post-onset segment is judged on medians of the
   rolling upper levels through its thirds — a steady climb spread
   across the thirds is a `sustained_rise`, a flat elevated plateau is
   a `step_stable`. A monotone rise has no single transition, so when
   the refined onset leaves too short a post segment to judge, the
   climb is judged from the raw split instead.
7. **Onset**: for a step, the refined transition; for a spike, the
   bracket midpoint; for a rise, back-extrapolating the fitted rolling
   upper-level trend (in linear value space, from a departure threshold
   scaled to the total rise) to the baseline level.

Rules A/B/C from the brief are applied: fewer than 15 active readings
or an active span under 14 days is `insufficient_data`; a clear upward
departure of only 2–5 readings at the very end, recent by the midpoint
rule, is also `insufficient_data`.

## Results

- Dev examples (kit): **8/8**, score **104/100**.
- Synthetic hidden-case-like suite (29 cases: rises, steps, spikes,
  no-change, insufficient-data, with floor bursts, gaps, bimodal
  levels, glitches, transients, cycles, noise): **29/29**.

Runtime is ~0.05 s per case, far under the 1.2 s cap.

## Files

- `main.py` — the whole entry, standard library only.
- `README.md`, `LICENSE` (MIT), `.makefun/owner.json`.
