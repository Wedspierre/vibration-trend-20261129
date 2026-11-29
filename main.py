#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series per case from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line per case to the
matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Input:  {"timestamps": [...elapsed days, strictly increasing...],
         "values": [...positive amplitudes...]}
Output: {"label": "<one of the five labels>", "onset_time": <number|null>}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Method (stdlib only, fully deterministic, no time or randomness anywhere):
  1. Drop low inactive ("floor") readings: the lowest value cluster, when it
     is separated from the rest by a large multiplicative gap and sits far
     below the active level, is the machine-off floor, not a regime.
  2. Mark isolated sensor glitches (single readings far from both neighbours)
     and exclude them from trend fitting, but keep them in the active set
     for the insufficient-data counts and spans, as the brief requires.
  3. Apply the brief's insufficient-data rules A (fewer than 15 active
     readings) and B (active span under 14 days).
  4. Search every split of the binned series for the largest upward level
     shift, requiring the confirmation counts and spans (at least 6 readings
     spanning 10 days before onset, at least 7 spanning 14 days after).
  5. Refine the transition by where the rolling level crosses the midpoint
     between the two levels, then classify the post-onset shape: a late
     level back near baseline after a sustained elevation is a
     spike_recovery; a post segment that climbs steadily through its
     thirds is a sustained_rise; a flat elevated plateau is a step_stable.
  6. With no confirmed change, apply rule C (a clear upward departure of
     only 2-5 readings at the very end, recent by the midpoint rule) and
     otherwise answer no_change.
  7. Onset is the refined transition for a step; for a spike, the bracket
     midpoint between the last baseline reading and the first elevated
     one; for a rise, back-extrapolating the fitted rolling upper-level
     trend to the baseline level.
Any failure anywhere still writes a minimal valid answer and exits 0.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- small numeric helpers (all deterministic) ----------------------------


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _quantile(sorted_xs, q):
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def _log(x):
    return math.log(x) if x > 0.0 else -30.0


# --- floor readings: low inactive values, not a regime --------------------
#
# The floor is the lowest value cluster when (a) it is separated from the
# next values by a multiplicative gap of at least 2x in sorted order, and
# (b) its largest value is at most 18% of the median of the values above it.
# Genuine low operating levels and pre-step baselines sit at 25% or more of
# the level above them, so they survive; observed floors sit at 11% or less.


def detect_floor(values):
    n = len(values)
    if n < 5:
        return [False] * n
    order = sorted(values)
    best_gap = 0.0
    best_idx = -1
    for i in range(1, n - 2):
        lo_v = order[i]
        hi_v = order[i + 1]
        if lo_v <= 0.0 or hi_v <= 0.0:
            continue
        gap = hi_v / lo_v
        if gap < 2.0:
            continue
        upper = order[i + 1:]
        if len(upper) < 3:
            continue
        if lo_v > 0.18 * _median(upper):
            continue
        if gap > best_gap:
            best_gap = gap
            best_idx = i
    if best_idx < 0:
        return [False] * n
    cutoff = order[best_idx]
    return [v <= cutoff for v in values]


# --- glitches: isolated single readings far from both neighbours ----------
#
# A glitch jumps away from the local level and jumps straight back: it is
# far from the median of its 5-reading window and far from both adjacent
# readings. A genuine step or ramp moves the window median with it, so it
# is never flagged. Glitches stay in the active set (rules A/B count them);
# they are only left out of trend fitting.


def detect_glitches(logv):
    n = len(logv)
    bad = [False] * n
    if n < 5:
        return bad
    # A glitch is a single reading more than 6x away from BOTH the lower
    # and the upper level of a wide window around it. Recurring operating
    # levels (which alternate low/high) are near one of the two window
    # levels, so they are never flagged; a genuine step or ramp moves the
    # window levels with it. Only an isolated spike or dip is removed.
    jump = math.log(6.0)
    for i in range(n):
        lo = max(0, i - 12)
        hi = min(n, i + 13)
        w = sorted(logv[lo:hi])
        q25 = _quantile(w, 0.25)
        q75 = _quantile(w, 0.75)
        if abs(logv[i] - q25) > jump and abs(logv[i] - q75) > jump:
            bad[i] = True
    return bad


# --- binned series ---------------------------------------------------------
#
# Irregular sampling is tamed by binning into ~120 time bins; each bin holds
# the median log-value of its readings. Binning also averages out daily and
# weekly cycles and keeps the split search O(B^2) with B ~ 120.


def bin_series(ts, ys):
    span = ts[-1] - ts[0]
    if span <= 0.0:
        return [(ts[0], _median(ys), len(ys))]
    width = span / 120.0
    if width < 0.5:
        width = 0.5
    if width > 5.0:
        width = 5.0
    bins = {}
    for t, y in zip(ts, ys):
        k = int((t - ts[0]) / width)
        bins.setdefault(k, []).append((t, y))
    out = []
    for k in sorted(bins):
        items = bins[k]
        bt = _median([x[0] for x in items])
        by = _median([x[1] for x in items])
        out.append((bt, by, len(items)))
    return out


def _level(ys):
    """Operating level of a window: 70th percentile of log-values.

    The median lands between two recurring operating levels; the 70th
    percentile tracks the upper (running) level in both unimodal and
    bimodal series, which is the level a change moves.
    """
    return _quantile(sorted(ys), 0.70)


def _window_level(ts, ys, t_from, t_to):
    vals = [y for t, y in zip(ts, ys) if t_from <= t <= t_to]
    if not vals:
        return None
    return _level(vals)


# --- recurring operating levels --------------------------------------------
#
# Some series alternate between two running levels (a low and a high one)
# all through the series. Their mix can drift, which makes any fixed
# quantile jump between the levels and fake a change. When the log-values
# split into two clusters separated by a >=2x gap, each holding at least a
# quarter of the readings, and the two clusters' time ranges overlap
# substantially (interleaved, not a step), the upper cluster is the running
# level to track; the lower one is a second operating level, not a change.


def level_series(ts, ys):
    n = len(ys)
    if n < 8:
        return ts, ys
    order = sorted(ys)
    best_gap = 0.0
    best_cut = None
    for i in range(n - 1):
        gap = order[i + 1] - order[i]
        if gap < math.log(1.5):
            continue
        if i + 1 < 0.25 * n or n - i - 1 < 0.25 * n:
            continue
        if gap > best_gap:
            best_gap = gap
            best_cut = order[i]
    if best_cut is None:
        return ts, ys
    low_t = [t for t, y in zip(ts, ys) if y <= best_cut]
    high_t = [t for t, y in zip(ts, ys) if y > best_cut]
    if not low_t or not high_t:
        return ts, ys
    lo_span = (min(low_t), max(low_t))
    hi_span = (min(high_t), max(high_t))
    overlap = min(lo_span[1], hi_span[1]) - max(lo_span[0], hi_span[0])
    shorter = min(lo_span[1] - lo_span[0], hi_span[1] - hi_span[0])
    if shorter <= 0.0 or overlap < 0.3 * shorter:
        return ts, ys
    return high_t, [y for t, y in zip(ts, ys) if y > best_cut]


# --- best upward split -----------------------------------------------------
#
# Returns (split_time, pre_level, post_level, diff) for the split with the
# largest upward level shift, or None. A split is only eligible when the
# pre side holds at least 6 readings spanning 10 days and the post side at
# least 7 readings spanning 14 days (the brief's confirmation rules).


def best_split(bins, ts, ys, active_ts):
    """Best upward split of the level series. The level shift is measured
    on the level series; the confirmation counts and spans are measured on
    the full active series (floor excluded, glitches included), as the
    brief's confirmation rules require."""
    nb = len(bins)
    if nb < 4:
        return None
    best = None
    for k in range(nb - 1):
        pre_t = [t for t in active_ts if t <= bins[k][0]]
        post_t = [t for t in active_ts if t > bins[k][0]]
        if len(pre_t) < 6 or len(post_t) < 7:
            continue
        if pre_t[-1] - pre_t[0] < 10.0:
            continue
        if post_t[-1] - post_t[0] < 14.0:
            continue
        pre_ys = [y for t, y in zip(ts, ys) if t <= bins[k][0]]
        post_ys = [y for t, y in zip(ts, ys) if t > bins[k][0]]
        pre_lvl = _level(pre_ys)
        post_lvl = _level(post_ys)
        diff = post_lvl - pre_lvl
        if diff <= 0.0:
            continue
        if best is None or diff > best[3]:
            best = (bins[k][0], pre_lvl, post_lvl, diff)
    return best


def _theil_sen_slope(xs, ys):
    """Robust slope (median of pairwise slopes) on binned points."""
    m = len(xs)
    if m < 3:
        return 0.0
    slopes = []
    for i in range(m):
        for j in range(i + 1, m):
            dx = xs[j] - xs[i]
            if dx > 1e-9:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return 0.0
    return _median(slopes)


# --- spike: a sustained elevation that then recovers -----------------------
#
# Scanned on the whole level series, independent of the split search: a
# candidate starts where a reading clears its trailing baseline by 0.30
# log, extends while readings stay above the pre-run baseline, and counts
# only with at least 7 readings spanning 2 days, a confirmed pre-run
# (6 readings over 10 days), a peak at least 0.45 log above baseline, and
# a recovery of at least half the log-distance in the readings that
# follow. A step's plateau and a rise never recover, so they never pass;
# a restart transient has no confirmed pre-run, so it never passes.


def find_spike(ts, ys, active_ts):
    n = len(ts)
    if n < 20:
        return None
    best = None
    i = 0
    while i < n:
        lo = max(0, i - 15)
        if i - lo < 6:
            i += 1
            continue
        trail = _level(ys[lo:i])
        if ys[i] <= trail + 0.30:
            i += 1
            continue
        # candidate run start at i; pre-run baseline from the trailing 40
        pre_lvl = _level(ys[max(0, i - 40):i])
        if ys[i] <= pre_lvl + 0.30:
            i += 1
            continue
        # confirmation: at least 6 readings spanning 10 days before onset
        if i < 6 or ts[i - 1] - ts[0] < 10.0:
            i += 1
            continue
        # Extend while readings stay near the run's peak. A reading far
        # below the pre-run baseline is a low operating level, not a
        # recovery, so it is skipped. A reading that drops more than 0.30
        # log below the run's peak so far is the recovery starting (a
        # partial recovery still sits above the old baseline, so the
        # baseline alone cannot end the run); two in a row end it, one
        # alone is a noise dip.
        run = [i]
        peak = ys[i]
        below = 0
        j = i + 1
        while j < n:
            # A genuine data gap ends the run: the gap is between
            # consecutive readings, whatever their mode, so a sparse
            # high-mode stretch in a bimodal series does not end it.
            if ts[j] - ts[j - 1] > 4.0:
                break
            if ys[j] < pre_lvl - 0.30:
                j += 1
                continue
            if ys[j] < peak - 0.30:
                below += 1
                if below >= 2:
                    break
                j += 1
                continue
            below = 0
            run.append(j)
            if ys[j] > peak:
                peak = ys[j]
            j += 1
        i = j
        if len(run) < 5:
            continue
        if ts[run[-1]] - ts[run[0]] < 2.0:
            continue
        peak = _level([ys[k] for k in run])
        if peak - pre_lvl < 0.45:
            continue
        # a spike sustains its elevation; a transient decays from the start
        half = len(run) // 2
        if half >= 2:
            first_half = _level([ys[k] for k in run[:half]])
            second_half = _level([ys[k] for k in run[half:]])
            if second_half < first_half - 0.30:
                continue
        after = [(t, y) for t, y in zip(ts, ys) if t > ts[run[-1]]]
        if len(after) < 7 or after[-1][0] - after[0][0] < 5.0:
            continue
        # Recovery is judged on all the readings after the run: in a
        # bimodal series the first few after the run can be low-mode by
        # chance, which would fake a recovery while the level keeps rising.
        late = _level([y for _, y in after])
        recov = (peak - late) / (peak - pre_lvl)
        if recov < 0.5:
            continue
        if best is None or (peak - pre_lvl) > best[0]:
            onset = _spike_onset(ts, ys, ts[run[0]], pre_lvl)
            best = (peak - pre_lvl, onset)
    return best[1] if best else None


# --- onset refinement ------------------------------------------------------


def _step_onset(ts, ys, split_t, pre_lvl, post_lvl):
    """Where the series leaves the old level for the new one: the first
    reading from which the 5-reading rolling 70th percentile stays above
    the log-midpoint between the two levels, searched near the split (a
    restart transient early in the series can cross the midpoint briefly,
    but it sits far from the split; the rolling 70th percentile also
    ignores a low operating level alternating with the running one).
    Falls back to the bracket midpoint between the last baseline reading
    and the first reading at the new level."""
    mid = 0.5 * (pre_lvl + post_lvl)
    n = len(ys)
    roll = [None] * n
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        roll[i] = _quantile(sorted(ys[lo:hi]), 0.70)
    for i in range(n - 2):
        if ts[i] < split_t - 5.0:
            continue
        if ts[i] > split_t + 30.0:
            break
        if roll[i] is None or roll[i] < mid:
            continue
        if roll[i + 1] is not None and roll[i + 1] >= mid and roll[i + 2] is not None and roll[i + 2] >= mid:
            return 0.5 * (ts[i - 1] + ts[i]) if i > 0 else ts[i]
    tol = 0.12
    last_pre = None
    first_post = None
    for t, y in zip(ts, ys):
        if t <= split_t and y <= pre_lvl + tol:
            last_pre = t
        if t > split_t and y >= post_lvl - tol and first_post is None:
            first_post = t
    if last_pre is not None and first_post is not None and first_post > last_pre:
        return 0.5 * (last_pre + first_post)
    return split_t


def _spike_onset(ts, ys, run_start_t, pre_lvl):
    last_base = None
    for t, y in zip(ts, ys):
        if t < run_start_t and y <= pre_lvl + 0.12:
            last_base = t
    if last_base is not None:
        return 0.5 * (last_base + run_start_t)
    return run_start_t


def _rolling_levels(ts, ys, half=4.0, q=0.70):
    """q-th percentile level in a +-half-day window around each reading.

    A sliding window (bisect on a sorted value list), so it stays linear
    even for dense series. The 70th percentile tracks the upper running
    level: it resists the low mode of bimodal series, where a bin median
    jumps between the two operating levels. The median (q=0.50) is
    available for callers that need a steadier, unbiased level.
    """
    import bisect
    n = len(ts)
    out = [0.0] * n
    win = []
    j = 0
    k = 0
    for i, t in enumerate(ts):
        lo = t - half
        hi = t + half
        while j < n and ts[j] < lo:
            v = ys[j]
            p = bisect.bisect_left(win, v)
            if p < len(win) and win[p] == v:
                win.pop(p)
            j += 1
        while k < n and ts[k] <= hi:
            bisect.insort(win, ys[k])
            k += 1
        out[i] = _quantile(win, q) if win else ys[i]
    return out


def _rise_onset(ts, ys, split_t, pre_lvl):
    """Back-extrapolate the clear part of the rise to the baseline level.

    A straight line is fitted to the rising rolling upper levels from
    the departure up to 80% of the way to the late level, in linear
    value space, and its crossing of the baseline is the onset. The
    estimate is clamped to the series start and to the departure, so an
    accelerating rise cannot drag it far from where the series visibly
    leaves the baseline."""
    n = len(ys)
    # Rolling upper levels (70th percentile: they sit on the high mode
    # of a bimodal series, where a median jumps between the modes).
    # Baseline and late level are medians OF the rolling series over
    # the first quarter / last tenth of the series: a median of
    # windowed levels is far steadier than a percentile of a handful
    # of raw readings, and it is in the same units as the fit.
    roll = _rolling_levels(ts, ys)
    k = max(15, n // 4)
    base = _median(roll[:k])
    late = _median(roll[-max(6, n // 10):])
    if late <= base + 0.05:
        return split_t
    dep = None
    # The departure threshold scales with the total rise: a small total
    # rise (a slow 1.6x climb is only ~0.45 log end to end) needs a low
    # threshold so the departure is found early enough to leave room to
    # fit, while a large rise keeps the full 0.25 so cycle noise cannot
    # fire it early.
    dep_thresh = min(0.25, 0.35 * (late - base))
    for i in range(n - 2):
        if roll[i] > base + dep_thresh and roll[i + 1] > base + 0.8 * dep_thresh and roll[i + 2] > base + 0.8 * dep_thresh:
            dep = ts[i]
            break
    if dep is None:
        return split_t
    # Fit up to 80% of the way to the late level; if that leaves too
    # few points (a small total rise), widen to the end.
    fit = []
    t_hi = ts[-1]
    for frac in (0.8, 1.01):
        hi = base + frac * (late - base)
        t_hi = ts[-1]
        for i in range(n):
            if ts[i] >= dep and roll[i] > hi:
                t_hi = ts[i]
                break
        fit = [(t, r) for t, r in zip(ts, roll) if dep <= t <= t_hi]
        if len(fit) >= 3 and t_hi - dep >= 2.0:
            break
    if len(fit) < 3 or t_hi - dep < 2.0:
        return dep
    # Drop bimodal dips before fitting: a rolling level far below the
    # highest level reached so far is a low-mode window, not the
    # running level, and a single late dip would drag an OLS slope flat.
    # Ordinary noise (under 0.30 log) is kept.
    kept = []
    rmax = -1e9
    for t, r in fit:
        if r > rmax:
            rmax = r
        if r >= rmax - 0.30:
            kept.append((t, math.exp(r)))
    if len(kept) >= 3:
        fit = kept
    else:
        fit = [(t, math.exp(r)) for t, r in fit]
    m = len(fit)
    sx = sum(p[0] for p in fit)
    sy = sum(p[1] for p in fit)
    sxx = sum(p[0] * p[0] for p in fit)
    sxy = sum(p[0] * p[1] for p in fit)
    den = m * sxx - sx * sx
    if abs(den) < 1e-12:
        return dep
    slope = (m * sxy - sx * sy) / den
    if slope <= 1e-9:
        return dep
    inter = (sy - slope * sx) / m
    onset = (math.exp(base) - inter) / slope
    if onset < ts[0]:
        onset = ts[0]
    if onset > dep:
        onset = dep
    return onset


# --- rule C: a clear upward departure of only 2-5 readings at the end -----


def _rule_c(ts_active, ts, ys, base_lvl):
    """Returns True when the series ends in a clear upward departure of 2-5
    elevated readings that is recent by the midpoint rule."""
    n = len(ys)
    if n < 3:
        return False
    thr = base_lvl + 0.25
    # maximal suffix of elevated analysis readings
    k = n - 1
    while k >= 0 and ys[k] > thr:
        k -= 1
    tail_len = n - 1 - k
    if tail_len < 2 or tail_len > 5:
        return False
    first_tail_t = ts[k + 1]
    # a return to an earlier high regime is not a new departure
    early_lvl = _level(ys[: max(1, n // 2)])
    tail_lvl = _level(ys[k + 1:])
    if abs(tail_lvl - early_lvl) < 0.25:
        return False
    # time rule, on the full active timestamps (glitches included)
    last_pre_active = None
    first_tail_active = None
    for t in ts_active:
        if t < first_tail_t:
            last_pre_active = t
        elif first_tail_active is None:
            first_tail_active = t
    if last_pre_active is None or first_tail_active is None:
        return False
    mid = 0.5 * (last_pre_active + first_tail_active)
    return (ts_active[-1] - mid) < 7.0


# --- main classification ---------------------------------------------------


def _post_rises(ts, ys, anchor_t, lvl):
    """True when the post-anchor segment climbs steadily through its thirds.

    The thirds are medians of the rolling upper levels, not window
    levels of the raw readings: a window of a few readings in a bimodal
    series can land on the low mode by chance and fake a dip or a jump,
    while the rolling level sits on the running level throughout. A
    flat plateau's thirds differ only by noise (under ~0.08 log); a
    genuine rise climbs steadily, so its last third sits clearly above
    its first, and the climb is spread across the thirds -- a tail
    departure, where only the last third is up, is not a rise. The
    slope confirms it, but on its own the slope fires on noisy
    plateaus, so it needs the thirds to agree. Needs at least 7
    readings spanning 14 days to judge at all."""
    post = [(t, r) for t, r in zip(ts, _rolling_levels(ts, ys)) if t > anchor_t]
    if len(post) < 7:
        return False
    span = post[-1][0] - post[0][0]
    if span < 14.0:
        return False
    t1 = anchor_t + span / 3.0
    t2 = anchor_t + 2.0 * span / 3.0

    def third(a, b):
        vals = [r for t, r in post if a < t <= b]
        return _median(vals) if vals else None

    l1 = third(anchor_t, t1)
    l2 = third(t1, t2)
    l3 = third(t2, post[-1][0])
    # An empty third (a data gap) takes the neighbour's level, never
    # the end level: falling back to the end level would erase the
    # climb for the first third or invent one for the last.
    if l1 is None:
        l1 = l2 if l2 is not None else lvl
    if l3 is None:
        l3 = l2 if l2 is not None else lvl
    if l2 is None:
        l2 = 0.5 * (l1 + l3)
    climb = l3 - l1
    if climb < 0.10:
        return False
    steady = l2 >= l1 - 0.05 and l3 >= l2 - 0.05
    spread = (l2 - l1) >= 0.20 * climb and (l3 - l2) >= 0.20 * climb
    if not (steady and spread):
        return False
    if climb >= 0.15:
        return True
    # A slow rise climbs only ~0.15 log over the post segment, so the
    # slope branch catches it at a lower bar; a flat plateau's slope
    # over the same span is near zero, so it still fails. The climb bar
    # for this branch is 0.12, not 0.10: a step's rolling level drifts
    # up ~0.10 log across the post segment as the rolling window
    # finishes crossing the step, and that artifact must not count as
    # a climb.
    slope = _theil_sen_slope([t for t, _ in post], [r for _, r in post])
    return climb >= 0.12 and slope * span >= 0.12


def classify(timestamps, values):
    n = len(timestamps)
    if n == 0:
        return ("insufficient_data", None)
    order = sorted(range(n), key=lambda i: timestamps[i])
    ts = [timestamps[i] for i in order]
    vs = [values[i] for i in order]

    floor = detect_floor(vs)
    active_t = [t for t, f in zip(ts, floor) if not f]
    active_v = [v for v, f in zip(vs, floor) if not f]

    # Rule A: fewer than 15 active readings.
    if len(active_t) < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days.
    if active_t[-1] - active_t[0] < 14.0:
        return ("insufficient_data", None)

    logv = [_log(v) for v in active_v]
    glitch = detect_glitches(logv)
    ats = [t for t, g in zip(active_t, glitch) if not g]
    ays = [y for y, g in zip(logv, glitch) if not g]
    if len(ats) < 15:
        return ("insufficient_data", None)

    # The running level: the upper cluster when the series alternates
    # between two operating levels, else the whole analysis series.
    lts, lys = level_series(ats, ays)

    # A spike is judged on its own shape, independent of the split search.
    spike_onset = find_spike(lts, lys, active_t)
    if spike_onset is not None:
        return ("spike_recovery", round(spike_onset, 4))

    base_lvl = _level(lys)
    bins = bin_series(lts, lys)
    split = best_split(bins, lts, lys, active_t)

    if split is not None and split[3] >= 0.15:
        split_t, pre_lvl, post_lvl, diff = split
        # Refine the transition: the raw best split maximises the level
        # difference, which for a small step can land well before the real
        # transition (noise) and for a rise well after it. The rolling
        # level's crossing of the midpoint between the two levels is the
        # transition; shape is judged on the post segment from there.
        t_on = _step_onset(lts, lys, split_t, pre_lvl, post_lvl)
        post_ts = [t for t in lts if t > t_on]
        post_ys = [y for t, y in zip(lts, lys) if t > t_on]
        # A monotone rise has no single transition: the refined onset
        # lands mid-rise and can leave too short a post segment to
        # judge, while the raw split leaves a long one that still shows
        # the climb. If the refined segment is too short, judge the
        # climb from the raw split instead; anything else stays
        # unconfirmed by the checks below.
        if len(post_ts) < 7 or post_ts[-1] - post_ts[0] < 14.0:
            if _post_rises(lts, lys, split_t, post_lvl):
                onset = _rise_onset(lts, lys, split_t, pre_lvl)
                return ("sustained_rise", round(onset, 4))
        # ambiguous middle ground (6 post readings or a 7-14 day post span)
        # is excluded by the brief; treat it as unconfirmed, not a change.
        if len(post_ts) == 6 or 7.0 <= (post_ts[-1] - post_ts[0]) < 14.0:
            return ("insufficient_data", None)
        post_span = post_ts[-1] - post_ts[0]
        # The elevated group itself must be confirmed: at least 7 readings
        # spanning 14 days above the old level. A departure of only a few
        # readings at the very end (rule C) has a small elevated group even
        # when the post segment as a whole is long.
        elevated = [t for t, y in zip(post_ts, post_ys) if y > pre_lvl + 0.05]
        if len(elevated) < 7 or elevated[-1] - elevated[0] < 14.0:
            if _rule_c(active_t, lts, lys, base_lvl):
                return ("insufficient_data", None)
            return ("no_change", None)
        # --- rise? the post segment climbs steadily through its thirds --
        if _post_rises(lts, lys, t_on, post_lvl):
            onset = _rise_onset(lts, lys, t_on, pre_lvl)
            return ("sustained_rise", round(onset, 4))

        # --- otherwise a flat elevated plateau: a step ------------------
        return ("step_stable", round(t_on, 4))

    # No confirmed change: rule C, else no change.
    if _rule_c(active_t, lts, lys, base_lvl):
        return ("insufficient_data", None)
    return ("no_change", None)


# --- driver ----------------------------------------------------------------


def _write_out(out_dir, stem, label, onset):
    path = os.path.join(out_dir, stem + ".out")
    try:
        os.unlink(path)
    except OSError:
        pass
    line = json.dumps({"label": label, "onset_time": onset}) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(line)


def process_file(in_path, out_dir, stem):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        timestamps = data["timestamps"]
        values = data["values"]
        if len(timestamps) != len(values):
            raise ValueError("length mismatch")
        label, onset = classify(
            [float(t) for t in timestamps], [float(v) for v in values]
        )
    except Exception:
        label, onset = "insufficient_data", None
    _write_out(out_dir, stem, label, onset)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name), out_dir, stem)
    return 0


if __name__ == "__main__":
    sys.exit(main())


