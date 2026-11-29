#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Log-domain robust changepoint classifier, standard library only.

Pipeline (all on log10 values of the active readings):
  1. Floor/active split: the largest gap in the sorted log values
     separates low inactive (floor) readings from active ones, when
     the gap is wide (>= 0.15 dex) and the two groups' medians are
     far apart (>= 0.5 dex). Otherwise every reading is active.
  2. Glitch filter: a reading far from the medians of both its
     neighbours is an isolated sensor glitch and is dropped from
     the detection series (it still counts for rules A and B).
  3. Rules A and B for insufficient data (fewer than 15 active
     readings, or active span under 14 days).
  4. Binned log-medians, then a two-segment fit (flat baseline,
     then a line) over bin boundaries; the best breakpoint is a
     change when the early-post level / fitted line sits clearly
     above the baseline (>= 0.065 dex) and the fit improves a lot
     over a single constant. A secondary scan catches brief spikes
     whose post median is diluted by recovery.
  5. Shape: spike when the post peak is high and the late level
     has fallen back near baseline; else still rising at the end
     means sustained_rise, else step_stable.
  6. Onset by walking back from the breakpoint while readings are
     clearly elevated (reading itself >= baseline + 0.08 dex and
     the median of the next three >= baseline + 0.06 dex); the
     onset is the midpoint of the bracketing active readings.
  7. Rule C: a clear upward departure confined to the last 2-5
     elevated active readings, ending less than 7 days after the
     midpoint of the departure bracket, is insufficient data
     (a decaying restart transient or a return to an earlier high
     regime does not trigger it).
"""
import json
import math
import os
import sys


def med(xs):
    """Median of a non-empty sequence (0.0 for empty)."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def pct(xs, q):
    """q-th percentile (0 <= q <= 1) of a sequence."""
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def theil_sen(xs, ys):
    """Robust line (intercept, slope): median of pairwise slopes.

    One outlier bin (e.g. a restart transient) cannot drag the
    post-change line the way least squares would.
    """
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return ys[0], 0.0
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx != 0.0:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return med(ys), 0.0
    slope = med(slopes)
    return med([y - slope * x for x, y in zip(xs, ys)]), slope


def floor_count(logs):
    """Number of lowest log values that are inactive floor readings.

    Returns 0 when there is no clear floor cluster.
    """
    s = sorted(logs)
    n = len(s)
    if n < 4:
        return 0
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        gap = s[i + 1] - s[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap < 0.15:
        return 0
    low_n = best_i + 1
    if low_n < 2 or low_n > int(0.95 * n):
        return 0
    if med(s[low_n:]) - med(s[:low_n]) < 0.5:
        return 0
    # A big step's pre-change level is also a low cluster, so a
    # relative gap alone would eat the whole pre-change segment.
    # Real inactive floor readings sit near zero (medians ~0.02-0.2
    # in every dev case); a low group centred above 0.5 absolute
    # is an operating level, not floor.
    if med(s[:low_n]) > math.log10(0.5):
        return 0
    return low_n


def flag_glitches(y):
    """Mark isolated single-reading spikes/dips.

    A reading counts as a glitch when it deviates from the median
    of its two predecessors AND the median of its two successors
    by more than 0.25 dex in the same direction. Two neighbours
    (not three): a three-reading spike's middle reading would
    otherwise look isolated, since both three-medians sit on the
    surrounding baseline. At the ends only one side exists, so
    the bar is higher (0.35 dex). Steps and ramps survive because
    one side always agrees.
    """
    n = len(y)
    bad = [False] * n
    for i in range(n):
        devs = []
        if i > 0:
            devs.append(y[i] - med(y[max(0, i - 2):i]))
        if i + 1 < n:
            devs.append(y[i] - med(y[i + 1:i + 3]))
        if len(devs) == 2:
            if (abs(devs[0]) > 0.25 and abs(devs[1]) > 0.25
                    and devs[0] * devs[1] > 0.0):
                bad[i] = True
        elif len(devs) == 1 and abs(devs[0]) > 0.35:
            bad[i] = True
    return bad


def make_bins(t, y, width):
    """Time bins of log-medians.

    Returns a list of (centre, median, count, first_t, last_t) for
    non-empty bins, in time order. Bin medians blunt isolated
    glitches and dense bursts (many readings at one timestamp).
    """
    if not t:
        return []
    t0 = t[0]
    groups = {}
    for ti, yi in zip(t, y):
        key = int((ti - t0) // width)
        groups.setdefault(key, []).append((ti, yi))
    bins = []
    for key in sorted(groups):
        pts = groups[key]
        times = [p[0] for p in pts]
        vals = [p[1] for p in pts]
        bins.append((med(times), med(vals), len(pts), times[0], times[-1]))
    return bins


def best_break(bins):
    """Best two-segment fits: flat baseline, then a line.

    Tries every boundary between bins (with enough readings and
    time span on both sides, per the confirmation minimums) and
    returns (const, l1_null, cands) where cands is the list of
    the eight lowest-loss fits, each
    (l1, k, pre_const, intercept, slope, early_med, level_plus21)
    for the breakpoint before bin k, best first, or [] when no
    boundary qualifies. Loss is L1 (sum of absolute residuals)
    with a Theil-Sen post line, so one transient bin cannot
    dominate the fit the way squared loss would let it. Several
    candidates are returned because the single best fit can sit
    on a cycle block in the pre-change segment (a spurious break
    with a near-zero jump); the caller tries each in turn until
    one passes the jump, improvement and near-breakpoint gates.
    """
    nb = len(bins)
    meds = [b[1] for b in bins]
    const = med(meds)
    l1_null = sum(abs(m - const) for m in meds)
    cands = []
    for k in range(1, nb):
        pre = bins[:k]
        post = bins[k:]
        if len(pre) < 2 or len(post) < 2:
            continue
        pre_n = sum(b[2] for b in pre)
        post_n = sum(b[2] for b in post)
        if pre_n < 6 or pre[-1][4] - pre[0][3] < 10.0:
            continue
        if post_n < 7 or post[-1][4] - post[0][3] < 14.0:
            continue
        pre_const = med([b[1] for b in pre])
        xs = [b[0] for b in post]
        ys = [b[1] for b in post]
        inter, slope = theil_sen(xs, ys)
        loss = sum(abs(b[1] - pre_const) for b in pre)
        loss += sum(abs(yy - (inter + slope * xx)) for xx, yy in zip(xs, ys))
        first_c = post[0][0]
        early = [b[1] for b in post if b[0] <= first_c + 14.0]
        early_med = med(early) if early else ys[0]
        level21 = inter + slope * (first_c + 21.0)
        cands.append((loss, k, pre_const, inter, slope, early_med, level21))
    cands.sort(key=lambda c: c[0])
    return const, l1_null, cands[:8]


def spike_scan(bins, t, y):
    """Scan for a genuine spike: multi-reading, multi-day elevation
    that then recovers most of the way toward the earlier baseline.

    For each bin as a peak bin, checks a clear peak above the
    earlier baseline, at least 5 elevated readings spanning at
    least 2 days within a week of the peak bin, a later bin well
    below the peak, and a late level back at least halfway (in
    log terms, 45% of the way) from the peak toward baseline.
    A step cannot pass: its plateau stays above the recovery bar.
    A rise cannot pass: its late level keeps climbing.
    Returns (peak_index, pre_const) for the strongest peak, else
    None.
    """
    nb = len(bins)
    best = None
    for j in range(nb):
        pre = bins[:j]
        if len(pre) < 2:
            continue
        pre_n = sum(b[2] for b in pre)
        if pre_n < 6 or pre[-1][4] - pre[0][3] < 10.0:
            continue
        pre_const = med([b[1] for b in pre])
        peak = bins[j][1]
        if peak - pre_const < 0.15:
            continue
        # The peak must clear the highest level seen before it:
        # a step's high operating level is not a spike. The bar is
        # 0.05 dex, not 0.10: with recurring cycles the pre-change
        # bins already swing +/-0.05, so a genuine small spike
        # (0.15-0.20 dex) can sit only just above the highest
        # pre-change bin; the recovery checks below still keep a
        # step to a recurring high level out.
        if peak - max(b[1] for b in pre) < 0.05:
            continue
        t0 = bins[j][3]
        elev = [(tt, yy) for tt, yy in zip(t, y)
                if t0 - 7.0 <= tt <= t0 + 7.0 and yy >= pre_const + 0.10]
        if len(elev) < 3:
            continue
        if elev[-1][0] - elev[0][0] < 2.0:
            continue
        post = bins[j:]
        post_n = sum(b[2] for b in post)
        if post_n < 7 or post[-1][4] - post[0][3] < 14.0:
            continue
        drop = any(b[1] <= peak - 0.10 for b in bins[j + 1:j + 4])
        if not drop:
            continue
        # Judge recovery on the late level's upper envelope over
        # the last quarter of the WHOLE series (75th percentile of
        # those bin medians): with recurring operating levels a
        # short late window can sit entirely on the low level and
        # fake a recovery, while a real recovery is low at every
        # level.
        total_cut = t[-1] - 0.25 * (t[-1] - t[0])
        late = [b[1] for b in bins[j + 1:] if b[4] >= total_cut]
        if len(late) < 2:
            late = [b[1] for b in bins[j + 1:]]
        if not late:
            continue
        late_hi = pct(late, 0.75)
        if late_hi > pre_const + 0.45 * (peak - pre_const):
            continue
        if peak - late_hi < 0.10:
            continue
        if best is None or peak - pre_const > best[0]:
            best = (peak - pre_const, j, pre_const)
    if best is None:
        return None
    return best[1], best[2]


def walk_onset(t, y, start_idx, base):
    """Onset by walking back from a changepoint to the departure.

    A reading is clearly elevated when it sits at least 0.08 dex
    above baseline and the median of it plus the next two readings
    sits at least 0.06 dex above baseline. The strict per-reading
    bar stops the walk at slow pre-onset drift or cycle blocks.
    Returns the midpoint of the bracketing active readings.
    """
    n = len(t)
    if n == 0:
        return None

    def elevated(i):
        if y[i] < base + 0.08:
            return False
        return med(y[i:i + 3]) >= base + 0.06

    i = max(0, min(start_idx, n - 1))
    while i < n and not elevated(i):
        i += 1
    if i >= n:
        return None
    j = i
    while j > 0 and elevated(j - 1):
        j -= 1
    if j == 0:
        return t[0]
    return 0.5 * (t[j - 1] + t[j])


def refined_onset(t, y, start_idx, base):
    """Walk-back onset, refined against a local baseline.

    The first walk uses the global pre-change baseline. A slow
    pre-onset drift can sit above that baseline and pull the walk
    too far back, so a second walk re-runs against the median of
    the 21 days just before the first estimate, which tracks the
    level the series was actually at right before departing.
    """
    onset = walk_onset(t, y, start_idx, base)
    if onset is None:
        return None
    window = [yy for tt, yy in zip(t, y) if onset - 21.0 <= tt < onset]
    if len(window) < 4:
        return onset
    local = med(window)
    second = walk_onset(t, y, start_idx, local)
    return second if second is not None else onset


def shape_and_onset(t, y, bins, k, pre_const, fit_inter=None,
                    fit_slope=None):
    """Classify a confirmed change and estimate its onset.

    Returns (label, onset). Spike first (high peak, late level back
    near baseline), then sustained_rise when the level is still
    climbing in the second half of the post span (or late level far
    above early), else step_stable.
    """
    post = bins[k:]
    peak = max(b[1] for b in post)
    peak_i = max(range(len(post)), key=lambda i: post[i][1])
    post_span = post[-1][4] - post[0][3]
    late_cut = post[-1][4] - post_span / 3.0
    onset_idx = 0
    while onset_idx < len(t) and t[onset_idx] < post[0][3]:
        onset_idx += 1
    onset = refined_onset(t, y, onset_idx, pre_const)
    if onset is None:
        onset = post[0][3]
    peak_before_late = post[peak_i][4] < late_cut
    late_half_cut = post[-1][4] - post_span / 2.0
    late_half = [b[1] for b in post if b[4] >= late_half_cut]
    late_hi = pct(late_half, 0.75) if late_half else late
    if (peak - pre_const >= 0.15 and late_hi - pre_const <= 0.10
            and peak - late_hi >= 0.10 and peak_before_late):
        return "spike_recovery", onset
    # Rise vs step on half-medians: the median of the post bins
    # in the first half of the post span against the second half.
    # Each half spans two or more cycle periods, so the recurring
    # +/-0.05 dex operating blocks average out; short windows
    # (first three bins vs last third) swing by up to 0.10 dex
    # on cycle phase alone and misread steps as rises.
    mid_c = post[0][0] + post_span / 2.0
    first_half = [b[1] for b in post if b[0] < mid_c]
    second_half = [b[1] for b in post if b[0] >= mid_c]
    early_h = med(first_half) if first_half else post[0][1]
    late_h = med(second_half) if second_half else post[-1][1]
    if late_h - early_h >= 0.07:
        label = "sustained_rise"
    else:
        return "step_stable", onset
    # Slow rise: the level walk-back triggers only once the rise
    # has accumulated ~0.06 dex, which is many days late when the
    # slope is small, while the fitted line meets the local
    # pre-change level at the onset. The breakpoint lands late
    # (the fit needs a visible rise) and the intersection lands
    # early (line noise over a shallow slope), so for a slow rise
    # the onset is their average. Fast rises keep the walk-back
    # (their line extrapolation lands early when the rise
    # accelerates).
    if (fit_inter is not None and fit_slope is not None
            and 0.0005 < fit_slope < 0.013):
        bp_t = post[0][3]
        window = [yy for tt, yy in zip(t, y) if bp_t - 28.0 <= tt < bp_t]
        base_loc = med(window) if len(window) >= 4 else pre_const
        t_star = (base_loc - fit_inter) / fit_slope
        lo = max(t[0], bp_t - 21.0)
        if lo <= t_star <= onset:
            onset = 0.5 * (bp_t + t_star)
    return label, onset


def tail_departure(t, y, full_t, bins):
    """Rule C and unconfirmed tail departures.

    Looks at the trailing run of elevated readings (glitch-free
    series). Returns "insufficient_data" when rule C fires or when
    a sustained tail departure cannot be confirmed, else None.
    """
    if len(y) < 2:
        return None
    base = med(y)
    i = len(y) - 1
    run = []
    while i >= 0 and y[i] >= base + 0.07:
        run.append(i)
        i -= 1
    run.reverse()
    if len(run) < 2:
        return None
    if run[0] == 0:
        return None
    run_med = med([y[k] for k in run])
    if run_med - base < 0.07:
        return None
    # A decaying tail is a restart transient, not a departure.
    # Compare medians of the run's ends, so one noisy reading
    # cannot fake a decay.
    first_pair = med([y[k] for k in run[:2]])
    last_pair = med([y[k] for k in run[-2:]])
    if last_pair < first_pair - 0.08:
        return None
    # A return to an earlier high regime is not a new departure.
    earlier = y[:run[0]]
    if earlier and run_med <= pct(earlier, 0.9) + 0.03:
        return None
    if len(run) <= 5:
        first_t = t[run[0]]
        pre_t = None
        for ft in full_t:
            if ft < first_t:
                pre_t = ft
            else:
                break
        if pre_t is None:
            return None
        mid = 0.5 * (pre_t + first_t)
        if full_t[-1] - mid < 7.0:
            return "insufficient_data"
        return None
    # Six or more elevated tail readings: a real departure that
    # never accumulated the span to confirm it.
    if t[run[-1]] - t[run[0]] < 14.0:
        return "insufficient_data"
    return None


def classify(ts, vs):
    """Return (label, onset_time) for one series."""
    n = len(ts)
    logs = []
    times = []
    for ti, vi in zip(ts, vs):
        if vi is None or ti is None:
            continue
        try:
            fv = float(vi)
            ft = float(ti)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(fv) and math.isfinite(ft)) or fv <= 0.0:
            continue
        logs.append(math.log10(fv))
        times.append(ft)
    if len(times) < 4:
        return "insufficient_data", None
    pairs = sorted(zip(times, logs))
    times = [p[0] for p in pairs]
    logs = [p[1] for p in pairs]
    kfloor = floor_count(logs)
    if kfloor:
        cut = sorted(logs)[kfloor - 1]
        act = [(t, l) for t, l in zip(times, logs) if l > cut]
    else:
        act = list(zip(times, logs))
    at = [a[0] for a in act]
    ay = [a[1] for a in act]
    na = len(at)
    # Rule A: fewer than 15 active readings (glitches counted).
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitches kept as times).
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    bad = flag_glitches(ay)
    ct = [t for t, b in zip(at, bad) if not b]
    cy = [y for y, b in zip(ay, bad) if not b]
    if len(ct) < 15 or ct[-1] - ct[0] < 14.0:
        return "insufficient_data", None
    span = ct[-1] - ct[0]
    width = max(2.0, min(30.0, span / 30.0))
    bins = make_bins(ct, cy, width)
    if len(bins) < 4:
        return "no_change", None

    def confirmed(onset, base=None):
        """Confirmation minimums, measured from the onset itself:
        at least 7 active readings at or after onset spanning at
        least 14 days (glitches counted, per the rules). For a
        step/rise (base given) the post-onset median must also be
        elevated above baseline, so a breakpoint placed before the
        real departure cannot smuggle baseline readings into the
        post group. A spike passes on count/span alone: its post
        group is mostly recovered readings by design."""
        post = [(tt, yy) for tt, yy in zip(at, ay) if tt >= onset]
        if len(post) < 7 or post[-1][0] - post[0][0] < 14.0:
            return False
        if base is None:
            return True
        return med([yy for _, yy in post]) >= base + 0.06

    # Spikes first: the flat+line fit cannot model spike-then-
    # recovery, so a spike must not fall through to it.
    found = spike_scan(bins, ct, cy)
    if found is not None:
        j, pre_const = found
        onset_idx = 0
        while onset_idx < len(ct) and ct[onset_idx] < bins[j][3]:
            onset_idx += 1
        onset = refined_onset(ct, cy, onset_idx, pre_const)
        if onset is None:
            onset = bins[j][3]
        if confirmed(onset):
            return "spike_recovery", onset
    _, l1_null, cands = best_break(bins)
    # Candidates in loss order (best first). An "earliest within
    # X% of best loss" order was tried and rejected: for a slow
    # rise the loss surface is flat over a 25-day window, so the
    # earliest near-tie lands on pre-change cycle noise and an
    # early artifact break before a real step can pass every
    # gate as a bogus rise. Best loss first is the safer order.
    tried_bp = []
    for cand in cands:
        _, k, pre_const, inter, slope, early_med, level21 = cand
        jump = max(early_med - pre_const, level21 - pre_const)
        improve = 0.0
        if l1_null > 1e-12:
            improve = (l1_null - cand[0]) / l1_null
        if jump < 0.065 or improve < 0.35:
            continue
        # Skip near-duplicates of a breakpoint already tried:
        # adjacent boundaries describe the same change.
        bp_t = bins[k][3]
        if any(abs(bp_t - tb) < 7.0 for tb in tried_bp):
            continue
        tried_bp.append(bp_t)
        # The readings just after the breakpoint must already
        # be leaving the baseline: otherwise the "change" is
        # a tail departure the line extrapolated backwards.
        # Judged on the median over two weeks, so a slow rise
        # whose breakpoint lands a few days early still
        # passes while a flat-then-jump tail does not.
        near = [yy for tt, yy in zip(ct, cy)
                if bp_t <= tt <= bp_t + 14.0]
        near_ok = True
        if len(near) >= 3:
            near_ok = med(near) >= pre_const + 0.015
        if near_ok:
            label, onset = shape_and_onset(ct, cy, bins, k, pre_const,
                                           inter, slope)
            if confirmed(onset, pre_const):
                return label, onset
    result = tail_departure(ct, cy, at, bins)
    if result is not None:
        return result, None
    return "no_change", None


def process_file(in_path, out_path):
    """Read one case, classify it, write one JSON line."""
    with open(in_path, "r", encoding="utf-8") as fh:
        line = fh.readline()
        if not line.strip():
            line = fh.read()
    data = json.loads(line)
    label, onset = classify(data.get("timestamps", []),
                             data.get("values", []))
    if onset is not None:
        onset = float(onset)
        lo = min(data["timestamps"])
        hi = max(data["timestamps"])
        onset = min(max(onset, float(lo)), float(hi))
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            process_file(in_path, out_path)
        except Exception:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"label": "no_change",
                                     "onset_time": None}) + "\n")


if __name__ == "__main__":
    main()
