#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist
of the eligible games (under 25,000 total visits) most likely to pass
100,000 visits within the 30 days after the snapshot.

How it runs
-----------
The grader mounts one case at /input/<id>.in and expects the answer at
/output/<id>.out. The program finds the single .in file under /input
itself (no arguments needed). For local runs you may also pass the input
and output paths as arguments: ``python3 main.py in.json out.json``.

How it decides
--------------
A logistic-regression forecaster, fitted offline on make.fun's twelve
public practice snapshots (three quiet, three normal, three viral and
three no-breakout weeks). It scores every eligible game from the shape
of its 14-day history:

* a burst-excluded recent level and a log-linear growth slope, so a
  one-day spike (which fades within days) is never mistaken for growth;
* the smoothness of that growth (fit quality, biggest day-to-day jump,
  share of rising days) and whether it is speeding up or slowing down;
* staying-power signals: the share of visits that became favorites
  and the average session length, which predict how long growth lasts;
* launch handling: games with only a few days of history are scored
  mostly on session length and favorites, not on a meaningless slope;
* the week itself: the platform-wide drift of daily visits. In a week
  where the whole platform is flat or falling, nothing breaks out, so
  the program answers with an empty list instead of guessing.

The fitted coefficients live in weights.json next to this file. The
program is deterministic: equal scores break ties by game id, so two
runs over the same snapshot write identical bytes. Standard library
only, no network, runs in well under a second.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _linfit(xs, ys):
    """Least-squares line through (xs, ys); returns (slope, intercept)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = _mean(xs)
    my = _mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0.0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return slope, my - slope * mx


def _log(value):
    return math.log(max(1.0, value))


def _platform_slope(games):
    """Log-linear slope of the whole platform's daily visits.

    In a viral week the platform drifts up, in a normal week it is
    flat, in a quiet week it drifts down, and in a week where nothing
    breaks out it is slowest of all. Used both as a model feature and
    as the empty-list gate.
    """
    if not games:
        return 0.0
    ndays = len(games[0].get("daily_visits") or [])
    if ndays < 2:
        return 0.0
    totals = []
    for day in range(ndays):
        total = 0.0
        for game in games:
            series = game.get("daily_visits") or []
            if day < len(series):
                total += series[day]
        totals.append(total)
    xs = list(range(ndays))
    ys = [math.log(max(1.0, t)) for t in totals]
    slope, _ = _linfit(xs, ys)
    return slope


def _features(game, platform_slope):
    """28 features describing one game's history, in model order."""
    series = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(series)
    visits = game.get("visits") or 0
    favorites = game.get("favorites") or 0
    session = game.get("avg_session_min") or 0.0
    age = game.get("days_since_release") or 1

    first_live = next((i for i, v in enumerate(series) if v > 0), n)
    days_active = n - first_live

    # A burst is a recent 1-3 day spike far above the game's own
    # baseline. It fades within days, so the level and slope below are
    # measured on the steady part of the history, before the burst.
    baseline = _median(series[:11])
    # A launch has a zero baseline (no history before the window), so
    # there is nothing to burst against; only a game with a real
    # baseline can spike.
    burst_mag = (
        max(series[-3:]) / max(1.0, baseline) if baseline > 0 else 1.0
    ) if series else 1.0
    burst = 1.0 if burst_mag > 3.0 else 0.0
    steady = series[:-3] if burst else series

    positions = [i for i, v in enumerate(steady) if v > 0]
    if len(positions) >= 4:
        xs = [float(i) for i in positions]
        ys = [math.log(steady[i]) for i in positions]
        slope, intercept = _linfit(xs, ys)
        fitted = [slope * x + intercept for x in xs]
        mean_y = _mean(ys)
        ss_res = sum((y - f) ** 2 for y, f in zip(ys, fitted))
        ss_tot = sum((y - mean_y) ** 2 for y in ys)
        fit_quality = 1.0 - ss_res / max(ss_tot, 1e-9)
        level = math.exp(intercept + slope * (len(steady) - 1))
        levels = [steady[i] for i in positions]
        jumps = 1.0
        rising = 0.5
        if len(levels) > 1:
            jumps = max(
                levels[k + 1] / max(levels[k], 1.0)
                for k in range(len(levels) - 1)
            )
            rising = _mean(
                [1.0 if levels[k + 1] >= levels[k] else 0.0
                 for k in range(len(levels) - 1)]
            )
        accel = 0.0
        if len(positions) >= 10:
            early_slope, _ = _linfit(xs[:5], ys[:5])
            late_slope, _ = _linfit(xs[-5:], ys[-5:])
            accel = late_slope - early_slope
    elif positions:
        slope, fit_quality, jumps, rising, accel = 0.0, 0.0, 1.0, 0.5, 0.0
        level = steady[positions[-1]]
    else:
        slope, fit_quality, jumps, rising, accel = 0.0, 0.0, 1.0, 0.5, 0.0
        level = 1.0

    fav_ratio = favorites / max(1, visits)
    log_session = math.log(max(0.5, session))
    log_level = _log(level)
    need = BREAKOUT_VISITS - visits
    launch = 1.0 if days_active <= 4 else 0.0
    last3 = _mean(series[-3:]) if series else 0.0
    last7 = _mean(series[-7:]) if series else 0.0

    live = series[first_live:] if first_live < n else [0.0]
    launch_rise = 0.0
    if launch and len(live) >= 2:
        launch_rise = (live[-1] - live[0]) / max(1.0, live[-1])

    return [
        log_level,                                  # 0  log recent level
        slope,                                      # 1  daily log growth
        slope * slope,                              # 2  slope squared
        fit_quality,                                # 3  log-linear fit R^2
        burst,                                      # 4  burst flag
        _log(burst_mag),                            # 5  log burst size
        jumps,                                      # 6  biggest daily jump
        fav_ratio,                                  # 7  favorites / visits
        log_session,                                # 8  log session length
        math.log(max(1.0, age)),                    # 9  log age in days
        launch,                                     # 10 new launch flag
        float(days_active),                         # 11 days with visits
        _log(need),                                 # 12 log visits still needed
        log_level * slope,                          # 13 level x growth
        slope * fav_ratio,                          # 14 growth x favorites
        slope * log_session,                        # 15 growth x session
        launch * log_session,                       # 16 launch x session
        launch * fav_ratio,                         # 17 launch x favorites
        launch * log_level,                         # 18 launch x level
        platform_slope,                             # 19 platform drift
        _log(last3),                                # 20 log last-3-day mean
        rising,                                     # 21 share of rising days
        accel,                                      # 22 late minus early slope
        launch_rise,                                # 23 launch first->last move
        _log(last3) - _log(last7),                  # 24 recent vs weekly mean
        _log(level * 14.0 / max(1, visits)),        # 25 window share of visits
        float(age - days_active),                   # 26 days before the window
        fit_quality * log_level,                    # 27 smooth growth x level
    ]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    top = math.exp(z)
    return top / (1.0 + top)


def rank_games(snapshot, model):
    games = snapshot.get("games") or []
    drift = _platform_slope(games)
    if drift < model["gate"]:
        # A flat or falling platform week: nothing breaks out.
        return []
    mean = model["mu"]
    scale = model["sd"]
    weights = model["w"]
    bias = model["b"]
    tau = model["tau"]
    if not (len(mean) == len(scale) == len(weights) == 28):
        raise ValueError("weights.json does not hold 28 features")

    scored = []
    for game in games:
        visits = game.get("visits")
        game_id = game.get("id")
        if not isinstance(game_id, str) or not isinstance(visits, (int, float)):
            continue
        if visits >= ELIGIBLE_MAX_VISITS:
            continue
        feats = _features(game, drift)
        z = bias
        for value, mu, sd, w in zip(feats, mean, scale, weights):
            z += w * (value - mu) / sd
        scored.append((_sigmoid(z), game_id))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for prob, game_id in scored if prob >= tau][:MAX_PICKS]


def _find_case():
    """Locate the snapshot to read and where to write the answer."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        return sys.argv[1], None
    for directory in ("/input", "input"):
        if os.path.isdir(directory):
            names = sorted(
                name for name in os.listdir(directory) if name.endswith(".in")
            )
            if names:
                return os.path.join(directory, names[0]), None
    return None, None


def main():
    in_path, out_arg = _find_case()
    if in_path is None:
        text = sys.stdin.read()
        snapshot = json.loads(text) if text.strip() else {"games": []}
        out_path = None
        stem = None
    else:
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except (OSError, ValueError):
            # An unreadable snapshot cannot be ranked; answer empty
            # rather than crash, which loses the case either way.
            snapshot = {"games": []}
        stem = os.path.splitext(os.path.basename(in_path))[0]
        if out_arg:
            out_path = out_arg
        else:
            out_dir = "/output" if os.path.isdir("/output") else "output"
            out_path = os.path.join(out_dir, stem + ".out")

    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as handle:
        model = json.load(handle)

    ranked = rank_games(snapshot, model)
    answer = json.dumps({"ranked": ranked}) + "\n"
    if out_path is None:
        sys.stdout.write(answer)
        return
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(answer)


if __name__ == "__main__":
    main()
