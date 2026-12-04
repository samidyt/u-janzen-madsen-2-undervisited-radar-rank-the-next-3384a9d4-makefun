[![Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/samidyt/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-makefun/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/samidyt/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-makefun/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

An offline forecaster for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
It reads one JSON snapshot of Roblox game records and writes a ranked
shortlist of the games under 25,000 total visits most likely to pass
100,000 visits within the following 30 days.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible
game with a logistic-regression forecaster fitted on make.fun's twelve
public practice snapshots (three quiet, three normal, three viral and
three no-breakout weeks). The fitted coefficients live in `weights.json`.

What the model looks at:

- **Real growth, not spikes.** The recent level and growth slope are
  measured on the steady part of a game's 14-day history; a 1–3 day
  burst far above the game's own baseline is treated as a spike that
  fades within days, never as growth.
- **Whether growth lasts.** Fit quality, biggest day-to-day jump,
  share of rising days, and acceleration tell a steady climber apart
  from a flash in the pan; very steep growth burns out fast, so the
  model has an inverted-U on slope.
- **Staying power.** The share of visits that became favorites and
  the average session length predict how long growth keeps going.
- **New launches.** Games with only a few days of history are scored
  mostly on session length and favorites, since a slope over two days
  means nothing.
- **The week itself.** The platform-wide drift of daily visits: in a
  flat or falling week nothing breaks out, so the program answers with
  an empty list instead of guessing.

Games are ranked by breakout probability (ties break by game id, so
output is byte-identical across runs), keeping only picks at or above
probability 0.4, at most 10.

## Running it

The grader runs `python3 -P -s /bot/main.py` with the case mounted at
`/input/<id>.in`; the answer is written to `/output/<id>.out`. No
arguments are needed. For a local run:

```sh
python3 main.py examples/p01.in /tmp/p01.out
```

## Local verification

Against the kit's 13 public examples (leave-one-snapshot-out fitting,
so the numbers below are honest out-of-sample estimates):

| Check | Result |
| --- | --- |
| Mean checker score (12 practice snapshots) | 0.63 |
| Cases passing the 0.4 bar | 9 / 12 |
| Cases passing the 0.2 bar | 11 / 12 |
| No-breakout weeks answered empty (score 1.0) | 3 / 3 |
| Sponsor example (`ex1`, Tiny Tycoon 2) | pass, score 1.0 |

## Files

| File | What it is |
| --- | --- |
| `main.py` | The entrypoint: snapshot in, ranked list out |
| `weights.json` | Fitted logistic-regression coefficients (data, not code) |
| `README.md` | This file |
| `LICENSE` | MIT |
